//! Talking: a conversation is opened by its first message, goes on by the next ones, asks for permissions, and is stopped.
//!
//! What a person does here is what the WebSocket does, by the same ways of [`ChatManager`]: a dead socket never leaves a
//! turn that cannot be stopped, nor a question without an answer.

use std::collections::HashSet;
use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::{Extension, Json};
use nexus_claude::agent::SubagentRequest;
use po_contract::conversations::Spilled;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::sessions::{session, shown, tell, unknown};
use super::{a_person_chooses, caller, told, Signed};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::attention::{permission_status, PermissionStatus};
use crate::chat::cancel_relay::CancelRelayError;
use crate::chat::discussed;
use crate::chat::effort::{EffortChoice, SessionEffortError};
use crate::chat::envelope::{self, mode_rank, SpawnCaller, TRUST_RANK};
use crate::chat::event_stream::wire_seconds;
use crate::chat::manager::{
    MessageDeliveryError, PermissionDeliveryError, PERMISSION_SCOPE_UNSUPPORTED_RPC,
};
use crate::chat::mirror::MirrorReadOnly;
use crate::chat::provenance::TurnAttribution;
use crate::chat::provider::errors::{classify_open_error, OpenFailure};
use crate::chat::spill;
use crate::chat::types::{
    ChatRequest, ChatSession, CreateSessionResponse, PermissionAnswerScope, SessionRoutingError,
    SessionRoutingRequest, SwitchProviderError, SwitchProviderResponse,
};
use crate::chat::ChatManager;
use crate::events::CrudAction;
use crate::modules::code::{Answer, Server};
use crate::modules::{said as says_something, Result};
use crate::neo4j::models::ChatEventRecord;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::refs::compose::compose_user_message;

// ============================================================================
// Opening one, or taking one up again
// ============================================================================

/// Whether a session that is opened may leave the directory of its project (decision fce98b8a): a person opens a new one
/// and says trust by its name. One that is taken up again, a mode that nobody said, and all that an agent asks do not.
pub(crate) fn leaves_its_directory(caller: &SpawnCaller, asked: &ChatRequest) -> bool {
    let person = asked.user_claims.as_ref();
    let trusts = asked.permission_mode.as_deref();
    matches!(caller, SpawnCaller::Human)
        && asked.session_id.is_none()
        && person.is_some_and(|claims| claims.may_lift_file_scope())
        && trusts.is_some_and(|mode| mode_rank(mode) >= TRUST_RANK)
}

/// The first message of a conversation, or the next one of that which `session_id` names.
pub(super) async fn open(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Json(mut asked): Json<ChatRequest>,
) -> Answer<CreateSessionResponse> {
    EffortChoice::of_request(asked.effort.as_deref()).map_err(AppError::Effort)?;
    // A conversation that calls through its own MCP server is held to its envelope (A17); a person is not.
    let caller = caller(&state, &claims, &headers)?;
    // Whose the session is, and what its tools may do in their name.
    asked.user_claims = claims.map(|claims| claims.0);
    // Never what the body says.
    asked.file_scope_lifted = leaves_its_directory(&caller, &asked);
    let manager = state.chat()?;
    // The child of an agent counts among those of its parent from now on, and until it is alive: another that is opened
    // at the same time would pass over how many there can be.
    let new = asked.session_id.is_none();
    let counted = new.then(|| caller.reserve_opening(&manager.child_openings));
    let counted = counted.flatten();
    let store = state.orchestrator.neo4j_arc();
    if let SpawnCaller::Agent { session_id, .. } = &caller {
        match asked.session_id.as_deref() {
            Some(other) => envelope::ensure_child_of(store.as_ref(), session_id, other).await?,
            None => {
                let most = manager.max_live_children();
                let envelope = envelope::envelope_for_caller(
                    store.as_ref(),
                    manager.as_ref(),
                    &caller,
                    most,
                    counted.as_ref(),
                );
                let envelope = envelope.await?.expect("an agent has an envelope");
                let mode = manager.default_permission_mode().await;
                envelope.apply(&mut asked, &mode)?;
                let parent = envelope::conversation_spawned_by(envelope.parent_session_id);
                asked.spawned_by = Some(parent);
            }
        }
    }
    // What the message points at and the files that go with it are written in it once, before it is kept and sent; what
    // looks like it in the text itself does nothing.
    let refs = manager.refs_v1_enabled();
    let (points, files) = (&asked.refs, &asked.attachments);
    asked.message = compose_user_message(&store, &asked.message, points, files, refs).await?;
    asked.attachments.clear();
    asked.refs.clear();

    if let Some(id) = asked.session_id.clone() {
        return take_up(&state, manager, &id, asked).await;
    }
    // An agent has its answer at once, and is told of a refusal in its own conversation (issue #1056): what it cannot
    // afford is a call that lasts (107 s were measured before the session was even kept, of the 120 that a client gives).
    // A person sees the refusal where they asked, and where the session runs. What the message says is not linked to a
    // session that may be refused.
    if let SpawnCaller::Agent { session_id, .. } = caller {
        let opened = manager.create_session_detached(asked, Some(session_id), counted);
        return Ok(Json(opened));
    }
    let provider = asked.provider.clone();
    let opened = manager.create_session(&asked).await;
    let opened = opened.map_err(|why| AppError::from_open_error(why, provider.as_deref()))?;
    // The manager says itself that it was opened.
    if let Ok(id) = opened.session_id.parse() {
        discussed::link(&state, id, &asked.message);
    }
    Ok(Json(opened))
}

/// To the program that runs it here, to the server that has it, or to a program that is started again.
async fn take_up(
    state: &OrchestratorState,
    manager: &Arc<ChatManager>,
    id: &str,
    asked: ChatRequest,
) -> Answer<CreateSessionResponse> {
    let malformed = |_| AppError::BadRequest("Invalid session_id UUID".to_string());
    let session_id = Uuid::parse_str(id).map_err(malformed)?;
    let provider = asked.provider.as_deref();
    let refused = |why| AppError::from_open_error(why, provider);
    // The mirror of a sub-agent takes no message (P18c).
    let mirror = manager.refuse_if_mirror(id).await;
    mirror.map_err(|why| AppError::from_open_error(why, None))?;
    let bound = manager.check_provider_binding(id, provider).await;
    bound.map_err(refused)?;
    // Before one looks for who has it, which can last: a session that is taken up meanwhile then has this message, instead
    // of being started over (follow-up of the review of #696).
    let from = manager.resume_point(id).await;
    let says = &asked.message;
    if manager.is_session_active(id).await {
        manager.send_message(id, says).await?;
    } else {
        let elsewhere = manager.try_remote_send(id, says, "user_message", None);
        if !elsewhere.await.unwrap_or(false) {
            let who = asked.user_claims.as_ref();
            let resumed = manager.resume_session_from(id, says, who, from).await;
            resumed.map_err(|why| {
                let named = classify_open_error(&why, None).is_some();
                match !named && why.to_string().contains("not found") {
                    true => unknown(session_id),
                    false => refused(why),
                }
            })?;
        }
    }
    discussed::link(state, session_id, says);
    let resumed = json!({"project_slug": asked.project_slug, "resumed": true});
    tell(state, CrudAction::Updated, session_id, Some(resumed));
    // It keeps its place and what it may do: who takes it up learns that it only reads.
    let it = session(state.orchestrator.neo4j(), session_id).await?;
    Ok(Json(CreateSessionResponse {
        session_id: id.to_string(),
        stream_url: format!("/ws/chat/{id}"),
        execution_place: it.execution_place,
        access: it.access,
        notices: Vec::new(),
    }))
}

// ============================================================================
// What is said
// ============================================================================

#[derive(Deserialize)]
pub(super) struct Page {
    /// 50 when it is not said, 1000 at most.
    limit: Option<usize>,
    #[serde(default)]
    offset: usize,
    /// A time, in seconds since the epoch: the page is the one that has it in its middle, and says where it is.
    around: Option<f64>,
}

/// Where a page of `limit` events begins for `at` to be in its middle. The events are in order: each step of the search
/// reads one of them.
async fn around(store: &dyn GraphStore, id: Uuid, at: f64, limit: usize) -> Result<usize> {
    let total = store.count_chat_events(id).await?;
    let (mut from, mut to) = (0, total);
    while from < to {
        let middle = from + (to - from) / 2;
        let one = store.get_chat_events_paginated(id, middle, 1).await?;
        let is_before = one
            .first()
            .is_some_and(|it| wire_seconds(it.created_at) < at);
        match is_before {
            true => from = middle + 1,
            false => to = middle,
        }
    }
    let limit = limit as i64;
    let first = (from - limit / 2).min(total - limit);
    Ok(first.max(0) as usize)
}

/// What was said and done, in order: each event as the stream gave it, with its rank and its time (seconds since the
/// epoch, and their fraction). The interface makes the conversation again from them.
pub(super) async fn said(
    State(state): Server,
    Path(id): Path<Uuid>,
    Query(asked): Query<Page>,
) -> Answer<Value> {
    session(state.orchestrator.neo4j(), id).await?;
    let limit = asked.limit.unwrap_or(50).min(1000);
    let (named, chat) = (id.to_string(), state.chat()?);
    let offset = match asked.around {
        Some(at) => around(state.orchestrator.neo4j(), id, at, limit).await?,
        None => asked.offset,
    };
    let page = chat.get_session_messages(&named, Some(limit), Some(offset));
    let page = page.await?;
    let messages: Vec<Value> = page.events.iter().map(event).collect();
    Ok(Json(json!({
        "messages": messages, "total_count": page.total_count, "has_more": page.has_more,
        "offset": page.offset, "limit": page.limit,
    })))
}

/// The old ones do not say what they are. The `id` of a tool stays: it is what its result answers to.
fn event(kept: &ChatEventRecord) -> Value {
    let kind = &kept.event_type;
    // The text that was taken out of an answer is asked for by its name (`spilled`).
    let read = match spill::told(kept) {
        Some(told) => Ok(told),
        None => serde_json::from_str(&kept.data),
    };
    let mut event = read.unwrap_or_else(|_| json!({"type": kind, "raw": kept.data}));
    if let Some(event) = event.as_object_mut() {
        event.entry("type").or_insert_with(|| json!(kind));
        event.entry("id").or_insert_with(|| json!(kept.id));
        event.insert("seq".into(), json!(kept.seq));
        let at = json!(wire_seconds(kept.created_at));
        event.insert("created_at".into(), at);
    }
    event
}

/// So much of a text is given at once.
const PART: usize = 256 * 1024;

#[derive(Deserialize)]
pub(super) struct Part {
    /// The rank of the result that it was taken from, when the client knows it.
    seq: Option<i64>,
    /// Where it begins, in bytes.
    #[serde(default)]
    from: usize,
}

/// An answer that was too long for a model, whole: the conversation has its start and its end, and this has all of it, a
/// part at a time.
pub(super) async fn spilled(
    State(state): Server,
    Path((id, key)): Path<(Uuid, Uuid)>,
    Query(part): Query<Part>,
) -> Answer<Spilled> {
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let text = spill::read_spill(store, id, &key.to_string(), part.seq).await?;
    let nothing = || AppError::NotFound(format!("No result is kept under {key} in this session"));
    let text = text.ok_or_else(nothing)?;
    if !text.is_char_boundary(part.from) {
        let why = format!("`from` is not the start of a character: {}", part.from);
        return Err(AppError::BadRequest(why));
    }
    let rest = &text[part.from..];
    let mut end = rest.len().min(PART);
    while !rest.is_char_boundary(end) {
        end -= 1;
    }
    let next = part.from + end;
    Ok(Json(Spilled {
        text: rest[..end].to_string(),
        bytes: text.len() as u64,
        next: (next < text.len()).then_some(next as u64),
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Message {
    content: String,
    /// Documents that were sent by `POST /api/documents`.
    #[serde(default)]
    attachments: Vec<Uuid>,
    /// What it points at (`{kind, id}`), written in the message by `refs::compose`.
    #[serde(default)]
    refs: Vec<Value>,
}

fn read_only() -> AppError {
    AppError::Provider(Box::new(MirrorReadOnly::failure()))
}

/// The next message, or the answer to a question, whether its program still runs or not: one that stopped is started
/// again, and the conversation keeps what it is.
pub(super) async fn say(
    State(state): Server,
    Path(id): Path<Uuid>,
    claims: Signed,
    Json(message): Json<Message>,
) -> Answer<Value> {
    let manager = state.chat()?;
    says_something("content", &message.content)?;
    let it = session(state.orchestrator.neo4j(), id).await?;
    if it.mirror_of.is_some() {
        return Err(read_only());
    }
    let who = claims.as_ref().map(|claims| &claims.0);
    // Whose words these are, as they were typed: read in the token, never in the body.
    let whose = TurnAttribution::from_ingress(who, &message.content);
    let store = state.orchestrator.neo4j_arc();
    let refs = manager.refs_v1_enabled();
    let (points, files) = (&message.refs, &message.attachments);
    let says = compose_user_message(&store, &message.content, points, files, refs).await?;
    // One that is refused says nothing of the code.
    let named = id.to_string();
    discussed::link(&state, id, &message.content);
    let sent = manager.route_user_message_attributed(&named, &says, who, whose);
    match sent.await {
        Ok((routed, turn)) => Ok(Json(json!({"routed": routed, "turn_id": turn}))),
        Err(MessageDeliveryError::MirrorReadOnly) => Err(read_only()),
        // Why it could not be started again is what who writes has to know: a vault that is locked, an engine that is not
        // there.
        Err(MessageDeliveryError::Resume(why))
        | Err(MessageDeliveryError::SendAndResume { resume: why, .. }) => {
            Err(AppError::from_open_error(why, None))
        }
    }
}

// ============================================================================
// What it asks
// ============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Answered {
    allow: bool,
    /// For how long: this time when it is not said.
    #[serde(default)]
    scope: PermissionAnswerScope,
}

/// The answer of a person to a program that asks for a permission. 409 for one that was decided already (two clicks, two
/// tabs), and 410 when who asked is gone: the answer is refused, never lost without a word.
pub(super) async fn answer(
    State(state): Server,
    Path((id, request)): Path<(Uuid, String)>,
    claims: Signed,
    Json(says): Json<Answered>,
) -> Answer<Value> {
    let manager = state.chat()?;
    says_something("request_id", &request)?;
    let store = state.orchestrator.neo4j();
    let it = session(store, id).await?;
    if it.mirror_of.is_some() {
        return Err(read_only());
    }
    let who = claims.as_ref().map(|claims| &claims.0);
    // Somebody else could allow a call in the conversation of another (review of #679). Without authentication there is
    // nobody, and one that belongs to somebody is refused to them, as on the WebSocket.
    if !it.answerable_by(who.map_or("", |who| who.sub.as_str())) {
        let why = "only the person this conversation belongs to can answer its permission requests";
        return Err(AppError::Forbidden(why.to_string()));
    }
    // An MCP token or the account of the server answers this time, or for the session (review of #714).
    let for_good = says.allow && says.scope == PermissionAnswerScope::Always;
    if for_good && !who.is_some_and(Claims::may_keep_lasting_approvals) {
        let why = "only the person, signed in with their own session, can allow a call for good";
        return Err(AppError::Forbidden(why.to_string()));
    }
    let decided = || {
        let why = format!("permission request {request} was already decided");
        Err(AppError::Conflict(why))
    };
    let known = async || -> Result<PermissionStatus> {
        let asked = store.get_attention_events(&[id]).await?;
        Ok(permission_status(&asked, &request))
    };
    // What was decided stays so, even when the program has stopped since.
    if known().await? == PermissionStatus::Decided {
        return decided();
    }
    let named = id.to_string();
    let sent = manager.route_permission_response(&named, &request, says.allow, says.scope, true);
    match sent.await {
        Ok(routed) => Ok(Json(json!({ "routed": routed }))),
        Err(PermissionDeliveryError::SessionDead(_)) => Err(AppError::Gone(GONE.to_string())),
        // The program lives and waits for no such answer: it was decided a moment ago, or never asked.
        Err(PermissionDeliveryError::NotPending) => match known().await? {
            PermissionStatus::Unknown => {
                let why = format!("no permission request {request} on session {id}");
                Err(AppError::NotFound(why))
            }
            _ => decided(),
        },
        Err(PermissionDeliveryError::ScopeUnsupported(scope)) => {
            Err(AppError::BadRequest(format!(
                "{PERMISSION_SCOPE_UNSUPPORTED_RPC}: this session cannot keep a permission for \
                 the scope '{}'",
                scope.as_str()
            )))
        }
        Err(PermissionDeliveryError::Failed(why)) => Err(why.into()),
    }
}

const GONE: &str = "le CLI qui demandait s'est arrêté ; continue par un message \
     (POST .../messages)";

// ============================================================================
// Stopping it
// ============================================================================

/// `{}`, or nothing: all of it.
#[derive(Default, Deserialize)]
pub(super) struct Interruption {
    /// `turn_and_tools`, or `turn` alone: what its tools run in the background goes on.
    scope: Option<String>,
    /// With those that it opened, and theirs.
    #[serde(default)]
    cascade: bool,
}

/// Ends its turn. The answer says whether it was: here (`delivered`), or asked to the server that has it (`routed:
/// nats`), or nowhere, and the interface stops saying that it is being stopped.
pub(super) async fn interrupt(
    State(state): Server,
    Path(id): Path<Uuid>,
    asked: Option<Json<Interruption>>,
) -> Answer<Value> {
    let manager = state.chat()?;
    let asked = asked.map(|asked| asked.0).unwrap_or_default();
    let tools = match asked.scope.as_deref().unwrap_or("turn_and_tools") {
        "turn_and_tools" => true,
        "turn" => false,
        other => {
            let why =
                format!("unknown interrupt scope '{other}' (expected 'turn' or 'turn_and_tools')");
            return Err(AppError::BadRequest(why));
        }
    };
    let mut others = None;
    if asked.cascade {
        // Those that were opened last first: a parent has no time to open another one while its own are stopped.
        let mut below = vec![];
        let mut seen = HashSet::from([id]);
        let mut left = vec![id];
        while let Some(parent) = left.pop() {
            for child in state
                .orchestrator
                .neo4j()
                .get_session_children(parent)
                .await?
            {
                if seen.insert(child.id) {
                    below.push(child.id);
                    left.push(child.id);
                }
            }
        }
        let mut stopped = 0;
        for child in below.iter().rev().map(Uuid::to_string) {
            let active = manager.is_session_active(&child).await;
            if active && manager.interrupt_scoped(&child, tools).await.is_ok() {
                stopped += 1;
            }
        }
        others = Some(json!({"stopped": stopped, "total": below.len()}));
    }
    let outcome = manager.interrupt_scoped(&id.to_string(), tools).await?;
    let mut says = serde_json::to_value(&outcome).map_err(anyhow::Error::from)?;
    if let Some(others) = others {
        says["cascade"] = others;
    }
    Ok(Json(says))
}

/// Stops the tools that run, and not the turn: who works sees that its command was cut, and goes on (decision d2bf0e7b).
/// `capped`: it was asked too often. Another server that has the session does it, and says what it did.
pub(super) async fn cancel_tools(State(state): Server, Path(id): Path<Uuid>) -> Answer<Value> {
    let cut = state.chat()?.cancel_running_tools(&id.to_string()).await;
    let cut = serde_json::to_value(cut.map_err(not_stopped)?);
    Ok(Json(cut.map_err(anyhow::Error::from)?))
}

/// Stops one of those that run in the background, by its `tool_use_id`; one that is over already stays so.
pub(super) async fn cancel_task(
    State(state): Server,
    Path((id, task)): Path<(Uuid, String)>,
) -> Answer<Value> {
    let cut = state.chat()?.cancel_task(&id.to_string(), &task).await;
    let cut = serde_json::to_value(cut.map_err(not_stopped)?);
    Ok(Json(cut.map_err(anyhow::Error::from)?))
}

/// Why nothing was stopped: its engine cannot (`unsupported`, 422), or the server that has the session did not say
/// (`owner_unreachable` 409, `owner_timeout` 504, `session_gone` 410, `owner_protocol` and `owner_failed` 502). What
/// timed out may have been done: for the tools, asking again would stop those that were started since.
pub(super) fn not_stopped(why: anyhow::Error) -> AppError {
    let relay = why
        .chain()
        .find_map(|it| it.downcast_ref::<CancelRelayError>());
    let said = match relay {
        Some(relay) => Some(relay.failure()),
        None => classify_open_error(&why, None),
    };
    match said {
        Some(failure) => {
            tracing::warn!(code = failure.code, error = %why, "nothing was stopped");
            AppError::Provider(Box::new(failure))
        }
        None => why.into(),
    }
}

/// What it runs in the background, as the stream says it: who connects again has it at once.
pub(super) async fn background_tasks(State(state): Server, Path(id): Path<Uuid>) -> Answer<Value> {
    let tasks = state.chat()?;
    let tasks = tasks.get_active_background_tasks(&id.to_string()).await;
    Ok(Json(json!({ "tasks": tasks })))
}

// ============================================================================
// Which model, how hard, on which engine
// ============================================================================

/// How this conversation is routed from its next turn on: left to PO, or among the models that the person ticked; one
/// alone is imposed. Its engine stays the one that it has: `switch-provider` moves it. The settings of the project and of
/// the server do not change.
pub(super) async fn set_routing(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Json(asked): Json<SessionRoutingRequest>,
) -> Answer<ChatSession> {
    let why = "only a signed-in user can change how a conversation is routed";
    a_person_chooses(&state, &claims, &headers, why)?;
    let manager = state.chat()?;
    let set = manager.set_session_routing(&id.to_string(), &asked).await;
    let it = set.map_err(|why| match why.downcast_ref::<SessionRoutingError>() {
        Some(SessionRoutingError::NotFound) => unknown(id),
        Some(refusal) => {
            AppError::refused(StatusCode::BAD_REQUEST, refusal.code(), refusal.to_string())
        }
        None => why.into(),
    })?;
    let routed = json!({"routing_mode": it.routing_mode, "routed_by": it.routed_by});
    tell(&state, CrudAction::Updated, id, Some(routed));
    // What the next turn can carry changes with it.
    let (_, images) = told(it.capabilities.as_deref());
    let mut it = shown(&state, it).await;
    it.effective_capabilities = manager
        .effective_capabilities(&id.to_string(), images)
        .await;
    Ok(it)
}

/// How hard its model thinks, from its next turn on: `low` to `max`, `auto`, or nothing for what the engine does by
/// itself. `effort` is what was asked, and `effort_applied` what the engine confirmed.
pub(super) async fn set_effort(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Json(asked): Json<Value>,
) -> Answer<ChatSession> {
    let why = "only a signed-in user can change the reasoning effort of a conversation";
    a_person_chooses(&state, &claims, &headers, why)?;
    let effort = EffortChoice::from_body(&asked).map_err(AppError::Effort)?;
    let chat = state.chat()?;
    let set = chat.set_session_effort(&id.to_string(), effort).await;
    let it = set.map_err(|why| match why.downcast::<SessionEffortError>() {
        Ok(refusal) => AppError::Effort(refusal),
        Err(why) => AppError::from_open_error(why, None),
    })?;
    let effort = json!({"effort": it.effort});
    tell(&state, CrudAction::Updated, id, Some(effort));
    Ok(shown(&state, it).await)
}

#[derive(Deserialize)]
pub(super) struct Elsewhere {
    provider: String,
    /// That of the instance when it is not said.
    model: Option<String>,
    /// What is said next, there: what was said before goes with it.
    message: String,
    /// The files that go with this message, and what it points at, as for any other.
    #[serde(default)]
    attachments: Vec<Uuid>,
    #[serde(default)]
    refs: Vec<Value>,
}

/// Goes on with another engine: a session is opened there, in the same project, what was said is told to it, and the
/// old one is closed. When that is refused, the old one is left as it is. What it said goes to another place: an agent
/// does not decide it.
pub(super) async fn switch_provider(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Json(to): Json<Elsewhere>,
) -> Answer<SwitchProviderResponse> {
    let why = "only a signed-in user can move a conversation to another provider";
    a_person_chooses(&state, &claims, &headers, why)?;
    let who = claims.map(|claims| claims.0);
    let named = id.to_string();
    let manager = state.chat()?;
    // A move without a word is refused as it was: what goes with a message does not make one.
    let message = match to.message.trim().is_empty() {
        true => to.message,
        false => {
            let store = state.orchestrator.neo4j_arc();
            let refs = manager.refs_v1_enabled();
            let (points, files) = (&to.refs, &to.attachments);
            compose_user_message(&store, &to.message, points, files, refs).await?
        }
    };
    let moved =
        manager.switch_session_provider(&named, &to.provider, to.model.as_deref(), &message, who);
    Ok(Json(moved.await.map_err(|why| not_moved(why, id))?))
}

/// What is wrong with the move itself, else why the session could not be opened there.
pub(super) fn not_moved(why: anyhow::Error, id: Uuid) -> AppError {
    let Some(refusal) = why.downcast_ref::<SwitchProviderError>() else {
        return AppError::from_open_error(why, None);
    };
    let says = refusal.to_string();
    match (refusal, refusal.code()) {
        (SwitchProviderError::NotFound, _) => unknown(id),
        (SwitchProviderError::SameProvider(same), Some(code)) => {
            AppError::Provider(Box::new(OpenFailure {
                provider_id: Some(same.clone()),
                ..OpenFailure::refusal(400, code, says)
            }))
        }
        (_, Some(code)) => AppError::refused(StatusCode::BAD_REQUEST, code, says),
        (_, None) => AppError::BadRequest(says),
    }
}

// ============================================================================
// The sub-agents of a conversation
// ============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Task {
    /// All that it needs to know: it sees nothing else.
    prompt: String,
    description: Option<String>,
    /// The kind of agent (`.claude/agents`, the registry).
    subagent_type: Option<String>,
    /// The session that asks, if it says so: another is refused.
    session_id: Option<String>,
}

/// The session whose sub-agent it will be: that of the token.
pub(super) fn parent(caller: &SpawnCaller, named: Option<&str>) -> Result<String> {
    let SpawnCaller::Agent { session_id, .. } = caller else {
        let why =
            "run_subagent is a chat session's sub-agent tool: only a session's own MCP server \
                   may call it";
        return Err(AppError::Forbidden(why.to_string()));
    };
    let another = named.map(str::trim).filter(|named| !named.is_empty());
    if let Some(another) = another.filter(|named| named != session_id) {
        return Err(AppError::Forbidden(format!(
            "a session runs its own sub-agents only: this call comes from session {session_id}, \
             not {another}"
        )));
    }
    Ok(session_id.clone())
}

/// A sub-agent of the conversation that asks, routed as those of a native engine are. It answers as soon as the child is
/// alive, and what the child found comes later, as a message to its parent (`<task-notification>`).
pub(super) async fn run_subagent(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Json(task): Json<Task>,
) -> Answer<Value> {
    let caller = caller(&state, &claims, &headers)?;
    let parent = parent(&caller, task.session_id.as_deref())?;
    // What the token could do when it was given: a parent that may do more since then does not raise it.
    let ceiling = match &caller {
        SpawnCaller::Agent { token_ceiling, .. } => token_ceiling.as_deref(),
        SpawnCaller::Human => None,
    };
    if task.prompt.trim().is_empty() {
        let why = "prompt is required: everything the sub-agent needs";
        return Err(AppError::BadRequest(why.to_string()));
    }
    // The call of a model has an id, by which its report comes back: this one is given its own.
    let call = format!("po_sub_{}", Uuid::new_v4().simple());
    let mut asked = SubagentRequest::new(call, task.prompt);
    let given = |text: Option<String>| text.filter(|text| !text.trim().is_empty());
    asked.description = given(task.description);
    asked.subagent_type = given(task.subagent_type);
    let who = claims.map(|Extension(claims)| claims);
    let launched = Arc::clone(state.chat()?).launch_subagent(&parent, who, &asked, ceiling);
    let launched = launched.await.map_err(AppError::Conflict)?;
    Ok(Json(json!({
        "child_session_id": launched.child_session_id,
        "provider": launched.provider,
        "model": launched.model,
        "tool_use_id": launched.tool_use_id,
        "status": "launched",
        "report": "arrives later in this conversation as a <task-notification> message",
    })))
}
