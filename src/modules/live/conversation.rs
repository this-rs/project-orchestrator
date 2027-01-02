//! A conversation, in both directions: `GET /ws/chat/{session_id}`.
//!
//! What was said since `last_event` comes first, then the turn that is under way and the messages that wait ([`catch_up`]),
//! and from there all that comes, whichever program runs it. A program that stops ends nothing: the next message starts
//! another one.
//!
//! What the client sends ([`Asks`]) is done in order, beside what the conversation says: a message that starts an engine
//! again can take a minute. All that it sent is done, even when it leaves.

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::anyhow;
use axum::extract::{Path, Query, State};
use axum::response::Response;
use chrono::Utc;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc::{self, error::TrySendError};
use uuid::Uuid;

use super::line::{Line, Opening, Sign};
use crate::api::handlers::OrchestratorState;
use crate::auth::jwt::Claims;
use crate::chat::cancel_relay::ws_error_event;
use crate::chat::discussed;
use crate::chat::envelope::{mode_rank, TRUST_RANK};
use crate::chat::event_stream::{catch_up, live_frame, FrameSink, Said};
use crate::chat::manager::{
    MessageDeliveryError, PermissionDeliveryError, PERMISSION_SCOPE_UNSUPPORTED_RPC,
};
use crate::chat::mirror::{MirrorReadOnly, MIRROR_READ_ONLY};
use crate::chat::pending_queue::QueueOp;
use crate::chat::provenance::TurnAttribution;
use crate::chat::provider::errors::open_failure;
use crate::chat::types::{ChatEvent, PermissionAnswerScope};
use crate::chat::ChatManager;
use crate::modules::chats::session;
use crate::modules::code::Server;
use crate::modules::Result;
use crate::neo4j::models::ChatSessionNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::refs;

/// So many of its messages can wait to be done.
const WAITING: usize = 64;

#[derive(Deserialize)]
pub(super) struct Since {
    /// The number of the last event that the client has.
    #[serde(default)]
    last_event: i64,
}

/// What the client sends.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Asks {
    UserMessage {
        content: String,
        /// Documents that were sent by `POST /api/documents`.
        #[serde(default)]
        attachments: Vec<Uuid>,
        /// To wait for the end of the turn under way. It is interrupted otherwise.
        #[serde(default)]
        queue: bool,
        /// What it points at (`{kind, id}`), written in the message by [`refs::compose`].
        #[serde(default)]
        refs: Vec<Value>,
    },
    /// On a message that waits: `{"op": "edit", "id", "content"}`, or `remove`, `prioritize` and `send_now` with its `id`,
    /// or `snapshot`. The new list is told to all the clients (`pending_queue`).
    QueueOp {
        #[serde(flatten)]
        op: QueueOp,
    },
    /// Ends the turn.
    Interrupt,
    /// Ends what its tools run, and not the turn.
    CancelTools,
    PermissionResponse {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        allow: bool,
        /// For how long: this time when it is not said.
        #[serde(default)]
        scope: PermissionAnswerScope,
    },
    /// The answer to a question.
    InputResponse {
        #[serde(default)]
        id: Option<String>,
        content: String,
    },
    SetPermissionMode {
        mode: String,
    },
    SetModel {
        model: String,
    },
    /// Of the first screens, and without effect: a conversation always goes on by itself, some turns (decision 7b95342a).
    /// The answer says whether it does.
    SetAutoContinue {
        enabled: bool,
    },
}

pub(super) async fn open(
    opening: Opening,
    State(state): Server,
    Path(id): Path<Uuid>,
    Query(since): Query<Since>,
) -> Result<Response> {
    let manager = state.chat()?.clone();
    session(state.orchestrator.neo4j(), id).await?;
    let features = refs::flag::features(manager.refs_v1_enabled());
    let talker = Talker {
        who: opening.who.clone(),
        named: id.to_string(),
        answered: HashSet::new(),
        state,
        manager,
        id,
    };
    Ok(opening.opens(features, move |line| talks(line, talker, since.last_event)))
}

#[async_trait::async_trait]
impl FrameSink for Line {
    async fn send_frame(&mut self, frame: Value) -> bool {
        self.says(&frame).await
    }
}

async fn talks(mut line: Line, talker: Talker, last_event: i64) {
    let (state, manager) = (talker.state.clone(), talker.manager.clone());
    let id = talker.named.clone();
    let elsewhere = state.nats_emitter.as_deref();
    let Ok(mut conversation) = catch_up(&manager, elsewhere, &id, last_event, &mut line).await
    else {
        return;
    };
    let goes_on = talker.goes_on().await;
    let (asks, mut answers) = talker.works();
    let mut holds = line.says(&goes_on).await;
    while holds {
        holds = tokio::select! {
            biased;
            sign = line.sign() => match sign {
                Sign::Says(text) => match takes(&text, &asks) {
                    Ok(()) => true,
                    Err(refusal) => line.says(&refusal).await,
                },
                // A page hears nothing of a ping: a turn that has nothing to say for ten minutes looks like a socket that is
                // dead, and it would open another one.
                Sign::Beat => {
                    let runs = json!({"type": "streaming_status", "is_streaming": true});
                    line.holds(Sign::Beat).await
                        && (!manager.is_session_streaming(&id).await || line.says(&runs).await)
                }
                sign => line.holds(sign).await,
            },
            Some(answer) = answers.recv() => line.says(&answer).await,
            said = conversation.next() => line.says(&match said {
                Said::Event(event) => live_frame(&event, Utc::now()),
                Said::Missed(missed) => json!({"type": "events_lagged", "skipped": missed}),
                Said::Stopped => json!({
                    "type": "session_dormant",
                    "message": "CLI session cleaned up (idle timeout). Will resume on next message.",
                }),
            }).await,
        };
    }
    line.closes(false).await;
}

/// Puts what the client sent among what is to be done.
fn takes(text: &str, asks: &mpsc::Sender<Asks>) -> std::result::Result<(), Value> {
    let asked = serde_json::from_str::<Asks>(text);
    let asked = asked.map_err(|why| refusal(format!("Invalid message format: {why}")))?;
    asks.try_send(asked).map_err(|full| {
        refusal(match full {
            TrySendError::Full(_) => format!("{WAITING} messages wait already: try again later"),
            TrySendError::Closed(_) => "Nothing is done here any more: connect again".to_string(),
        })
    })
}

// ============================================================================
// What is asked
// ============================================================================

/// Who talks to the conversation on this socket.
struct Talker {
    state: OrchestratorState,
    manager: Arc<ChatManager>,
    id: Uuid,
    named: String,
    who: Claims,
    /// The requests for a permission that were answered here.
    answered: HashSet<String>,
}

impl Talker {
    /// Does what comes, one after the other, until the client has left and nothing is left to do. What it gives is for this
    /// client alone.
    fn works(mut self) -> (mpsc::Sender<Asks>, mpsc::Receiver<Value>) {
        let (asks, mut asked) = mpsc::channel(WAITING);
        let (answers, heard) = mpsc::channel(WAITING);
        tokio::spawn(async move {
            while let Some(asked) = asked.recv().await {
                if let Some(answer) = self.does(asked, &answers).await {
                    // Nobody reads it when the client has left.
                    let _ = answers.send(answer).await;
                }
            }
        });
        (asks, heard)
    }

    async fn does(&mut self, asked: Asks, answers: &mpsc::Sender<Value>) -> Option<Value> {
        // The mirror of a sub-agent of Claude Code only reads (P18c). Stopping it does nothing.
        if writes(&asked) && self.manager.refuse_if_mirror(&self.named).await.is_err() {
            return Some(read_only());
        }
        match asked {
            Asks::UserMessage {
                content,
                attachments,
                queue,
                refs,
            } => self.says(&content, &attachments, &refs, queue).await,
            Asks::QueueOp { op } => {
                let held = self.manager.pending_queue_op(&self.named, &op).await;
                let held = held.unwrap_or_else(|why| {
                    tracing::warn!(session = %self.id, %why, "a waiting message was not changed");
                    false
                });
                // Nobody has this conversation: nothing waits.
                (!held).then(|| json!({"type": "pending_queue", "messages": []}))
            }
            Asks::Interrupt => {
                if let Err(why) = self.manager.interrupt(&self.named).await {
                    tracing::warn!(session = %self.id, %why, "a turn was not interrupted");
                }
                None
            }
            Asks::CancelTools => {
                self.stops_tools(answers.clone());
                None
            }
            Asks::PermissionResponse { id, allow, scope } => {
                self.decides(id.unwrap_or_default(), allow, scope).await
            }
            Asks::InputResponse { content, .. } => self.replies(&content).await,
            Asks::SetPermissionMode { mode } => Some(self.takes_mode(&mode).await),
            Asks::SetModel { model } => self.takes_model(&model).await,
            Asks::SetAutoContinue { .. } => Some(self.goes_on().await),
        }
    }

    /// By the same ways as `POST /api/chat/sessions/{id}/messages`: to the program that runs it here, to the server that has
    /// it, or to a program that is started again.
    async fn says(
        &self,
        content: &str,
        files: &[Uuid],
        points: &[Value],
        waits: bool,
    ) -> Option<Value> {
        let store = self.state.orchestrator.neo4j_arc();
        let refs = self.manager.refs_v1_enabled();
        let whole = refs::compose::compose_user_message(&store, content, points, files, refs);
        let whole = match whole.await {
            Ok(whole) => whole,
            Err(why) => return Some(json!(why.to_ws_event())),
        };
        // One that is refused says nothing of the code.
        discussed::link(&self.state, self.id, content);
        let (id, who) = (self.named.as_str(), Some(&self.who));
        let sent = match waits {
            true => {
                self.manager
                    .route_queued_user_message(id, &whole, who)
                    .await
            }
            false => {
                // Whose words these are, as they were typed.
                let whose = TurnAttribution::from_ingress(who, content);
                let sent = self
                    .manager
                    .route_user_message_attributed(id, &whole, who, whose);
                sent.await
            }
        };
        let why = sent.err()?;
        tracing::error!(session = %self.id, ?why, "a message was not delivered");
        Some(undelivered(&why))
    }

    /// Apart: another server that has the conversation can take long to answer, and its events tell what was stopped.
    fn stops_tools(&self, answers: mpsc::Sender<Value>) {
        let (manager, id) = (self.manager.clone(), self.named.clone());
        tokio::spawn(async move {
            let Err(why) = manager.cancel_running_tools(&id).await else {
                return;
            };
            tracing::warn!(session = %id, %why, "the tools were not stopped");
            // One that the client was told of already is not said twice.
            if let Some(event) = ws_error_event(&why) {
                let mut event = json!(event);
                event["seq"] = json!(0);
                let _ = answers.send(event).await;
            }
        });
    }

    /// The answer to a request for a permission, as `POST .../permissions/{request}` takes it. One that nobody waits for any
    /// more changes nothing: the server answered it itself, or another tab did.
    async fn decides(
        &mut self,
        request: String,
        allow: bool,
        scope: PermissionAnswerScope,
    ) -> Option<Value> {
        let refused = match answers_for(self.state.orchestrator.neo4j(), self.id, &self.who).await {
            Err(why) => Some(why),
            Ok(_) => not_for_good(&self.who, allow, scope),
        };
        if let Some(why) = refused {
            tracing::warn!(session = %self.id, %request, why = why.reason(), "a permission was not theirs to give");
            return Some(forbidden(&request, why));
        }
        // Two clicks are one answer.
        if !request.is_empty() && !self.answered.insert(request.clone()) {
            return None;
        }
        let (manager, scoped) = (&self.manager, scope.as_str());
        let sent = manager.route_permission_response(&self.named, &request, allow, scope, true);
        let sent = sent.await;
        tracing::info!(session = %self.id, %request, allow, scope = scoped, ?sent, "a permission was answered");
        let refusal = match sent {
            Ok(_) | Err(PermissionDeliveryError::NotPending) => return None,
            Err(PermissionDeliveryError::ScopeUnsupported(scope)) => unsupported(&request, scope),
            Err(PermissionDeliveryError::SessionDead(_)) => of_request(
                &request,
                "permission_gone",
                None,
                "The program that asked has stopped: go on with a message.",
            ),
            Err(PermissionDeliveryError::Failed(why)) => {
                let why = format!("The answer was not delivered: {why}");
                of_request(&request, "permission_undelivered", None, &why)
            }
        };
        // It was not answered, and can be once more.
        self.answered.remove(&request);
        Some(refusal)
    }

    /// The answer to a question of the program. It is not composed: what looks like a reference in it is a text.
    async fn replies(&self, content: &str) -> Option<Value> {
        let content = refs::compose::inert(content);
        let (manager, id) = (&self.manager, self.named.as_str());
        let sent = match manager.is_session_active(id).await {
            true => manager.send_message(id, &content).await,
            false => {
                let sent = manager.try_remote_send(id, &content, "input_response", None);
                match sent.await {
                    Ok(true) => Ok(()),
                    Ok(false) => Err(anyhow!("the program that asked has stopped")),
                    Err(why) => Err(why),
                }
            }
        };
        let why = sent.err()?;
        tracing::warn!(session = %self.id, %why, "an answer was not delivered");
        Some(refusal(format!("Failed to send the answer: {why}")))
    }

    async fn takes_mode(&self, mode: &str) -> Value {
        let (manager, id) = (&self.manager, self.named.as_str());
        let store = self.state.orchestrator.neo4j();
        let it = match answers_for(store, self.id, &self.who).await {
            Ok(it) => it,
            Err(why) => {
                tracing::warn!(session = %self.id, why = why.reason(), "a permission mode was not theirs to change");
                return refusal(format!("Permission mode not changed: {}", why.reason()));
            }
        };
        if !manager.is_session_active(id).await {
            return refusal("Session not active on this instance".to_string());
        }
        if let Err(why) = manager.set_session_permission_mode(id, mode).await {
            tracing::warn!(session = %self.id, %why, "a permission mode was not changed");
            return refusal(format!("Failed to set permission mode: {why}"));
        }
        if trusts_theirs(&self.who, mode, it.owner.as_deref()) {
            manager.lift_file_scope(id).await;
        }
        json!({"type": "permission_mode_changed", "mode": mode})
    }

    /// Of one that runs, or of the next program. The first tells it in the conversation, and nobody hears the second.
    async fn takes_model(&self, model: &str) -> Option<Value> {
        match self.manager.set_session_model(&self.named, model).await {
            Ok(true) => None,
            Ok(false) => Some(json!({"type": "model_changed", "model": model})),
            Err(why) => {
                tracing::warn!(session = %self.id, %why, "a model was not changed");
                Some(refusal(format!("Failed to set model: {why}")))
            }
        }
    }

    /// Whether it goes on by itself, for the first screens, which have a button for it.
    async fn goes_on(&self) -> Value {
        let enabled = self.manager.get_auto_continue_state(&self.named).await;
        let (id, enabled) = (&self.named, enabled.unwrap_or(true));
        json!({"type": "auto_continue_state_changed", "session_id": id, "enabled": enabled, "seq": 0})
    }
}

fn writes(asked: &Asks) -> bool {
    match asked {
        Asks::UserMessage { .. }
        | Asks::PermissionResponse { .. }
        | Asks::InputResponse { .. }
        | Asks::SetModel { .. }
        | Asks::SetPermissionMode { .. } => true,
        Asks::QueueOp { .. }
        | Asks::Interrupt
        | Asks::CancelTools
        | Asks::SetAutoContinue { .. } => false,
    }
}

// ============================================================================
// Who can answer
// ============================================================================

/// Why an answer is refused before it reaches anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refused {
    /// The conversation is somebody else's.
    NotOwner,
    /// Whose it is could not be read: nobody answers until it can.
    OwnerUnreadable,
    /// Allowed for good by a token or by the account of the server (review of #714).
    NotAPerson,
}

impl Refused {
    fn reason(self) -> &'static str {
        match self {
            Self::NotOwner => "not_owner",
            Self::OwnerUnreadable => "owner_unreadable",
            Self::NotAPerson => "not_a_person",
        }
    }
}

/// The conversation, for who answers in it: the person that it belongs to, or anybody when it is nobody's. Without
/// authentication there is nobody, and one that belongs to somebody is refused, as over HTTP.
async fn answers_for(
    store: &dyn GraphStore,
    id: Uuid,
    who: &Claims,
) -> std::result::Result<ChatSessionNode, Refused> {
    match store.get_chat_session(id).await {
        Ok(Some(it)) if it.answerable_by(&who.sub) => Ok(it),
        Ok(Some(_)) => Err(Refused::NotOwner),
        Ok(None) | Err(_) => Err(Refused::OwnerUnreadable),
    }
}

/// An MCP token or the account of the server answers this time, or for the session.
fn not_for_good(who: &Claims, allow: bool, scope: PermissionAnswerScope) -> Option<Refused> {
    let for_good = allow && scope == PermissionAnswerScope::Always;
    (for_good && !who.may_keep_lasting_approvals()).then_some(Refused::NotAPerson)
}

/// Whether a session may leave the directory of its project from now on (decision fce98b8a): a person trusts one that is
/// theirs. Anybody changes the mode of one that is nobody's, and that changes nothing else.
fn trusts_theirs(who: &Claims, mode: &str, owner: Option<&str>) -> bool {
    who.may_lift_file_scope() && owner == Some(who.sub.as_str()) && mode_rank(mode) >= TRUST_RANK
}

// ============================================================================
// What is refused
// ============================================================================

/// For this client alone: the conversation is not told, and keeps nothing of it.
fn refusal(message: String) -> Value {
    json!({"type": "error", "message": message})
}

/// About one request for a permission, which it names: several can wait.
fn of_request(request: &str, code: &str, reason: Option<&str>, message: &str) -> Value {
    json!(ChatEvent::Error {
        message: message.to_string(),
        parent_tool_use_id: None,
        code: Some(code.to_string()),
        reason: reason.map(str::to_string),
        index: None,
        request_id: Some(request.to_string()),
        image_diagnostic: None,
    })
}

fn forbidden(request: &str, why: Refused) -> Value {
    let message = match why {
        Refused::NotOwner => {
            "Only the person this conversation belongs to can answer its permission requests."
        }
        Refused::OwnerUnreadable => {
            "Who this conversation belongs to could not be checked: nothing was answered, try again."
        }
        Refused::NotAPerson => {
            "Only the person, signed in with their own session, can allow a call for good: nothing was answered."
        }
    };
    of_request(request, "permission_forbidden", Some(why.reason()), message)
}

/// The session cannot keep what was allowed for so long. The request still waits.
fn unsupported(request: &str, scope: PermissionAnswerScope) -> Value {
    let scope = scope.as_str();
    let message = format!(
        "This session cannot keep a permission for the scope '{scope}': answer with a scope it offers."
    );
    let code = PERMISSION_SCOPE_UNSUPPORTED_RPC;
    of_request(request, code, Some(scope), &message)
}

/// One form for all that is written to a mirror: the client knows it by its code.
fn read_only() -> Value {
    json!({"type": "error", "message": MirrorReadOnly.to_string(), "code": MIRROR_READ_ONLY})
}

/// Why a message could not be delivered. What the engine says of it (a vault that is locked, an engine that is not there)
/// comes with its code: the screen shows what to do from it.
fn undelivered(why: &MessageDeliveryError) -> Value {
    let (causes, message): (Vec<&anyhow::Error>, _) = match why {
        MessageDeliveryError::MirrorReadOnly => return read_only(),
        MessageDeliveryError::SendAndResume { send, resume } => (
            vec![send, resume],
            format!("Failed to send message: {resume}"),
        ),
        MessageDeliveryError::Resume(why) => {
            (vec![why], format!("Failed to resume session: {why}"))
        }
    };
    if causes
        .iter()
        .any(|why| why.chain().any(|it| it.is::<MirrorReadOnly>()))
    {
        return read_only();
    }
    let mut refusal = refusal(message);
    let typed = |why: &&anyhow::Error| {
        let engine = why.chain().find_map(|it| it.downcast_ref())?;
        Some(open_failure(engine, None))
    };
    if let Some(failure) = causes.iter().find_map(typed) {
        refusal["code"] = json!(failure.code);
        refusal["message"] = json!(failure.message);
        refusal["retryable"] = json!(failure.retryable);
        if let Some(engine) = &failure.provider_id {
            refusal["provider_id"] = json!(engine);
        }
    }
    refusal
}

#[cfg(test)]
mod tests;
