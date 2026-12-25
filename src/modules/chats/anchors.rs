//! What a conversation is anchored on: a person or an agent says that it is about a thing of the project, and in what
//! role (`focus`, `mention`, `origin`).
//!
//! Each set has a version, which every answer says and gives as an `ETag`: a change that names the one it read
//! (`If-Match`, or the `version` of an anchor) is refused when it is not the last (409, with the set as it is). Who
//! places an anchor is read in the token, and what each may do in `chat::anchor`. A change is told on `/ws/events`
//! (`chat_session`, `updated`, `anchors`).

use std::collections::BTreeSet;

use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::sessions::{at_work_now, tell, unknown, view};
use super::Signed;
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::{agent_session_binding, Claims};
use crate::chat::anchor::{
    validate_target_id, AnchorActor, AnchorError, AnchorOp, AnchorRole, AnchorSet, AnchorSetChange,
    AnchorState, AnchorTargetType, NewAnchor,
};
use crate::chat::envelope;
use crate::events::CrudAction;
use crate::modules::code::{Answer, Server};
use crate::modules::Result;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

// ============================================================================
// Who, and of which version
// ============================================================================

/// Who places an anchor, and what the journal calls them: never a secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Placed {
    pub(super) by: AnchorActor,
    pub(super) actor: String,
}

/// A person who signed in with their own session; anything else is an agent. Without authentication, who does not say
/// that it is a conversation (`X-Session-Id`) is a person, as [`envelope::identify_caller`] has it.
pub(super) fn placed_by(claims: Option<&Claims>, session: Option<&str>, signed: bool) -> Placed {
    let agent = |actor| Placed {
        by: AnchorActor::Agent,
        actor,
    };
    let person = |who: &str| Placed {
        by: AnchorActor::User,
        actor: format!("user:{who}"),
    };
    if let Some(claims) = claims.filter(|claims| claims.is_agent_session()) {
        let bound = agent_session_binding(claims);
        let session = bound.map(|bound| bound.session_id).unwrap_or_default();
        return agent(format!("agent_session:{session}"));
    }
    let session = session.map(str::trim).filter(|session| !session.is_empty());
    match (claims, session) {
        (_, Some(session)) if !signed => agent(format!("agent_session:{session}")),
        (claims, _) if !signed => person(claims.map_or("local", |claims| &claims.sub)),
        (Some(claims), _) if claims.may_keep_lasting_approvals() => person(&claims.sub),
        (Some(claims), _) if claims.is_mcp_token() => agent(format!("mcp_token:{}", claims.sub)),
        (Some(claims), _) => agent(format!("token:{}", claims.sub)),
        (None, _) => agent("unauthenticated".to_string()),
    }
}

fn who(state: &OrchestratorState, claims: &Signed, headers: &HeaderMap) -> Placed {
    let claims = claims.as_ref().map(|claims| &claims.0);
    let session = envelope::session_header(headers);
    placed_by(claims, session, state.auth_config.is_some())
}

/// `If-Match`: `"<n>"`, `W/"<n>"` or `<n>`; `*`, or nothing, for whatever version it is.
pub(super) fn version_read(headers: &HeaderMap) -> Result<Option<u64>> {
    let Some(says) = headers.get(header::IF_MATCH) else {
        return Ok(None);
    };
    let wrong = |why: String| AppError::BadRequest(format!("If-Match: {why}"));
    let says = says
        .to_str()
        .map_err(|_| wrong("not a valid header value".to_string()))?
        .trim();
    if says == "*" {
        return Ok(None);
    }
    let version = says.strip_prefix("W/").unwrap_or(says).trim_matches('"');
    let expected = "expected the ETag of the anchor set (\"<n>\"), got";
    let version = version.parse().map(Some);
    version.map_err(|_| wrong(format!("{expected} {says}")))
}

fn target_type(says: &str) -> Result<AnchorTargetType> {
    AnchorTargetType::parse(says).ok_or_else(|| {
        let known = AnchorTargetType::ALL.iter().map(|kind| kind.as_str());
        let known = known.collect::<Vec<_>>().join(", ");
        let why = format!("unknown target_type `{says}` (expected one of {known})");
        AppError::BadRequest(why)
    })
}

fn role(says: &str) -> Result<AnchorRole> {
    AnchorRole::parse(says).ok_or_else(|| {
        let why = format!("unknown role `{says}` (expected focus, mention or origin)");
        AppError::BadRequest(why)
    })
}

// ============================================================================
// Reading and changing the set
// ============================================================================

fn answered(status: StatusCode, version: u64, says: Value) -> Response {
    let etag = [(header::ETAG, format!("\"{version}\""))];
    (status, etag, Json(says)).into_response()
}

async fn set_of(state: &OrchestratorState, id: Uuid) -> Result<AnchorSet> {
    let set = state.orchestrator.neo4j().get_anchor_set(id).await?;
    set.ok_or_else(|| unknown(id))
}

pub(super) async fn all(State(state): Server, Path(id): Path<Uuid>) -> Result<Response> {
    let set = set_of(&state, id).await?;
    let says = json!({"session_id": id, "version": set.version, "anchors": set.anchors});
    Ok(answered(StatusCode::OK, set.version, says))
}

/// Does `op`, if the set is still of the version that was read, and tells it: the check and the write are one
/// transaction in the store.
async fn change_set(
    state: &OrchestratorState,
    id: Uuid,
    op: AnchorOp,
    read: Option<u64>,
) -> Result<Response> {
    let store = state.orchestrator.neo4j();
    let done = match store.apply_anchor_op_if(id, op, read).await {
        Ok(done) => done,
        Err(why) => return refused(state, id, why).await,
    };
    let AnchorSetChange { version, change } = done;
    let anchor = &change.anchor;
    if let Some(event) = &change.event {
        let says = json!({"anchors": {
            "change": event.kind.as_str(), "anchor_id": anchor.id,
            "target_type": anchor.target_type, "target_id": anchor.target_id,
            "roles": anchor.roles, "state": anchor.state, "by": event.by, "version": version,
        }});
        tell(state, CrudAction::Updated, id, Some(says));
    }
    // `changed` is false for what was already so.
    let says = json!({
        "anchor": anchor, "created": change.created, "changed": change.event.is_some(),
        "version": version,
    });
    let status = match change.created {
        true => StatusCode::CREATED,
        false => StatusCode::OK,
    };
    Ok(answered(status, version, says))
}

/// A conflict comes with the set as it is now: who asked starts again from it without reading it.
async fn refused(state: &OrchestratorState, id: Uuid, why: anyhow::Error) -> Result<Response> {
    use AnchorError as E;
    let Some(refusal) = why.downcast_ref::<AnchorError>() else {
        return Err(why.into());
    };
    let status = match refusal {
        E::InvalidTargetId { .. }
        | E::EmptyRoles
        | E::InvalidConfidence
        | E::FieldTooLong { .. }
        | E::LastRole => StatusCode::BAD_REQUEST,
        E::OriginImmutable | E::AgentCannotFocus | E::AgentRoleForbidden(_) => {
            StatusCode::FORBIDDEN
        }
        E::NotFound(_) | E::SessionNotFound(_) => StatusCode::NOT_FOUND,
        E::FocusCapReached { .. }
        | E::SessionCapReached { .. }
        | E::OriginAlreadyExists
        | E::AlreadyAnchored { .. }
        | E::VersionConflict { .. }
        | E::SetVersionConflict { .. } => StatusCode::CONFLICT,
    };
    let mut says = json!({"error": refusal.to_string(), "code": refusal.code()});
    if let E::AlreadyAnchored { anchor_id } = refusal {
        says["anchor_id"] = json!(anchor_id);
    }
    if status == StatusCode::CONFLICT {
        if let Ok(set) = set_of(state, id).await {
            says["current"] = json!({"version": set.version, "anchors": set.anchors});
            return Ok(answered(status, set.version, says));
        }
    }
    Ok((status, Json(says)).into_response())
}

#[derive(Deserialize)]
pub(super) struct New {
    target_type: String,
    target_id: String,
    /// `mention` when none is said.
    #[serde(default)]
    roles: Vec<String>,
    snapshot_name: Option<String>,
    snapshot_path: Option<String>,
    snapshot_type: Option<String>,
    rev: Option<String>,
}

/// 201 for a new one, 200 when the same thing had these roles already.
pub(super) async fn add(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Json(new): Json<New>,
) -> Result<Response> {
    let read = version_read(&headers)?;
    let Placed { by, actor } = who(&state, &claims, &headers);
    let kind = target_type(&new.target_type)?;
    let mut roles = BTreeSet::new();
    for says in &new.roles {
        roles.insert(role(says)?);
    }
    if roles.is_empty() {
        roles.insert(AnchorRole::Mention);
    }
    let mut anchor = NewAnchor::new(kind, new.target_id, roles, by, actor);
    anchor.snapshot_name = new.snapshot_name;
    anchor.snapshot_path = new.snapshot_path;
    anchor.snapshot_type = new.snapshot_type;
    anchor.rev = new.rev;
    change_set(&state, id, AnchorOp::Add(anchor), read).await
}

/// The version of an anchor that the caller read, or the one that it has.
async fn version_of(
    state: &OrchestratorState,
    id: Uuid,
    anchor: Uuid,
    read: Option<u64>,
) -> Result<u64> {
    let set = set_of(state, id).await?;
    let now = set.anchors.iter().find(|it| it.id == anchor);
    let now = read.or(now.map(|it| it.version));
    now.ok_or_else(|| {
        let why = format!("Anchor {anchor} not found in this session");
        AppError::NotFound(why)
    })
}

#[derive(Deserialize)]
pub(super) struct Change {
    /// `promote` gives the role, `demote` takes it away.
    action: String,
    role: String,
    version: Option<u64>,
}

pub(super) async fn change(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Path((id, anchor_id)): Path<(Uuid, Uuid)>,
    Json(asked): Json<Change>,
) -> Result<Response> {
    let read = version_read(&headers)?;
    let Placed { by, actor } = who(&state, &claims, &headers);
    let role = role(&asked.role)?;
    let expected_version = version_of(&state, id, anchor_id, asked.version).await?;
    let op = match asked.action.as_str() {
        "promote" => AnchorOp::Promote {
            anchor_id,
            role,
            expected_version,
            by,
            actor,
        },
        "demote" => AnchorOp::Demote {
            anchor_id,
            role,
            expected_version,
            by,
            actor,
        },
        other => {
            let why = format!("unknown action `{other}` (expected promote or demote)");
            return Err(AppError::BadRequest(why));
        }
    };
    change_set(&state, id, op, read).await
}

#[derive(Deserialize)]
pub(super) struct Read {
    version: Option<u64>,
}

/// Never the one of its origin. The thing itself is left alone.
pub(super) async fn remove(
    State(state): Server,
    claims: Signed,
    headers: HeaderMap,
    Path((id, anchor_id)): Path<(Uuid, Uuid)>,
    Query(asked): Query<Read>,
) -> Result<Response> {
    let read = version_read(&headers)?;
    let Placed { by, actor } = who(&state, &claims, &headers);
    let expected_version = version_of(&state, id, anchor_id, asked.version).await?;
    let op = AnchorOp::Remove {
        anchor_id,
        expected_version,
        by,
        actor,
    };
    change_set(&state, id, op, read).await
}

// ============================================================================
// Which conversations are about a thing
// ============================================================================

#[derive(Deserialize)]
pub(super) struct Target {
    target_type: String,
    target_id: String,
    /// `live`, `moved`...: all of them when it is not said.
    state: Option<String>,
    /// 20 when it is not said, 100 at most.
    limit: Option<usize>,
    /// The `next_cursor` of the page before.
    cursor: Option<String>,
}

pub(super) async fn on_a_target(
    State(state): Server,
    Query(asked): Query<Target>,
) -> Answer<Value> {
    let wrong = |why: String| AppError::BadRequest(why);
    let kind = target_type(&asked.target_type)?;
    let target = validate_target_id(kind, &asked.target_id);
    let target = target.map_err(|why| wrong(why.to_string()))?;
    let mut in_state = None;
    if let Some(says) = &asked.state {
        let known = AnchorState::parse(says);
        in_state = Some(known.ok_or_else(|| wrong(format!("unknown anchor state `{says}`")))?);
    }
    let limit = asked.limit.unwrap_or(20);
    if !(1..=100).contains(&limit) {
        return Err(wrong("limit must be between 1 and 100".to_string()));
    }
    let cursor = asked.cursor.as_deref();
    if cursor.is_some_and(|cursor| Uuid::parse_str(cursor).is_err()) {
        return Err(wrong("invalid cursor".to_string()));
    }
    let store = state.orchestrator.neo4j();
    let page = store.list_sessions_for_target(kind, &target, in_state, limit, cursor);
    let page = page.await?;
    let (mut sessions, mut anchors) = (Vec::new(), Vec::new());
    for anchor in page.items {
        // One that was deleted meanwhile took its anchors with it.
        if let Some(it) = store.get_chat_session(anchor.session_id).await? {
            sessions.push(view(it));
            anchors.push(anchor);
        }
    }
    at_work_now(&state, &mut sessions).await;
    let items = sessions.iter().zip(&anchors);
    let items = items.map(|(session, anchor)| json!({"session": session, "anchor": anchor}));
    let mut says = json!({"items": items.collect::<Vec<_>>()});
    if let Some(next) = page.next_cursor {
        says["next_cursor"] = json!(next);
    }
    Ok(Json(says))
}
