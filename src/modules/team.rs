//! What the sessions that work together say to each other: one writes to the session that opened it and to those that it
//! opened, whatever engine each runs on.
//!
//! - `GET  /api/chat/team`
//! - `POST /api/chat/team/message`
//!
//! The MCP tool `chat` calls them (`team_status`, `team_message`). Who writes is read in the signed token
//! ([`envelope::identify_caller`]), never in the body: a model cannot write as another session, nor to one that is not of
//! its team. A person has the chat itself.

use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{said, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::envelope::{self, SpawnCaller};
use crate::chat::team::{
    render_team_message, resolve_targets, team_of, Team, TeamMember, TeamMessageKind,
};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "team",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let team = Router::new()
        .route("/api/chat/team", get(team))
        .route("/api/chat/team/message", post(write))
        .with_state(state.clone());
    vec![Entity::new("team_message", "team_messages", team)]
}

/// The session that asks, and those that it can write to.
async fn mine(
    state: &OrchestratorState,
    claims: Option<Extension<Claims>>,
    headers: &HeaderMap,
) -> Result<(Uuid, TeamMember, Team)> {
    let claims = claims.as_ref().map(|claims| &claims.0);
    let named = envelope::session_header(headers);
    let caller = envelope::identify_caller(claims, named, state.auth_config.is_some())?;
    let SpawnCaller::Agent { session_id, .. } = caller else {
        let why = "team_agent_only: team messages are sent by a chat session (a person writes in the chat)";
        return Err(AppError::Forbidden(why.to_string()));
    };
    let unknown = || format!("team_unknown_session: {session_id}");
    let session = Uuid::parse_str(&session_id).map_err(|_| AppError::Forbidden(unknown()))?;
    let team = team_of(state.orchestrator.neo4j(), session).await?;
    let (me, team) = team.ok_or_else(|| AppError::NotFound(unknown()))?;
    Ok((session, me, team))
}

/// Of the same team, and whether it is at work now.
#[derive(Serialize)]
struct Member {
    #[serde(flatten)]
    member: TeamMember,
    is_streaming: bool,
}

async fn at_work(state: &OrchestratorState, member: TeamMember) -> Member {
    let is_streaming = match &state.chat_manager {
        Some(manager) => manager.session_is_streaming(&member.session_id).await,
        None => false,
    };
    Member {
        member,
        is_streaming,
    }
}

async fn team(
    State(state): Server,
    claims: Option<Extension<Claims>>,
    headers: HeaderMap,
) -> Answer<Value> {
    let (_, me, team) = mine(&state, claims, &headers).await?;
    let mut parent = None;
    if let Some(member) = team.parent {
        parent = Some(at_work(&state, member).await);
    }
    let mut children = Vec::with_capacity(team.children.len());
    for member in team.children {
        children.push(at_work(&state, member).await);
    }
    Ok(Json(
        json!({"self": me, "parent": parent, "children": children}),
    ))
}

/// Nothing in it widens what the other may do: a field that is not one of these is refused.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    text: String,
    /// `parent`, `children`, `all`, or one of them: its id, the beginning of it, or that of its title. None: the
    /// children of a session that has some, else its parent.
    to: Option<String>,
    /// `message`, or `dispatch_request`: something for the parent to open, in a project or for a task.
    kind: Option<String>,
    project_slug: Option<String>,
    task_id: Option<String>,
}

/// Those that got it, and those that did not and why: one that is closed gets nothing.
async fn write(
    State(state): Server,
    claims: Option<Extension<Claims>>,
    headers: HeaderMap,
    Json(asked): Json<Message>,
) -> Answer<Value> {
    let (from, me, team) = mine(&state, claims, &headers).await?;
    let text = asked.text.trim();
    said("team_empty: the message", text)?;
    let kind = match asked.kind.as_deref().map_or("", str::trim) {
        "" | "message" => TeamMessageKind::Message,
        "dispatch_request" => TeamMessageKind::DispatchRequest {
            project_slug: asked.project_slug,
            task_id: asked.task_id,
        },
        other => {
            let why =
                format!("team_kind_unknown: {other:?} (expected message or dispatch_request)");
            return Err(AppError::BadRequest(why));
        }
    };
    let targets = resolve_targets(&team, asked.to.as_deref(), &kind);
    let targets = targets.map_err(|why| AppError::BadRequest(why.to_string()))?;
    let why = || AppError::NotImplemented("the chat is not enabled on this server".to_string());
    let manager = state.chat_manager.as_ref().ok_or_else(why)?;
    let says = render_team_message(&kind, text);
    let (mut delivered, mut failed) = (Vec::new(), Vec::new());
    for target in targets {
        let to = &target.session_id;
        let sent = manager.inject_team_message(from, &me.name, to, &says);
        match sent.await {
            Ok(()) => delivered.push(target),
            Err(why) => failed.push(json!({"session_id": to, "error": why.to_string()})),
        }
    }
    Ok(Json(json!({"delivered": delivered, "failed": failed})))
}
