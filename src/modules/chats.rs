//! The conversations: opening one and talking in it, those that there are, what each is about, and how the chat is set.
//!
//! - `talk`: `POST /api/chat/sessions`, and under `/api/chat/sessions/{id}`: `messages`, `spilled/{key}`,
//!   `permissions/{request_id}`, `interrupt`, `cancel-tools`, `cancel-task/{task_id}`, `background-tasks`, `routing`, `effort`, `switch-provider`;
//!   `POST /api/chat/subagents`
//! - `sessions`: `/api/chat/sessions` and `/api/chat/sessions/{id}`, its `children`, its `tree`, its `usage`, what it
//!   `discussed`, `work`; those of a run, of a plan and of a task; `/api/chat/search`, `/api/chat/live-activity`
//! - `anchors`: `/api/chat/sessions/{id}/anchors`, `/api/chat/anchored-sessions`
//! - `setup`: `/api/chat/config`, `/api/chat/models`, `/api/chat/permission-rules`, the Claude Code CLI of this server
//!
//! What a turn says comes on the WebSocket ([`super::live`]); what is said here goes the same ways
//! ([`crate::chat::ChatManager`]). An agent writes to its own conversation and to those that it opened: `auth::middleware`
//! sees to it.

use axum::routing::{delete, get, patch, post, put};
use axum::{Extension, Router};
use serde_json::Value;

use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::envelope::{self, SpawnCaller};

mod anchors;
mod sessions;
mod setup;
pub(crate) mod talk;

pub(super) use sessions::session;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "chats",
        entities: protected_routes(state),
    }
}

/// What can be known before one signs in: the models that the selector shows.
pub(super) fn open_domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "chat_models",
        entities: public_routes(state),
    }
}

fn public_routes(state: &OrchestratorState) -> Vec<Entity> {
    let models = Router::new()
        .route("/api/chat/models", get(setup::models))
        .with_state(state.clone());
    vec![Entity::new("chat_model", "chat_models", models)]
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let sessions = Router::new()
        .route("/api/chat/sessions", get(sessions::list).post(talk::open))
        .route(
            "/api/chat/sessions/{id}",
            get(sessions::one)
                .patch(sessions::rename)
                .delete(sessions::delete),
        )
        .route("/api/chat/sessions/{id}/close", post(sessions::close))
        .route("/api/chat/sessions/{id}/children", get(sessions::children))
        .route("/api/chat/sessions/{id}/tree", get(sessions::tree))
        .route("/api/chat/sessions/{id}/usage", get(sessions::usage))
        .route("/api/chat/sessions/{id}/work", get(sessions::work))
        .route(
            "/api/chat/sessions/{id}/discussed",
            get(sessions::discussed).post(sessions::discuss),
        )
        .route(
            "/api/chat/sessions/{id}/associate",
            post(sessions::associate),
        )
        .route(
            "/api/chat/sessions/{id}/associate/{entity_type}/{entity_id}",
            axum::routing::delete(sessions::dissociate),
        )
        .route("/api/plans/{plan_id}/sessions", get(sessions::of_a_plan))
        .route("/api/tasks/{task_id}/sessions", get(sessions::of_a_task))
        .route("/api/chat/runs/{run_id}/sessions", get(sessions::of_a_run))
        .route(
            "/api/chat/runs/{run_id}/costs",
            get(sessions::cost_of_a_run),
        )
        .route("/api/chat/search", get(sessions::search))
        .route("/api/chat/live-activity", get(sessions::at_work))
        .route(
            "/api/chat/sessions/backfill-previews",
            post(sessions::backfill),
        )
        .with_state(state.clone());
    let talk = Router::new()
        .route(
            "/api/chat/sessions/{id}/messages",
            get(talk::said).post(talk::say),
        )
        .route(
            "/api/chat/sessions/{id}/permissions/{request_id}",
            post(talk::answer),
        )
        .route("/api/chat/sessions/{id}/interrupt", post(talk::interrupt))
        .route(
            "/api/chat/sessions/{id}/cancel-tools",
            post(talk::cancel_tools),
        )
        .route(
            "/api/chat/sessions/{id}/cancel-task/{task_id}",
            post(talk::cancel_task),
        )
        .route(
            "/api/chat/sessions/{id}/background-tasks",
            get(talk::background_tasks),
        )
        .route("/api/chat/sessions/{id}/spilled/{key}", get(talk::spilled))
        .route("/api/chat/sessions/{id}/routing", put(talk::set_routing))
        .route("/api/chat/sessions/{id}/effort", put(talk::set_effort))
        .route(
            "/api/chat/sessions/{id}/switch-provider",
            post(talk::switch_provider),
        )
        .route("/api/chat/subagents", post(talk::run_subagent))
        .with_state(state.clone());
    let anchors = Router::new()
        .route(
            "/api/chat/sessions/{id}/anchors",
            get(anchors::all).post(anchors::add),
        )
        .route(
            "/api/chat/sessions/{id}/anchors/{anchor_id}",
            patch(anchors::change).delete(anchors::remove),
        )
        .route("/api/chat/anchored-sessions", get(anchors::on_a_target))
        .with_state(state.clone());
    let setup = Router::new()
        .route(
            "/api/chat/config",
            get(setup::config).patch(setup::set_config),
        )
        .route(
            "/api/chat/config/permissions",
            get(setup::permissions).put(setup::set_permissions),
        )
        .route("/api/chat/permission-rules", get(setup::lasting_rules))
        .route(
            "/api/chat/permission-rules/{id}",
            delete(setup::revoke_rule),
        )
        .route("/api/chat/effort/stalls", get(setup::stalls))
        .route("/api/chat/detect-path", get(setup::shell_path))
        .route("/api/chat/cli/status", get(setup::cli))
        .route("/api/chat/cli/auth-status", get(setup::cli_account))
        .route("/api/chat/cli/install", post(setup::install_cli))
        .with_state(state.clone());
    vec![
        Entity::new("chat_session", "chat_sessions", sessions),
        Entity::new("chat_message", "chat_messages", talk),
        Entity::new("chat_anchor", "chat_anchors", anchors),
        Entity::new("chat_setting", "chat_settings", setup),
    ]
}

type Signed = Option<Extension<Claims>>;

/// A person, or the conversation that calls through its own MCP server: read in the token.
fn caller(
    state: &OrchestratorState,
    claims: &Signed,
    headers: &axum::http::HeaderMap,
) -> Result<SpawnCaller> {
    let claims = claims.as_ref().map(|claims| &claims.0);
    let named = envelope::session_header(headers);
    let caller = envelope::identify_caller(claims, named, state.auth_config.is_some());
    Ok(caller?)
}

/// Refuses an agent what is the choice of a person, and says `why`.
fn a_person_chooses(
    state: &OrchestratorState,
    claims: &Signed,
    headers: &axum::http::HeaderMap,
    why: &str,
) -> Result<()> {
    match caller(state, claims, headers)? {
        SpawnCaller::Agent { .. } => Err(AppError::Forbidden(why.to_string())),
        SpawnCaller::Human => Ok(()),
    }
}

/// What was told of what a session can do (its `capabilities`), and of its images among it.
fn told(capabilities: Option<&str>) -> (Option<Value>, Option<bool>) {
    let told = capabilities.and_then(|told| serde_json::from_str::<Value>(told).ok());
    let images = told.as_ref().and_then(|told| told.get("images")?.as_bool());
    (told, images)
}

#[cfg(test)]
mod tests;
