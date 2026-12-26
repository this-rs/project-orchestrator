//! What the server says of itself: whether it is well, which build it is, whether somebody set it up, what it holds open;
//! and the release that comes after it.
//!
//! - `GET   /health`, `/api/version`, `/api/setup-status`: to whoever asks
//! - `GET   /api/diagnostics/resources`
//! - `POST  /api/update/check`, `/install`, `/restart`: for a person

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde_json::{json, Value};

use super::code::{Answer, Server};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::events::TransportState;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::update::service::schedule_restart;
use crate::update::{self, UpdateService, UpdateStatus};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "server",
        entities: protected_routes(state),
    }
}

pub(super) fn public_domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "server",
        entities: public_routes(state),
    }
}

/// What a probe has to know, or somebody who has yet to sign in. No number is here: they would calibrate whoever wants to
/// exhaust the server.
fn public_routes(state: &OrchestratorState) -> Vec<Entity> {
    let itself = Router::new()
        .route("/health", get(health))
        .route("/api/version", get(version))
        .route("/api/setup-status", get(set_up))
        .with_state(state.clone());
    vec![Entity::new("server", "servers", itself)]
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let held = Router::new().route("/api/diagnostics/resources", get(resources));
    let next = Router::new()
        .route("/api/update/check", post(check))
        .route("/api/update/install", post(install))
        .route("/api/update/restart", post(restart))
        .with_state(state.clone());
    vec![
        Entity::new("resource_usage", "resource_usages", held),
        Entity::new("update", "updates", next),
    ]
}

// ============================================================================
// How it is
// ============================================================================

/// A probe that waits learns nothing: what has not answered by then does not.
const TO_ANSWER: Duration = Duration::from_secs(5);

async fn answers(asked: impl Future<Output = anyhow::Result<bool>>) -> bool {
    matches!(tokio::time::timeout(TO_ANSWER, asked).await, Ok(Ok(true)))
}

/// 503 without its base. The names of the services are those that the clients know, whatever serves them.
async fn health(State(state): Server) -> (StatusCode, Json<Value>) {
    let (store, search) = (state.orchestrator.neo4j(), state.orchestrator.meili());
    let answered = tokio::join!(
        answers(store.health_check()),
        answers(search.health_check())
    );
    let transport = state
        .nats_emitter
        .as_ref()
        .map(|nats| nats.transport_state());
    let status = match answered.0 {
        true => StatusCode::OK,
        false => StatusCode::SERVICE_UNAVAILABLE,
    };
    let refused = store.refuses_writes();
    let connected = |it: bool| if it { "connected" } else { "disconnected" };
    let says = json!({
        "status": verdict(answered.0, answered.1 && refused.is_none(), knows_what_it_holds()),
        "version": env!("CARGO_PKG_VERSION"),
        "storage_backend": state.orchestrator.config().storage_backend,
        "services": {
            "neo4j": connected(answered.0),
            "meilisearch": connected(answered.1),
            "nats": transport_label(transport),
        },
        "storage_capabilities": store.capabilities(),
        // `null` when it takes them.
        "storage_refuses_writes": refused.map(|why| why.to_string()),
    });
    (status, Json(says))
}

/// Without its base, the server is of no use; when it can only read it, without its search, or when it no longer knows how
/// many files it holds open, it still is.
fn verdict(store: bool, search: bool, meter: bool) -> &'static str {
    match (store, search && meter) {
        (false, _) => "unhealthy",
        (true, false) => "degraded",
        (true, true) => "ok",
    }
}

/// `false` from 80 % of the descriptors on, and when they cannot be counted.
#[cfg(unix)]
fn knows_what_it_holds() -> bool {
    !crate::fd_guard::fd_status().degraded()
}

#[cfg(not(unix))]
fn knows_what_it_holds() -> bool {
    true
}

/// Nothing configured, and nothing that can be used now, read the same.
fn transport_label(state: Option<TransportState>) -> &'static str {
    match state {
        Some(TransportState::Connected) => "connected",
        Some(TransportState::Disconnected) => "disconnected",
        None | Some(TransportState::Disabled | TransportState::Unknown) => "disabled",
    }
}

async fn version(State(state): Server) -> Json<Value> {
    let chat = state.chat_manager.as_ref();
    let mut says = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "features": {
            "embedded_frontend": cfg!(feature = "embedded-frontend"),
            "serve_frontend": state.serve_frontend,
            // A client may send `refs` with its first message, when no socket told it so yet.
            "refs_v1": chat.is_some_and(|chat| chat.refs_v1_enabled()),
        },
        "build": {
            "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            // `null` when it was built without git: `cargo xtask in-service` reads it to say whether what runs is `main`.
            "git_sha": update::version::git_sha(),
        },
    });
    // Nothing is said of the releases when nobody looks for them.
    if let Some(releases) = update::global() {
        says["update"] = json!(releases.status());
    }
    Json(says)
}

/// Whether the wizard of the first start was gone through.
async fn set_up(State(state): Server) -> Json<Value> {
    Json(json!({ "configured": state.setup_completed }))
}

/// The files and the connections that it holds open (`docs/guides/file-descriptors.md`).
#[cfg(unix)]
async fn resources() -> Json<Value> {
    use crate::fd_guard::{fd_status, global, FdStatus, UNLIMITED};
    let status = fd_status();
    let connections = global().map(|guard| guard.snapshot_counters());
    let connections = connections.as_ref();
    // What cannot be counted is `null`, with its reason, and never a number.
    let (open, limit, percent, error) = match &status {
        FdStatus::Usage(of) if of.soft_limit == UNLIMITED => (Some(of.open), None, None, None),
        FdStatus::Usage(of) => {
            let percent = (of.ratio() * 100.0) as u32;
            (Some(of.open), Some(of.soft_limit), Some(percent), None)
        }
        FdStatus::Unavailable { .. } => (None, None, None, Some(status.describe())),
    };
    Json(json!({
        "open_fds": open,
        "fd_soft_limit": limit,
        "fd_percent": percent,
        "fd_alert": status.alert(),
        "fd_measure_error": error,
        "connections": connections.map_or(0, |of| of.active),
        // 0 when there is no cap.
        "max_connections": global().and_then(|guard| guard.effective_cap()).unwrap_or(0),
        "connections_rejected": connections.map_or(0, |of| of.rejected),
        "accept_errors": connections.map_or(0, |of| of.accept_errors),
    }))
}

#[cfg(not(unix))]
async fn resources() -> StatusCode {
    StatusCode::NOT_IMPLEMENTED
}

// ============================================================================
// The next release
// ============================================================================

/// How long an installation is waited for before it goes on by itself, and the time that an answer takes to leave before
/// the server does.
const TO_INSTALL: Duration = Duration::from_millis(300);
const TO_LEAVE: Duration = Duration::from_millis(750);

/// Another program in its place, and the end of every conversation: an agent decides of neither. Without accounts, nobody
/// can be told from another, and the server is trusted as a whole.
fn may_replace_it(who: &Claims, accounts: bool) -> bool {
    !accounts || who.is_human()
}

fn releases(state: &OrchestratorState, who: &Claims) -> Result<&'static Arc<UpdateService>> {
    if !may_replace_it(who, state.auth_config.is_some()) {
        let why = "updating requires a user session, not an agent token";
        return Err(AppError::Forbidden(why.into()));
    }
    let why =
        "the update service is not running (disabled with PO_UPDATE_CHECK, or failed to start)";
    update::global().ok_or_else(|| AppError::NotImplemented(why.into()))
}

fn conflict(why: impl ToString) -> AppError {
    AppError::Conflict(why.to_string())
}

/// Looks for it now.
async fn check(State(state): Server, Extension(who): Extension<Claims>) -> Answer<UpdateStatus> {
    let releases = releases(&state, &who)?;
    Ok(Json(releases.check().await.map_err(conflict)?))
}

/// Fetches it, checks it, and puts it on the disk. `GET /api/version` says how it goes.
async fn install(
    State(state): Server,
    Extension(who): Extension<Claims>,
) -> Result<(StatusCode, Json<UpdateStatus>)> {
    let installed = releases(&state, &who)?.install(TO_INSTALL).await;
    Ok((StatusCode::ACCEPTED, Json(installed.map_err(conflict)?)))
}

/// Stops, for whoever watches over the server to start what was installed.
async fn restart(
    State(state): Server,
    Extension(who): Extension<Claims>,
) -> Result<(StatusCode, Json<Value>)> {
    releases(&state, &who)?.may_restart().map_err(conflict)?;
    tracing::warn!("Restart requested through the API to apply a staged update");
    schedule_restart(TO_LEAVE);
    let says = json!({"restarting": true, "in_ms": TO_LEAVE.as_millis() as u64});
    Ok((StatusCode::ACCEPTED, Json(says)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_is_degraded_when_the_descriptor_meter_is_blind() {
        assert_eq!(verdict(true, true, true), "ok");
        assert_eq!(verdict(true, true, false), "degraded");
        assert_eq!(verdict(true, false, true), "degraded");
        assert_eq!(verdict(false, true, true), "unhealthy");
        #[cfg(unix)]
        assert!(crate::fd_guard::FdStatus::Unavailable { errno: Some(2) }.degraded());
    }

    #[tokio::test(start_paused = true)]
    async fn a_service_that_does_not_answer_is_not_waited_for() {
        assert!(answers(async { Ok(true) }).await);
        assert!(!answers(async { Ok(false) }).await);
        assert!(!answers(async { anyhow::bail!("refused") }).await);
        assert!(!answers(std::future::pending()).await);
    }

    #[test]
    fn a_live_connection_is_the_only_thing_that_reads_connected() {
        let said = [
            (None, "disabled"),
            (Some(TransportState::Disabled), "disabled"),
            (Some(TransportState::Unknown), "disabled"),
            (Some(TransportState::Disconnected), "disconnected"),
            (Some(TransportState::Connected), "connected"),
        ];
        for (state, label) in said {
            assert_eq!(transport_label(state), label);
        }
    }

    #[test]
    fn agents_are_refused_but_people_and_unauthenticated_servers_are_not() {
        let who = |token_type: Option<&str>| Claims {
            sub: uuid::Uuid::new_v4().to_string(),
            email: "a@b.c".into(),
            name: "n".into(),
            iat: 0,
            exp: i64::MAX,
            token_type: token_type.map(str::to_string),
            scope: None,
            jti: None,
        };
        assert!(may_replace_it(&who(None), true));
        for token in ["agent_session", "mcp", "vault"] {
            assert!(!may_replace_it(&who(Some(token)), true), "{token}");
        }
        assert!(may_replace_it(&who(Some("agent_session")), false));
    }
}
