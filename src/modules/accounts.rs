//! The account of whoever signed in, and the tokens that they give to the tools that call this server for them (MCP).
//!
//! - `GET     /auth/me`
//! - `GET     /auth/mcp-tokens`, `POST`: a new one, shown once
//! - `DELETE  /auth/mcp-tokens`: forgets those that are over; `/auth/mcp-tokens/{jti}` ends one, and keeps that it was

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{delete, get};
use axum::{Extension, Json, Router};
use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::extractor::AuthUser;
use crate::auth::jwt::{encode_mcp_token, Claims, SCOPES, SCOPE_ALL};
use crate::auth::session::{self, Person};
use crate::neo4j::models::McpTokenNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::AuthConfig;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "accounts",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let me = Router::new()
        .route("/auth/me", get(me))
        .with_state(state.clone());
    let tokens = Router::new()
        .route(
            "/auth/mcp-tokens",
            get(tokens).post(give).delete(forget_the_dead),
        )
        .route("/auth/mcp-tokens/{jti}", delete(end))
        .with_state(state.clone());
    vec![
        Entity::new("account", "accounts", me),
        Entity::new("tool_token", "tool_tokens", tokens),
    ]
}

/// What the screens know of somebody.
#[derive(Serialize)]
pub(super) struct Account {
    id: Uuid,
    email: String,
    name: String,
    picture_url: Option<String>,
    /// Decides for everybody on this server.
    is_root: bool,
}

impl Account {
    pub(super) fn of(who: Person, picture_url: Option<String>, auth: Option<&AuthConfig>) -> Self {
        Self {
            is_root: auth.is_some_and(|auth| auth.is_deciding_account(who.id, &who.email)),
            id: who.id,
            email: who.email,
            name: who.name,
            picture_url,
        }
    }
}

/// As the base knows them now; as their token says, for an account of the settings.
async fn me(State(state): Server, user: AuthUser) -> Answer<Account> {
    let store = state.orchestrator.neo4j();
    let known = store.get_user_by_id(user.user_id).await?;
    let (who, picture) = match known {
        Some(known) => (Person::from(&known), known.picture_url),
        None => {
            let (id, email, name) = (user.user_id, user.email, user.name);
            (Person { id, email, name }, None)
        }
    };
    let auth = state.auth_config.as_ref();
    Ok(Json(Account::of(who, picture, auth)))
}

// ============================================================================
// The tokens of the tools
// ============================================================================

const DAYS: u32 = 90;
const DAYS_AT_MOST: u32 = 365;

#[derive(Deserialize)]
struct Wanted {
    /// What they call it: "claude-code laptop".
    label: String,
    expiry_days: Option<u32>,
    scope: Option<String>,
}

/// The token is not kept, only its number, which is enough to end it.
async fn give(
    State(state): Server,
    user: AuthUser,
    Extension(claims): Extension<Claims>,
    Json(wanted): Json<Wanted>,
) -> Answer<Value> {
    let auth = session::settings(&state)?;
    // It lasts for months, and can do what they can: an agent would outlive its conversation with it.
    if !claims.is_human() {
        let why = "MCP tokens can only be issued from a user session";
        return Err(AppError::Forbidden(why.to_string()));
    }
    let label = wanted.label.trim();
    if label.is_empty() {
        return Err(AppError::BadRequest("label is required".to_string()));
    }
    let days = wanted.expiry_days.unwrap_or(DAYS).clamp(1, DAYS_AT_MOST);
    let lasts = Duration::days(days.into());
    let scope = wanted.scope.as_deref().map(str::trim);
    let scope = scope.filter(|it| !it.is_empty()).unwrap_or(SCOPE_ALL);
    let mut words = scope.split_whitespace();
    if let Some(unknown) = words.find(|word| !SCOPES.contains(word)) {
        let why = format!(
            "unknown scope `{unknown}` (expected {})",
            SCOPES.join(" or ")
        );
        return Err(AppError::BadRequest(why));
    }

    let (id, email, name) = (user.user_id, &user.email, &user.name);
    let (secret, seconds) = (&auth.jwt_secret, lasts.num_seconds() as u64);
    let (token, jti) = encode_mcp_token(id, email, name, scope, secret, seconds)?;
    let until = Utc::now() + lasts;
    let store = state.orchestrator.neo4j();
    store
        .create_mcp_token(id, &jti, label, scope, until)
        .await?;
    tracing::info!(user = %email, %jti, label, "a token was given to a tool");
    Ok(Json(json!({
        "token": token, "jti": jti, "label": label, "scope": scope, "expires_at": until,
    })))
}

async fn tokens(State(state): Server, user: AuthUser) -> Answer<Vec<McpTokenNode>> {
    let store = state.orchestrator.neo4j();
    Ok(Json(store.list_mcp_tokens(user.user_id).await?))
}

/// Their own, ended or past their time. One that still opens something stays, and one that is forgotten opens nothing.
async fn forget_the_dead(State(state): Server, user: AuthUser) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let purged = store.purge_mcp_tokens(user.user_id).await?;
    Ok(Json(json!({"purged": purged})))
}

async fn end(State(state): Server, user: AuthUser, Path(jti): Path<String>) -> Result<StatusCode> {
    let store = state.orchestrator.neo4j();
    if !store.revoke_mcp_token(user.user_id, &jti).await? {
        return Err(AppError::NotFound("No such MCP token".to_string()));
    }
    tracing::info!(user = %user.email, %jti, "a token of a tool was ended");
    Ok(StatusCode::NO_CONTENT)
}
