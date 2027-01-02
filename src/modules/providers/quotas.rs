//! The quota of an account: until when its provider refuses, and how much of its windows is used.
//!
//! A person says it for a provider that says nothing, and only a person: it decides which engine a router may use, and an
//! agent that could write it would choose the one that it runs on. The next word of the provider takes its place. Times
//! are epoch milliseconds, and the interface shows them in the time zone of who reads.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use serde_json::{json, Value};

use super::{graph, stored};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::provider::quota::{ManualQuota, QuotaRegistry};
use crate::chat::provider::resolver::CLAUDE_CODE;
use crate::modules::code::{Answer, Server};
use crate::modules::who::who_sets;
use crate::modules::Result;

/// A date that a person types and that is further than this is a slip, not a quota.
const FURTHEST_MS: u64 = 400 * 24 * 3_600_000;
/// The longest name of a window.
const LONGEST_NAME: usize = 32;

fn registry(state: &OrchestratorState) -> Result<Arc<QuotaRegistry>> {
    let manager = state.chat_manager.as_ref();
    let routing = manager.and_then(|manager| manager.cognitive_routing());
    let why = || AppError::NotImplemented("the chat router is not running".to_string());
    Ok(Arc::clone(&routing.ok_or_else(why)?.quota))
}

/// The registry, for an instance that there is.
async fn of(state: &OrchestratorState, id: &str) -> Result<Arc<QuotaRegistry>> {
    let registry = registry(state)?;
    if id != CLAUDE_CODE {
        stored(graph(state).as_ref(), id).await?;
    }
    Ok(registry)
}

/// With the clock of the server: the interface does not trust its own.
fn view(registry: &QuotaRegistry, id: &str) -> Json<Value> {
    Json(json!({"now_ms": registry.now_ms(), "quota": registry.view(id)}))
}

/// Of every instance of which something is known.
pub(super) async fn all(State(state): Server) -> Answer<Value> {
    let registry = registry(&state)?;
    let quotas = json!({"now_ms": registry.now_ms(), "quotas": registry.views()});
    Ok(Json(quotas))
}

/// `null` when nothing is known.
pub(super) async fn one(State(state): Server, Path(id): Path<String>) -> Answer<Value> {
    Ok(view(&*of(&state, &id).await?, &id))
}

/// What is wrong with what a person typed, `now_ms`.
pub(super) fn wrong(manual: &ManualQuota, now_ms: u64) -> Option<String> {
    let share = |of: f64| of.is_finite() && (0.0..=1.0).contains(&of);
    if manual.utilization.is_some_and(|used| !share(used)) {
        return Some("utilization is a share between 0 and 1".to_string());
    }
    for (name, at) in [
        ("exhausted_until_ms", manual.exhausted_until_ms),
        ("resets_at_ms", manual.resets_at_ms),
    ] {
        if at.is_some_and(|at| at > now_ms + FURTHEST_MS) {
            return Some(format!("{name} is more than 400 days away"));
        }
    }
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let named = |name: &String| (1..=LONGEST_NAME).contains(&name.len()) && name.chars().all(plain);
    if manual.window.as_ref().is_some_and(|name| !named(name)) {
        return Some("window is a short name (letters, digits, - and _)".to_string());
    }
    let says = manual.exhausted_until_ms.is_some()
        || manual.utilization.is_some()
        || manual.resets_at_ms.is_some();
    let nothing = "say something: exhausted_until_ms, utilization or resets_at_ms";
    (!says).then(|| nothing.to_string())
}

pub(super) async fn said(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
    Json(manual): Json<ManualQuota>,
) -> Answer<Value> {
    who_sets(&state, &claims)?;
    let registry = of(&state, &id).await?;
    if let Some(why) = wrong(&manual, registry.now_ms()) {
        return Err(AppError::BadRequest(why));
    }
    registry.set_manual(&id, &manual, &claims.email);
    registry.persist(&id).await?;
    Ok(view(&registry, &id))
}

pub(super) async fn forget(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    who_sets(&state, &claims)?;
    let registry = registry(&state)?;
    registry.clear(&id);
    registry.persist(&id).await?;
    Ok(StatusCode::NO_CONTENT)
}
