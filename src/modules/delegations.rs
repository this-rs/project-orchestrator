//! A task given to an agent, and the place where it writes when a person has to say yes to it.
//!
//! - `POST  /api/plans/{plan_id}/tasks/{task_id}/delegate`
//! - `GET   /api/execution-places`, `/api/execution-places/{placement_id}`
//! - `POST  /api/execution-places/{placement_id}/confirm`, `/reject`
//! - `GET   /api/tasks/{task_id}/execution-places`
//!
//! What a delegation does is in [`crate::delegation`].

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::tasks::in_its_plan;
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::delegation::place::{self, ExecutionPlaceView};
use crate::delegation::{self, DelegateTaskOutcome, DelegateTaskRequest};
use crate::neo4j::models::ExecutionPlaceEvent;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "delegations",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let delegations = Router::new()
        .route(
            "/api/plans/{plan_id}/tasks/{task_id}/delegate",
            post(delegate),
        )
        .with_state(state.clone());
    let places = Router::new()
        .route("/api/execution-places", get(waiting))
        .route("/api/execution-places/{placement_id}", get(one))
        .route(
            "/api/execution-places/{placement_id}/confirm",
            post(confirm),
        )
        .route("/api/execution-places/{placement_id}/reject", post(reject))
        .route("/api/tasks/{task_id}/execution-places", get(history))
        .with_state(state.clone());
    vec![
        Entity::new("delegation", "delegations", delegations),
        Entity::new("execution_place", "execution_places", places),
    ]
}

/// Who asks, as their token says; `None` when nobody has an account here.
type By = Option<Extension<Claims>>;

fn who(by: &By) -> Option<&Claims> {
    by.as_ref().map(|by| &by.0)
}

/// 202: the session is open and works behind the answer, or a person has to say where it may write first.
pub(crate) async fn delegate(
    State(state): Server,
    by: By,
    headers: HeaderMap,
    Path((plan, task)): Path<(Uuid, Uuid)>,
    Json(asked): Json<DelegateTaskRequest>,
) -> Result<(StatusCode, Json<DelegateTaskOutcome>)> {
    in_its_plan(state.orchestrator.neo4j(), plan, task).await?;
    let given = delegation::delegate(&state, who(&by), &headers, plan, task, asked).await?;
    Ok((StatusCode::ACCEPTED, Json(given)))
}

#[derive(Debug, Deserialize)]
pub(crate) struct Waiting {
    /// `pending`, the only ones that are kept to be listed.
    pub status: Option<String>,
}

/// What waits for the person who asks.
pub(crate) async fn waiting(
    State(state): Server,
    by: By,
    headers: HeaderMap,
    Query(wanted): Query<Waiting>,
) -> Answer<Vec<ExecutionPlaceView>> {
    let why = match wanted.status.as_deref() {
        Some("pending") => return Ok(Json(place::waiting_for(&state, who(&by), &headers)?)),
        Some(other) => {
            format!("unsupported status filter: {other:?} (only \"pending\" is available)")
        }
        None => "missing required query parameter: status (expected \"pending\")".to_string(),
    };
    Err(AppError::BadRequest(why))
}

pub(crate) async fn one(by: By, Path(placement): Path<Uuid>) -> Answer<ExecutionPlaceView> {
    Ok(Json(place::one(who(&by), placement)?))
}

/// What the person was shown, word for word.
#[derive(Debug, Deserialize)]
pub(crate) struct Answered {
    pub path: String,
}

/// 202, as for a delegation: its session opens there.
pub(crate) async fn confirm(
    State(state): Server,
    by: By,
    headers: HeaderMap,
    Path(placement): Path<Uuid>,
    Json(answered): Json<Answered>,
) -> Result<(StatusCode, Json<DelegateTaskOutcome>)> {
    let path = &answered.path;
    let opened = place::confirm(&state, who(&by), &headers, placement, path).await?;
    Ok((StatusCode::ACCEPTED, Json(opened)))
}

pub(crate) async fn reject(
    State(state): Server,
    by: By,
    headers: HeaderMap,
    Path(placement): Path<Uuid>,
) -> Answer<Value> {
    place::reject(&state, who(&by), &headers, placement).await?;
    Ok(Json(
        json!({"status": "rejected", "placement_id": placement}),
    ))
}

/// What became of the places of a task, from the first.
pub(crate) async fn history(
    State(state): Server,
    by: By,
    Path(task): Path<Uuid>,
) -> Answer<Vec<ExecutionPlaceEvent>> {
    Ok(Json(place::history(&state, who(&by), task).await?))
}
