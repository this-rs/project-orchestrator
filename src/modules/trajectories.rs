//! What the conversations did, step by step, as the router learns from it.
//!
//! - `GET   /api/trajectories`, `/api/trajectories/stats`, `/api/trajectories/{id}`
//! - `POST  /api/trajectories/similar`

use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use neural_routing_runtime::{TrajectoryFilter, TrajectoryStore, TOTAL_DIM};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "trajectories",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let trajectories = Router::new()
        .route("/api/trajectories", get(followed))
        .route("/api/trajectories/stats", get(measured))
        .route("/api/trajectories/similar", post(alike))
        .route("/api/trajectories/{id}", get(one))
        .with_state(state.clone());
    vec![Entity::new("trajectory", "trajectories", trajectories)]
}

fn store(state: &OrchestratorState) -> Result<&Arc<dyn TrajectoryStore>> {
    let nowhere = "Trajectory store not available (neural routing may be disabled)";
    let store = state.trajectory_store.as_ref();
    store.ok_or_else(|| AppError::BadRequest(nowhere.into()))
}

/// The base is at fault.
fn failed(error: impl std::fmt::Display) -> AppError {
    AppError::Internal(anyhow::anyhow!("the trajectories: {error}"))
}

#[derive(Deserialize)]
struct Wanted {
    session_id: Option<String>,
    min_reward: Option<f64>,
    max_reward: Option<f64>,
    min_steps: Option<usize>,
    max_steps: Option<usize>,
    /// 50 when it is not said, 200 at most.
    limit: Option<usize>,
    offset: Option<usize>,
}

async fn followed(State(state): Server, Query(of): Query<Wanted>) -> Answer<Value> {
    let wanted = TrajectoryFilter {
        session_id: of.session_id,
        min_reward: of.min_reward,
        max_reward: of.max_reward,
        from_date: None,
        to_date: None,
        min_steps: of.min_steps,
        max_steps: of.max_steps,
        limit: Some(of.limit.unwrap_or(50).min(200)),
        offset: of.offset,
    };
    let found = store(&state)?.list_trajectories(&wanted);
    let found = found.await.map_err(failed)?;
    Ok(Json(json!({"count": found.len(), "trajectories": found})))
}

async fn measured(State(state): Server) -> Answer<Value> {
    let stats = store(&state)?.get_stats().await.map_err(failed)?;
    Ok(Json(json!({"stats": stats})))
}

/// With each of its steps.
async fn one(State(state): Server, Path(id): Path<Uuid>) -> Answer<Value> {
    let found = store(&state)?.get_trajectory(&id).await.map_err(failed)?;
    let lost = || AppError::NotFound(format!("Trajectory {id} not found"));
    Ok(Json(json!({"trajectory": found.ok_or_else(lost)?})))
}

#[derive(Deserialize)]
struct Alike {
    embedding: Vec<f32>,
    /// 10 when it is not said, 100 at most.
    top_k: Option<usize>,
    min_similarity: Option<f32>,
}

/// Those that began where this one does, the nearest first.
async fn alike(State(state): Server, Json(to): Json<Alike>) -> Answer<Value> {
    let store = store(&state)?;
    if to.embedding.len() != TOTAL_DIM {
        let got = to.embedding.len();
        let why = format!("Embedding must be {TOTAL_DIM}d, got {got}d");
        return Err(AppError::BadRequest(why));
    }
    let (most, near) = (
        to.top_k.unwrap_or(10).min(100),
        to.min_similarity.unwrap_or(0.7),
    );
    let found = store.search_similar(&to.embedding, most, near);
    let found = found.await.map_err(failed)?;
    let results = found
        .iter()
        .map(|(it, similarity)| json!({"trajectory": it, "similarity": similarity}));
    let results: Vec<_> = results.collect();
    Ok(Json(json!({"count": results.len(), "results": results})))
}
