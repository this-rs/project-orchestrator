//! What can be relied on: how a claim stands, how it is withdrawn, contested or concluded from others, and the journal of
//! each change.
//!
//! - `GET   /api/epistemic/{id}/standing`, `/journal`
//! - `POST  /api/epistemic/{id}/retract`, `/restore`
//! - `POST  /api/epistemic/contradictions`, `/contradictions/resolve`
//! - `POST  /api/epistemic/deductions`
//!
//! A deduction is always a supposition, and always names its premises: what is concluded can be shown from what was
//! read.

use axum::extract::{Path, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{Caller, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::epistemic::{Deduction, RevisionError};
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "epistemic",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let claims = Router::new()
        .route("/api/epistemic/{id}/standing", get(standing))
        .route("/api/epistemic/{id}/journal", get(journal))
        .route("/api/epistemic/{id}/retract", post(retract))
        .route("/api/epistemic/{id}/restore", post(restore))
        .route("/api/epistemic/contradictions", post(contradict))
        .route("/api/epistemic/contradictions/resolve", post(resolve))
        .route("/api/epistemic/deductions", post(deduce))
        .with_state(state.clone());
    vec![Entity::new("claim", "claims", claims)]
}

/// What is asked cannot be done, or the base is at fault.
fn refused(error: anyhow::Error) -> AppError {
    match error.downcast_ref::<RevisionError>() {
        Some(RevisionError::UnknownNode(_)) => AppError::NotFound(error.to_string()),
        Some(_) => AppError::BadRequest(error.to_string()),
        None => AppError::Internal(error),
    }
}

/// Whether it can be relied on.
async fn standing(State(state): Server, Path(id): Path<Uuid>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let standing = store.epistemic_standing(id).await.map_err(refused)?;
    Ok(Json(json!({"id": id, "standing": standing.name()})))
}

/// Everything that changed how it stands, the oldest first.
async fn journal(State(state): Server, Path(id): Path<Uuid>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let changes = store.revision_journal(id).await?;
    if changes.is_empty() {
        // Nothing changed, or there is nothing.
        store.epistemic_standing(id).await.map_err(refused)?;
    }
    let told = changes.iter().map(|it| {
        json!({
            "node": it.node,
            "change": it.change.name(),
            "with": it.change.other(),
            "cause": it.cause,
            "at": it.at,
        })
    });
    Ok(Json(json!({"id": id, "journal": told.collect::<Vec<_>>()})))
}

/// A change that nobody can explain cannot be audited.
fn cause(said: &str) -> Result<&str> {
    let nothing = "a cause is required: a change nobody can explain cannot be audited";
    match said.trim().is_empty() {
        true => Err(AppError::BadRequest(nothing.into())),
        false => Ok(said),
    }
}

#[derive(Deserialize)]
struct Because {
    cause: String,
}

/// What rests on it must be checked again.
async fn retract(state: Server, id: Path<Uuid>, Json(why): Json<Because>) -> Answer<Value> {
    withdraw(state, id, true, why).await
}

async fn restore(state: Server, id: Path<Uuid>, Json(why): Json<Because>) -> Answer<Value> {
    withdraw(state, id, false, why).await
}

async fn withdraw(
    State(state): Server,
    Path(id): Path<Uuid>,
    retracted: bool,
    why: Because,
) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let withdrawn = store.set_retracted(id, retracted, cause(&why.cause)?);
    let on_it = withdrawn.await.map_err(refused)?;
    Ok(Json(json!({
        "id": id,
        "retracted": retracted,
        "to_revalidate": on_it,
    })))
}

/// Two claims that cannot both hold.
#[derive(Deserialize)]
struct Pair {
    a: Uuid,
    b: Uuid,
    cause: String,
}

async fn contradict(state: Server, Json(pair): Json<Pair>) -> Answer<Value> {
    contest(state, pair, true).await
}

async fn resolve(state: Server, Json(pair): Json<Pair>) -> Answer<Value> {
    contest(state, pair, false).await
}

async fn contest(State(state): Server, pair: Pair, open: bool) -> Answer<Value> {
    let Pair { a, b, cause: why } = pair;
    let store = state.orchestrator.neo4j();
    let contested = store.set_contradiction(a, b, open, cause(&why)?);
    let on_them = contested.await.map_err(refused)?;
    Ok(Json(json!({
        "a": a,
        "b": b,
        "open": open,
        "to_revalidate": on_them,
    })))
}

#[derive(Deserialize)]
struct Conclusion {
    statement: String,
    rule: String,
    #[serde(default = "first")]
    rule_version: u32,
    premises: Vec<Uuid>,
}

fn first() -> u32 {
    1
}

/// Something is concluded from named premises, by a named rule: by the conversation whose agent says so.
async fn deduce(State(state): Server, by: Caller, Json(it): Json<Conclusion>) -> Answer<Value> {
    let deduction = Deduction::new(it.statement, it.rule, it.rule_version, it.premises);
    let mut deduction = deduction.map_err(|why| AppError::BadRequest(why.to_string()))?;
    let store = state.orchestrator.neo4j();
    if let Some(conversation) = by.agent_of(&state) {
        let known = store.get_chat_session(conversation).await?;
        deduction.produced_by = known.map(|it| it.id);
    }
    store.create_deduction(&deduction).await.map_err(refused)?;
    let standing = store.epistemic_standing(deduction.id).await?;
    Ok(Json(json!({
        "id": deduction.id,
        "status": deduction.status(),
        "premises": deduction.premises,
        "standing": standing.name(),
    })))
}
