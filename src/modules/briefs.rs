//! What an agent is told of a task: all that is known of it, or its prompt; and the same kept on it, to be looked at.
//!
//! - `GET   /api/plans/{plan_id}/tasks/{task_id}/{context,prompt}`
//! - `POST  /api/plans/{plan_id}/tasks/{task_id}/{build_prompt,enrich}`
//! - `POST  /api/plans/{plan_id}/enrich`
//!
//! It is read in `orchestrator/context.rs`, and told in `orchestrator/brief.rs`.

use axum::extract::{Path, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::tasks::in_its_plan;
use super::{Domain, Entity};
use crate::api::handlers::{AppError, OrchestratorState};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::orchestrator::brief;
use crate::orchestrator::context::{EnrichmentResult, PlanEnrichmentResult};
use crate::plan::models::AgentContext;
use crate::runner::prompt::StructuredPrompt;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "briefs",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let routes = Router::new()
        .route("/api/plans/{plan_id}/tasks/{task_id}/context", get(context))
        .route("/api/plans/{plan_id}/tasks/{task_id}/prompt", get(prompt))
        .route(
            "/api/plans/{plan_id}/tasks/{task_id}/build_prompt",
            post(sections),
        )
        .route("/api/plans/{plan_id}/tasks/{task_id}/enrich", post(prepare))
        .route("/api/plans/{plan_id}/enrich", post(prepare_all))
        .with_state(state.clone());
    vec![Entity::new("brief", "briefs", routes)]
}

/// All that is known of a task.
async fn context(
    State(state): Server,
    Path((plan, task)): Path<(Uuid, Uuid)>,
) -> Answer<AgentContext> {
    in_its_plan(state.orchestrator.neo4j(), plan, task).await?;
    let known = state.orchestrator.context_builder();
    Ok(Json(known.build_context(task, plan).await?))
}

/// The same in words, for an agent that works by itself.
async fn prompt(state: Server, of: Path<(Uuid, Uuid)>) -> Answer<Value> {
    let Json(known) = context(state, of).await?;
    Ok(Json(json!({ "prompt": brief::alone(&known).build() })))
}

#[derive(Deserialize)]
struct Adding {
    /// What who asks adds to the prompt, a section each.
    #[serde(default)]
    custom_sections: Vec<String>,
}

/// The prompt section by section, with those that who asks adds.
async fn sections(
    State(state): Server,
    Path((plan, task)): Path<(Uuid, Uuid)>,
    Json(adding): Json<Adding>,
) -> Answer<StructuredPrompt> {
    in_its_plan(state.orchestrator.neo4j(), plan, task).await?;
    let known = state.orchestrator.context_builder();
    let more = adding.custom_sections;
    // What a conversation finds around its messages is added when the task is handed over, and not here.
    let told = known.build_enriched_context(task, plan, None, None, None, more);
    Ok(Json(told.await?))
}

/// The prompt that a run would send now is kept on the task, for who looks at it before.
async fn prepare(
    State(state): Server,
    Path((plan, task)): Path<(Uuid, Uuid)>,
) -> Answer<EnrichmentResult> {
    in_its_plan(state.orchestrator.neo4j(), plan, task).await?;
    let known = state.orchestrator.context_builder();
    Ok(Json(known.enrich_task(task, plan).await?))
}

/// The same for all the tasks of a plan that are to do.
async fn prepare_all(State(state): Server, Path(plan): Path<Uuid>) -> Answer<PlanEnrichmentResult> {
    let lost = || AppError::NotFound(format!("Plan {plan} not found"));
    let found = state.orchestrator.neo4j().get_plan(plan).await?;
    found.ok_or_else(lost)?;
    let known = state.orchestrator.context_builder();
    Ok(Json(known.enrich_plan(plan).await?))
}
