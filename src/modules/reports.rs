//! What comes back once the work is done: an agent whose task is over, something that happened elsewhere, and what
//! somebody thinks of a result; and what this server counts of what it does with it.
//!
//! - `POST  /api/wake`, `/hooks/wake`
//! - `POST  /internal/events`
//! - `POST  /api/feedback`
//! - `GET   /api/feedback`, `/api/feedback/stats`
//! - `GET   /api/retrieval-ledger`
//! - `GET   /api/reactor/status`

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{Caller, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudEvent, EventEmitter};
use crate::feedback::{
    self, CreateFeedbackRequest, ExplicitFeedback, FeedbackStatsQuery, FeedbackStatsResponse,
    FeedbackTarget, ListFeedbackQuery, OutcomeTracker,
};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::notes::retrieval_ledger::{self as ledger, RetrievalEvent};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "reports",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let reports = Router::new()
        .route("/api/wake", post(over))
        // The same, where the agents knew it first.
        .route("/hooks/wake", post(over))
        // Kept for those that still call it: NATS carries the events from one process to another.
        .route("/internal/events", post(happened))
        .with_state(state.clone());
    let opinions = Router::new()
        .route("/api/feedback", get(opinions).post(judge))
        .route("/api/feedback/stats", get(count_opinions))
        .with_state(state.clone());
    let counters = Router::new()
        .route("/api/retrieval-ledger", get(retrievals))
        .route("/api/reactor/status", get(reactions))
        .with_state(state.clone());
    vec![
        Entity::new("report", "reports", reports),
        Entity::new("feedback", "feedbacks", opinions),
        Entity::new("counter", "counters", counters),
    ]
}

// ============================================================================
// What was done, and what happened
// ============================================================================

#[derive(Deserialize)]
struct Over {
    task_id: Uuid,
    success: bool,
    /// In words, what was done or what went wrong.
    summary: String,
    /// From the directory of the project, or whole paths.
    files_modified: Option<Vec<String>>,
}

#[derive(Serialize)]
struct Heard {
    acknowledged: bool,
    /// Those of its files that neither the project nor the graph has: they are linked to nothing.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    unknown_files: Vec<String>,
}

/// An agent says that its task is over.
async fn over(State(state): Server, Json(said): Json<Over>) -> Answer<Heard> {
    let (orchestrator, id) = (&state.orchestrator, said.task_id);
    let task = orchestrator.neo4j().get_task(id).await?;
    let task = task.ok_or_else(|| AppError::NotFound(format!("Task not found: {id}")))?;
    let files = said.files_modified.unwrap_or_default();
    let ended = orchestrator.a_task_is_over(&task, said.success, &said.summary, &files);
    Ok(Json(Heard {
        unknown_files: ended.await?,
        acknowledged: true,
    }))
}

/// Something happened in another process: whoever listens here hears it.
async fn happened(State(state): Server, Json(event): Json<CrudEvent>) {
    state.event_bus.emit(event);
}

// ============================================================================
// What somebody thinks of a result
// ============================================================================

/// From -1 to 1. What is known of the thing moves with it, behind the answer.
async fn judge(
    State(state): Server,
    by: Caller,
    Json(said): Json<CreateFeedbackRequest>,
) -> Result<(StatusCode, Json<ExplicitFeedback>)> {
    let (kind, id, score) = (said.target_type, said.target_id, said.score);
    // An agent that says so of a delivery proves nothing (RM-7): it is for a person to say.
    let of_a_delivery = matches!(kind, FeedbackTarget::Task | FeedbackTarget::Plan);
    if of_a_delivery && by.is_an_agent() {
        let why = format!("What a {kind} is worth is for a person to say, not for an agent");
        return Err(AppError::Forbidden(why));
    }
    let store = state.orchestrator.neo4j_arc();
    if !is_there(&*store, &kind, id).await? {
        return Err(AppError::NotFound(format!("No {kind} is {id}")));
    }
    // A project supplied by a screen can be stale. Never train a different
    // project from the one that currently owns execution of this task.
    let project_id = if matches!(kind, FeedbackTarget::Task) {
        let effective = store.get_project_for_task(id).await?.map(|p| p.id);
        if said.project_id.is_some() && said.project_id != effective {
            return Err(AppError::BadRequest(
                "Feedback project differs from the task execution project".into(),
            ));
        }
        effective
    } else {
        said.project_id
    };
    let who = by.author(&state, "api").await;
    let out_of_range =
        || AppError::BadRequest(format!("Score must be in [-1.0, +1.0], got {score}"));
    let mut opinion = ExplicitFeedback::new(kind, id, score, who).ok_or_else(out_of_range)?;
    opinion.comment = said.comment;
    opinion.project_id = project_id;
    opinion.session_id = said.session_id;
    feedback::learn(store, opinion.clone()).await;
    Ok((StatusCode::CREATED, Json(opinion)))
}

/// A commit has no such id, and a path of reasoning is kept by nobody: they are taken at their word.
async fn is_there(store: &dyn GraphStore, kind: &FeedbackTarget, id: Uuid) -> Result<bool> {
    Ok(match kind {
        FeedbackTarget::Note => store.get_note(id).await?.is_some(),
        FeedbackTarget::Decision => store.get_decision(id).await?.is_some(),
        FeedbackTarget::Plan => store.get_plan(id).await?.is_some(),
        FeedbackTarget::Task => store.get_task(id).await?.is_some(),
        FeedbackTarget::Commit | FeedbackTarget::ReasoningPath => true,
    })
}

/// Since this server started, the last first.
async fn opinions(Query(of): Query<ListFeedbackQuery>) -> Json<Vec<ExplicitFeedback>> {
    let tracker = OutcomeTracker::global();
    let found = tracker.list_feedback(&of.about, of.limit, of.offset);
    Json(found.await)
}

async fn count_opinions(Query(of): Query<FeedbackStatsQuery>) -> Json<FeedbackStatsResponse> {
    Json(OutcomeTracker::global().compute_stats(&of).await)
}

// ============================================================================
// What this server counts
// ============================================================================

#[derive(Deserialize)]
struct Recent {
    /// 20 when it is not said, 200 at most.
    limit: Option<usize>,
    /// Of one conversation: its events, and what they add up to.
    session_id: Option<Uuid>,
}

/// What was looked for in what is known: how often, for whom, and what came of it. Names and scores, never what a note
/// says.
async fn retrievals(Query(of): Query<Recent>) -> Json<Value> {
    let limit = of.limit.unwrap_or(20).min(200);
    if let Some(session) = of.session_id {
        // Read at once: the sum and the events are of the same moment.
        let (sum, recent) = ledger::session_view(session, limit);
        let ratios = [
            sum.calls_per_nonempty(),
            sum.mean_latency_ms(),
            sum.cost_per_correct(),
        ];
        let note = "per-session aggregate computed from the bounded in-memory journal: recent, not since start; \
                    `snapshot.window.evicted_total` > 0 means events of this session may have left the journal";
        return Json(measured(json!(sum), ratios, recent, note));
    }
    let (sum, recent) = (ledger::snapshot(), ledger::recent(limit));
    let ratios = [
        sum.calls_per_nonempty(),
        sum.mean_latency_ms(),
        sum.cost_per_correct(),
    ];
    let note =
        "journal in-memory and bounded; `snapshot.dropped` > 0 means the measurement is incomplete";
    Json(measured(json!(sum), ratios, recent, note))
}

/// A ratio that cannot be measured yet is `null`, and not zero.
fn measured(
    sum: Value,
    ratios: [Option<f64>; 3],
    recent: Vec<RetrievalEvent>,
    note: &str,
) -> Value {
    let [calls_per_nonempty, mean_latency_ms, cost_per_correct] = ratios;
    json!({
        "snapshot": sum,
        "derived": {
            "calls_per_nonempty": calls_per_nonempty,
            "mean_latency_ms": mean_latency_ms,
            "cost_per_correct": cost_per_correct,
        },
        "recent": recent,
        "note": note,
    })
}

/// How what happens is followed: how many events, and what was started by them.
async fn reactions(State(state): Server) -> Json<Value> {
    let Some(counters) = state.reactor_counters.get() else {
        return Json(json!({"running": false, "error": "reactor not initialized"}));
    };
    let so_far = counters.snapshot(0, 0);
    Json(json!({
        "running": so_far.running,
        "events_received": so_far.events_received,
        "events_matched": so_far.events_matched,
        "handlers_invoked": so_far.handlers_invoked,
        "handler_errors": so_far.handler_errors,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    use super::*;
    use crate::events::ReactorCounters;
    use crate::test_helpers::{mock_app_state, server_state_from};

    #[tokio::test]
    async fn what_is_followed_is_counted() {
        let state = server_state_from(mock_app_state()).await;
        let counters = ReactorCounters::default();
        counters.running.store(true, Ordering::Relaxed);
        for (counter, count) in [
            (&counters.events_received, 42),
            (&counters.events_matched, 10),
            (&counters.handlers_invoked, 8),
            (&counters.handler_errors, 1),
        ] {
            counter.store(count, Ordering::Relaxed);
        }
        state.reactor_counters.set(Arc::new(counters)).unwrap();
        let Json(told) = reactions(State(state)).await;
        let expected = json!({"running": true, "events_received": 42, "events_matched": 10,
            "handlers_invoked": 8, "handler_errors": 1});
        assert_eq!(told, expected);
    }
}
