//! What asks for somebody, who works, and what runs.
//!
//! - `GET   /api/attention`
//! - `GET   /api/agents/live`
//! - `GET   /api/activity/snapshot`
//! - `GET   /api/alerts`
//! - `POST  /api/alerts/{alert_id}/acknowledge`
//!
//! It is read in `src/cockpit/`.

use axum::extract::{Path, Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{workspace, Caller, Domain, Entity, Result};
use crate::api::handlers::{normalize_slug, AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::cockpit::activity::{snapshot, ActivitySnapshot, Scope};
use crate::cockpit::agents::{build_live_agents, LiveAgentsResponse};
use crate::cockpit::aggregate::{build_attention, AttentionParams};
use crate::cockpit::alerts::see;
use crate::cockpit::attention::AttentionResponse;
use crate::neo4j::models::AlertNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "cockpit",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let now = Router::new()
        .route("/api/attention", get(attention))
        .route("/api/agents/live", get(agents))
        .route("/api/activity/snapshot", get(activity))
        .with_state(state.clone());
    let alerts = Router::new()
        .route("/api/alerts", get(alerts))
        .route("/api/alerts/{alert_id}/acknowledge", post(acknowledge))
        .with_state(state.clone());
    vec![
        Entity::new("activity", "activities", now),
        Entity::new("alert", "alerts", alerts),
    ]
}

#[derive(Deserialize)]
struct Lane {
    /// The slug of a workspace. When it says nothing, all of them.
    workspace_slug: Option<String>,
}

/// What asks for somebody, in every workspace or in one.
async fn attention(State(state): Server, Query(of): Query<Lane>) -> Answer<AttentionResponse> {
    let alive = match &state.chat_manager {
        Some(chats) => chats.live_session_snapshot().await,
        None => Default::default(),
    };
    let asked = AttentionParams {
        now: Utc::now(),
        workspace_slug: normalize_slug(of.workspace_slug.as_deref()).map(str::to_string),
        live: alive.live,
        streaming: alive.streaming,
        pending_permissions: alive.pending_permissions,
        runner: crate::runner::RUNNER_STATE.read().await.clone(),
    };
    Ok(Json(
        build_attention(state.orchestrator.neo4j(), &asked).await,
    ))
}

/// Every agent that is running.
async fn agents(State(state): Server) -> Answer<LiveAgentsResponse> {
    let alive = match &state.chat_manager {
        Some(chats) => chats.live_session_snapshot().await,
        None => Default::default(),
    };
    let store = state.orchestrator.neo4j();
    Ok(Json(build_live_agents(store, Utc::now(), &alive).await))
}

#[derive(Deserialize)]
struct Within {
    /// It wins over the workspace.
    project_id: Option<Uuid>,
    workspace_slug: Option<String>,
    /// Of each family: 50 when it is not said, 200 at most.
    limit: Option<usize>,
}

async fn activity(State(state): Server, Query(of): Query<Within>) -> Answer<ActivitySnapshot> {
    // Read before the rest: what happens meanwhile is heard again from the feed, and not missed.
    let last_event_seq = state.event_bus.activity().latest_seq();
    let store = state.orchestrator.neo4j();
    let scope = scope(store, &of).await?;
    let talking = match &state.chat_manager {
        Some(chats) => chats.session_activity_map().await,
        None => Default::default(),
    };
    let running = snapshot(store, &scope, talking, last_event_seq, of.limit);
    Ok(Json(running.await?))
}

async fn scope(store: &dyn GraphStore, of: &Within) -> Result<Scope> {
    if let Some(id) = of.project_id {
        let project = store.get_project(id).await?;
        let lost = || AppError::NotFound(format!("Project {id} not found"));
        return Ok(Scope::Project(project.ok_or_else(lost)?));
    }
    let Some(slug) = normalize_slug(of.workspace_slug.as_deref()) else {
        return Ok(Scope::Everywhere);
    };
    let workspace = workspace(store, slug).await?;
    Ok(Scope::Workspace {
        projects: store.list_workspace_projects(workspace.id).await?,
        slug: workspace.slug,
    })
}

// ============================================================================
// The alerts of the heartbeat
// ============================================================================

#[derive(Deserialize)]
struct Raised {
    /// It wins over the workspace.
    project_id: Option<Uuid>,
    workspace_slug: Option<String>,
    #[serde(flatten)]
    page: PaginationParams,
}

const MOST_ALERTS: usize = 200;

/// The most pressing first.
async fn alerts(
    State(state): Server,
    Query(of): Query<Raised>,
) -> Answer<PaginatedResponse<AlertNode>> {
    let (limit, offset) = (of.page.limit.min(MOST_ALERTS), of.page.offset);
    let lane = normalize_slug(of.workspace_slug.as_deref());
    let store = state.orchestrator.neo4j();
    let found = store.list_alerts(of.project_id, lane, limit, offset);
    let (items, total) = found.await?;
    Ok(Json(PaginatedResponse::new(items, total, limit, offset)))
}

#[derive(Deserialize)]
struct Seen {
    /// Who has seen it. The agent of a conversation signs by itself, whatever it says.
    acknowledged_by: Option<String>,
}

/// Somebody has seen it. The first one who said so stays the one who did.
async fn acknowledge(
    State(state): Server,
    Path(id): Path<Uuid>,
    by: Caller,
    Json(seen): Json<Seen>,
) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let lost = || AppError::NotFound(format!("Alert not found: {id}"));
    let alert = store.get_alert(id).await?.ok_or_else(lost)?;
    let said = seen.acknowledged_by.as_deref().unwrap_or("api");
    let who = by.author(&state, said).await;
    let who = see(store, &*state.event_bus, alert, who).await?;
    Ok(Json(json!({
        "id": id,
        "acknowledged": true,
        "acknowledged_by": who,
    })))
}
