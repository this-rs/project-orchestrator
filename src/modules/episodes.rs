//! What was lived: the episode that a protocol run or a conversation leaves, and what a project can give of it.
//!
//! - `GET   /api/episodes`
//! - `POST  /api/episodes/collect`, `/anonymize`, `/export-artifact`

use std::cmp::Reverse;

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, Duration, Utc};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::episodes::artifact::EnrichedArtifact;
use crate::episodes::models::close_reason;
use crate::episodes::{collector, Episode};
use crate::events::{EntityType, EventEmitter};
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "episodes",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let episodes = Router::new()
        .route("/api/episodes", get(lived))
        .route("/api/episodes/collect", post(collect))
        .route("/api/episodes/anonymize", post(anonymize))
        .route("/api/episodes/export-artifact", post(export))
        .with_state(state.clone());
    vec![Entity::new("episode", "episodes", episodes)]
}

// ============================================================================
// Those of a project
// ============================================================================

#[derive(Deserialize)]
struct Lived {
    project_id: Uuid,
    /// 20 when it is not said, 100 at most.
    limit: Option<usize>,
    source: Option<String>,
}

/// The last that ended first: those of the protocol runs, unless those of the conversations are asked for.
async fn lived(State(state): Server, Query(of): Query<Lived>) -> Answer<Value> {
    let (runs, conversations) = match of.source.as_deref() {
        None | Some("run") => (true, false),
        Some("session") => (false, true),
        Some("all") => (true, true),
        Some(other) => {
            return Err(AppError::BadRequest(format!(
                "unknown episode source `{other}`: expected run, session or all"
            )))
        }
    };
    let (store, limit) = (state.orchestrator.neo4j(), of.limit.unwrap_or(20).min(100));
    let mut episodes = Vec::new();
    if runs {
        episodes.extend(collector::list_episodes(store, of.project_id, limit).await?);
    }
    if conversations {
        episodes.extend(store.list_session_episodes(of.project_id, limit).await?);
    }
    if runs && conversations {
        // Each kind was cut on this same key: the last ones of both are here.
        episodes.sort_by_key(|it| Reverse(ended_at(it)));
        episodes.truncate(limit);
    }
    Ok(Json(json!({"count": episodes.len(), "episodes": episodes})))
}

/// That of a conversation is written when it closes; that of a run ends with it.
fn ended_at(it: &Episode) -> DateTime<Utc> {
    let begun = it.stimulus.timestamp;
    match (&it.session, it.process.duration_ms) {
        (Some(_), _) => it.collected_at,
        (None, Some(lasted)) => begun + Duration::milliseconds(lasted),
        (None, None) => begun,
    }
}

// ============================================================================
// One
// ============================================================================

#[derive(Deserialize)]
struct Collected {
    run_id: Option<Uuid>,
    session_id: Option<Uuid>,
    /// Needed with a run. A conversation names its own project: another one is refused.
    project_id: Option<Uuid>,
}

/// The episode of a run, or the one that a conversation would leave if it closed now. Nothing is written: the close of
/// the conversation does it, and that of a run is put together each time it is read.
async fn collect(State(state): Server, Json(of): Json<Collected>) -> Answer<Value> {
    let bad = |why: &str| Err(AppError::BadRequest(why.into()));
    let episode = match (of.run_id, of.session_id, of.project_id) {
        (Some(_), Some(_), _) => return bad("give either run_id or session_id, not both"),
        (None, None, _) => {
            return bad("run_id (a protocol run) or session_id (a chat session) is required")
        }
        (Some(_), None, None) => return bad("project_id is required with run_id"),
        (Some(run), None, Some(project)) => of_a_run(&state, run, project).await?,
        (None, Some(conversation), project) => {
            of_a_conversation(&state, conversation, project).await?
        }
    };
    if let (Some(run), Some(project), Some(_)) = (of.run_id, of.project_id, &episode) {
        // Who lists the episodes of a project reads them again.
        let says = json!({"run_id": run, "project_id": project});
        let of_project = Some(project.to_string());
        let id = run.to_string();
        let bus = &state.event_bus;
        bus.emit_created(EntityType::Episode, &id, says, of_project);
    }
    Ok(Json(json!({"episode": episode})))
}

fn elsewhere(what: &str, id: Uuid, its: Uuid, asked: Uuid) -> AppError {
    AppError::BadRequest(format!("{what} {id} belongs to project {its}, not {asked}"))
}

async fn of_a_run(state: &OrchestratorState, run: Uuid, project: Uuid) -> Result<Option<Episode>> {
    let store = state.orchestrator.neo4j();
    let Some(kept) = store.get_protocol_run(run).await? else {
        return Ok(None);
    };
    // As they are listed: a run that says no project is of that of its protocol.
    let its = match kept.project_id {
        None => store.get_protocol(kept.protocol_id).await?,
        Some(_) => None,
    };
    let its = its.map_or(kept.project_id, |protocol| protocol.project_id);
    if let Some(its) = its.filter(|its| *its != project) {
        return Err(elsewhere("run", run, its, project));
    }
    Ok(collector::collect_episode(store, run, project).await?)
}

async fn of_a_conversation(
    state: &OrchestratorState,
    id: Uuid,
    project: Option<Uuid>,
) -> Result<Option<Episode>> {
    let alive = match &state.chat_manager {
        Some(chats) => chats.is_session_active(&id.to_string()).await,
        None => false,
    };
    // It does not close: no ending is made up for it.
    let ending = match alive {
        true => close_reason::OPEN,
        false => close_reason::UNKNOWN,
    };
    let store = state.orchestrator.neo4j();
    let episode = collector::snapshot_session_episode(store, id, ending).await?;
    match (project, &episode) {
        (Some(asked), Some(it)) if it.project_id != asked => {
            Err(elsewhere("session", id, it.project_id, asked))
        }
        _ => Ok(episode),
    }
}

// ============================================================================
// What can be given of them
// ============================================================================

#[derive(Deserialize)]
struct OfARun {
    run_id: Uuid,
    project_id: Uuid,
}

/// The episode of a run, without what names the project, its people and its machines.
async fn anonymize(State(state): Server, Json(of): Json<OfARun>) -> Answer<Value> {
    let episode = of_a_run(&state, of.run_id, of.project_id).await?;
    let portable = episode.map(|it| it.to_portable());
    Ok(Json(json!({"portable_episode": portable})))
}

#[derive(Deserialize)]
struct Export {
    project_id: Uuid,
    /// 50 when it is not said, 200 at most.
    max_episodes: Option<usize>,
    /// Whether the files that change together come with them.
    include_structure: Option<bool>,
}

/// How often two files changed together before they are said to go together, and how many pairs are told.
const TOGETHER: i64 = 2;
const PAIRS: i64 = 100;

async fn export(State(state): Server, Json(of): Json<Export>) -> Answer<EnrichedArtifact> {
    let store = state.orchestrator.neo4j();
    let project = store.get_project(of.project_id).await?;
    let project = project.ok_or_else(|| AppError::NotFound("Project not found".into()))?;
    let most = of.max_episodes.unwrap_or(50).min(200);
    let episodes = collector::list_episodes(store, project.id, most).await?;
    let together = match of.include_structure.unwrap_or(true) {
        true => {
            store
                .get_co_change_graph(project.id, TOGETHER, PAIRS)
                .await?
        }
        false => Vec::new(),
    };
    let episodes = episodes.iter().map(Episode::to_portable).collect();
    Ok(Json(EnrichedArtifact::of(&project, episodes, together)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::episodes::collector::tests_support::episode_at;

    /// A conversation that began first and closed last is the last lived; a run counts from its end.
    #[test]
    fn an_episode_counts_from_when_it_ended() {
        let begun = Utc::now() - Duration::hours(10);
        let hour = |n: i64| begun + Duration::hours(n);
        let long = episode_at(begun, None, Some(hour(9)));
        let short = episode_at(hour(1), None, Some(hour(2)));
        let run = episode_at(hour(3), Some(3_600_000), None);
        let ended = [&long, &run, &short].map(ended_at);
        assert_eq!(ended, [hour(9), hour(4), hour(2)]);
    }
}
