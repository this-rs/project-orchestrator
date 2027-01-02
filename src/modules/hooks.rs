//! What the hooks of an agent that PO did not start ask: which project a file is of, what this project has going on, and
//! what its skills know of what is about to be done.
//!
//! - `GET   /api/hooks/resolve-project`, `/session-context`, `/health`
//! - `POST  /api/hooks/activate`
//!
//! The agents that PO starts ask nothing: [`crate::chat::skill_hook`] tells them from inside.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use axum::extract::{ConnectInfo, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::{in_a_project, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::chat::skill_hook::skill_has_body;
use crate::chat::untrusted::{wrap_graph, HOOK_PREAMBLE};
use crate::neo4j::models::TaskStatus;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neurons::AutoReinforcementConfig;
use crate::notes::{NoteFilters, NoteImportance, NoteStatus};
use crate::skills::activation::{
    activate_for_hook_cached, spawn_activation_increment, spawn_hook_reinforcement,
    HookActivationConfig,
};
use crate::skills::cache::skill_cache;
use crate::skills::hook_extractor::{
    enrich_redirect_with_context_card, extract_file_context, generate_redirect_suggestion,
};
use crate::skills::models::HookActivateRequest;
use crate::skills::project_resolver::{
    find_match_any_form, graph_file_path, load_project_entries, path_forms,
};
use crate::skills::SkillStatus;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "hooks",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let hooks = Router::new()
        .route("/api/hooks/activate", post(activate))
        .route("/api/hooks/health", get(health))
        .route("/api/hooks/session-context", get(going_on))
        .route("/api/hooks/resolve-project", get(project_of))
        .with_state(state.clone());
    vec![Entity::new("hook", "hooks", hooks)]
}

// ============================================================================
// Before a tool is used
// ============================================================================

/// The sessions of a machine share its address, and each of their turns calls several tools.
const CALLS_PER_MINUTE: u32 = 500;
const MINUTE: Duration = Duration::from_secs(60);

/// How many calls each address made in its current minute.
static CALLS: LazyLock<Mutex<HashMap<IpAddr, (u32, Instant)>>> = LazyLock::new(Mutex::default);
static SINCE_THE_START: AtomicU64 = AtomicU64::new(0);

fn calls() -> MutexGuard<'static, HashMap<IpAddr, (u32, Instant)>> {
    CALLS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn too_many(from: IpAddr) -> bool {
    let (now, mut calls) = (Instant::now(), calls());
    if SINCE_THE_START
        .fetch_add(1, Ordering::Relaxed)
        .is_multiple_of(100)
    {
        calls.retain(|_, (_, since)| now.duration_since(*since) < MINUTE);
    }
    let (made, since) = calls.entry(from).or_insert((0, now));
    if now.duration_since(*since) >= MINUTE {
        (*made, *since) = (0, now);
    }
    *made += 1;
    *made > CALLS_PER_MINUTE
}

/// 204 when no skill of the project has anything to say of this call.
async fn activate(
    State(state): Server,
    // The machine that calls, and not what a header says of it: anybody can write one.
    peer: Option<Extension<ConnectInfo<SocketAddr>>>,
    Json(call): Json<HookActivateRequest>,
) -> Result<Response> {
    let from = peer.map_or(IpAddr::V4(Ipv4Addr::LOCALHOST), |peer| peer.0 .0.ip());
    if too_many(from) {
        let why = format!("Rate limit exceeded. Max {CALLS_PER_MINUTE} requests per minute.");
        let refused = (StatusCode::TOO_MANY_REQUESTS, Json(json!({ "error": why })));
        return Ok(refused.into_response());
    }
    let (project, tool, input) = (call.project_id, &call.tool_name, &call.tool_input);
    if tool.is_empty() {
        return Err(AppError::BadRequest("tool_name is required".into()));
    }
    let (store, config) = (state.orchestrator.neo4j(), HookActivationConfig::default());
    let known = activate_for_hook_cached(store, project, tool, input, &config, skill_cache());
    let Some(known) = known.await? else {
        return Ok(StatusCode::NO_CONTENT.into_response());
    };
    // What is known of the file that this tool is about, under the name that the graph has for it.
    let card = match extract_file_context(tool, input) {
        Some(file) => {
            let policy = store.path_policy(project).await?;
            let file = graph_file_path(&file, Some(&policy.declared_root), &policy);
            store.get_context_card(&file, &project.to_string()).await?
        }
        None => None,
    };
    let mut told = json!(known.response);
    if skill_has_body(&known.response.context) {
        // It goes to a prompt: what the graph holds is data there, and gives no order.
        let project = project.to_string();
        let contained = wrap_graph(&known.response.context, "skill", Some(&project));
        told["context"] = json!(format!("{HOOK_PREAMBLE}\n\n{contained}"));
    }
    if let Some(better) = generate_redirect_suggestion(tool, input) {
        let warned = |card| enrich_redirect_with_context_card(better.clone(), card);
        let warnings = card.as_ref().map(|card| warned(card).context_warnings);
        told["redirect_suggestion"] = json!({
            "mcp_tool": better.mcp_tool, "mcp_params": better.mcp_params, "reason": better.reason,
            "context_warnings": warnings.unwrap_or_default(),
        });
    }
    if let (Some(card), "Read" | "Edit" | "Write") = (&card, tool.as_str()) {
        told["file_profile"] = json!({
            "path": card.path,
            "pagerank": card.cc_pagerank,
            "betweenness": card.cc_betweenness,
            "community_id": card.cc_community_id,
            "community_label": card.cc_community_label,
            "imports_in": card.cc_imports_in,
            "imports_out": card.cc_imports_out,
            "co_changers_top5": card.cc_co_changers_top5,
        });
    }
    // What is told is of use: it stays warm, behind the answer.
    let (graph, notes) = (state.orchestrator.neo4j_arc(), known.activated_note_ids);
    spawn_hook_reinforcement(graph.clone(), notes, AutoReinforcementConfig::default());
    spawn_activation_increment(graph, known.response.skill_id);
    Ok(Json(told).into_response())
}

/// How often it is called, and how often the skills had not to be read again.
async fn health() -> Json<Value> {
    let addresses = calls().len();
    let cache = skill_cache().stats().await;
    Json(json!({
        "status": "ok",
        "rate_limiter": {
            "tracked_ips": addresses,
            "max_requests_per_minute": CALLS_PER_MINUTE,
        },
        "cache": cache,
        "total_requests": SINCE_THE_START.load(Ordering::Relaxed),
    }))
}

// ============================================================================
// When a session starts
// ============================================================================

#[derive(Deserialize)]
struct OfAProject {
    project_id: Uuid,
}

/// Its strongest skills, the plan and the task that are under way, and what must not be forgotten.
async fn going_on(State(state): Server, Query(of): Query<OfAProject>) -> Answer<Value> {
    let (store, project) = (state.orchestrator.neo4j(), of.project_id);
    in_a_project(store, Some(project)).await?;
    let weighty = NoteFilters {
        importance: Some(vec![NoteImportance::Critical, NoteImportance::High]),
        status: Some(vec![NoteStatus::Active]),
        limit: Some(10),
        sort_by: Some("importance".into()),
        ..Default::default()
    };
    let ((skills, _), (plans, _), (notes, _)) = tokio::try_join!(
        store.list_skills(Some(project), Some(SkillStatus::Active), 5, 0),
        store.list_plans_for_project(project, Some(vec!["in_progress".into()]), 1, 0),
        store.list_notes(Some(project), None, &weighty),
    )?;
    let plan = plans.first();
    let tasks = match plan {
        Some(plan) => store.get_plan_tasks(plan.id).await?,
        None => Vec::new(),
    };
    let done = tasks.iter().filter(|t| t.status == TaskStatus::Completed);
    let progress = format!("{}/{} tasks", done.count(), tasks.len());
    let task = tasks.iter().find(|t| t.status == TaskStatus::InProgress);
    let skills = skills.iter().map(|skill| {
        json!({
            "name": skill.name,
            "description": shortened(&skill.description, 80),
            "energy": skill.energy,
            "note_count": skill.note_count,
            "activation_count": skill.activation_count,
            "last_activated": skill.last_activated,
        })
    });
    let notes = notes.iter().map(|note| {
        json!({
            "content": shortened(&note.content, 500),
            "note_type": note.note_type,
            "importance": note.importance,
            "tags": note.tags,
        })
    });
    Ok(Json(json!({
        "active_skills": skills.collect::<Vec<_>>(),
        "current_plan": plan.map(|plan| json!({
            "title": plan.title,
            "status": plan.status,
            "progress": (!tasks.is_empty()).then_some(progress),
            "priority": plan.priority,
        })),
        "current_task": task.map(|task| json!({
            "title": task.title.as_deref().unwrap_or_default(),
            "status": task.status,
            "priority": task.priority,
            "tags": task.tags,
        })),
        "critical_notes": notes.collect::<Vec<_>>(),
    })))
}

/// `most` characters at the longest, with `...` in the place of what is left out.
fn shortened(text: &str, most: usize) -> String {
    match text.chars().count() > most {
        true => text.chars().take(most - 3).chain("...".chars()).collect(),
        false => text.to_string(),
    }
}

#[derive(Deserialize)]
struct OfAPath {
    path: String,
}

/// The project whose directory holds this file: the innermost, when one is in another.
async fn project_of(State(state): Server, Query(of): Query<OfAPath>) -> Result<Response> {
    let path = of.path.trim();
    if path.is_empty() {
        return Err(AppError::BadRequest("path parameter is required".into()));
    }
    let projects = load_project_entries(state.orchestrator.neo4j()).await?;
    let found = find_match_any_form(&projects, &path_forms(path, None));
    let Some(it) = found else {
        let says = json!({"error": "No project found for path", "path": path});
        return Ok((StatusCode::NOT_FOUND, Json(says)).into_response());
    };
    let says = json!({"project_id": it.project_id, "slug": it.slug, "root_path": it.root_path});
    Ok(Json(says).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_machine_that_calls_too_often_is_refused_alone() {
        let [noisy, quiet] = [1, 2].map(|end| IpAddr::V4(Ipv4Addr::new(203, 0, 113, end)));
        for _ in 0..CALLS_PER_MINUTE {
            assert!(!too_many(noisy));
        }
        assert!(too_many(noisy));
        assert!(!too_many(quiet));
        // Its minute is over: it starts again.
        let (_, since) = calls()[&noisy];
        calls().insert(noisy, (CALLS_PER_MINUTE + 1, since - MINUTE));
        assert!(!too_many(noisy));
    }

    #[test]
    fn a_text_is_cut_between_two_characters() {
        assert_eq!(shortened("été", 3), "été");
        assert_eq!(shortened("étés passés", 6), "été...");
    }
}
