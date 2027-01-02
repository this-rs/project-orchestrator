//! What is known about a question, as a tree of what leads to what; and what following it was worth.
//!
//! - `POST  /api/reason`
//! - `POST  /api/reason/{tree_id}/feedback`
//!
//! The tree is made in `src/reasoning/`.

use axum::extract::{Path, State};
use axum::routing::post;
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::neurons::ensure_single_project;
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::notes::coactivation::coactivation_ids;
use crate::reasoning::models::ReasoningTreeConfig;
use crate::reasoning::{Action, ReasoningNode, ReasoningTree};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "reasoning",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let trees = Router::new()
        .route("/api/reason", post(reason))
        .route("/api/reason/{tree_id}/feedback", post(learn))
        .with_state(state.clone());
    vec![Entity::new("reasoning", "reasonings", trees)]
}

// ============================================================================
// The tree
// ============================================================================

#[derive(Deserialize)]
struct Question {
    /// In words.
    request: String,
    /// What is known by this project only. All of it when it is not said.
    project_id: Option<Uuid>,
    /// 4 when it is not said.
    depth: Option<u8>,
    /// Whether what can be done comes with it.
    include_actions: Option<bool>,
    /// 50 when it is not said, 500 at most.
    max_nodes: Option<usize>,
}

const MOST_NODES: usize = 500;

#[derive(Serialize)]
struct Known {
    /// What its feedback names.
    id: Uuid,
    request: String,
    roots: Vec<ReasoningNode>,
    depth: usize,
    confidence: f64,
    node_count: usize,
    build_time_ms: u64,
    project_id: Option<Uuid>,
    /// The surest first.
    suggested_actions: Vec<Action>,
}

async fn reason(State(state): Server, Json(about): Json<Question>) -> Answer<Known> {
    if about.request.trim().is_empty() {
        return Err(AppError::BadRequest("request cannot be empty".into()));
    }
    let unavailable = "Reasoning engine unavailable (embedding provider not configured)";
    let engine = state.orchestrator.reasoning_engine();
    let engine = engine.ok_or_else(|| AppError::BadRequest(unavailable.into()))?;
    let within = ReasoningTreeConfig {
        max_depth: about.depth.unwrap_or(4).into(),
        max_nodes: about.max_nodes.unwrap_or(50).min(MOST_NODES),
        ..Default::default()
    };
    let tree = engine.build(&about.request, about.project_id, &within);
    let tree = tree.await?;
    let suggested_actions = match about.include_actions.unwrap_or(true) {
        true => tree.suggested_actions().into_iter().cloned().collect(),
        false => Vec::new(),
    };
    Ok(Json(Known {
        id: tree.id,
        request: tree.request,
        roots: tree.roots,
        depth: tree.depth,
        confidence: tree.confidence,
        node_count: tree.node_count,
        build_time_ms: tree.build_time_ms.unwrap_or(0),
        project_id: tree.project_id,
        suggested_actions,
    }))
}

// ============================================================================
// What it was worth
// ============================================================================

#[derive(Deserialize)]
struct Followed {
    /// Those of its nodes that were used: notes and decisions.
    followed_nodes: Vec<Uuid>,
    outcome: Outcome,
    /// The task that it was for. A failure is one more for it.
    task_id: Option<Uuid>,
    /// The protocol run that it was for: its episode will name the tree.
    run_id: Option<Uuid>,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Success,
    Partial,
    Failure,
}

#[derive(Serialize)]
struct Learnt {
    /// Whether anything moved.
    applied: bool,
    neurons_boosted: u64,
    synapses_reinforced: usize,
    /// How many notes were linked to one another: each once, and at most so many.
    notes_wired: usize,
    energy_boost: f64,
    synapse_boost: f64,
    #[serde(skip_serializing_if = "none")]
    scars_applied: usize,
    /// It is made again at the next question, with what was learnt.
    cache_invalidated: bool,
    /// One that led somewhere is kept.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    tree_persisted: bool,
}

fn none(count: &usize) -> bool {
    *count == 0
}

const SCAR: f64 = 0.2;
const FRUSTRATION: f64 = 0.3;

/// What was followed grows with what it led to, or is scarred by it.
async fn learn(
    State(state): Server,
    Path(id): Path<Uuid>,
    Json(said): Json<Followed>,
) -> Answer<Learnt> {
    if said.followed_nodes.is_empty() {
        return Err(AppError::BadRequest(
            "followed_nodes cannot be empty".into(),
        ));
    }
    let store = state.orchestrator.neo4j();
    let engine = state.orchestrator.reasoning_engine();
    let tree = match engine {
        Some(engine) => engine.cache().get_by_id(id).await,
        None => None,
    };
    let notes = followed_notes(store, &said.followed_nodes, tree.as_ref()).await?;
    let (energy_boost, synapse_boost) = match said.outcome {
        Outcome::Success => (0.15, 0.05),
        Outcome::Partial => (0.075, 0.025),
        Outcome::Failure => (0.0, 0.0),
    };
    let mut learnt = Learnt {
        applied: false,
        neurons_boosted: 0,
        synapses_reinforced: 0,
        notes_wired: 0,
        energy_boost,
        synapse_boost,
        scars_applied: 0,
        cache_invalidated: false,
        tree_persisted: false,
    };
    if said.outcome == Outcome::Failure {
        learnt.scars_applied = store.apply_scars(&said.followed_nodes, SCAR).await?;
        if let Some(task) = said.task_id {
            let one_more = store.increment_frustration(task, FRUSTRATION).await;
            if let Err(error) = one_more {
                tracing::warn!(%task, %error, "A failed reasoning could not be told to its task");
            }
        }
    } else {
        for note in &notes {
            store.boost_energy(*note, energy_boost).await?;
            learnt.neurons_boosted += 1;
        }
        // Whoever asks chooses the set and its order: each note once, and at most so many.
        let together = coactivation_ids(&notes);
        if together.len() >= 2 {
            let linked = store.reinforce_synapses(&together, synapse_boost).await?;
            (learnt.synapses_reinforced, learnt.notes_wired) = (linked, together.len());
        }
    }
    if let (Outcome::Success, Some(tree)) = (said.outcome, &tree) {
        let of = said.run_id.map(|_| "ProtocolRun");
        store.persist_reasoning_tree(tree, of, said.run_id).await?;
        learnt.tree_persisted = true;
    }
    if let Some(engine) = engine {
        learnt.cache_invalidated = engine.invalidate_cache(id).await;
    }
    learnt.applied =
        learnt.neurons_boosted > 0 || learnt.scars_applied > 0 || learnt.tree_persisted;
    Ok(Json(learnt))
}

/// Those that are notes. What is followed is of one project: that of the tree when it has one. A decision whose project
/// nobody knows cannot be told from another: it can only be scarred.
async fn followed_notes(
    store: &dyn GraphStore,
    followed: &[Uuid],
    tree: Option<&ReasoningTree>,
) -> Result<Vec<Uuid>> {
    let (mut notes, mut others) = (Vec::new(), Vec::new());
    for id in followed {
        match store.get_note(*id).await? {
            Some(note) => notes.push((*id, note.project_id)),
            None => others.push(*id),
        }
    }
    let decisions = store.get_decision_project_ids(&others).await?;
    let mut whose = notes.clone();
    whose.extend(decisions.iter().map(|(id, project)| (*id, Some(*project))));
    if !whose.is_empty() {
        let project = ensure_single_project(&whose)?;
        let of_tree = tree.and_then(|tree| tree.project_id);
        if of_tree.is_some_and(|its| its != project) {
            let why = "followed_nodes belong to a project other than the one of the reasoning tree";
            return Err(AppError::BadRequest(why.into()));
        }
    }
    Ok(notes.into_iter().map(|(id, _)| id).collect())
}
