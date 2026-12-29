//! What a change to the code may touch, and what to do about it.
//!
//! - `GET   /api/code/impact`
//! - `GET   /api/code/impact/multi`
//! - `GET   /api/code/bridge`
//! - `POST  /api/code/plan-implementation`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashSet;
use std::time::Instant;

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde::{Deserialize, Serialize};

use super::analysis_profiles::profile;
use super::code::{asked, file_named, functions_named, kept_at, Answer, Server};
use super::projects::project;
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::graph::algorithms::{
    compute_bridge_density, double_radius_label, find_bottleneck_nodes, into_ranked,
};
use crate::graph::confidence::{confidence_from_graph_density, ConfidenceScore};
use crate::graph::impact::{advice, fuse, is_test, risk, Reach, Signals};
use crate::graph::models::{
    profile_default, BridgeEdge, BridgeNode, BridgeSubgraph, ContextCard, MultiSignalImpact,
    RankedList,
};
use crate::neo4j::models::{DecisionNode, TransitiveCoChangeConfig, TransitiveCoChanger};
use crate::neo4j::GraphStore;
use crate::notes::coactivation::reinforce_around;
use crate::orchestrator::planner::{ImplementationPlan, PlanRequest, PlanScope};
use crate::orchestrator::Orchestrator;
use crate::storage::migrate::ReadOnlyGate;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "impact",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let impacts = Router::new()
        .route("/api/code/impact", get(impact))
        .route("/api/code/impact/multi", get(impact_by_signals))
        .with_state(state.clone());
    let bridges = Router::new()
        .route("/api/code/bridge", get(bridge))
        .with_state(state.clone());
    let plans = Router::new()
        .route("/api/code/plan-implementation", post(plan))
        .with_state(state.clone());
    vec![
        Entity::new("impact", "impacts", impacts),
        Entity::new("bridge", "bridges", bridges),
        Entity::new("planned_change", "planned_changes", plans),
    ]
}

// ============================================================================
// What it may touch
// ============================================================================

#[derive(Deserialize)]
struct Change {
    /// The path of a file, or the name of a function.
    target: String,
    /// `file`, when it is not said, or `function`.
    target_type: Option<String>,
    project_slug: Option<String>,
    /// How much each thing weighs in the risk: the name of an analysis profile, or its identifier.
    profile: Option<String>,
}

#[derive(Serialize)]
struct Impact {
    target: String,
    /// The files that depend on it, or that call it.
    directly_affected: Vec<String>,
    /// Those that do up to three steps away, the first ones included.
    transitively_affected: Vec<String>,
    test_files_affected: Vec<String>,
    caller_count: i64,
    /// `low`, `medium` or `high`.
    risk_level: &'static str,
    suggestion: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile_name: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    affected_communities: Vec<String>,
    /// How much of the code goes through it, once the graph has been analysed.
    #[serde(skip_serializing_if = "Option::is_none")]
    betweenness_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    risk_formula: Option<String>,
    /// What was decided about it, or about the first files that depend on it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    affecting_decisions: Vec<DecisionNode>,
    /// The same files, the nearest first.
    ranked_affected: RankedList<Touched>,
    /// What is known of the files that depend on it directly.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    context_cards: Vec<ContextCard>,
    /// Those that change with the files that change with it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    transitive_co_changers: Vec<TransitiveCoChanger>,
    confidence: ConfidenceScore,
}

#[derive(Clone, Serialize)]
struct Touched {
    path: String,
}

/// How far through the graph a change is followed.
const FARTHEST: u32 = 3;

async fn impact(State(state): Server, Query(change): Query<Change>) -> Answer<Impact> {
    let code = &state.orchestrator;
    let store = code.neo4j();
    let project = asked(store, &change.project_slug).await?;
    let project_id = project.as_ref().map(|project| project.id);
    let weighed = match &change.profile {
        Some(named) => Some(profile(store, named, project_id).await?),
        None => None,
    };

    let kind = change.target_type.as_deref().unwrap_or("file");
    let (target, file, direct, farther, caller_count) = match kind {
        "file" => {
            let of = project.as_ref().map(|p| (p.id, p.root_path.as_str()));
            let target = file_named(store, &change.target, of).await?;
            let (direct, farther) = tokio::try_join!(
                store.find_impacted_files(&target, 1, project_id),
                store.find_impacted_files(&target, FARTHEST, project_id),
            )?;
            let callers = direct.len() as i64;
            (target.clone(), target, direct, farther, callers)
        }
        "function" => {
            let name = change.target;
            let places = functions_named(store, &name, project.as_ref()).await?;
            let (near, far, callers) = tokio::try_join!(
                store.get_function_callers_by_name(&name, 1, project_id),
                store.get_function_callers_by_name(&name, FARTHEST, project_id),
                store.get_function_caller_count(&name, project_id),
            )?;
            let file = places[0].file_path.clone();
            (name, file, files_of(near), files_of(far), callers)
        }
        other => {
            let why = format!("Unknown target_type '{other}': file or function");
            return Err(AppError::BadRequest(why));
        }
    };

    let root = root_of(code, &file).await?;
    let is_test = |file: &&String| is_test(file, root.as_deref());
    let test_files_affected: Vec<String> = farther.iter().filter(is_test).cloned().collect();
    let mut seen = HashSet::new();
    let near = direct.iter().map(|path| (path, 1.0));
    let touched = near.chain(farther.iter().map(|path| (path, 0.33)));
    let touched = touched.filter(|(path, _)| seen.insert(path.as_str()));
    let touched: Vec<(Touched, f64)> = touched
        .map(|(path, score)| (Touched { path: path.clone() }, score))
        .collect();
    let paths: Vec<String> = touched.iter().map(|(file, _)| file.path.clone()).collect();

    let config = TransitiveCoChangeConfig::default();
    let (analytics, affected_communities, transitive_co_changers, affecting_decisions) = tokio::try_join!(
        store.get_node_analytics(&target, kind),
        store.get_affected_communities(&paths),
        store.get_file_transitive_co_changers(&file, config.min_transitive_score, 20),
        decisions_on(store, kind, &target, &direct),
    )?;
    let of = project_id.map(|id| id.to_string());
    let context_cards = match &of {
        Some(project) => store.get_context_cards_batch(&direct, project).await?,
        None => Vec::new(),
    };

    let betweenness_score = analytics.and_then(|known| known.betweenness);
    let reach = Reach {
        callers: caller_count.max(0) as usize,
        files: farther.len(),
        communities: affected_communities.len(),
    };
    let weights = weighed.as_ref().map(|profile| &profile.fusion_weights);
    let risk = risk(&reach, betweenness_score, weights);
    // As many links as files that lean on it, near and far.
    let confidence = confidence_from_graph_density(direct.len() + farther.len(), paths.len() + 1);
    state.confidence_tracker.record(confidence.clone());
    let total = touched.len();
    Ok(Json(Impact {
        suggestion: advice(&test_files_affected, &direct),
        target,
        directly_affected: direct,
        transitively_affected: farther,
        test_files_affected,
        caller_count,
        risk_level: risk.level,
        profile_name: weighed.map(|profile| profile.name),
        affected_communities,
        betweenness_score,
        risk_formula: risk.formula,
        affecting_decisions,
        ranked_affected: into_ranked(touched, total),
        context_cards,
        transitive_co_changers,
        confidence,
    }))
}

/// The files of these functions, each once.
fn files_of(functions: Vec<(String, String)>) -> Vec<String> {
    let mut seen = HashSet::new();
    let files = functions.into_iter().map(|(_, file)| file);
    files.filter(|file| seen.insert(file.clone())).collect()
}

/// The directory of the project that a file is in.
async fn root_of(code: &Orchestrator, file: &str) -> Result<Option<String>> {
    let file = code.neo4j().get_file(file).await?;
    let Some(project) = file.and_then(|file| file.project_id) else {
        return Ok(None);
    };
    let policy = code.path_policy(project).await?;
    Ok(Some(policy.stored_root().to_string()))
}

/// What was decided about what changes, then about the first files that depend on it.
async fn decisions_on(
    store: &dyn GraphStore,
    kind: &str,
    target: &str,
    direct: &[String],
) -> anyhow::Result<Vec<DecisionNode>> {
    let label = match kind {
        "function" => "Function",
        _ => "File",
    };
    let mut decisions = store.get_decisions_affecting(label, target, None).await?;
    for file in direct.iter().take(5) {
        for decision in store.get_decisions_affecting("File", file, None).await? {
            if decisions.iter().all(|known| known.id != decision.id) {
                decisions.push(decision);
            }
        }
    }
    Ok(decisions)
}

#[derive(Deserialize)]
struct ChangeInProject {
    target: String,
    project_slug: String,
    profile: Option<String>,
}

/// The files that a change may touch, by five signals: what depends on the file, what changes with it, what is close to
/// it, how much is known of it, and how much it counts.
async fn impact_by_signals(
    State(state): Server,
    Query(change): Query<ChangeInProject>,
) -> Answer<MultiSignalImpact> {
    let start = Instant::now();
    let store = state.orchestrator.neo4j();
    let project = project(store, &change.project_slug).await?;
    let (id, of) = (project.id, project.id.to_string());
    let file = file_named(store, &change.target, Some((id, &project.root_path))).await?;
    let profile = match &change.profile {
        Some(named) => profile(store, named, Some(id)).await?,
        None => profile_default(),
    };
    let (direct, farther, together, near, knowledge, pagerank) = tokio::try_join!(
        store.find_impacted_files(&file, 1, Some(id)),
        store.find_impacted_files(&file, FARTHEST, Some(id)),
        store.get_file_co_changers(&file, 1, 20),
        store.get_bridge_proximity(&file, &of),
        store.get_knowledge_density(&file, &of),
        store.get_node_pagerank(&file, &of),
    )?;
    let together = together
        .into_iter()
        .map(|changer| (changer.path, changer.count));
    let signals = Signals {
        direct,
        farther,
        together: together.collect(),
        near,
        knowledge,
        pagerank,
    };
    let fused = fuse(&signals, &profile.fusion_weights);
    let total = fused.len();
    Ok(Json(MultiSignalImpact {
        target: file,
        profile_used: profile.name,
        weights: profile.fusion_weights,
        ranked: into_ranked(fused, total),
        timing_ms: start.elapsed().as_millis() as u64,
    }))
}

// ============================================================================
// What links two parts of the code
// ============================================================================

#[derive(Deserialize)]
struct Ends {
    /// The path of a file, or the identifier of a function.
    source: String,
    target: String,
    project_slug: String,
    /// 3 when it is not said, 5 at most.
    max_hops: Option<u32>,
    /// How many of those that the most ways go through are named.
    top_bottlenecks: Option<usize>,
}

const FOLLOWED: [&str; 5] = ["IMPORTS", "CALLS", "CO_CHANGED", "EXTENDS", "IMPLEMENTS"];

async fn bridge(
    State(state): Server,
    gate: Option<Extension<ReadOnlyGate>>,
    Query(ends): Query<Ends>,
) -> Answer<BridgeSubgraph> {
    let code = &state.orchestrator;
    let store = code.neo4j_arc();
    let project = project(&*store, &ends.project_slug).await?;
    let source = kept_at(code, &project, &ends.source).await?;
    let target = kept_at(code, &project, &ends.target).await?;
    let hops = ends.max_hops.unwrap_or(3).clamp(1, 5);
    let (followed, of) = (FOLLOWED.map(String::from), project.id.to_string());
    let found = store.find_bridge_subgraph(&source, &target, hops, &followed, &of);
    let (mut nodes, mut edges) = found.await?;
    if nodes.is_empty() {
        return Err(AppError::NotFound(format!(
            "No bridge subgraph found between '{source}' and '{target}' within {hops} hops"
        )));
    }
    // The store states no order, and the bottlenecks of a tie follow the one they are given.
    nodes.sort_by(|a, b| a.path.cmp(&b.path));
    edges.sort_by(|a, b| {
        (&a.from_path, &a.to_path, &a.rel_type).cmp(&(&b.from_path, &b.to_path, &b.rel_type))
    });
    let paths: Vec<String> = nodes.iter().map(|node| node.path.clone()).collect();
    let links: Vec<_> = edges
        .iter()
        .map(|edge| (edge.from_path.clone(), edge.to_path.clone()))
        .collect();
    let distances = double_radius_label(&paths, &links, &source, &target);
    let most = ends.top_bottlenecks.unwrap_or(3);
    let bridge = BridgeSubgraph {
        density: compute_bridge_density(nodes.len(), edges.len()),
        bottleneck_nodes: find_bottleneck_nodes(&paths, &links, &source, &target, most),
        nodes: nodes
            .into_iter()
            .map(|node| {
                let distances = distances.get(&node.path).copied();
                let (from_source, from_target) = distances.unwrap_or((u32::MAX, u32::MAX));
                BridgeNode {
                    path: node.path,
                    node_type: node.node_type,
                    distance_to_source: from_source,
                    distance_to_target: from_target,
                }
            })
            .collect(),
        edges: edges
            .into_iter()
            .map(|edge| BridgeEdge {
                from_path: edge.from_path,
                to_path: edge.to_path,
                rel_type: edge.rel_type,
            })
            .collect(),
        source,
        target,
    };
    // What is known of the files that a bridge goes through belongs together. The answer does not wait for it, and a server
    // that only reads writes nothing.
    if !gate.is_some_and(|Extension(gate)| gate.is_read_only()) {
        tokio::spawn(async move {
            if let Err(error) = reinforce_around(&*store, &paths, 0.05).await {
                tracing::warn!(%error, "the notes along a bridge were not linked to each other");
            }
        });
    }
    Ok(Json(bridge))
}

// ============================================================================
// What to do about it
// ============================================================================

#[derive(Deserialize)]
struct Wish {
    project_slug: String,
    description: String,
    entry_points: Option<Vec<String>>,
    scope: Option<PlanScope>,
    auto_create_plan: Option<bool>,
}

async fn plan(State(state): Server, Json(wish): Json<Wish>) -> Answer<ImplementationPlan> {
    let code = &state.orchestrator;
    let project = project(code.neo4j(), &wish.project_slug).await?;
    let request = PlanRequest {
        project_id: project.id,
        project_slug: Some(project.slug),
        description: wish.description,
        entry_points: wish.entry_points,
        scope: wish.scope,
        auto_create_plan: wish.auto_create_plan,
        root_path: Some(project.root_path),
    };
    Ok(Json(code.planner().plan_implementation(request).await?))
}
