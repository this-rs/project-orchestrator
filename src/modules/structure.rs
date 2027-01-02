//! What the files of a project look like, which links they lack, and what would come of losing one.
//!
//! - `POST  /api/code/structural-profile`
//! - `POST  /api/code/structural-twins`
//! - `POST  /api/code/structural-twins/cross-project`
//! - `POST  /api/code/structural-clusters`
//! - `GET   /api/code/structural-templates`
//! - `GET   /api/code/isomorphic`
//! - `GET   /api/code/fingerprint`
//! - `GET   /api/code/context-card`
//! - `POST  /api/code/context-cards/refresh`
//! - `POST  /api/code/predict-links`
//! - `POST  /api/code/link-plausibility`
//! - `POST  /api/code/find-bridges`
//! - `POST  /api/code/stress-test-node`
//! - `POST  /api/code/stress-test-edge`
//! - `POST  /api/code/stress-test-cascade`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{file_named, Answer, Server};
use super::projects::project;
use super::{workspace, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::graph::algorithms::{self, co_change_weights};
use crate::graph::confidence::{
    confidence_from_signal_convergence, ConfidenceBasis, ConfidenceScore,
};
use crate::graph::cpu::run_cpu;
use crate::graph::extraction::GraphExtractor;
use crate::graph::likeness::{in_words, shared_start, Twin, Twins};
use crate::graph::models::{
    CodeGraph, ContextCard, IsomorphicGroup, LinkPrediction, StressTestResult, StructuralTemplate,
    FINGERPRINT_DIMS, FINGERPRINT_LABELS,
};
use crate::neo4j::models::ProjectNode;
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "structure",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let shapes = Router::new()
        .route("/api/code/structural-profile", post(profile))
        .route("/api/code/structural-twins", post(twins))
        .route(
            "/api/code/structural-twins/cross-project",
            post(twins_elsewhere),
        )
        .route("/api/code/structural-clusters", post(clusters))
        .route("/api/code/structural-templates", get(templates))
        .route("/api/code/isomorphic", get(alike))
        .route("/api/code/fingerprint", get(fingerprint))
        .with_state(state.clone());
    let cards = Router::new()
        .route("/api/code/context-card", get(card))
        .route("/api/code/context-cards/refresh", post(refresh))
        .with_state(state.clone());
    let links = Router::new()
        .route("/api/code/predict-links", post(missing_links))
        .route("/api/code/link-plausibility", post(plausibility))
        .with_state(state.clone());
    let losses = Router::new()
        .route("/api/code/find-bridges", post(bridges))
        .route("/api/code/stress-test-node", post(without_a_file))
        .route("/api/code/stress-test-edge", post(without_a_link))
        .route("/api/code/stress-test-cascade", post(one_after_the_other))
        .with_state(state.clone());
    vec![
        Entity::new("file_shape", "file_shapes", shapes),
        Entity::new("context_card", "context_cards", cards),
        Entity::new("missing_link", "missing_links", links),
        Entity::new("stress_test", "stress_tests", losses),
    ]
}

/// The file of a project that a request names, from its directory or by its whole path.
async fn file_of(store: &dyn GraphStore, project: &ProjectNode, path: &str) -> Result<String> {
    file_named(store, path, Some((project.id, &project.root_path))).await
}

#[derive(Deserialize)]
struct Of {
    project_slug: String,
}

// ============================================================================
// The shape of a file, and those that have the same
// ============================================================================

#[derive(Deserialize)]
struct OfFile {
    project_slug: String,
    file_path: String,
}

/// How far a file is from the most central ones of its project.
async fn profile(State(state): Server, Json(of): Json<OfFile>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let file = file_of(store, &project, &of.file_path).await?;
    let whole = project.id.to_string();
    let dna = store.get_file_structural_dna(&whole, &file).await?;
    Ok(Json(match dna {
        Some(dna) => json!({
            "file_path": file,
            "dimensions": dna.len(),
            "dna": dna,
            "has_dna": true,
        }),
        None => json!({
            "file_path": file,
            "dna": null,
            "dimensions": 0,
            "has_dna": false,
            "hint": "Run project sync + analytics first to compute structural DNA",
        }),
    }))
}

#[derive(Deserialize)]
struct Alike {
    project_slug: String,
    file_path: String,
    /// The twins that are told: 10 when it is not said.
    top_n: Option<usize>,
}

/// The files of its project that look the most like one.
async fn twins(State(state): Server, Json(of): Json<Alike>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let file = file_of(store, &project, &of.file_path).await?;
    let mut files = store
        .get_project_file_signals(&project.id.to_string())
        .await?;
    let Some(at) = files.iter().position(|other| other.path == file) else {
        return Ok(Json(no_shape(&file)));
    };
    let mut twins = Twins::of(files.swap_remove(at), of.top_n.unwrap_or(10));
    let (found, total) = run_cpu(move || {
        twins.compare(files, ());
        twins.found()
    })
    .await?;
    let found: Vec<Twin> = found.into_iter().map(|(twin, ())| twin).collect();
    Ok(Json(json!({
        "file_path": file,
        "returned": found.len(),
        "twins": found,
        "total": total,
        "method": "fingerprint_v2",
    })))
}

fn no_shape(file: &str) -> Value {
    json!({
        "file_path": file,
        "twins": [],
        "total": 0,
        "hint": format!("File '{file}' has no structural fingerprint. Run project sync + analytics first."),
    })
}

#[derive(Deserialize)]
struct Elsewhere {
    workspace_slug: String,
    source_project_slug: String,
    file_path: String,
    /// The twins that are told: 10 when it is not said.
    top_n: Option<usize>,
}

#[derive(Serialize)]
struct TwinElsewhere<'a> {
    #[serde(flatten)]
    twin: Twin,
    project_slug: &'a str,
    project_name: &'a str,
}

/// The files of the other projects of a workspace that look the most like one, of those in the same language.
async fn twins_elsewhere(State(state): Server, Json(of): Json<Elsewhere>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let workspace = workspace(store, &of.workspace_slug).await?;
    let source = project(store, &of.source_project_slug).await?;
    let file = file_of(store, &source, &of.file_path).await?;
    let whole = source.id.to_string();
    let its_own = store.get_project_file_signals(&whole).await?;
    let shape = its_own.into_iter().find(|other| other.path == file);
    let Some(shape) = shape else {
        return Ok(Json(no_shape(&file)));
    };
    let language = |path: &str| path.rsplit('.').next().unwrap_or("").to_string();
    let its_language = language(&file);
    let mut twins = Twins::of(shape, of.top_n.unwrap_or(10));
    let mut projects = store.list_workspace_projects(workspace.id).await?;
    projects.retain(|project| project.id != source.id);
    for (n, project) in projects.iter().enumerate() {
        let whole = project.id.to_string();
        let mut files = store.get_project_file_signals(&whole).await?;
        files.retain(|other| language(&other.path) == its_language);
        twins = run_cpu(move || {
            twins.compare(files, n);
            twins
        })
        .await?;
    }
    let (found, total) = twins.found();
    let found = found.into_iter().map(|(twin, n)| TwinElsewhere {
        twin,
        project_slug: &projects[n].slug,
        project_name: &projects[n].name,
    });
    let found: Vec<_> = found.collect();
    Ok(Json(json!({
        "file_path": file,
        "source_project": of.source_project_slug,
        "returned": found.len(),
        "twins": found,
        "total": total,
    })))
}

#[derive(Deserialize)]
struct Clusters {
    project_slug: String,
    /// How many: 5 when it is not said.
    n_clusters: Option<usize>,
}

/// The files of a project, by the place that they have in it.
async fn clusters(State(state): Server, Json(of): Json<Clusters>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let whole = project.id.to_string();
    let dna = store.get_project_structural_dna(&whole).await?;
    let dna: HashMap<String, Vec<f64>> = dna.into_iter().collect();
    if dna.is_empty() {
        return Ok(Json(json!({
            "clusters": [],
            "total_files": 0,
            "n_clusters": 0,
            "hint": "No structural DNA found. Run project sync + analytics first.",
        })));
    }
    let count = of.n_clusters.unwrap_or(5).min(dna.len());
    let clusters = run_cpu(move || algorithms::cluster_dna_vectors(&dna, count)).await?;
    let files: usize = clusters.iter().map(|cluster| cluster.members.len()).sum();
    Ok(Json(json!({
        "n_clusters": clusters.len(),
        "clusters": clusters,
        "total_files": files,
    })))
}

#[derive(Deserialize)]
struct Groups {
    project_slug: String,
    /// The files of the smallest one that is told: 2 when it is not said.
    min_group_size: Option<usize>,
}

/// The files that have the same surroundings, together.
async fn alike(State(state): Server, Query(of): Query<Groups>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let least = of.min_group_size.unwrap_or(2);
    let whole = project.id.to_string();
    let groups = store.find_isomorphic_groups(&whole, least).await?;
    Ok(Json(json!({
        "project_slug": of.project_slug,
        "min_group_size": least,
        "groups_count": groups.len(),
        "groups": groups,
    })))
}

#[derive(Deserialize)]
struct Templates {
    project_slug: String,
    /// How many files make a template: 3 when it is not said.
    min_occurrences: Option<usize>,
}

/// The files of a template that are given as examples, and those of them whose vectors are compared.
const EXAMPLES: usize = 5;
const COMPARED: usize = 3;

/// The shapes that a project repeats, the most repeated first.
async fn templates(State(state): Server, Query(of): Query<Templates>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let whole = project.id.to_string();
    let least = of.min_occurrences.unwrap_or(3);
    let groups = store.find_isomorphic_groups(&whole, least).await?;
    let compared = groups.iter().flat_map(|g| g.members.iter().take(COMPARED));
    let compared: Vec<String> = compared.cloned().collect();
    let cards = store.get_context_cards_batch(&compared, &whole).await?;
    let dna = cards
        .into_iter()
        .map(|card| (card.path, card.cc_structural_dna));
    let dna: HashMap<String, Vec<f64>> = dna.filter(|(_, dna)| !dna.is_empty()).collect();
    let template = |group: IsomorphicGroup| {
        let compared = group.members.iter().take(COMPARED);
        let vectors: Vec<Vec<f64>> = compared.filter_map(|f| dna.get(f).cloned()).collect();
        StructuralTemplate {
            wl_hash: group.wl_hash,
            occurrences: group.size,
            description: in_words(&group.members),
            common_dna_prefix: shared_start(&vectors),
            exemplars: group.members.into_iter().take(EXAMPLES).collect(),
        }
    };
    let mut templates: Vec<StructuralTemplate> = groups.into_iter().map(template).collect();
    templates.sort_by_key(|template| std::cmp::Reverse(template.occurrences));
    Ok(Json(json!({
        "project_slug": of.project_slug,
        "min_occurrences": least,
        "template_count": templates.len(),
        "templates": templates,
    })))
}

// ============================================================================
// The card of a file
// ============================================================================

#[derive(Deserialize)]
struct OfPath {
    project_slug: String,
    path: String,
}

/// The card of the file that a request names, and its path when it has none yet.
async fn card_of(
    state: &OrchestratorState,
    of: &OfPath,
) -> Result<std::result::Result<ContextCard, String>> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let file = file_of(store, &project, &of.path).await?;
    let whole = project.id.to_string();
    let card = store.get_context_card(&file, &whole).await?;
    Ok(card.ok_or(file))
}

/// What the last analysis measured of a file, together.
async fn card(State(state): Server, Query(of): Query<OfPath>) -> Answer<Value> {
    Ok(Json(match card_of(&state, &of).await? {
        Ok(card) => json!(card),
        Err(file) => json!({
            "path": file,
            "error": "no_context_card",
            "message": "No context card found. Run analytics (sync project) to compute context cards.",
        }),
    }))
}

/// The place of a file in the code, in numbers that can be compared from a project to another.
async fn fingerprint(State(state): Server, Query(of): Query<OfPath>) -> Answer<Value> {
    Ok(Json(match card_of(&state, &of).await? {
        Ok(card) => {
            let whole = card.cc_fingerprint.len() == FINGERPRINT_DIMS;
            let named = FINGERPRINT_LABELS.iter().zip(&card.cc_fingerprint);
            let named = named.map(|(label, value)| json!({"label": label, "value": value}));
            let named: Option<Value> = whole.then(|| named.collect());
            json!({
                "path": card.path,
                "project_slug": of.project_slug,
                "fingerprint": card.cc_fingerprint,
                "fingerprint_dims": FINGERPRINT_DIMS,
                "fingerprint_labeled": named,
                "wl_hash": card.cc_wl_hash,
                "structural_dna": card.cc_structural_dna,
            })
        }
        Err(file) => json!({
            "path": file,
            "project_slug": of.project_slug,
            "fingerprint": null,
            "wl_hash": null,
            "message": "No fingerprint computed yet. Run analytics or refresh context cards.",
        }),
    }))
}

/// Asks for the analysis that makes them.
async fn refresh(State(state): Server, Json(of): Json<Of>) -> Answer<Value> {
    let project = project(state.orchestrator.neo4j(), &of.project_slug).await?;
    state.orchestrator.analytics_debouncer().trigger(project.id);
    Ok(Json(json!({
        "status": "triggered",
        "project_slug": of.project_slug,
        "message": "Analytics refresh triggered. Context cards will be recomputed shortly.",
    })))
}

// ============================================================================
// The links that are not there
// ============================================================================

async fn graph_of(state: &OrchestratorState, project: Uuid) -> Result<CodeGraph> {
    let extractor = GraphExtractor::new(state.orchestrator.neo4j_arc());
    Ok(extractor.extract_file_graph(project).await?)
}

/// What tells that two files of a project should be linked.
struct Clues {
    graph: CodeGraph,
    /// How much two files change together.
    together: HashMap<(String, String), f64>,
    dna: HashMap<String, Vec<f64>>,
}

/// The pairs of files that change together that are read, as for the graph of the fabric.
const PAIRS: i64 = 10_000;
const TIMES_TOGETHER: i64 = 2;

impl Clues {
    async fn of(state: &OrchestratorState, project: Uuid) -> Result<Self> {
        let store = state.orchestrator.neo4j();
        let whole = project.to_string();
        let (graph, together, dna) = tokio::join!(
            graph_of(state, project),
            store.get_co_change_graph(project, TIMES_TOGETHER, PAIRS),
            store.get_project_structural_dna(&whole),
        );
        Ok(Self {
            graph: graph?,
            together: co_change_weights(&together?),
            dna: dna?.into_iter().collect(),
        })
    }

    fn dna(&self) -> Option<&HashMap<String, Vec<f64>>> {
        Some(&self.dna).filter(|dna| !dna.is_empty())
    }
}

#[derive(Deserialize)]
struct Missing {
    project_slug: String,
    /// The links that are told: 20 when it is not said.
    top_n: Option<usize>,
    /// From 0, when it is not said, to 1.
    min_plausibility: Option<f64>,
}

/// The links that a project lacks the most plausibly.
async fn missing_links(State(state): Server, Json(of): Json<Missing>) -> Answer<Value> {
    let project = project(state.orchestrator.neo4j(), &of.project_slug).await?;
    let clues = Clues::of(&state, project.id).await?;
    let (most, least) = (of.top_n.unwrap_or(20), of.min_plausibility.unwrap_or(0.0));
    let links = run_cpu(move || {
        let (graph, together, dna) = (&clues.graph, &clues.together, clues.dna());
        algorithms::suggest_missing_links(graph, together, dna, most, least)
    });
    let links = links.await?;
    let sure = links
        .iter()
        .map(|link| confidence_from_signal_convergence(&link.signals).score);
    let sure = crate::utils::total(sure) / links.len().max(1) as f64;
    let confidence = ConfidenceScore::new(sure, ConfidenceBasis::SignalConvergence, links.len());
    state.confidence_tracker.record(confidence.clone());
    Ok(Json(json!({
        "total": links.len(),
        "predictions": links,
        "top_n": most,
        "min_plausibility": least,
        "confidence": confidence,
    })))
}

#[derive(Deserialize)]
struct Between {
    project_slug: String,
    source: String,
    target: String,
}

/// How plausible a link between two files is, and by what.
async fn plausibility(State(state): Server, Json(of): Json<Between>) -> Answer<LinkPrediction> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let source = file_of(store, &project, &of.source).await?;
    let target = file_of(store, &project, &of.target).await?;
    let clues = Clues::of(&state, project.id).await?;
    let place = |file: &str| {
        let place = clues.graph.get_index(file);
        place
            .ok_or_else(|| AppError::NotFound(format!("'{file}' is not in the graph of the files")))
    };
    let (from, to) = (place(&source)?, place(&target)?);
    let link = run_cpu(move || {
        let (graph, together, dna) = (&clues.graph, &clues.together, clues.dna());
        algorithms::link_plausibility(graph, from, to, together, dna)
    });
    Ok(Json(link.await?))
}

// ============================================================================
// What would come of a loss
// ============================================================================

/// The links that alone hold two parts of the code together.
async fn bridges(State(state): Server, Json(of): Json<Of>) -> Answer<Value> {
    let project = project(state.orchestrator.neo4j(), &of.project_slug).await?;
    let graph = graph_of(&state, project.id).await?;
    let bridges = run_cpu(move || algorithms::find_bridges(&graph)).await?;
    Ok(Json(json!({"total": bridges.len(), "bridges": bridges})))
}

#[derive(Deserialize)]
struct Loss {
    project_slug: String,
    target_id: String,
    /// How far the losses that follow go: 10 steps when it is not said.
    max_iterations: Option<usize>,
}

fn not_in_the_graph(file: &str) -> AppError {
    AppError::NotFound(format!("Target node '{file}' not found in graph"))
}

/// What a file that goes leaves alone.
async fn without_a_file(State(state): Server, Json(of): Json<Loss>) -> Answer<StressTestResult> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let file = file_of(store, &project, &of.target_id).await?;
    let graph = graph_of(&state, project.id).await?;
    let gone = file.clone();
    let left = run_cpu(move || algorithms::stress_test_node_removal(&graph, &gone)).await?;
    Ok(Json(left.ok_or_else(|| not_in_the_graph(&file))?))
}

/// What a file that goes takes with it: those that only what is gone led to, and so on.
async fn one_after_the_other(
    State(state): Server,
    Json(of): Json<Loss>,
) -> Answer<StressTestResult> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let file = file_of(store, &project, &of.target_id).await?;
    let graph = graph_of(&state, project.id).await?;
    let (gone, steps) = (file.clone(), of.max_iterations.unwrap_or(10));
    let left = run_cpu(move || algorithms::stress_test_cascade(&graph, &gone, steps)).await?;
    Ok(Json(left.ok_or_else(|| not_in_the_graph(&file))?))
}

#[derive(Deserialize)]
struct LostLink {
    project_slug: String,
    from_id: String,
    to_id: String,
}

/// Whether two parts of the code hold together by this link alone.
async fn without_a_link(
    State(state): Server,
    Json(of): Json<LostLink>,
) -> Answer<StressTestResult> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let from = file_of(store, &project, &of.from_id).await?;
    let to = file_of(store, &project, &of.to_id).await?;
    let graph = graph_of(&state, project.id).await?;
    let ends = (from.clone(), to.clone());
    let left = run_cpu(move || algorithms::stress_test_edge_removal(&graph, &ends.0, &ends.1));
    let absent = || AppError::NotFound(format!("Edge '{from}' -> '{to}' not found in graph"));
    Ok(Json(left.await?.ok_or_else(absent)?))
}
