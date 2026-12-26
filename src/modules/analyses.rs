//! What the analysis of a project finds in its code: its communities, its health, what counts the most in it, what
//! changes the most, what is not explained, what is risky, and the processes that go through it.
//!
//! - `GET   /api/code/communities`
//! - `POST  /api/code/communities/enrich`
//! - `GET   /api/code/health`
//! - `GET   /api/code/node-importance`
//! - `GET   /api/code/hotspots`
//! - `GET   /api/code/knowledge-gaps`
//! - `GET   /api/code/risk-assessment`
//! - `GET   /api/code/homeostasis`
//! - `GET   /api/code/structural-drift`
//! - `POST  /api/code/processes/detect`
//! - `GET   /api/code/processes`
//! - `GET   /api/code/processes/detail`
//! - `GET   /api/code/entry-points`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::future::Future;

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{file_named, Answer, Server};
use super::projects::project;
use super::{Domain, Entity};
use crate::analytics::distribution::{adaptive_threshold, analyze_distribution};
use crate::analytics::hypothesis::test_community_homogeneity;
use crate::api::handlers::{AppError, OrchestratorState};
use crate::graph::models::TopologySeverity;
use crate::neo4j::models::{
    HomeostasisReport, NodeGdsMetrics, ProjectPercentiles, StructuralDriftReport,
};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "analyses",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let communities = Router::new()
        .route("/api/code/communities", get(communities))
        .route("/api/code/communities/enrich", post(analyse))
        .with_state(state.clone());
    let reports = Router::new()
        .route("/api/code/health", get(health))
        .route("/api/code/node-importance", get(importance))
        .route("/api/code/hotspots", get(hotspots))
        .route("/api/code/knowledge-gaps", get(gaps))
        .route("/api/code/risk-assessment", get(risks))
        .route("/api/code/homeostasis", get(balance))
        .route("/api/code/structural-drift", get(drift))
        .with_state(state.clone());
    let processes = Router::new()
        .route("/api/code/processes/detect", post(detect))
        .route("/api/code/processes", get(processes))
        .route("/api/code/processes/detail", get(process))
        .route("/api/code/entry-points", get(entry_points))
        .with_state(state.clone());
    vec![
        Entity::new("community", "communities", communities),
        Entity::new("code_report", "code_reports", reports),
        Entity::new("process", "processes", processes),
    ]
}

#[derive(Deserialize)]
struct Of {
    project_slug: String,
}

/// The first files of a report: 20 when it is not said.
#[derive(Deserialize)]
struct First {
    project_slug: String,
    limit: Option<usize>,
}

// ============================================================================
// The communities
// ============================================================================

#[derive(Deserialize)]
struct Communities {
    project_slug: String,
    /// The files of the smallest one that is told: 2 when it is not said.
    min_size: Option<usize>,
}

async fn communities(State(state): Server, Query(of): Query<Communities>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let mut communities = store.get_project_communities(project.id).await?;
    if communities.is_empty() {
        return Ok(Json(json!({
            "message": "No structural analytics available. Run sync_project first.",
            "communities": [],
            "total_files": 0,
            "community_count": 0,
        })));
    }
    communities.retain(|community| community.file_count >= of.min_size.unwrap_or(2));
    communities.sort_by_key(|community| std::cmp::Reverse(community.file_count));
    let total: usize = communities.iter().map(|c| c.file_count).sum();
    let count = communities.len();
    let told = communities.into_iter().map(|community| {
        json!({
            "id": community.community_id,
            "label": community.community_label,
            "size": community.file_count,
            "key_files": community.key_files,
            "unique_fingerprints": community.unique_fingerprints,
        })
    });
    Ok(Json(json!({
        "communities": told.collect::<Value>(),
        "total_files": total,
        "community_count": count,
    })))
}

/// Finds the communities again, and names them.
async fn analyse(State(state): Server, Json(of): Json<Of>) -> Answer<Value> {
    let project = project(state.orchestrator.neo4j(), &of.project_slug).await?;
    let analysis = state.orchestrator.analytics();
    let communities = analysis.analyze_file_graph(project.id).await?.communities;
    let total = communities.len();
    Ok(Json(json!({"communities": communities, "total": total})))
}

// ============================================================================
// The health of a project
// ============================================================================

#[derive(Deserialize)]
struct Health {
    project_slug: String,
    /// How many functions call one that is called too much: 10 when it is not said.
    god_function_threshold: Option<usize>,
}

/// A section of the report: none when it cannot be read, which the others do not wait for nor go with. An empty list
/// would say that there is nothing to tell.
async fn section<T>(
    name: &str,
    project: Uuid,
    read: impl Future<Output = anyhow::Result<T>>,
) -> Option<T> {
    let read = read.await;
    if let Err(error) = &read {
        tracing::warn!(%project, section = name, %error, "a section of the health of the code cannot be read");
    }
    read.ok()
}

async fn health(State(state): Server, Query(of): Query<Health>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let id = project(store, &of.project_slug).await?.id;
    let whole = id.to_string();
    let threshold = of.god_function_threshold.unwrap_or(10);
    let (
        report,
        circles,
        hotspots,
        gaps,
        risk,
        neurons,
        impact,
        breaches,
        balance,
        ranks,
        risks,
        by_community,
    ) = tokio::join!(
        store.get_code_health_report(id, threshold),
        section(
            "circular_dependencies",
            id,
            store.get_circular_dependencies(id)
        ),
        section("hotspots", id, store.get_top_hotspots(id, 5)),
        section("knowledge_gaps", id, store.get_top_knowledge_gaps(id, 5)),
        section("risk_assessment", id, store.get_risk_summary(id)),
        section("neural_metrics", id, store.get_neural_metrics(id)),
        section("avg_impact_score", id, store.get_avg_multi_signal_score(id)),
        section(
            "topology_violations",
            id,
            store.check_topology_rules(&whole)
        ),
        section("homeostasis", id, store.compute_homeostasis(id, None)),
        section(
            "pagerank_distribution",
            id,
            store.get_all_pagerank_values(id)
        ),
        section(
            "risk_score_distribution",
            id,
            store.get_all_risk_score_values(id)
        ),
        section(
            "community_risk_anova",
            id,
            store.get_community_risk_vectors(id)
        ),
    );
    let report = report?;
    let breaches = breaches.map(|breaches| {
        let errors = breaches
            .iter()
            .filter(|b| b.severity == TopologySeverity::Error);
        let (errors, total) = (errors.count(), breaches.len());
        json!({"errors": errors, "warnings": total - errors, "total": total})
    });
    let balance = balance.map(|balance| {
        let ratios = balance.ratios.into_iter().map(|ratio| {
            json!({
                "name": ratio.name,
                "value": ratio.value,
                "severity": ratio.severity,
                "distance": ratio.distance_to_equilibrium,
            })
        });
        json!({
            "pain_score": balance.pain_score,
            "ratios": ratios.collect::<Value>(),
            "recommendations": balance.recommendations,
        })
    });
    let neurons = neurons.map(|neurons| {
        json!({
            "active_synapses": neurons.active_synapses,
            "avg_energy": neurons.avg_energy,
            "weak_synapses_ratio": neurons.weak_synapses_ratio,
            "dead_notes_count": neurons.dead_notes_count,
        })
    });
    let risks = risks.filter(|risks| !risks.is_empty());
    Ok(Json(json!({
        "god_function_count": report.god_function_count,
        "god_functions": report.god_functions,
        "god_function_threshold": threshold,
        "orphan_file_count": report.orphan_file_count,
        "orphan_files": report.orphan_files,
        "coupling_metrics": report.coupling_metrics,
        "circular_dependency_count": circles.as_ref().map(Vec::len),
        "circular_dependencies": circles,
        "hotspots": hotspots,
        "knowledge_gaps": gaps,
        "risk_assessment": risk,
        "neural_metrics": neurons,
        "avg_impact_score": impact,
        "topology_violations": breaches,
        "homeostasis": balance,
        "pagerank_distribution": ranks.and_then(|ranks| analyze_distribution(&ranks)),
        "risk_score_distribution": risks.as_ref().and_then(|risks| analyze_distribution(risks)),
        "risk_score_p95_threshold": risks.map(|risks| adaptive_threshold(&risks, 0.95, 0.75)),
        "community_risk_anova": by_community.and_then(|groups| test_community_homogeneity(&groups)),
    })))
}

// ============================================================================
// What counts the most
// ============================================================================

#[derive(Deserialize)]
struct Node {
    project_slug: String,
    /// The path of a file, or the name of a function.
    node_path: String,
    /// `file`, when it is not said, or `function`.
    node_type: Option<String>,
}

async fn importance(State(state): Server, Query(of): Query<Node>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let kind = of.node_type.unwrap_or_else(|| "file".into()).to_lowercase();
    let node = match kind.as_str() {
        "file" => {
            let here = Some((project.id, project.root_path.as_str()));
            file_named(store, &of.node_path, here).await?
        }
        "function" => of.node_path,
        _ => {
            let why = format!("Unknown node_type '{kind}': file or function");
            return Err(AppError::BadRequest(why));
        }
    };
    let metrics = store.get_node_gds_metrics(&node, &kind, project.id).await?;
    let metrics = metrics
        .ok_or_else(|| AppError::NotFound(format!("Node not found: '{node}' (type: {kind})")))?;
    if metrics.pagerank.is_none() {
        return Ok(Json(json!({
            "node": node,
            "node_type": kind,
            "message": "No structural analytics available for this node. Run sync_project first, then wait for \
                        analytics computation.",
            "metrics": {"in_degree": metrics.in_degree, "out_degree": metrics.out_degree},
        })));
    }
    let percentiles = store.get_project_percentiles(project.id, &kind).await?;
    let (level, says) = weight(&metrics, &percentiles);
    Ok(Json(json!({
        "summary": format!("{node} {says}"),
        "node": node,
        "node_type": kind,
        "risk_level": level,
        "metrics": {
            "pagerank": metrics.pagerank,
            "betweenness": metrics.betweenness.unwrap_or(0.0),
            "clustering_coefficient": metrics.clustering_coefficient,
            "community_id": metrics.community_id,
            "in_degree": metrics.in_degree,
            "out_degree": metrics.out_degree,
        },
        "fabric_metrics": {
            "fabric_pagerank": metrics.fabric_pagerank,
            "fabric_betweenness": metrics.fabric_betweenness,
            "fabric_community_id": metrics.fabric_community_id,
            "fabric_community_label": metrics.fabric_community_label,
        },
        "percentiles": {
            "pagerank_p80": percentiles.pagerank_p80,
            "pagerank_p95": percentiles.pagerank_p95,
            "betweenness_p80": percentiles.betweenness_p80,
            "betweenness_p95": percentiles.betweenness_p95,
        },
    })))
}

/// How much a node counts among those of its project, and what it says of a change to it.
fn weight(node: &NodeGdsMetrics, among: &ProjectPercentiles) -> (&'static str, &'static str) {
    let rank = node.pagerank.unwrap_or(0.0);
    let passage = node.betweenness.unwrap_or(0.0);
    let first = [rank > among.pagerank_p95, passage > among.betweenness_p95];
    match first {
        [true, true] => (
            "critical",
            "has very high PageRank and betweenness — modifying it has significant regression risk",
        ),
        [true, _] | [_, true] => ("high", "has high centrality — changes may have wide impact"),
        _ if rank > among.pagerank_p80 || passage > among.betweenness_p80 => (
            "medium",
            "has moderate importance — standard review recommended",
        ),
        _ => ("low", "has low centrality — changes are relatively safe"),
    }
}

/// The first of these, under `name`, and how many there are.
fn first_of<T: Serialize>(name: &str, mut found: Vec<T>, limit: Option<usize>) -> Value {
    let (total, limit) = (found.len(), limit.unwrap_or(20));
    found.truncate(limit);
    json!({name: found, "total_files": total, "limit": limit})
}

/// The files that change the most.
async fn hotspots(State(state): Server, Query(of): Query<First>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let churned = store.compute_churn_scores(project.id).await?;
    Ok(Json(first_of("hotspots", churned, of.limit)))
}

/// The files that the least is known of.
async fn gaps(State(state): Server, Query(of): Query<First>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let mut known = store.compute_knowledge_density(project.id).await?;
    known.sort_by(|a, b| a.knowledge_density.total_cmp(&b.knowledge_density));
    Ok(Json(first_of("knowledge_gaps", known, of.limit)))
}

/// The files that it is the riskiest to change, and how many there are at each level.
async fn risks(State(state): Server, Query(of): Query<First>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let risks = store.compute_risk_scores(project.id).await?;
    let at = |level: &str| risks.iter().filter(|risk| risk.risk_level == level).count();
    let sum = crate::utils::total(risks.iter().map(|risk| risk.risk_score));
    let summary = json!({
        "avg_risk_score": sum / risks.len().max(1) as f64,
        "critical_count": at("critical"),
        "high_count": at("high"),
        "medium_count": at("medium"),
        "low_count": at("low"),
    });
    let mut told = first_of("risk_files", risks, of.limit);
    told["summary"] = summary;
    Ok(Json(told))
}

/// How far what is known of a project is from its balance.
async fn balance(State(state): Server, Query(of): Query<Of>) -> Answer<HomeostasisReport> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    Ok(Json(store.compute_homeostasis(project.id, None).await?))
}

#[derive(Deserialize)]
struct Drift {
    project_slug: String,
    /// How far from its community a file is worth a word: 1.5 when it is not said.
    warning_threshold: Option<f64>,
    /// How far is too far: 3 when it is not said.
    critical_threshold: Option<f64>,
}

/// The files that no longer look like those of their community.
async fn drift(State(state): Server, Query(of): Query<Drift>) -> Answer<StructuralDriftReport> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let (warning, critical) = (of.warning_threshold, of.critical_threshold);
    let drift = store.compute_structural_drift(project.id, warning, critical);
    Ok(Json(drift.await?))
}

// ============================================================================
// The processes
// ============================================================================

/// Finds the processes of a project again, from the functions that nothing calls.
async fn detect(State(state): Server, Json(of): Json<Of>) -> Answer<Value> {
    let project = project(state.orchestrator.neo4j(), &of.project_slug).await?;
    let analysis = state.orchestrator.analytics();
    let processes = analysis.detect_processes(project.id).await?;
    let total = processes.len();
    let told = processes.into_iter().map(|process| {
        json!({
            "id": process.id,
            "label": process.label,
            "process_type": process.process_type.to_string(),
            "step_count": process.steps.len(),
            "entry_point": process.entry_point_id,
            "terminal": process.terminal_id,
            "steps": process.steps,
            "communities": process.communities,
        })
    });
    let processes: Value = told.collect();
    Ok(Json(json!({"processes": processes, "total": total})))
}

async fn processes(State(state): Server, Query(of): Query<Of>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let processes = store.list_processes(project.id).await?;
    let total = processes.len();
    Ok(Json(json!({"processes": processes, "total": total})))
}

#[derive(Deserialize)]
struct OfProcess {
    process_id: String,
}

/// A process, with its steps in their order.
async fn process(State(state): Server, Query(of): Query<OfProcess>) -> Answer<Value> {
    let id = of.process_id;
    let found = state.orchestrator.neo4j().get_process_detail(&id).await?;
    let found = found.ok_or_else(|| AppError::NotFound(format!("Process '{id}' not found")))?;
    Ok(Json(found))
}

/// The functions that nothing calls, and that call others.
async fn entry_points(State(state): Server, Query(of): Query<First>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?;
    let limit = of.limit.unwrap_or(50);
    let entry_points = store.get_entry_points(project.id, limit).await?;
    let total = entry_points.len();
    Ok(Json(json!({"entry_points": entry_points, "total": total})))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A node is placed by the two ranks: both in the first twentieth, one of them, one in the first fifth, none.
    #[test]
    fn a_node_counts_by_its_place_among_the_others() {
        let node = |pagerank, betweenness| NodeGdsMetrics {
            node_path: "a".into(),
            node_type: "file".into(),
            pagerank: Some(pagerank),
            betweenness,
            clustering_coefficient: None,
            community_id: None,
            community_label: None,
            in_degree: 0,
            out_degree: 0,
            fabric_pagerank: None,
            fabric_betweenness: None,
            fabric_community_id: None,
            fabric_community_label: None,
        };
        let among = ProjectPercentiles {
            pagerank_p50: 0.1,
            pagerank_p80: 0.2,
            pagerank_p95: 0.3,
            betweenness_p50: 0.1,
            betweenness_p80: 0.2,
            betweenness_p95: 0.3,
            betweenness_mean: 0.1,
            betweenness_stddev: 0.1,
        };
        let level = |pagerank, betweenness| weight(&node(pagerank, betweenness), &among).0;
        assert_eq!(level(0.4, Some(0.4)), "critical");
        assert_eq!(level(0.4, Some(0.0)), "high");
        assert_eq!(level(0.0, Some(0.4)), "high");
        assert_eq!(level(0.25, Some(0.0)), "medium");
        assert_eq!(level(0.0, Some(0.25)), "medium");
        assert_eq!(level(0.2, None), "low", "as many as the others is not more");
    }
}
