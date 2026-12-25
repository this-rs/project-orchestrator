//! What the analysis of the code says: the health of a project, its processes, its topology and its structure. What the
//! code itself says is in `src/modules/code.rs`, and what a change to it may touch in `src/modules/impact.rs`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use axum::{
    extract::{Path, Query, State},
    Json,
};
use serde::Deserialize;

use super::handlers::{AppError, OrchestratorState};
use crate::analytics::distribution::{adaptive_threshold, analyze_distribution};
use crate::analytics::hypothesis::test_community_homogeneity;
use crate::events::EventEmitter;

// ============================================================================
// Structural Analytics
// ============================================================================

#[derive(Deserialize)]
pub struct CommunitiesQuery {
    pub project_slug: String,
    pub min_size: Option<usize>,
}

/// GET /api/code/communities
pub async fn get_code_communities(
    State(state): State<OrchestratorState>,
    Query(params): Query<CommunitiesQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let min_size = params.min_size.unwrap_or(2);
    let communities = state
        .orchestrator
        .neo4j()
        .get_project_communities(project.id)
        .await?;

    if communities.is_empty() {
        return Ok(Json(serde_json::json!({
            "message": "No structural analytics available. Run sync_project first.",
            "communities": [],
            "total_files": 0
        })));
    }

    let mut filtered: Vec<_> = communities
        .into_iter()
        .filter(|c| c.file_count >= min_size)
        .collect();
    filtered.sort_by(|a, b| b.file_count.cmp(&a.file_count));

    let total_files: usize = filtered.iter().map(|c| c.file_count).sum();

    let communities_json: Vec<serde_json::Value> = filtered
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.community_id,
                "label": c.community_label,
                "size": c.file_count,
                "key_files": c.key_files,
                "unique_fingerprints": c.unique_fingerprints,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "communities": communities_json,
        "total_files": total_files,
        "community_count": communities_json.len(),
    })))
}

#[derive(Deserialize)]
pub struct CodeHealthQuery {
    pub project_slug: String,
    pub god_function_threshold: Option<usize>,
}

/// GET /api/code/health
/// One best-effort section of the code-health report: its value when it can be computed,
/// `null` when it cannot.
///
/// `null` is not `[]`: an empty list would claim "we looked and found none", while `null`
/// says "not computed". One expensive section used to lose the WHOLE report — a 500 after
/// 100 s, god functions, orphans, hotspots and knowledge gaps included (#1365).
async fn health_section<T, F>(
    label: &'static str,
    project: uuid::Uuid,
    work: F,
) -> serde_json::Value
where
    T: serde::Serialize,
    F: std::future::Future<Output = anyhow::Result<T>>,
{
    match work.await {
        Ok(value) => serde_json::to_value(value).unwrap_or(serde_json::Value::Null),
        Err(error) => {
            tracing::warn!(
                project = %project,
                section = label,
                error = %error,
                "code health: a section is unavailable, the rest of the report is served"
            );
            serde_json::Value::Null
        }
    }
}

pub async fn get_code_health(
    State(state): State<OrchestratorState>,
    Query(params): Query<CodeHealthQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let threshold = params.god_function_threshold.unwrap_or(10);
    let report = state
        .orchestrator
        .neo4j()
        .get_code_health_report(project.id, threshold)
        .await?;

    let circular_deps = health_section(
        "circular_dependencies",
        project.id,
        state
            .orchestrator
            .neo4j()
            .get_circular_dependencies(project.id),
    )
    .await;

    let god_functions_json: Vec<serde_json::Value> = report
        .god_functions
        .iter()
        .map(|g| {
            serde_json::json!({
                "name": g.name,
                "file": g.file,
                "in_degree": g.in_degree,
                "out_degree": g.out_degree,
            })
        })
        .collect();

    let coupling_json = report.coupling_metrics.as_ref().map(|c| {
        serde_json::json!({
            "avg_clustering_coefficient": c.avg_clustering_coefficient,
            "max_clustering_coefficient": c.max_clustering_coefficient,
            "most_coupled_file": c.most_coupled_file,
        })
    });

    // Best-effort: fetch hotspots, knowledge gaps, and risk summary.
    // Returns empty arrays / null if properties have not been computed yet.
    let hotspots = state
        .orchestrator
        .neo4j()
        .get_top_hotspots(project.id, 5)
        .await?;

    let knowledge_gaps = state
        .orchestrator
        .neo4j()
        .get_top_knowledge_gaps(project.id, 5)
        .await?;

    let risk_assessment = state
        .orchestrator
        .neo4j()
        .get_risk_summary(project.id)
        .await
        .unwrap_or(serde_json::json!(null));

    // Neural metrics (SYNAPSE layer health)
    let neural_metrics = match state
        .orchestrator
        .neo4j()
        .get_neural_metrics(project.id)
        .await
    {
        Ok(nm) => serde_json::json!({
            "active_synapses": nm.active_synapses,
            "avg_energy": nm.avg_energy,
            "weak_synapses_ratio": nm.weak_synapses_ratio,
            "dead_notes_count": nm.dead_notes_count,
        }),
        Err(_) => serde_json::json!(null),
    };

    // Multi-signal impact score (average combined score of top-10 files by PageRank)
    let avg_impact_score = state
        .orchestrator
        .neo4j()
        .get_avg_multi_signal_score(project.id)
        .await
        .unwrap_or(0.0);

    // Topology violations (best-effort — returns null if no rules defined)
    let topology_violations = match state
        .orchestrator
        .neo4j()
        .check_topology_rules(&project.id.to_string())
        .await
    {
        Ok(violations) => {
            let errors = violations
                .iter()
                .filter(|v| v.severity == crate::graph::models::TopologySeverity::Error)
                .count();
            let warnings = violations.len() - errors;
            serde_json::json!({
                "errors": errors,
                "warnings": warnings,
                "total": violations.len(),
            })
        }
        Err(_) => serde_json::json!(null),
    };

    // Homeostasis pain score (best-effort)
    let homeostasis = state
        .orchestrator
        .neo4j()
        .compute_homeostasis(project.id, None)
        .await
        .ok();

    let homeostasis_json = homeostasis.as_ref().map(|h| {
        serde_json::json!({
            "pain_score": h.pain_score,
            "ratios": h.ratios.iter().map(|r| serde_json::json!({
                "name": r.name,
                "value": r.value,
                "severity": r.severity,
                "distance": r.distance_to_equilibrium,
            })).collect::<Vec<_>>(),
            "recommendations": h.recommendations,
        })
    });

    // ── rs-stats Statistical Analytics (best-effort — graceful degradation) ──
    //
    // Fetch raw metric vectors from Neo4j and run statistical analysis.
    // All calls are best-effort: failures return None and don't block the response.

    // PageRank distribution analysis
    let pagerank_distribution = {
        let pr_vals = state
            .orchestrator
            .neo4j()
            .get_all_pagerank_values(project.id)
            .await?;
        analyze_distribution(&pr_vals)
    };

    // Risk score distribution + adaptive p95 threshold
    let (risk_score_distribution, risk_score_p95_threshold) = {
        let risk_vals = state
            .orchestrator
            .neo4j()
            .get_all_risk_score_values(project.id)
            .await?;

        let dist = analyze_distribution(&risk_vals);
        let p95 = if !risk_vals.is_empty() {
            Some(adaptive_threshold(&risk_vals, 0.95, 0.75))
        } else {
            None
        };
        (dist, p95)
    };

    // Community risk ANOVA — detect structurally fragile communities
    let community_risk_anova = {
        let groups = state
            .orchestrator
            .neo4j()
            .get_community_risk_vectors(project.id)
            .await?;
        test_community_homogeneity(&groups)
    };

    Ok(Json(serde_json::json!({
        "god_functions": god_functions_json,
        "god_function_count": god_functions_json.len(),
        "god_function_threshold": threshold,
        "orphan_files": report.orphan_files,
        "orphan_file_count": report.orphan_files.len(),
        "coupling_metrics": coupling_json,
        "circular_dependencies": circular_deps,
        "circular_dependency_count": circular_deps.as_array().map(|cycles| cycles.len()),
        "hotspots": hotspots,
        "knowledge_gaps": knowledge_gaps,
        "risk_assessment": risk_assessment,
        "neural_metrics": neural_metrics,
        "avg_impact_score": avg_impact_score,
        "topology_violations": topology_violations,
        "homeostasis": homeostasis_json,
        // Statistical analytics (rs-stats engine)
        "pagerank_distribution": pagerank_distribution,
        "risk_score_distribution": risk_score_distribution,
        "risk_score_p95_threshold": risk_score_p95_threshold,
        "community_risk_anova": community_risk_anova,
    })))
}

// ============================================================================
// Node Importance (GDS Analytics)
// ============================================================================

#[derive(Deserialize)]
pub struct NodeImportanceQuery {
    pub project_slug: String,
    pub node_path: String,
    pub node_type: Option<String>,
}

/// GET /api/code/node-importance — Get GDS metrics for a specific node
pub async fn get_node_importance(
    State(state): State<OrchestratorState>,
    Query(params): Query<NodeImportanceQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let node_type = params.node_type.as_deref().unwrap_or("file");

    let metrics = state
        .orchestrator
        .neo4j()
        .get_node_gds_metrics(&params.node_path, node_type, project.id)
        .await
        .map_err(AppError::Internal)?;

    let metrics = match metrics {
        Some(m) => m,
        None => {
            return Err(AppError::NotFound(format!(
                "Node not found: '{}' (type: {})",
                params.node_path, node_type
            )));
        }
    };

    if metrics.pagerank.is_none() {
        return Ok(Json(serde_json::json!({
            "node": params.node_path,
            "node_type": node_type,
            "message": "No structural analytics available for this node. Run sync_project first, then wait for analytics computation.",
            "metrics": {
                "in_degree": metrics.in_degree,
                "out_degree": metrics.out_degree,
            }
        })));
    }

    let percentiles = state
        .orchestrator
        .neo4j()
        .get_project_percentiles(project.id)
        .await
        .map_err(AppError::Internal)?;

    // Calculate risk level based on PageRank + betweenness
    let pagerank = metrics.pagerank.unwrap_or(0.0);
    let betweenness = metrics.betweenness.unwrap_or(0.0);

    let risk_level =
        if pagerank > percentiles.pagerank_p95 && betweenness > percentiles.betweenness_p95 {
            "critical"
        } else if pagerank > percentiles.pagerank_p95 || betweenness > percentiles.betweenness_p95 {
            "high"
        } else if pagerank > percentiles.pagerank_p80 || betweenness > percentiles.betweenness_p80 {
            "medium"
        } else {
            "low"
        };

    let summary = match risk_level {
        "critical" => format!("{} has very high PageRank and betweenness — modifying it has significant regression risk", params.node_path),
        "high" => format!("{} has high centrality — changes may have wide impact", params.node_path),
        "medium" => format!("{} has moderate importance — standard review recommended", params.node_path),
        _ => format!("{} has low centrality — changes are relatively safe", params.node_path),
    };

    Ok(Json(serde_json::json!({
        "node": params.node_path,
        "node_type": node_type,
        "risk_level": risk_level,
        "summary": summary,
        "metrics": {
            "pagerank": pagerank,
            "betweenness": betweenness,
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
        }
    })))
}

// ============================================================================
// T5.5 — Change Hotspots (Churn Score)
// ============================================================================

#[derive(Deserialize)]
pub struct HotspotsQuery {
    pub project_slug: String,
    pub limit: Option<usize>,
}

/// GET /api/code/hotspots — Get files sorted by churn score (most frequently changed first)
pub async fn get_change_hotspots(
    State(state): State<OrchestratorState>,
    Query(params): Query<HotspotsQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let limit = params.limit.unwrap_or(20);
    let scores = state
        .orchestrator
        .neo4j()
        .compute_churn_scores(project.id)
        .await?;

    let limited: Vec<&crate::neo4j::models::FileChurnScore> = scores.iter().take(limit).collect();

    Ok(Json(serde_json::json!({
        "hotspots": limited,
        "total_files": scores.len(),
        "limit": limit,
    })))
}

// ============================================================================
// T5.6 — Knowledge Gaps (Knowledge Density)
// ============================================================================

#[derive(Deserialize)]
pub struct KnowledgeGapsQuery {
    pub project_slug: String,
    pub limit: Option<usize>,
}

/// GET /api/code/knowledge-gaps — Get files sorted by knowledge density ASC (least documented first)
pub async fn get_knowledge_gaps(
    State(state): State<OrchestratorState>,
    Query(params): Query<KnowledgeGapsQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let limit = params.limit.unwrap_or(20);
    let mut scores = state
        .orchestrator
        .neo4j()
        .compute_knowledge_density(project.id)
        .await?;

    // Sort by knowledge_density ASC (least documented first)
    scores.sort_by(|a, b| {
        a.knowledge_density
            .partial_cmp(&b.knowledge_density)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let limited: Vec<&crate::neo4j::models::FileKnowledgeDensity> =
        scores.iter().take(limit).collect();

    Ok(Json(serde_json::json!({
        "knowledge_gaps": limited,
        "total_files": scores.len(),
        "limit": limit,
    })))
}

// ============================================================================
// T5.7 — Risk Assessment (Composite Risk Score)
// ============================================================================

#[derive(Deserialize)]
pub struct RiskAssessmentQuery {
    pub project_slug: String,
    pub limit: Option<usize>,
}

/// GET /api/code/risk-assessment — Get files sorted by composite risk score DESC
pub async fn get_risk_assessment(
    State(state): State<OrchestratorState>,
    Query(params): Query<RiskAssessmentQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let limit = params.limit.unwrap_or(20);
    let scores = state
        .orchestrator
        .neo4j()
        .compute_risk_scores(project.id)
        .await?;

    let limited: Vec<&crate::neo4j::models::FileRiskScore> = scores.iter().take(limit).collect();

    // Compute summary stats
    let total = scores.len();
    let critical = scores.iter().filter(|s| s.risk_level == "critical").count();
    let high = scores.iter().filter(|s| s.risk_level == "high").count();
    let medium = scores.iter().filter(|s| s.risk_level == "medium").count();
    let low = scores.iter().filter(|s| s.risk_level == "low").count();
    let avg_risk = if total > 0 {
        scores.iter().map(|s| s.risk_score).sum::<f64>() / total as f64
    } else {
        0.0
    };

    Ok(Json(serde_json::json!({
        "risk_files": limited,
        "total_files": total,
        "limit": limit,
        "summary": {
            "avg_risk_score": avg_risk,
            "critical_count": critical,
            "high_count": high,
            "medium_count": medium,
            "low_count": low,
        }
    })))
}

// ============================================================================
// Homeostasis — Bio-inspired auto-regulation
// ============================================================================

#[derive(Deserialize)]
pub struct HomeostasisQuery {
    pub project_slug: String,
}

/// GET /api/code/homeostasis — Get homeostatic equilibrium report for the knowledge graph
pub async fn get_homeostasis(
    State(state): State<OrchestratorState>,
    Query(params): Query<HomeostasisQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let report = state
        .orchestrator
        .neo4j()
        .compute_homeostasis(project.id, None)
        .await?;

    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

// ============================================================================
// Identity Manifold — Structural Drift
// ============================================================================

/// Query params for GET /api/code/structural-drift
#[derive(Debug, Deserialize)]
pub struct StructuralDriftQuery {
    pub project_slug: String,
    /// Warning threshold (default: 1.5)
    pub warning_threshold: Option<f64>,
    /// Critical threshold (default: 3.0)
    pub critical_threshold: Option<f64>,
}

/// GET /api/code/structural-drift
///
/// Compute structural drift for all files in a project.
/// Returns community centroids and per-file drift from their community identity.
/// Biomimicry: maps to Elun's HypersphereIdentity distance_squared_f64.
pub async fn get_structural_drift(
    State(state): State<OrchestratorState>,
    Query(params): Query<StructuralDriftQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let report = state
        .orchestrator
        .neo4j()
        .compute_structural_drift(
            project.id,
            params.warning_threshold,
            params.critical_threshold,
        )
        .await?;

    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

// ============================================================================
// Process Detection
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct ProjectSlugBody {
    pub project_slug: String,
}

/// POST /api/code/processes/detect
///
/// Detect business processes by scoring entry points, BFS traversal through
/// the CALLS graph, deduplication, and classification.
pub async fn detect_processes(
    State(state): State<OrchestratorState>,
    Json(body): Json<ProjectSlugBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let processes = state
        .orchestrator
        .analytics()
        .detect_processes(project.id)
        .await?;

    let processes_json: Vec<serde_json::Value> = processes
        .iter()
        .map(|p| {
            serde_json::json!({
                "id": p.id,
                "label": p.label,
                "process_type": p.process_type.to_string(),
                "step_count": p.steps.len(),
                "entry_point": p.entry_point_id,
                "terminal": p.terminal_id,
                "steps": p.steps,
                "communities": p.communities.iter().collect::<Vec<_>>(),
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "processes": processes_json,
        "total": processes.len(),
    })))
}

// ============================================================================
// Process navigation handlers
// ============================================================================

#[derive(Deserialize)]
pub struct ListProcessesQuery {
    pub project_slug: String,
}

/// GET /api/code/processes
///
/// List all detected processes for a project.
pub async fn list_processes(
    State(state): State<OrchestratorState>,
    Query(params): Query<ListProcessesQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let processes = state
        .orchestrator
        .neo4j()
        .list_processes(project.id)
        .await?;

    Ok(Json(serde_json::json!({
        "processes": processes,
        "total": processes.len(),
    })))
}

#[derive(Deserialize)]
pub struct GetProcessQuery {
    pub process_id: String,
}

/// GET /api/code/processes/detail
///
/// Get details of a specific process including ordered steps.
pub async fn get_process_detail(
    State(state): State<OrchestratorState>,
    Query(params): Query<GetProcessQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let process = state
        .orchestrator
        .neo4j()
        .get_process_detail(&params.process_id)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Process '{}' not found", params.process_id)))?;

    Ok(Json(process))
}

#[derive(Deserialize)]
pub struct EntryPointsQuery {
    pub project_slug: String,
    pub limit: Option<usize>,
}

/// GET /api/code/entry-points
///
/// Get scored entry points for a project.
pub async fn get_entry_points(
    State(state): State<OrchestratorState>,
    Query(params): Query<EntryPointsQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", params.project_slug))
        })?;

    let limit = params.limit.unwrap_or(50);
    let entry_points = state
        .orchestrator
        .neo4j()
        .get_entry_points(project.id, limit)
        .await?;

    Ok(Json(serde_json::json!({
        "entry_points": entry_points,
        "total": entry_points.len(),
    })))
}

// ============================================================================
// Community enrichment handler
// ============================================================================

/// POST /api/code/communities/enrich
///
/// Trigger LLM enrichment of community labels.
pub async fn enrich_communities(
    State(state): State<OrchestratorState>,
    Json(body): Json<ProjectSlugBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    // Run file graph analysis which includes enrichment
    let analytics = state
        .orchestrator
        .analytics()
        .analyze_file_graph(project.id)
        .await?;

    let communities_json: Vec<serde_json::Value> = analytics
        .communities
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.id,
                "label": c.label,
                "size": c.size,
                "cohesion": c.cohesion,
                "enriched_by": c.enriched_by,
                "members": c.members,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "communities": communities_json,
        "total": communities_json.len(),
    })))
}

// ============================================================================
// Topological Firewall (Plan 3 — GraIL)
// ============================================================================

#[derive(Deserialize)]
pub struct TopologyCheckQuery {
    /// Project slug (required for scoping)
    pub project_slug: String,
}

/// GET /api/code/topology/check — Check all topology rules for violations.
///
/// Returns a `TopologyCheckResult` with all violations found, sorted by
/// violation_score descending (most dangerous first).
pub async fn check_topology(
    State(state): State<OrchestratorState>,
    Query(params): Query<TopologyCheckQuery>,
) -> Result<Json<crate::graph::models::TopologyCheckResult>, AppError> {
    let start = std::time::Instant::now();
    let neo4j = state.orchestrator.neo4j();

    // Resolve project
    let project = neo4j
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", params.project_slug)))?;
    let project_id_str = project.id.to_string();

    // Count rules
    let rules = neo4j.list_topology_rules(&project_id_str).await?;
    let rules_checked = rules.len();

    // Check all rules
    let violations = neo4j.check_topology_rules(&project_id_str).await?;

    let error_count = violations
        .iter()
        .filter(|v| v.severity == crate::graph::models::TopologySeverity::Error)
        .count();
    let warning_count = violations
        .iter()
        .filter(|v| v.severity == crate::graph::models::TopologySeverity::Warning)
        .count();

    let timing_ms = start.elapsed().as_millis() as u64;

    Ok(Json(crate::graph::models::TopologyCheckResult {
        project_id: project_id_str,
        rules_checked,
        violations,
        error_count,
        warning_count,
        timing_ms,
    }))
}

#[derive(Deserialize)]
pub struct TopologyRulesQuery {
    /// Project slug (required for scoping)
    pub project_slug: String,
}

/// GET /api/code/topology/rules — List all topology rules for a project.
pub async fn list_topology_rules(
    State(state): State<OrchestratorState>,
    Query(params): Query<TopologyRulesQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let neo4j = state.orchestrator.neo4j();

    let project = neo4j
        .get_project_by_slug(&params.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", params.project_slug)))?;

    let rules = neo4j.list_topology_rules(&project.id.to_string()).await?;

    Ok(Json(serde_json::json!({
        "rules": rules,
        "total": rules.len(),
    })))
}

#[derive(Deserialize)]
pub struct CreateTopologyRuleBody {
    /// Project slug
    pub project_slug: String,
    /// Rule type: must_not_import, must_not_call, max_distance, max_fan_out, no_circular
    pub rule_type: String,
    /// Glob pattern for source files (e.g. "src/neo4j/**")
    pub source_pattern: String,
    /// Glob pattern for target files (e.g. "src/api/**") — optional for MaxFanOut, NoCircular
    pub target_pattern: Option<String>,
    /// Numeric threshold (for MaxDistance, MaxFanOut)
    pub threshold: Option<u32>,
    /// Severity: "error" or "warning" (default: "error")
    pub severity: Option<String>,
    /// Human-readable description
    pub description: String,
}

/// POST /api/code/topology/rules — Create a new topology rule.
pub async fn create_topology_rule(
    State(state): State<OrchestratorState>,
    Json(body): Json<CreateTopologyRuleBody>,
) -> Result<Json<crate::graph::models::TopologyRule>, AppError> {
    let neo4j = state.orchestrator.neo4j();

    let project = neo4j
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", body.project_slug)))?;

    let rule_type = crate::graph::models::TopologyRuleType::from_str_loose(&body.rule_type)
        .ok_or_else(|| {
            AppError::BadRequest(format!(
                "Invalid rule_type: {}. Valid: must_not_import, must_not_call, max_distance, max_fan_out, no_circular",
                body.rule_type
            ))
        })?;

    let severity = body
        .severity
        .as_deref()
        .map(crate::graph::models::TopologySeverity::from_str_loose)
        .unwrap_or(Some(crate::graph::models::TopologySeverity::Error))
        .ok_or_else(|| {
            AppError::BadRequest("Invalid severity. Valid: error, warning".to_string())
        })?;

    let rule = crate::graph::models::TopologyRule {
        id: uuid::Uuid::new_v4().to_string(),
        project_id: project.id.to_string(),
        rule_type,
        source_pattern: body.source_pattern,
        target_pattern: body.target_pattern,
        threshold: body.threshold,
        severity,
        description: body.description,
    };

    neo4j.create_topology_rule(&rule).await?;

    state.event_bus.emit_created(
        crate::events::EntityType::TopologyRule,
        &rule.id,
        serde_json::json!({
            "project_id": rule.project_id,
            "rule_type": format!("{:?}", rule.rule_type),
            "source_pattern": rule.source_pattern,
            "target_pattern": rule.target_pattern,
        }),
        Some(rule.project_id.clone()),
    );

    Ok(Json(rule))
}

/// DELETE /api/code/topology/rules/:rule_id — Delete a topology rule.
pub async fn delete_topology_rule(
    State(state): State<OrchestratorState>,
    Path(rule_id): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let neo4j = state.orchestrator.neo4j();
    neo4j.delete_topology_rule(&rule_id).await?;

    state
        .event_bus
        .emit_deleted(crate::events::EntityType::TopologyRule, &rule_id, None);

    Ok(Json(serde_json::json!({"deleted": true})))
}

// ============================================================================
// Topology: Single-file check (real-time pre-write validation)
// ============================================================================

/// Request body for checking a single file's imports against topology rules.
#[derive(Deserialize)]
pub struct CheckFileTopologyBody {
    pub project_slug: String,
    pub file_path: String,
    pub new_imports: Vec<String>,
}

/// POST /api/code/topology/check-file
///
/// Real-time pre-write validation: checks if the given `new_imports` for
/// `file_path` would violate any MustNotImport/MustNotCall topology rules.
/// Designed for <50ms response time (in-memory regex matching after 1 Neo4j query).
pub async fn check_file_topology(
    State(state): State<OrchestratorState>,
    Json(body): Json<CheckFileTopologyBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let violations = state
        .orchestrator
        .neo4j()
        .check_file_topology(&project.id.to_string(), &body.file_path, &body.new_imports)
        .await?;

    Ok(Json(serde_json::json!({
        "file_path": body.file_path,
        "violations": violations,
        "violation_count": violations.len(),
        "has_violations": !violations.is_empty(),
    })))
}

// ============================================================================
// Structural DNA: Profile & Twins
// ============================================================================

/// Request body for structural DNA endpoints.
#[derive(Deserialize)]
pub struct StructuralDnaBody {
    pub project_slug: String,
    pub file_path: String,
    /// Max results for find_structural_twins (default 10)
    pub top_n: Option<usize>,
}

/// POST /api/code/structural-profile
///
/// Returns the structural DNA vector for a single file within a project.
/// The DNA is a K-dimensional distance vector from the file node to K anchor
/// nodes (highest PageRank), normalized to [0,1]. Requires prior analytics run.
pub async fn get_structural_profile(
    State(state): State<OrchestratorState>,
    Json(body): Json<StructuralDnaBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    // Resolve relative path to absolute
    let resolved_path = if !body.file_path.starts_with('/') {
        let expanded = crate::expand_tilde(&project.root_path);
        format!("{}/{}", expanded.trim_end_matches('/'), &body.file_path)
    } else {
        body.file_path.clone()
    };

    // Targeted: the DNA vector of ONE file. Reading the whole project (one vector per
    // file) to look at a single one is hundreds of MB on a large project.
    let target_dna = state
        .orchestrator
        .neo4j()
        .get_file_structural_dna(&project.id.to_string(), &resolved_path)
        .await?;

    match target_dna {
        Some(dna) => Ok(Json(serde_json::json!({
            "file_path": body.file_path,
            "dna": dna,
            "dimensions": dna.len(),
            "has_dna": true,
        }))),
        None => Ok(Json(serde_json::json!({
            "file_path": body.file_path,
            "dna": null,
            "dimensions": 0,
            "has_dna": false,
            "hint": "Run project sync + analytics first to compute structural DNA",
        }))),
    }
}

/// POST /api/code/structural-twins
///
/// Finds files structurally similar to a target file within the same project.
/// Uses multi-signal fusion (fingerprint cosine + WL hash match + file name
/// similarity + size similarity) with backward-compatible DNA fallback.
/// Returns ranked results sorted by descending similarity.
pub async fn find_structural_twins(
    State(state): State<OrchestratorState>,
    Json(body): Json<StructuralDnaBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::{compute_multi_signal_similarity, FileSignals};

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    // Resolve relative path to absolute
    let resolved_path = if !body.file_path.starts_with('/') {
        let expanded = crate::expand_tilde(&project.root_path);
        format!("{}/{}", expanded.trim_end_matches('/'), &body.file_path)
    } else {
        body.file_path.clone()
    };

    // Try fingerprint-based multi-signal comparison first
    let file_signals = state
        .orchestrator
        .neo4j()
        .get_project_file_signals(&project.id.to_string())
        .await?;

    if !file_signals.is_empty() {
        // Find source file signals
        let source_record = match file_signals.iter().find(|r| r.path == resolved_path) {
            Some(r) => r,
            None => {
                return Ok(Json(serde_json::json!({
                    "file_path": body.file_path,
                    "twins": [],
                    "total": 0,
                    "hint": format!("File '{}' has no structural fingerprint", body.file_path),
                })));
            }
        };

        let source_file = FileSignals {
            path: source_record.path.clone(),
            fingerprint: source_record.fingerprint.clone(),
            wl_hash: if source_record.wl_hash != 0 {
                Some(source_record.wl_hash)
            } else {
                None
            },
            function_count: source_record.function_count,
        };

        let top_n = body.top_n.unwrap_or(10);

        // Compute multi-signal similarities (skip self)
        let mut twins: Vec<serde_json::Value> = file_signals
            .iter()
            .filter(|r| r.path != resolved_path)
            .map(|record| {
                let target_file = FileSignals {
                    path: record.path.clone(),
                    fingerprint: record.fingerprint.clone(),
                    wl_hash: if record.wl_hash != 0 {
                        Some(record.wl_hash)
                    } else {
                        None
                    },
                    function_count: record.function_count,
                };
                let sim = compute_multi_signal_similarity(&source_file, &target_file);
                serde_json::json!({
                    "file_path": record.path,
                    "similarity": sim.similarity,
                    "signals": {
                        "fingerprint_similarity": sim.signals.fingerprint_similarity,
                        "wl_hash_match": sim.signals.wl_hash_match,
                        "name_similarity": sim.signals.name_similarity,
                        "size_similarity": sim.signals.size_similarity,
                    },
                    "shared_role": sim.shared_role,
                })
            })
            .collect();

        // Sort by descending similarity
        twins.sort_by(|a, b| {
            let sa = a["similarity"].as_f64().unwrap_or(0.0);
            let sb = b["similarity"].as_f64().unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        let total = twins.len();
        twins.truncate(top_n);

        return Ok(Json(serde_json::json!({
            "file_path": body.file_path,
            "twins": twins,
            "total": total,
            "returned": twins.len(),
            "method": "fingerprint_v2",
        })));
    }

    // Fallback: DNA-based cosine similarity (backward compatibility)
    use crate::graph::algorithms::cosine_similarity;

    let all_dna = state
        .orchestrator
        .neo4j()
        .get_project_structural_dna(&project.id.to_string())
        .await?;

    if all_dna.is_empty() {
        return Ok(Json(serde_json::json!({
            "file_path": body.file_path,
            "twins": [],
            "total": 0,
            "hint": "No structural data found. Run project sync + analytics first.",
        })));
    }

    let dna_map: std::collections::HashMap<String, Vec<f64>> = all_dna.into_iter().collect();

    let target_dna = match dna_map.get(&resolved_path) {
        Some(dna) => dna,
        None => {
            return Ok(Json(serde_json::json!({
                "file_path": body.file_path,
                "twins": [],
                "total": 0,
                "hint": format!("File '{}' has no structural DNA", body.file_path),
            })));
        }
    };

    let top_n = body.top_n.unwrap_or(10);

    let mut twins: Vec<serde_json::Value> = dna_map
        .iter()
        .filter(|(path, _)| path.as_str() != resolved_path)
        .map(|(path, dna)| {
            let similarity = cosine_similarity(target_dna, dna);
            serde_json::json!({
                "file_path": path,
                "similarity": similarity,
            })
        })
        .collect();

    twins.sort_by(|a, b| {
        let sa = a["similarity"].as_f64().unwrap_or(0.0);
        let sb = b["similarity"].as_f64().unwrap_or(0.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let total = twins.len();
    twins.truncate(top_n);

    Ok(Json(serde_json::json!({
        "file_path": body.file_path,
        "twins": twins,
        "total": total,
        "returned": twins.len(),
        "method": "dna_legacy",
    })))
}

/// Request body for DNA clustering endpoint.
#[derive(Deserialize)]
pub struct ClusterDnaBody {
    pub project_slug: String,
    /// Number of clusters (default 5)
    pub n_clusters: Option<usize>,
}

/// POST /api/code/structural-clusters
///
/// Performs K-means clustering on structural DNA vectors to discover
/// architectural roles (handlers, models, services, etc.) within a project.
pub async fn cluster_dna(
    State(state): State<OrchestratorState>,
    Json(body): Json<ClusterDnaBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::cluster_dna_vectors;

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let all_dna = state
        .orchestrator
        .neo4j()
        .get_project_structural_dna(&project.id.to_string())
        .await?;

    if all_dna.is_empty() {
        return Ok(Json(serde_json::json!({
            "clusters": [],
            "total_files": 0,
            "hint": "No structural DNA found. Run project sync + analytics first.",
        })));
    }

    let dna_map: std::collections::HashMap<String, Vec<f64>> = all_dna.into_iter().collect();

    let n_clusters = body.n_clusters.unwrap_or(5).min(dna_map.len());
    let clusters = cluster_dna_vectors(&dna_map, n_clusters);

    let total_files: usize = clusters.iter().map(|c| c.members.len()).sum();

    Ok(Json(serde_json::json!({
        "clusters": clusters,
        "total_files": total_files,
        "n_clusters": clusters.len(),
    })))
}

/// Request body for cross-project structural twins.
#[derive(Deserialize)]
pub struct CrossProjectTwinsBody {
    pub workspace_slug: String,
    pub source_project_slug: String,
    pub file_path: String,
    /// Max results (default 10)
    pub top_n: Option<usize>,
}

/// POST /api/code/structural-twins/cross-project
///
/// Finds structurally similar files across other projects in the same workspace.
/// Uses multi-signal fusion (fingerprint cosine + WL hash match + file name
/// similarity + size similarity) instead of raw DNA cosine.
///
/// Enables knowledge transfer: notes from a twin file in project B can be
/// suggested for the source file in project A.
pub async fn find_cross_project_twins(
    State(state): State<OrchestratorState>,
    Json(body): Json<CrossProjectTwinsBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::{compute_multi_signal_similarity, FileSignals};

    let neo4j = state.orchestrator.neo4j();

    // Resolve workspace
    let workspace = neo4j
        .get_workspace_by_slug(&body.workspace_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Workspace '{}' not found", body.workspace_slug))
        })?;

    // Get all projects in workspace
    let projects = neo4j.list_workspace_projects(workspace.id).await?;

    // Resolve source project
    let source_project = neo4j
        .get_project_by_slug(&body.source_project_slug)
        .await?
        .ok_or_else(|| {
            AppError::NotFound(format!("Project '{}' not found", body.source_project_slug))
        })?;

    // Resolve relative path to absolute
    let resolved_path = if !body.file_path.starts_with('/') {
        let expanded = crate::expand_tilde(&source_project.root_path);
        format!("{}/{}", expanded.trim_end_matches('/'), &body.file_path)
    } else {
        body.file_path.clone()
    };

    // Get source project file signals (fingerprints + WL hashes + function counts)
    let source_signals = neo4j
        .get_project_file_signals(&source_project.id.to_string())
        .await?;

    // Find the source file's signals
    let source_record = match source_signals.iter().find(|r| r.path == resolved_path) {
        Some(r) => r,
        None => {
            return Ok(Json(serde_json::json!({
                "file_path": body.file_path,
                "twins": [],
                "total": 0,
                "hint": format!("File '{}' has no structural fingerprint in project '{}'. Run analytics first.", body.file_path, body.source_project_slug),
            })));
        }
    };

    let source_file = FileSignals {
        path: source_record.path.clone(),
        fingerprint: source_record.fingerprint.clone(),
        wl_hash: if source_record.wl_hash != 0 {
            Some(source_record.wl_hash)
        } else {
            None
        },
        function_count: source_record.function_count,
    };

    // Detect source language (extension) for hard filter
    let source_ext = resolved_path.rsplit('.').next().unwrap_or("");

    let top_n = body.top_n.unwrap_or(10);
    // Bounded selection. Every candidate used to become one `serde_json::Value`
    // (two owned strings plus an object, ~400 B) and be dropped by `truncate(top_n)`
    // afterwards: memory grew with the number of files in the whole workspace for a
    // request that returns ten rows. `TopScored` keeps at most `top_n` hits alive; the
    // JSON is built only for the survivors.
    struct TwinHit {
        path: String,
        project_slug: String,
        project_name: String,
        similarity: f64,
        fingerprint_similarity: f64,
        wl_hash_match: f64,
        name_similarity: f64,
        size_similarity: f64,
        shared_role: Option<String>,
    }
    let mut best: crate::graph::algorithms::TopScored<TwinHit> =
        crate::graph::algorithms::TopScored::new(top_n);
    let mut total = 0usize;

    // Search across all other projects using multi-signal fusion
    for project in &projects {
        if project.id == source_project.id {
            continue; // Skip source project
        }

        let other_signals = neo4j
            .get_project_file_signals(&project.id.to_string())
            .await?;

        for record in &other_signals {
            // Language hard filter: skip files with different extensions
            let target_ext = record.path.rsplit('.').next().unwrap_or("");
            if target_ext != source_ext {
                continue;
            }

            let target_file = FileSignals {
                path: record.path.clone(),
                fingerprint: record.fingerprint.clone(),
                wl_hash: if record.wl_hash != 0 {
                    Some(record.wl_hash)
                } else {
                    None
                },
                function_count: record.function_count,
            };

            let sim = compute_multi_signal_similarity(&source_file, &target_file);
            total += 1;

            best.offer(
                sim.similarity,
                TwinHit {
                    path: record.path.clone(),
                    project_slug: project.slug.clone(),
                    project_name: project.name.clone(),
                    similarity: sim.similarity,
                    fingerprint_similarity: sim.signals.fingerprint_similarity,
                    wl_hash_match: sim.signals.wl_hash_match,
                    name_similarity: sim.signals.name_similarity,
                    size_similarity: sim.signals.size_similarity,
                    shared_role: sim.shared_role.clone(),
                },
            );
        }
    }

    let twins: Vec<serde_json::Value> = best
        .into_items()
        .iter()
        .map(|hit| {
            serde_json::json!({
                "file_path": hit.path,
                "project_slug": hit.project_slug,
                "project_name": hit.project_name,
                "similarity": hit.similarity,
                "signals": {
                    "fingerprint_similarity": hit.fingerprint_similarity,
                    "wl_hash_match": hit.wl_hash_match,
                    "name_similarity": hit.name_similarity,
                    "size_similarity": hit.size_similarity,
                },
                "shared_role": hit.shared_role,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "file_path": body.file_path,
        "source_project": body.source_project_slug,
        "twins": twins,
        "total": total,
        "returned": twins.len(),
    })))
}

// ============================================================================
// Link Prediction
// ============================================================================

/// Request body for predict_missing_links endpoint.
#[derive(Debug, Deserialize)]
pub struct PredictMissingLinksBody {
    pub project_slug: String,
    pub top_n: Option<usize>,
    pub min_plausibility: Option<f64>,
}

/// POST /api/code/predict-links
///
/// Suggests the top-N most plausible missing links in the project's file graph.
/// Uses 5 signals (Jaccard, co-change, proximity, Adamic-Adar, DNA similarity)
/// to score candidate pairs at distance 2-3 that are not directly connected.
pub async fn predict_missing_links(
    State(state): State<OrchestratorState>,
    Json(body): Json<PredictMissingLinksBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::{extract_co_change_data, suggest_missing_links};
    use crate::graph::extraction::GraphExtractor;

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let project_id = project.id.to_string();

    // Get structural DNA (optional, used as signal if available)
    let all_dna = state
        .orchestrator
        .neo4j()
        .get_project_structural_dna(&project_id)
        .await?;

    let dna_map: std::collections::HashMap<String, Vec<f64>> = all_dna.into_iter().collect();
    let dna_ref = if dna_map.is_empty() {
        None
    } else {
        Some(&dna_map)
    };

    // Extract file graph
    let extractor = GraphExtractor::new(state.orchestrator.neo4j_arc());
    let graph = extractor.extract_file_graph(project.id).await?;

    // Extract co-change data from CoChanged edges
    let co_change = extract_co_change_data(&graph);

    let top_n = body.top_n.unwrap_or(20);
    let min_plausibility = body.min_plausibility.unwrap_or(0.0);

    let predictions = suggest_missing_links(&graph, &co_change, dna_ref, top_n, min_plausibility);

    // Compute confidence from signal convergence across predictions.
    // Each prediction carries independent signals (co-change, Jaccard, Adamic-Adar,
    // proximity, DNA similarity). Higher convergence = higher confidence.
    //
    // # References
    // - ELL (2025) — "Experience-driven Lifelong Learning" — 4th pillar: self-evaluation
    let confidence = if predictions.is_empty() {
        crate::graph::confidence::ConfidenceScore::new(
            0.0,
            crate::graph::confidence::ConfidenceBasis::SignalConvergence,
            0,
        )
    } else {
        let mut total_score = 0.0;
        let mut count = 0usize;
        for pred in &predictions {
            let cs = crate::graph::confidence::confidence_from_signal_convergence(&pred.signals);
            total_score += cs.score;
            count += 1;
        }
        crate::graph::confidence::ConfidenceScore::new(
            if count > 0 {
                total_score / count as f64
            } else {
                0.0
            },
            crate::graph::confidence::ConfidenceBasis::SignalConvergence,
            count,
        )
    };
    state.confidence_tracker.record(confidence.clone());

    Ok(Json(serde_json::json!({
        "predictions": predictions,
        "total": predictions.len(),
        "top_n": top_n,
        "min_plausibility": min_plausibility,
        "confidence": confidence,
    })))
}

/// Request body for check_link_plausibility endpoint.
#[derive(Debug, Deserialize)]
pub struct CheckLinkPlausibilityBody {
    pub project_slug: String,
    pub source: String,
    pub target: String,
}

/// POST /api/code/link-plausibility
///
/// Checks how plausible a specific link between two nodes would be.
/// Returns a single LinkPrediction with the combined score and individual
/// signal values (Jaccard, co-change, proximity, Adamic-Adar, DNA similarity).
pub async fn check_link_plausibility(
    State(state): State<OrchestratorState>,
    Json(body): Json<CheckLinkPlausibilityBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::{extract_co_change_data, link_plausibility};
    use crate::graph::extraction::GraphExtractor;

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let project_id = project.id.to_string();

    // Get structural DNA (optional)
    let all_dna = state
        .orchestrator
        .neo4j()
        .get_project_structural_dna(&project_id)
        .await?;

    let dna_map: std::collections::HashMap<String, Vec<f64>> = all_dna.into_iter().collect();
    let dna_ref = if dna_map.is_empty() {
        None
    } else {
        Some(&dna_map)
    };

    // Extract file graph
    let extractor = GraphExtractor::new(state.orchestrator.neo4j_arc());
    let graph = extractor.extract_file_graph(project.id).await?;

    // Look up source and target in the graph
    let source_idx = graph.id_to_index.get(&body.source).ok_or_else(|| {
        AppError::NotFound(format!("Source node '{}' not found in graph", body.source))
    })?;
    let target_idx = graph.id_to_index.get(&body.target).ok_or_else(|| {
        AppError::NotFound(format!("Target node '{}' not found in graph", body.target))
    })?;

    // Extract co-change data
    let co_change = extract_co_change_data(&graph);

    let prediction = link_plausibility(&graph, *source_idx, *target_idx, &co_change, dna_ref);

    Ok(Json(serde_json::json!(prediction)))
}

// ============================================================================
// Stress Testing (Plan 5)
// ============================================================================

/// Request body for stress_test_node endpoint.
#[derive(Debug, Deserialize)]
pub struct StressTestNodeBody {
    pub project_slug: String,
    pub target_id: String,
}

/// POST /api/code/stress-test-node
///
/// Simulates removing a node from the project's file graph and measures the
/// impact: orphaned nodes, blast radius, resilience score, etc.
pub async fn stress_test_node(
    State(state): State<OrchestratorState>,
    Json(body): Json<StressTestNodeBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::stress_test_node_removal;
    use crate::graph::extraction::GraphExtractor;

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let extractor = GraphExtractor::new(state.orchestrator.neo4j_arc());
    let graph = extractor.extract_file_graph(project.id).await?;

    let result = stress_test_node_removal(&graph, &body.target_id).ok_or_else(|| {
        AppError::NotFound(format!(
            "Target node '{}' not found in graph",
            body.target_id
        ))
    })?;

    Ok(Json(serde_json::json!(result)))
}

/// Request body for stress_test_edge endpoint.
#[derive(Debug, Deserialize)]
pub struct StressTestEdgeBody {
    pub project_slug: String,
    pub from_id: String,
    pub to_id: String,
}

/// POST /api/code/stress-test-edge
///
/// Simulates removing an edge from the project's file graph and measures
/// whether it is a bridge (increases connected components).
pub async fn stress_test_edge(
    State(state): State<OrchestratorState>,
    Json(body): Json<StressTestEdgeBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::stress_test_edge_removal;
    use crate::graph::extraction::GraphExtractor;

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let extractor = GraphExtractor::new(state.orchestrator.neo4j_arc());
    let graph = extractor.extract_file_graph(project.id).await?;

    let result = stress_test_edge_removal(&graph, &body.from_id, &body.to_id).ok_or_else(|| {
        AppError::NotFound(format!(
            "Edge '{}' -> '{}' not found in graph",
            body.from_id, body.to_id
        ))
    })?;

    Ok(Json(serde_json::json!(result)))
}

/// Request body for stress_test_cascade endpoint.
#[derive(Debug, Deserialize)]
pub struct StressTestCascadeBody {
    pub project_slug: String,
    pub target_id: String,
    pub max_iterations: Option<usize>,
}

/// POST /api/code/stress-test-cascade
///
/// Simulates a cascading removal starting from a target node: removes the node,
/// then iteratively removes nodes whose incoming dependencies are all removed,
/// until no new orphans appear or max_iterations is reached.
pub async fn stress_test_cascade(
    State(state): State<OrchestratorState>,
    Json(body): Json<StressTestCascadeBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::stress_test_cascade;
    use crate::graph::extraction::GraphExtractor;

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let extractor = GraphExtractor::new(state.orchestrator.neo4j_arc());
    let graph = extractor.extract_file_graph(project.id).await?;

    let max_iterations = body.max_iterations.unwrap_or(10);

    let result = stress_test_cascade(&graph, &body.target_id, max_iterations).ok_or_else(|| {
        AppError::NotFound(format!(
            "Target node '{}' not found in graph",
            body.target_id
        ))
    })?;

    Ok(Json(serde_json::json!(result)))
}

/// Request body for find_bridges endpoint.
#[derive(Debug, Deserialize)]
pub struct FindBridgesBody {
    pub project_slug: String,
}

/// POST /api/code/find-bridges
///
/// Finds all bridge edges in the project's file graph. A bridge is an edge
/// whose removal increases the number of connected components.
pub async fn find_bridges(
    State(state): State<OrchestratorState>,
    Json(body): Json<FindBridgesBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::algorithms::find_bridges;
    use crate::graph::extraction::GraphExtractor;

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&body.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", body.project_slug)))?;

    let extractor = GraphExtractor::new(state.orchestrator.neo4j_arc());
    let graph = extractor.extract_file_graph(project.id).await?;

    let bridges = find_bridges(&graph);

    Ok(Json(serde_json::json!({
        "bridges": bridges,
        "total": bridges.len(),
    })))
}

// ============================================================================
// Context Cards (GraIL Plan 8)
// ============================================================================

#[derive(Deserialize)]
pub struct ContextCardQuery {
    /// File path (absolute or relative — resolved with project root)
    pub path: String,
    /// Project slug (required for scoping)
    pub project_slug: String,
}

/// Get pre-computed context card for a single file.
///
/// Returns the cached cc_* properties from Neo4j. If `cc_version == -1`,
/// the card is stale and should be refreshed via analytics re-run.
pub async fn get_context_card(
    State(state): State<OrchestratorState>,
    Query(query): Query<ContextCardQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&query.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", query.project_slug)))?;

    // Resolve relative path to absolute
    let path = if !query.path.starts_with('/') {
        let expanded = crate::expand_tilde(&project.root_path);
        format!("{}/{}", expanded.trim_end_matches('/'), &query.path)
    } else {
        query.path.clone()
    };

    let card = state
        .orchestrator
        .neo4j()
        .get_context_card(&path, &project.id.to_string())
        .await?;

    match card {
        Some(c) => Ok(Json(serde_json::to_value(c).unwrap_or_default())),
        None => Ok(Json(serde_json::json!({
            "path": path,
            "error": "no_context_card",
            "message": "No context card found. Run analytics (sync project) to compute context cards."
        }))),
    }
}

#[derive(Deserialize)]
pub struct RefreshContextCardsBody {
    /// Project slug (required)
    pub project_slug: String,
}

/// Force refresh of all context cards for a project by triggering analytics.
///
/// This triggers the analytics debouncer which will re-run compute_all
/// and persist updated context cards.
pub async fn refresh_context_cards(
    State(state): State<OrchestratorState>,
    Json(query): Json<RefreshContextCardsBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&query.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", query.project_slug)))?;

    // Trigger analytics debouncer (will recompute all cards)
    state.orchestrator.analytics_debouncer().trigger(project.id);

    Ok(Json(serde_json::json!({
        "status": "triggered",
        "project_slug": query.project_slug,
        "message": "Analytics refresh triggered. Context cards will be recomputed shortly."
    })))
}

// ============================================================================
// WL Fingerprint & Isomorphic Groups (Plan 7)
// ============================================================================

#[derive(Deserialize)]
pub struct FingerprintQuery {
    /// File path (required)
    pub path: String,
    /// Project slug (required)
    pub project_slug: String,
}

/// Get the structural fingerprint for a single file.
///
/// Returns the 17-dim universal fingerprint vector with dimension labels,
/// plus the WL hash and legacy structural DNA for backward compatibility.
pub async fn get_fingerprint(
    State(state): State<OrchestratorState>,
    Query(query): Query<FingerprintQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::graph::models::{FINGERPRINT_DIMS, FINGERPRINT_LABELS};

    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&query.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", query.project_slug)))?;

    // Resolve relative path
    let path = if !query.path.starts_with('/') {
        let expanded = crate::expand_tilde(&project.root_path);
        format!("{}/{}", expanded.trim_end_matches('/'), &query.path)
    } else {
        query.path.clone()
    };

    let card = state
        .orchestrator
        .neo4j()
        .get_context_card(&path, &project.id.to_string())
        .await?;

    match card {
        Some(c) => {
            // Build labeled fingerprint dimensions for readability
            let labeled_fingerprint: serde_json::Value =
                if c.cc_fingerprint.len() == FINGERPRINT_DIMS {
                    let dims: Vec<serde_json::Value> = FINGERPRINT_LABELS
                        .iter()
                        .zip(c.cc_fingerprint.iter())
                        .map(|(label, &val)| serde_json::json!({ "label": label, "value": val }))
                        .collect();
                    serde_json::json!(dims)
                } else {
                    serde_json::json!(null)
                };

            Ok(Json(serde_json::json!({
                "path": c.path,
                "project_slug": query.project_slug,
                "fingerprint": c.cc_fingerprint,
                "fingerprint_dims": FINGERPRINT_DIMS,
                "fingerprint_labeled": labeled_fingerprint,
                "wl_hash": c.cc_wl_hash,
                "structural_dna": c.cc_structural_dna,
            })))
        }
        None => Ok(Json(serde_json::json!({
            "path": path,
            "project_slug": query.project_slug,
            "fingerprint": null,
            "wl_hash": null,
            "message": "No fingerprint computed yet. Run analytics or refresh context cards.",
        }))),
    }
}

#[derive(Deserialize)]
pub struct IsomorphicQuery {
    /// Project slug (required)
    pub project_slug: String,
    /// Minimum group size (default: 2)
    pub min_group_size: Option<usize>,
}

/// Find groups of files with identical WL subgraph hash (isomorphic neighborhoods).
pub async fn find_isomorphic(
    State(state): State<OrchestratorState>,
    Query(query): Query<IsomorphicQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&query.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", query.project_slug)))?;

    let min_size = query.min_group_size.unwrap_or(2);
    let groups = state
        .orchestrator
        .neo4j()
        .find_isomorphic_groups(&project.id.to_string(), min_size)
        .await?;

    Ok(Json(serde_json::json!({
        "project_slug": query.project_slug,
        "min_group_size": min_size,
        "groups_count": groups.len(),
        "groups": groups,
    })))
}

// ============================================================================
// Structural Templates
// ============================================================================

#[derive(Deserialize)]
pub struct StructuralTemplateQuery {
    pub project_slug: String,
    /// Minimum number of files sharing the same WL hash to form a template (default: 3)
    pub min_occurrences: Option<usize>,
}

/// GET /api/code/structural-templates — Suggest reusable structural templates
/// from isomorphic groups (files sharing the same WL hash fingerprint).
pub async fn suggest_structural_templates(
    State(state): State<OrchestratorState>,
    Query(query): Query<StructuralTemplateQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&query.project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", query.project_slug)))?;

    let min_occ = query.min_occurrences.unwrap_or(3);

    // Get isomorphic groups with min_size = min_occurrences
    let groups = state
        .orchestrator
        .neo4j()
        .find_isomorphic_groups(&project.id.to_string(), min_occ)
        .await?;

    // For each group, try to derive a description from common path patterns and structural DNA
    let mut templates: Vec<crate::graph::models::StructuralTemplate> = Vec::new();

    for group in groups {
        // Derive description from common path pattern
        let description = derive_pattern_description(&group.members);

        // Find common DNA prefix from context cards
        let exemplars: Vec<String> = group.members.iter().take(5).cloned().collect();

        // Try to get context cards for DNA info — convert Vec<f64> to string for comparison
        let mut dna_strings: Vec<String> = Vec::new();
        for path in exemplars.iter().take(3) {
            if let Ok(Some(card)) = state
                .orchestrator
                .neo4j()
                .get_context_card(path, &project.id.to_string())
                .await
            {
                if !card.cc_structural_dna.is_empty() {
                    // Format DNA as compact string: "0.12,0.45,0.78,..."
                    let dna_str: String = card
                        .cc_structural_dna
                        .iter()
                        .map(|v| format!("{:.2}", v))
                        .collect::<Vec<_>>()
                        .join(",");
                    dna_strings.push(dna_str);
                }
            }
        }

        let common_dna_prefix = if dna_strings.len() >= 2 {
            find_common_prefix(&dna_strings)
        } else {
            None
        };

        templates.push(crate::graph::models::StructuralTemplate {
            wl_hash: group.wl_hash,
            occurrences: group.size,
            exemplars,
            description,
            common_dna_prefix,
        });
    }

    // Sort by occurrences descending
    templates.sort_by(|a, b| b.occurrences.cmp(&a.occurrences));

    Ok(Json(serde_json::json!({
        "project_slug": query.project_slug,
        "min_occurrences": min_occ,
        "template_count": templates.len(),
        "templates": templates,
    })))
}

/// Derive a human-readable description from file path patterns
fn derive_pattern_description(paths: &[String]) -> String {
    if paths.is_empty() {
        return "Unknown pattern".to_string();
    }

    // Find common directory
    let parts: Vec<Vec<&str>> = paths.iter().map(|p| p.split('/').collect()).collect();

    // Find common prefix length
    let min_len = parts.iter().map(|p| p.len()).min().unwrap_or(0);
    let mut common_depth = 0;
    for i in 0..min_len {
        if parts.iter().all(|p| p[i] == parts[0][i]) {
            common_depth = i + 1;
        } else {
            break;
        }
    }

    // Find common file suffixes (e.g., all end in "_handler.rs", "_test.rs")
    let filenames: Vec<&str> = paths.iter().filter_map(|p| p.rsplit('/').next()).collect();
    let common_suffix = find_common_filename_suffix(&filenames);

    let dir_prefix = if common_depth > 0 {
        parts[0][..common_depth].join("/")
    } else {
        String::new()
    };

    match (dir_prefix.is_empty(), common_suffix.is_empty()) {
        (false, false) => format!(
            "Files in {dir_prefix}/ matching *{common_suffix} ({} files)",
            paths.len()
        ),
        (false, true) => format!(
            "Files in {dir_prefix}/ with identical topology ({} files)",
            paths.len()
        ),
        (true, false) => format!(
            "Files matching *{common_suffix} with identical topology ({} files)",
            paths.len()
        ),
        (true, true) => format!("Structurally identical files ({} files)", paths.len()),
    }
}

/// Find common suffix in filenames (e.g., "_handler.rs", "_test.rs")
fn find_common_filename_suffix(names: &[&str]) -> String {
    if names.len() < 2 {
        return String::new();
    }
    let first: Vec<char> = names[0].chars().rev().collect();
    let mut common_len = 0;
    for i in 0..first.len() {
        if names.iter().all(|n| {
            let chars: Vec<char> = n.chars().rev().collect();
            chars.len() > i && chars[i] == first[i]
        }) {
            common_len = i + 1;
        } else {
            break;
        }
    }
    if common_len > 3 {
        // Only return if meaningful
        first[..common_len].iter().rev().collect()
    } else {
        String::new()
    }
}

/// Find common prefix among DNA strings
fn find_common_prefix(values: &[String]) -> Option<String> {
    if values.is_empty() {
        return None;
    }
    let first = &values[0];
    let mut prefix_len = first.len();
    for v in &values[1..] {
        prefix_len = prefix_len.min(v.len());
        for (i, (a, b)) in first.chars().zip(v.chars()).enumerate() {
            if a != b {
                prefix_len = prefix_len.min(i);
                break;
            }
        }
    }
    if prefix_len > 5 {
        Some(first[..prefix_len].to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::handlers::ServerState;
    use crate::api::routes::create_router;
    use crate::neo4j::models::FileNode;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    #[allow(unused_imports)]
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::{mock_app_state, test_bearer_token};
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use tower::ServiceExt;

    /// Create an authenticated GET request for a given URI
    fn auth_get(uri: &str) -> Request<Body> {
        Request::builder()
            .uri(uri)
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap()
    }

    /// Build a test router with mock backends
    async fn test_app() -> axum::Router {
        test_app_on(mock_app_state()).await
    }

    /// The same router, over a state the caller has seeded.
    async fn test_app_on(app_state: crate::AppState) -> axum::Router {
        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let state = Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(crate::test_helpers::test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: Arc::new(crate::api::ws_auth::WsTicketStore::new()),
            registry_remote_url: None,
            oidc_client: None,
            neural_router: crate::test_helpers::mock_neural_router(),
            trajectory_collector: std::sync::RwLock::new(None),
            trajectory_store: None,
            identity: None,
            reactor_counters: std::sync::OnceLock::new(),
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        });
        create_router(state)
    }

    // ====================================================================
    // A project whose graph has been analysed
    // ====================================================================

    /// Build a test router with files that have GDS analytics scores
    async fn test_app_with_analytics() -> (axum::Router, uuid::Uuid) {
        use crate::graph::models::FileAnalyticsUpdate;
        use crate::meilisearch::mock::MockSearchStore;
        use crate::neo4j::mock::MockGraphStore;
        use crate::neo4j::models::ProjectNode;
        use crate::test_helpers::mock_app_state_with;

        let graph = MockGraphStore::new();
        let project_id = uuid::Uuid::new_v4();

        // Create project
        let project = ProjectNode {
            id: project_id,
            name: "analytics-proj".to_string(),
            slug: "analytics-proj".to_string(),
            description: None,
            root_path: "/tmp/analytics".to_string(),
            created_at: chrono::Utc::now(),
            last_synced: Some(chrono::Utc::now()),
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: true,
            profile: Default::default(),
        };
        graph.create_project(&project).await.unwrap();

        // Seed files with project_id
        let file_paths = [
            "src/main.rs",
            "src/handler.rs",
            "src/utils.rs",
            "src/config.rs",
        ];
        for path in &file_paths {
            let file = FileNode {
                path: path.to_string(),
                language: "rust".to_string(),
                hash: "h".to_string(),
                last_parsed: chrono::Utc::now(),
                project_id: Some(project_id),
            };
            graph.upsert_file(&file).await.unwrap();
        }

        // Seed import relationships
        // main.rs imports handler.rs and config.rs
        graph
            .create_import_relationship("src/main.rs", "src/handler.rs", "handler")
            .await
            .unwrap();
        graph
            .create_import_relationship("src/main.rs", "src/config.rs", "config")
            .await
            .unwrap();
        // handler.rs imports utils.rs
        graph
            .create_import_relationship("src/handler.rs", "src/utils.rs", "utils")
            .await
            .unwrap();

        // Seed GDS analytics: main.rs has HIGH pagerank, utils.rs has LOW pagerank
        let analytics = vec![
            FileAnalyticsUpdate {
                path: "src/main.rs".to_string(),
                pagerank: 0.15,
                betweenness: 0.30,
                community_id: 0,
                community_label: "Core".to_string(),
                clustering_coefficient: 0.5,
                component_id: 0,
            },
            FileAnalyticsUpdate {
                path: "src/handler.rs".to_string(),
                pagerank: 0.10,
                betweenness: 0.20,
                community_id: 0,
                community_label: "Core".to_string(),
                clustering_coefficient: 0.3,
                component_id: 0,
            },
            FileAnalyticsUpdate {
                path: "src/utils.rs".to_string(),
                pagerank: 0.05,
                betweenness: 0.05,
                community_id: 1,
                community_label: "Utilities".to_string(),
                clustering_coefficient: 0.0,
                component_id: 0,
            },
            FileAnalyticsUpdate {
                path: "src/config.rs".to_string(),
                pagerank: 0.03,
                betweenness: 0.01,
                community_id: 1,
                community_label: "Utilities".to_string(),
                clustering_coefficient: 0.0,
                component_id: 0,
            },
        ];
        graph.batch_update_file_analytics(&analytics).await.unwrap();

        let app_state = mock_app_state_with(graph, MockSearchStore::new());
        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let state = Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(crate::test_helpers::test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: Arc::new(crate::api::ws_auth::WsTicketStore::new()),
            registry_remote_url: None,
            oidc_client: None,
            neural_router: crate::test_helpers::mock_neural_router(),
            trajectory_collector: std::sync::RwLock::new(None),
            trajectory_store: None,
            identity: None,
            reactor_counters: std::sync::OnceLock::new(),
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        });
        (create_router(state), project_id)
    }

    // ================================================================
    // Knowledge Fabric — Structural Analytics & Risk Tests
    // ================================================================

    /// Parse response body as JSON
    async fn body_json(resp: axum::http::Response<Body>) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    // ----------------------------------------------------------------
    // GET /api/code/communities
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_communities_valid_project() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/communities?project_slug=analytics-proj",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        // May be empty or have communities depending on mock
        assert!(json["communities"].is_array());
    }

    #[tokio::test]
    async fn test_get_communities_project_not_found() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/code/communities?project_slug=nonexistent"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_communities_with_min_size() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/communities?project_slug=analytics-proj&min_size=5",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ----------------------------------------------------------------
    // GET /api/code/health
    // ----------------------------------------------------------------

    /// Une section en échec rend `null`, jamais `[]` — et surtout jamais un 500 qui emporte
    /// tout le rapport (#1365). `null` dit « pas calculé » ; `[]` dirait « aucun cycle ».
    #[tokio::test]
    async fn a_section_that_fails_is_null_and_does_not_sink_the_report() {
        let computed: serde_json::Value = health_section("cycles", uuid::Uuid::nil(), async {
            Ok::<_, anyhow::Error>(vec![vec!["a.rs".to_string(), "a.rs".to_string()]])
        })
        .await;
        assert_eq!(computed, serde_json::json!([["a.rs", "a.rs"]]));

        let failed: serde_json::Value = health_section("cycles", uuid::Uuid::nil(), async {
            Err::<Vec<Vec<String>>, _>(anyhow::anyhow!("transaction memory limit reached"))
        })
        .await;
        assert!(
            failed.is_null(),
            "a failed section must be null, not an empty list: {failed}"
        );
    }

    #[tokio::test]
    async fn test_get_code_health_valid_project() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get("/api/code/health?project_slug=analytics-proj"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert!(json["god_functions"].is_array());
        assert!(json["orphan_files"].is_array());
    }

    #[tokio::test]
    async fn test_get_code_health_project_not_found() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/code/health?project_slug=nonexistent"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_code_health_custom_threshold() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/health?project_slug=analytics-proj&god_function_threshold=5",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ----------------------------------------------------------------
    // GET /api/code/node-importance
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_node_importance_not_in_mock() {
        // Mock get_node_gds_metrics returns None for all nodes,
        // so this should return 404
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/node-importance?project_slug=analytics-proj&node_path=src/main.rs",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_node_importance_nonexistent_node() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/node-importance?project_slug=analytics-proj&node_path=nonexistent.rs",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_node_importance_project_not_found() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/node-importance?project_slug=nonexistent&node_path=src/main.rs",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    // ----------------------------------------------------------------
    // GET /api/code/hotspots — Change hotspots (churn)
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_change_hotspots_valid() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get("/api/code/hotspots?project_slug=analytics-proj"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert!(json["hotspots"].is_array());
        assert!(json["total_files"].is_number());
    }

    #[tokio::test]
    async fn test_get_change_hotspots_project_not_found() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/code/hotspots?project_slug=nonexistent"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_change_hotspots_with_limit() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/hotspots?project_slug=analytics-proj&limit=5",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ----------------------------------------------------------------
    // GET /api/code/knowledge-gaps — Knowledge density
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_knowledge_gaps_valid() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/knowledge-gaps?project_slug=analytics-proj",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert!(json["knowledge_gaps"].is_array());
        assert!(json["total_files"].is_number());
    }

    #[tokio::test]
    async fn test_get_knowledge_gaps_project_not_found() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/knowledge-gaps?project_slug=nonexistent",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_knowledge_gaps_with_limit() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/knowledge-gaps?project_slug=analytics-proj&limit=10",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ----------------------------------------------------------------
    // GET /api/code/risk-assessment — Composite risk score
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_risk_assessment_valid() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/risk-assessment?project_slug=analytics-proj",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert!(json["risk_files"].is_array());
        assert!(json["total_files"].is_number());
        assert!(json["summary"]["avg_risk_score"].is_number());
    }

    #[tokio::test]
    async fn test_get_risk_assessment_project_not_found() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/risk-assessment?project_slug=nonexistent",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_risk_assessment_with_limit() {
        let (app, _pid) = test_app_with_analytics().await;
        let resp = app
            .oneshot(auth_get(
                "/api/code/risk-assessment?project_slug=analytics-proj&limit=10",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ----------------------------------------------------------------
    // Deserialization tests for query structs
    // ----------------------------------------------------------------

    #[test]
    fn test_communities_query_deserialize() {
        let json = r#"{"project_slug":"my-proj","min_size":3}"#;
        let q: CommunitiesQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.project_slug, "my-proj");
        assert_eq!(q.min_size, Some(3));
    }

    #[test]
    fn test_communities_query_defaults() {
        let json = r#"{"project_slug":"my-proj"}"#;
        let q: CommunitiesQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.min_size, None);
    }

    #[test]
    fn test_code_health_query_deserialize() {
        let json = r#"{"project_slug":"my-proj","god_function_threshold":5}"#;
        let q: CodeHealthQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.project_slug, "my-proj");
        assert_eq!(q.god_function_threshold, Some(5));
    }

    #[test]
    fn test_hotspots_query_deserialize() {
        let json = r#"{"project_slug":"my-proj","limit":10}"#;
        let q: HotspotsQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.project_slug, "my-proj");
        assert_eq!(q.limit, Some(10));
    }

    #[test]
    fn test_knowledge_gaps_query_deserialize() {
        let json = r#"{"project_slug":"my-proj","limit":15}"#;
        let q: KnowledgeGapsQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.project_slug, "my-proj");
        assert_eq!(q.limit, Some(15));
    }

    #[test]
    fn test_risk_assessment_query_deserialize() {
        let json = r#"{"project_slug":"my-proj","limit":20}"#;
        let q: RiskAssessmentQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.project_slug, "my-proj");
        assert_eq!(q.limit, Some(20));
    }

    #[test]
    fn test_node_importance_query_deserialize() {
        let json = r#"{"project_slug":"my-proj","node_path":"src/main.rs","node_type":"file"}"#;
        let q: NodeImportanceQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.project_slug, "my-proj");
        assert_eq!(q.node_path, "src/main.rs");
        assert_eq!(q.node_type, Some("file".to_string()));
    }

    // ====================================================================
    // POST /api/code/processes/detect — nonexistent project
    // ====================================================================

    #[tokio::test]
    async fn cross_project_twins_compare_same_language_files_of_the_other_projects() {
        let (app_state, graph, _search) = crate::test_helpers::mock_app_state_with_stores();
        let workspace = crate::test_helpers::test_workspace();
        graph.create_workspace(&workspace).await.unwrap();

        let mut source = crate::test_helpers::test_project_named("twins-source");
        source.root_path = "/tmp/twins-source".to_string();
        let mut other = crate::test_helpers::test_project_named("twins-other");
        other.root_path = "/tmp/twins-other".to_string();
        for project in [&source, &other] {
            graph.create_project(project).await.unwrap();
            graph
                .add_project_to_workspace(workspace.id, project.id)
                .await
                .unwrap();
        }

        // Same fingerprint everywhere, so the file's own similarity is what varies. A zero
        // WL hash means "not computed" and takes the other branch of the hash signal.
        let fingerprint = vec![0.5; 17];
        let record = |path: &str, wl_hash: u64| crate::graph::models::FileSignalRecord {
            path: path.to_string(),
            fingerprint: fingerprint.clone(),
            wl_hash,
            function_count: 3,
        };
        {
            let mut signals = graph.file_signals.write().await;
            signals.insert(source.id, vec![record("/tmp/twins-source/src/lib.rs", 7)]);
            // The Python file is dropped by the language filter before any scoring.
            signals.insert(
                other.id,
                vec![
                    record("/tmp/twins-other/src/mod.rs", 7),
                    record("/tmp/twins-other/src/zero.rs", 0),
                    record("/tmp/twins-other/src/notes.py", 7),
                ],
            );
        }

        let app = test_app_on(app_state).await;
        let response = app
            .oneshot(auth_post(
                "/api/code/structural-twins/cross-project",
                serde_json::json!({
                    "workspace_slug": workspace.slug,
                    "source_project_slug": source.slug,
                    "file_path": "src/lib.rs",
                    "top_n": 5,
                }),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Two candidates survive the language filter; the source itself is never one.
        assert_eq!(json["total"], 2, "{json}");
        let twins = json["twins"].as_array().unwrap();
        assert_eq!(twins.len(), 2, "{json}");
        let mut paths: Vec<&str> = twins
            .iter()
            .map(|twin| twin["file_path"].as_str().unwrap())
            .collect();
        paths.sort();
        assert_eq!(
            paths,
            [
                "/tmp/twins-other/src/mod.rs",
                "/tmp/twins-other/src/zero.rs"
            ]
        );
        assert!(twins.iter().all(|twin| twin["project_slug"] == other.slug));
    }

    #[tokio::test]
    async fn structural_endpoints_accept_a_path_relative_to_the_project_root_or_absolute() {
        // Both spellings reach the store resolved against the root. The mock holds no
        // fingerprint or DNA for the file, so the answers are the empty ones: a 200 is the
        // contract here, not a similarity.
        for endpoint in ["/api/code/structural-twins", "/api/code/structural-profile"] {
            for file_path in ["src/lib.rs", "/tmp/struct-twins/src/lib.rs"] {
                let (app_state, graph, _search) = crate::test_helpers::mock_app_state_with_stores();
                let mut project = crate::test_helpers::test_project_named("struct-twins");
                project.root_path = "/tmp/struct-twins".to_string();
                graph.create_project(&project).await.unwrap();

                let app = test_app_on(app_state).await;
                let response = app
                    .oneshot(auth_post(
                        endpoint,
                        serde_json::json!({
                            "project_slug": project.slug,
                            "file_path": file_path,
                            "top_n": 3,
                        }),
                    ))
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK, "{endpoint} {file_path}");
            }
        }
    }

    /// Create an authenticated POST request with JSON body
    fn auth_post(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", test_bearer_token())
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn test_detect_processes_404() {
        let app = test_app().await;
        let body = serde_json::json!({ "project_slug": "nonexistent-project" });
        let resp = app
            .oneshot(auth_post("/api/code/processes/detect", body))
            .await
            .unwrap();

        // Project not found should return 404
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }
}
