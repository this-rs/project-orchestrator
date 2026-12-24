//! Workspace API handlers
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::api::{PaginatedResponse, PaginationParams};
use crate::modules::components::ComponentResponse;
use crate::modules::resources::ResourceResponse;
use crate::modules::workspace_milestones::WorkspaceMilestoneResponse;
use crate::neo4j::models::*;
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use futures::StreamExt;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;
use uuid::Uuid;

use super::handlers::{AppError, OrchestratorState};

// ============================================================================
// Slug validation
// ============================================================================

/// Regex for valid workspace slugs: lowercase alphanumeric + hyphens,
/// must start and end with alphanumeric, min 2 chars, max 64 chars.
static SLUG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9-]*[a-z0-9]$").unwrap());

/// Validate a workspace slug format.
///
/// Rules:
/// - 2-64 characters
/// - Only lowercase letters, digits, and hyphens
/// - Must start and end with a letter or digit (no leading/trailing hyphens)
pub fn validate_slug(slug: &str) -> Result<(), AppError> {
    if slug.len() < 2 || slug.len() > 64 {
        return Err(AppError::BadRequest(format!(
            "Slug must be between 2 and 64 characters, got {}. \
             Expected format: ^[a-z0-9][a-z0-9-]*[a-z0-9]$",
            slug.len()
        )));
    }
    if !SLUG_RE.is_match(slug) {
        return Err(AppError::BadRequest(format!(
            "Invalid slug '{}'. Slugs must match ^[a-z0-9][a-z0-9-]*[a-z0-9]$ \
             (lowercase alphanumeric + hyphens, no leading/trailing hyphens)",
            slug
        )));
    }
    Ok(())
}

// ============================================================================
// Request/Response types - Workspace
// ============================================================================

#[derive(Deserialize)]
pub struct CreateWorkspaceRequest {
    pub name: String,
    pub slug: Option<String>,
    pub description: Option<String>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Deserialize)]
pub struct UpdateWorkspaceRequest {
    pub name: Option<String>,
    pub description: Option<String>,
    pub metadata: Option<serde_json::Value>,
    pub slug: Option<String>,
}

#[derive(Serialize)]
pub struct WorkspaceResponse {
    pub id: String,
    pub name: String,
    pub slug: String,
    pub description: Option<String>,
    pub created_at: String,
    pub updated_at: Option<String>,
    pub metadata: serde_json::Value,
}

impl From<WorkspaceNode> for WorkspaceResponse {
    fn from(w: WorkspaceNode) -> Self {
        Self {
            id: w.id.to_string(),
            name: w.name,
            slug: w.slug,
            description: w.description,
            created_at: w.created_at.to_rfc3339(),
            updated_at: w.updated_at.map(|dt| dt.to_rfc3339()),
            metadata: w.metadata,
        }
    }
}

#[derive(Serialize)]
pub struct WorkspaceOverviewResponse {
    pub workspace: WorkspaceResponse,
    pub projects: Vec<ProjectSummary>,
    pub milestones: Vec<WorkspaceMilestoneResponse>,
    pub resources: Vec<ResourceResponse>,
    pub components: Vec<ComponentResponse>,
}

#[derive(Serialize)]
pub struct ProjectSummary {
    pub id: String,
    pub name: String,
    pub slug: String,
    pub root_path: String,
    /// When the project was created (RFC 3339). The node has always stored it; the
    /// overview now says it, so a client can place the project on a timeline.
    pub created_at: String,
}

// ============================================================================
// Workspace Handlers
// ============================================================================

/// List all workspaces
pub async fn list_workspaces(
    State(state): State<OrchestratorState>,
    Query(query): Query<PaginationParams>,
) -> Result<Json<PaginatedResponse<WorkspaceResponse>>, AppError> {
    let workspaces = state.orchestrator.neo4j().list_workspaces().await?;

    let total = workspaces.len() as i64;
    let limit = query.validated_limit();
    let offset = query.offset;

    let items: Vec<WorkspaceResponse> = workspaces
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(WorkspaceResponse::from)
        .collect();

    Ok(Json(PaginatedResponse {
        items,
        total: total as usize,
        limit,
        offset,
        has_more: (offset + limit) < total as usize,
    }))
}

/// Create a new workspace
pub async fn create_workspace(
    State(state): State<OrchestratorState>,
    Json(req): Json<CreateWorkspaceRequest>,
) -> Result<(StatusCode, Json<WorkspaceResponse>), AppError> {
    let slug = req.slug.unwrap_or_else(|| {
        req.name
            .to_lowercase()
            .replace(' ', "-")
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '-')
            .collect()
    });

    // Validate slug format (whether explicit or auto-generated)
    validate_slug(&slug)?;

    // Check uniqueness
    if state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .is_some()
    {
        return Err(AppError::Conflict(format!(
            "Slug '{}' is already taken by another workspace",
            slug
        )));
    }

    let workspace = WorkspaceNode {
        id: Uuid::new_v4(),
        name: req.name,
        slug,
        description: req.description,
        created_at: chrono::Utc::now(),
        updated_at: None,
        metadata: req.metadata,
    };

    state.orchestrator.create_workspace(&workspace).await?;

    Ok((
        StatusCode::CREATED,
        Json(WorkspaceResponse::from(workspace)),
    ))
}

/// Get workspace by slug
pub async fn get_workspace(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<WorkspaceResponse>, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    Ok(Json(WorkspaceResponse::from(workspace)))
}

/// Update workspace
pub async fn update_workspace(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Json(req): Json<UpdateWorkspaceRequest>,
) -> Result<Json<WorkspaceResponse>, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    // Validate and check uniqueness if slug is being updated
    if let Some(ref new_slug) = req.slug {
        validate_slug(new_slug)?;

        // Check uniqueness: another workspace must not already use this slug
        if let Some(existing) = state
            .orchestrator
            .neo4j()
            .get_workspace_by_slug(new_slug)
            .await?
        {
            if existing.id != workspace.id {
                return Err(AppError::Conflict(format!(
                    "Slug '{}' is already taken by another workspace",
                    new_slug
                )));
            }
        }
    }

    state
        .orchestrator
        .update_workspace(
            workspace.id,
            req.name,
            req.description,
            req.metadata,
            req.slug,
        )
        .await?;

    let updated = state
        .orchestrator
        .neo4j()
        .get_workspace(workspace.id)
        .await?
        .unwrap();

    Ok(Json(WorkspaceResponse::from(updated)))
}

/// Delete workspace
pub async fn delete_workspace(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<StatusCode, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    state.orchestrator.delete_workspace(workspace.id).await?;

    Ok(StatusCode::NO_CONTENT)
}

/// Get workspace overview
pub async fn get_workspace_overview(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<WorkspaceOverviewResponse>, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    let projects = state
        .orchestrator
        .neo4j()
        .list_workspace_projects(workspace.id)
        .await?;

    let milestones = state
        .orchestrator
        .neo4j()
        .list_workspace_milestones(workspace.id)
        .await?;

    let resources = state
        .orchestrator
        .neo4j()
        .list_workspace_resources(workspace.id)
        .await?;

    let components = state
        .orchestrator
        .neo4j()
        .list_components(workspace.id)
        .await?;

    Ok(Json(WorkspaceOverviewResponse {
        workspace: WorkspaceResponse::from(workspace),
        projects: projects
            .into_iter()
            .map(|p| ProjectSummary {
                id: p.id.to_string(),
                name: p.name,
                slug: p.slug,
                root_path: p.root_path,
                created_at: p.created_at.to_rfc3339(),
            })
            .collect(),
        milestones: milestones
            .into_iter()
            .map(WorkspaceMilestoneResponse::from)
            .collect(),
        resources: resources.into_iter().map(ResourceResponse::from).collect(),
        components: components
            .into_iter()
            .map(ComponentResponse::from)
            .collect(),
    }))
}

// ============================================================================
// Workspace Project Handlers
// ============================================================================

#[derive(Deserialize)]
pub struct AddProjectRequest {
    pub project_id: String,
}

/// List projects in workspace
pub async fn list_workspace_projects(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<Vec<ProjectNode>>, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    let projects = state
        .orchestrator
        .neo4j()
        .list_workspace_projects(workspace.id)
        .await?;

    Ok(Json(projects))
}

/// Add project to workspace
pub async fn add_project_to_workspace(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Json(req): Json<AddProjectRequest>,
) -> Result<StatusCode, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    let project_id: Uuid = req
        .project_id
        .parse()
        .map_err(|_| AppError::BadRequest("Invalid project ID".to_string()))?;

    state
        .orchestrator
        .add_project_to_workspace(workspace.id, project_id)
        .await?;

    Ok(StatusCode::CREATED)
}

/// Remove project from workspace
pub async fn remove_project_from_workspace(
    State(state): State<OrchestratorState>,
    Path((slug, project_id)): Path<(String, String)>,
) -> Result<StatusCode, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    let project_id: Uuid = project_id
        .parse()
        .map_err(|_| AppError::BadRequest("Invalid project ID".to_string()))?;

    state
        .orchestrator
        .remove_project_from_workspace(workspace.id, project_id)
        .await?;

    Ok(StatusCode::NO_CONTENT)
}

// ============================================================================
// P2P Coupling Matrix (Biomimicry — inter-project influence field)
// ============================================================================

/// GET /api/workspaces/{slug}/coupling-matrix
///
/// Compute the coupling matrix between all projects in the workspace.
/// Returns NxN pairwise coupling entries with breakdown by signal.
pub async fn get_coupling_matrix(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let workspace = state
        .orchestrator
        .neo4j()
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    let start = std::time::Instant::now();
    let matrix = state
        .orchestrator
        .neo4j()
        .compute_coupling_matrix(workspace.id)
        .await
        .map_err(AppError::Internal)?;
    let elapsed_ms = start.elapsed().as_millis() as u64;

    Ok(Json(serde_json::json!({
        "workspace_id": matrix.workspace_id,
        "project_count": matrix.project_count,
        "entries": matrix.entries,
        "elapsed_ms": elapsed_ms,
    })))
}

// ============================================================================
// Workspace Intelligence — Graph & Summary (aggregated across all projects)
// ============================================================================

use super::graph_types::{
    parse_layers, GraphQuery, IntelligenceSummaryResponse, ProjectGraphMeta,
    ProjectIntelligenceSummary, WorkspaceGraphResponse, WorkspaceIntelligenceSummaryResponse,
};

/// GET /api/workspaces/{slug}/graph — Multi-layer graph aggregated across all workspace projects
pub async fn get_workspace_graph(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Query(params): Query<GraphQuery>,
) -> Result<impl IntoResponse, AppError> {
    let neo4j = state.orchestrator.neo4j_arc();

    let workspace = neo4j
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    let projects = neo4j.list_workspace_projects(workspace.id).await?;

    let requested_layers = parse_layers(&params.layers);
    let sync = super::graph_sync::SyncParams::from_query(&params)?;
    let cursor = super::graph_sync::new_cursor();
    // Spending happens once per project: the total is `limit × #projects`.
    let limit = params.effective_workspace_limit();
    let live: Vec<_> = match state.chat_manager.as_ref() {
        Some(cm) => cm.live_session_snapshot().await.live.into_iter().collect(),
        None => Vec::new(),
    };

    // Build graph data for each project in parallel
    let graph_futures: Vec<_> = projects
        .iter()
        .map(|project| {
            let neo4j = neo4j.clone();
            let layers = requested_layers.clone();
            let community = params.community;
            let project = project.clone();
            let live = live.clone();
            async move {
                let result = super::graph_sync::project_graph_response(
                    &*neo4j, &project, &layers, limit, community, &live, &sync, cursor,
                )
                .await;
                (project, result)
            }
        })
        .collect();

    let results = futures::future::join_all(graph_futures).await;

    // Merge all project results
    let mut all_nodes = Vec::new();
    let mut all_edges = Vec::new();
    let mut all_communities = Vec::new();
    let mut merged_stats = std::collections::HashMap::new();
    let mut project_metas = Vec::new();
    let mut workspace_sync: Option<super::graph_sync::GraphSyncInfo> = None;

    for (project, result) in results {
        let (mut nodes, mut edges, mut communities, stats, project_sync) = match result {
            Ok(data) => (
                data.nodes,
                data.edges,
                data.communities,
                data.stats,
                data.sync,
            ),
            Err(e) => {
                tracing::warn!(project_slug = %project.slug, error = ?e, "Failed to build graph for project, skipping");
                continue;
            }
        };

        let project_slug = &project.slug;
        let project_name = &project.name;

        if let Some(info) = project_sync {
            let ws = workspace_sync.get_or_insert_with(|| super::graph_sync::GraphSyncInfo {
                synced_at: info.synced_at.clone(),
                since: info.since.clone(),
                ..Default::default()
            });
            ws.untracked_nodes += info.untracked_nodes;
            if let Some(t) = info.deletions_tracked {
                ws.deletions_tracked = Some(ws.deletions_tracked.unwrap_or(true) && t);
            }
            if let Some(dn) = info.deleted_nodes {
                ws.deleted_nodes
                    .get_or_insert_with(Vec::new)
                    .extend(dn.into_iter().map(|mut d| {
                        d.id = format!("{}::{}", project_slug, d.id);
                        d
                    }));
            }
            if let Some(de) = info.deleted_edges {
                ws.deleted_edges
                    .get_or_insert_with(Vec::new)
                    .extend(de.into_iter().map(|mut d| {
                        d.source = format!("{}::{}", project_slug, d.source);
                        d.target = format!("{}::{}", project_slug, d.target);
                        d
                    }));
            }
        }

        // Prefix node IDs with project slug to avoid collisions
        for node in &mut nodes {
            node.id = format!("{}::{}", project_slug, node.id);
            // Add project info to attributes
            let mut attrs = node.attributes.take().unwrap_or(serde_json::json!({}));
            if let Some(obj) = attrs.as_object_mut() {
                obj.insert("project_slug".to_string(), serde_json::json!(project_slug));
                obj.insert("project_name".to_string(), serde_json::json!(project_name));
            }
            node.attributes = Some(attrs);
        }

        // Prefix edge source/target IDs
        for edge in &mut edges {
            edge.source = format!("{}::{}", project_slug, edge.source);
            edge.target = format!("{}::{}", project_slug, edge.target);
        }

        // Prefix community key_files
        for community in &mut communities {
            community.key_files = community
                .key_files
                .iter()
                .map(|f| format!("{}::{}", project_slug, f))
                .collect();
        }

        let node_count = nodes.len();
        let edge_count = edges.len();

        project_metas.push(ProjectGraphMeta {
            id: project.id.to_string(),
            name: project_name.clone(),
            slug: project_slug.clone(),
            node_count,
            edge_count,
        });

        all_nodes.extend(nodes);
        all_edges.extend(edges);
        all_communities.extend(communities);

        // Merge stats (sum per layer)
        for (layer, layer_stats) in stats {
            let entry = merged_stats
                .entry(layer)
                .or_insert(super::graph_types::LayerStats { nodes: 0, edges: 0 });
            entry.nodes += layer_stats.nodes;
            entry.edges += layer_stats.edges;
        }
    }

    if sync.is_active() && workspace_sync.is_none() {
        workspace_sync = Some(super::graph_sync::GraphSyncInfo {
            synced_at: super::graph_sync::format_cursor(cursor),
            since: sync.since.map(super::graph_sync::format_cursor),
            ..Default::default()
        });
    }

    Ok((
        [(
            super::graph_sync::SYNCED_AT_HEADER,
            super::graph_sync::format_cursor(cursor),
        )],
        Json(WorkspaceGraphResponse {
            projects: project_metas,
            nodes: all_nodes,
            edges: all_edges,
            communities: all_communities,
            stats: merged_stats,
            cross_project_edges: Vec::new(), // Future: detect cross-project links
            sync: workspace_sync,
        }),
    ))
}

// ============================================================================
// Workspace intelligence summary — admission control and cache
// ============================================================================

/// How many projects the workspace intelligence summary may process at once.
///
/// Each project fires 14 queries concurrently (see `build_intelligence_summary`),
/// and the Neo4j pool holds `NEO4J_MAX_CONNECTIONS` (50 by default). What matters
/// is the product of the two, because every one of those queries holds a pool
/// connection: an unbounded `join_all` asked a 12-project workspace for ~170
/// connections at once, starved the pool, and made every other request —
/// `/auth/refresh`, `/health`, the Claude Code hooks — wait tens of seconds for a
/// free connection (measured 2026-10-31: 57 s on `/auth/refresh` while Neo4j
/// itself answered in 5 ms). Raising the pool does not fix it: the demand grows
/// with the number of projects, the pool is fixed.
///
/// With the default of 3, the fan-out never holds more than 3 × 14 = 42 of the
/// 50 connections, so the rest of the server keeps 8 connections whatever the
/// size of the workspace. Override with `WORKSPACE_INTELLIGENCE_CONCURRENCY`.
fn workspace_intelligence_concurrency() -> usize {
    std::env::var("WORKSPACE_INTELLIGENCE_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(3)
}

/// A cached workspace intelligence summary and the instant it was computed.
struct CachedIntelligence {
    computed_at: std::time::Instant,
    response: WorkspaceIntelligenceSummaryResponse,
}

/// Process-local cache for the workspace intelligence summary.
///
/// The overview page asks for this summary on every load, and building it costs
/// the whole workspace (14 queries per project). Without a cache, a reload, a
/// client-side navigation or a second tab re-fires the entire fan-out — that is
/// the burst that starved the pool. A short TTL turns those into a map lookup
/// without pretending the numbers are real-time.
static INTELLIGENCE_CACHE: LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, CachedIntelligence>>,
> = LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// TTL of the cached summary, in seconds. `0` disables the cache entirely.
fn intelligence_cache_ttl() -> u64 {
    std::env::var("WORKSPACE_INTELLIGENCE_TTL_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(20)
}

/// Fresh cached summary for `slug`, if there is one.
///
/// The lock is taken and released without crossing an `.await`, and a poisoned
/// lock only means "no cache" — it must never turn a read into a 500.
fn cached_intelligence(
    slug: &str,
    ttl: std::time::Duration,
) -> Option<WorkspaceIntelligenceSummaryResponse> {
    if ttl.is_zero() {
        return None;
    }
    let cache = INTELLIGENCE_CACHE.lock().ok()?;
    let entry = cache.get(slug)?;
    (entry.computed_at.elapsed() < ttl).then(|| entry.response.clone())
}

/// Cache a freshly computed summary for `slug`.
fn store_intelligence(
    slug: &str,
    response: &WorkspaceIntelligenceSummaryResponse,
    ttl: std::time::Duration,
) {
    if ttl.is_zero() {
        return;
    }
    if let Ok(mut cache) = INTELLIGENCE_CACHE.lock() {
        // Bound the map: one entry per existing workspace is small, but a
        // long-lived server must not keep deleted workspaces forever.
        if cache.len() > 64 {
            cache.retain(|_, entry| entry.computed_at.elapsed() < ttl);
        }
        cache.insert(
            slug.to_string(),
            CachedIntelligence {
                computed_at: std::time::Instant::now(),
                response: response.clone(),
            },
        );
    }
}

#[cfg(test)]
mod intelligence_cache_tests {
    use super::*;

    #[test]
    fn zero_ttl_disables_the_cache() {
        // `WORKSPACE_INTELLIGENCE_TTL_SECS=0` must mean "always recompute", so an
        // operator can turn the cache off without rebuilding.
        assert!(cached_intelligence("any-slug", std::time::Duration::ZERO).is_none());
    }

    #[test]
    fn concurrency_is_never_zero() {
        // `buffered(0)` would never make progress; the helper must refuse it.
        assert!(workspace_intelligence_concurrency() >= 1);
    }
}

/// GET /api/workspaces/{slug}/intelligence/summary — Aggregated intelligence summary across all workspace projects
pub async fn get_workspace_intelligence_summary(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<WorkspaceIntelligenceSummaryResponse>, AppError> {
    // A reload within the TTL must not re-fire the whole workspace fan-out.
    let ttl = std::time::Duration::from_secs(intelligence_cache_ttl());
    if let Some(cached) = cached_intelligence(&slug, ttl) {
        return Ok(Json(cached));
    }

    let neo4j = state.orchestrator.neo4j_arc();

    let workspace = neo4j
        .get_workspace_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Workspace '{}' not found", slug)))?;

    let projects = neo4j.list_workspace_projects(workspace.id).await?;

    // Build the per-project summaries with BOUNDED concurrency.
    //
    // `buffered` (not `buffer_unordered`) keeps the projects in their original
    // order while never running more than `concurrency` of them at once, which
    // caps the number of pool connections this handler can check out. See
    // `workspace_intelligence_concurrency` for the arithmetic and for what an
    // unbounded `join_all` used to cost the rest of the server.
    let concurrency = workspace_intelligence_concurrency();
    let results: Vec<_> = futures::stream::iter(projects.into_iter().map(|project| {
        let neo4j = neo4j.clone();
        async move {
            let result = super::graph_types::build_intelligence_summary(&*neo4j, project.id).await;
            (project, result)
        }
    }))
    .buffered(concurrency)
    .collect()
    .await;

    let mut per_project = Vec::new();
    let mut total_files: i64 = 0;
    let mut total_functions: usize = 0;
    let mut total_communities: usize = 0;
    let mut all_hotspots = Vec::new();
    let mut total_orphans: usize = 0;
    let mut total_notes: usize = 0;
    let mut total_decisions: usize = 0;
    let mut total_stale: usize = 0;
    let mut merged_types: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut total_co_changed_pairs: usize = 0;
    let mut total_active_synapses: i64 = 0;
    let mut sum_energy: f64 = 0.0;
    let mut sum_weak_ratio: f64 = 0.0;
    let mut total_dead_notes: i64 = 0;
    let mut total_skills: usize = 0;
    let mut total_active_skills: usize = 0;
    let mut total_emerging_skills: usize = 0;
    let mut sum_cohesion: f64 = 0.0;
    let mut total_activations: i64 = 0;
    let mut total_protocols: usize = 0;
    let mut total_states: usize = 0;
    let mut total_transitions: usize = 0;
    let mut total_system_protocols: usize = 0;
    let mut total_business_protocols: usize = 0;
    let mut total_skill_linked: usize = 0;
    let mut pm_plans: usize = 0;
    let mut pm_tasks: usize = 0;
    let mut pm_tasks_completed: usize = 0;
    let mut pm_tasks_in_progress: usize = 0;
    let mut pm_steps: usize = 0;
    let mut pm_milestones: usize = 0;
    let mut pm_releases: usize = 0;
    let mut chat_sessions: usize = 0;
    let mut chat_messages: i64 = 0;
    let mut chat_cost: f64 = 0.0;
    let mut chat_discussed: usize = 0;
    let mut project_count: usize = 0;

    for (project, result) in results {
        let summary = match result {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(project_slug = %project.slug, error = ?e, "Failed to build summary for project, skipping");
                continue;
            }
        };

        per_project.push(ProjectIntelligenceSummary {
            project_id: project.id.to_string(),
            project_name: project.name.clone(),
            project_slug: project.slug.clone(),
            summary: summary.clone(),
        });

        // Aggregate
        total_files += summary.code.files;
        total_functions += summary.code.functions;
        total_communities += summary.code.communities;
        all_hotspots.extend(summary.code.hotspots);
        total_orphans += summary.code.orphans;

        total_notes += summary.knowledge.notes;
        total_decisions += summary.knowledge.decisions;
        total_stale += summary.knowledge.stale_count;
        for (k, v) in summary.knowledge.types_distribution {
            *merged_types.entry(k).or_insert(0) += v;
        }

        total_co_changed_pairs += summary.fabric.co_changed_pairs;

        total_active_synapses += summary.neural.active_synapses;
        sum_energy += summary.neural.avg_energy;
        sum_weak_ratio += summary.neural.weak_synapses_ratio;
        total_dead_notes += summary.neural.dead_notes_count;

        total_skills += summary.skills.total;
        total_active_skills += summary.skills.active;
        total_emerging_skills += summary.skills.emerging;
        sum_cohesion += summary.skills.avg_cohesion;
        total_activations += summary.skills.total_activations;

        total_protocols += summary.behavioral.protocols;
        total_states += summary.behavioral.states;
        total_transitions += summary.behavioral.transitions;
        total_system_protocols += summary.behavioral.system_protocols;
        total_business_protocols += summary.behavioral.business_protocols;
        total_skill_linked += summary.behavioral.skill_linked;

        if let Some(ref pm) = summary.pm {
            pm_plans += pm.plans;
            pm_tasks += pm.tasks;
            pm_tasks_completed += pm.tasks_completed;
            pm_tasks_in_progress += pm.tasks_in_progress;
            pm_steps += pm.steps;
            pm_milestones += pm.milestones;
            pm_releases += pm.releases;
        }
        if let Some(ref chat) = summary.chat {
            chat_sessions += chat.sessions;
            chat_messages += chat.total_messages;
            chat_cost += chat.total_cost_usd;
            chat_discussed += chat.discussed_entity_count;
        }

        project_count += 1;
    }

    // Sort hotspots by churn_score descending, take top 10
    all_hotspots.sort_by(|a, b| {
        b.churn_score
            .partial_cmp(&a.churn_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    all_hotspots.truncate(10);

    let avg_energy = if project_count > 0 {
        sum_energy / project_count as f64
    } else {
        0.0
    };
    let avg_weak_ratio = if project_count > 0 {
        sum_weak_ratio / project_count as f64
    } else {
        0.0
    };
    let avg_cohesion = if project_count > 0 {
        sum_cohesion / project_count as f64
    } else {
        0.0
    };

    let aggregated = IntelligenceSummaryResponse {
        code: super::graph_types::CodeLayerSummary {
            files: total_files,
            functions: total_functions,
            communities: total_communities,
            hotspots: all_hotspots,
            orphans: total_orphans,
        },
        knowledge: super::graph_types::KnowledgeLayerSummary {
            notes: total_notes,
            decisions: total_decisions,
            stale_count: total_stale,
            types_distribution: merged_types,
        },
        fabric: super::graph_types::FabricLayerSummary {
            co_changed_pairs: total_co_changed_pairs,
        },
        neural: super::graph_types::NeuralLayerSummary {
            active_synapses: total_active_synapses,
            avg_energy,
            weak_synapses_ratio: avg_weak_ratio,
            dead_notes_count: total_dead_notes,
        },
        skills: super::graph_types::SkillsLayerSummary {
            total: total_skills,
            active: total_active_skills,
            emerging: total_emerging_skills,
            avg_cohesion,
            total_activations,
        },
        behavioral: super::graph_types::BehavioralLayerSummary {
            protocols: total_protocols,
            states: total_states,
            transitions: total_transitions,
            system_protocols: total_system_protocols,
            business_protocols: total_business_protocols,
            skill_linked: total_skill_linked,
        },
        pm: if pm_plans > 0 || pm_tasks > 0 {
            Some(super::graph_types::PmLayerSummary {
                plans: pm_plans,
                tasks: pm_tasks,
                tasks_completed: pm_tasks_completed,
                tasks_in_progress: pm_tasks_in_progress,
                steps: pm_steps,
                milestones: pm_milestones,
                releases: pm_releases,
                completion_rate: if pm_tasks > 0 {
                    pm_tasks_completed as f64 / pm_tasks as f64
                } else {
                    0.0
                },
            })
        } else {
            None
        },
        chat: if chat_sessions > 0 {
            Some(super::graph_types::ChatLayerSummary {
                sessions: chat_sessions,
                total_messages: chat_messages,
                total_cost_usd: chat_cost,
                discussed_entity_count: chat_discussed,
            })
        } else {
            None
        },
    };

    let response = WorkspaceIntelligenceSummaryResponse {
        aggregated,
        per_project,
    };
    store_intelligence(&slug, &response, ttl);
    Ok(Json(response))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::handlers::ServerState;
    use crate::api::routes::create_router;
    use crate::neo4j::models::{MilestoneStatus, WorkspaceMilestoneNode};
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::notes::NoteType;
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::{
        mock_app_state, test_bearer_token, test_note, test_plan, test_project, test_task_titled,
        test_workspace,
    };
    use axum::body::Body;
    use axum::http::{Request, StatusCode as HttpStatus};
    use std::sync::Arc;
    use tower::ServiceExt;

    /// Create an authenticated GET request
    fn auth_get(uri: &str) -> Request<Body> {
        Request::builder()
            .uri(uri)
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap()
    }

    /// Build a test router with mock backends
    async fn test_app() -> axum::Router {
        test_app_with(mock_app_state()).await
    }

    /// Same router, on an already seeded mock store.
    ///
    /// Tests that need data to exist *before* the router is built (a workspace
    /// with projects, a milestone with tasks…) come through here instead of
    /// duplicating the `ServerState` boilerplate.
    async fn test_app_with(app_state: crate::AppState) -> axum::Router {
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

    /// Build a test router pre-seeded with workspace milestone + tasks
    async fn test_app_with_milestone_tasks() -> (axum::Router, Uuid, Uuid, Uuid) {
        let app_state = mock_app_state();

        // Create workspace
        let ws = test_workspace();
        app_state.neo4j.create_workspace(&ws).await.unwrap();

        // Create workspace milestone
        let milestone_id = Uuid::new_v4();
        let milestone = WorkspaceMilestoneNode {
            id: milestone_id,
            workspace_id: ws.id,
            title: "Test Milestone".to_string(),
            description: Some("Milestone for testing".to_string()),
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: chrono::Utc::now(),
            tags: vec!["test".to_string()],
        };
        app_state
            .neo4j
            .create_workspace_milestone(&milestone)
            .await
            .unwrap();

        // Create a plan (needed to create tasks)
        let plan = test_plan();
        app_state.neo4j.create_plan(&plan).await.unwrap();

        // Create two tasks and link them to the milestone
        let task1 = test_task_titled("Task Alpha");
        let task2 = test_task_titled("Task Beta");
        app_state.neo4j.create_task(plan.id, &task1).await.unwrap();
        app_state.neo4j.create_task(plan.id, &task2).await.unwrap();
        app_state
            .neo4j
            .add_task_to_workspace_milestone(milestone_id, task1.id)
            .await
            .unwrap();
        app_state
            .neo4j
            .add_task_to_workspace_milestone(milestone_id, task2.id)
            .await
            .unwrap();

        // Create a third task NOT linked to the milestone
        let task3 = test_task_titled("Task Gamma (not linked)");
        app_state.neo4j.create_task(plan.id, &task3).await.unwrap();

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
        (create_router(state), milestone_id, task1.id, task2.id)
    }

    #[tokio::test]
    async fn get_workspace_graph_with_incremental_params_returns_sync_info() {
        let app_state = mock_app_state();

        let ws = test_workspace();
        app_state.neo4j.create_workspace(&ws).await.unwrap();

        let project = test_project();
        app_state.neo4j.create_project(&project).await.unwrap();
        app_state
            .neo4j
            .add_project_to_workspace(ws.id, project.id)
            .await
            .unwrap();

        let note = test_note(project.id, NoteType::Observation, "n");
        app_state.neo4j.create_note(&note).await.unwrap();

        let app = test_app_with(app_state).await;

        let uri = format!(
            "/api/workspaces/{}/graph?layers=knowledge&include_deleted=true",
            ws.slug
        );
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);

        // The cursor always travels in the header, even when the body stays unchanged.
        assert!(
            resp.headers().get("x-graph-synced-at").is_some(),
            "the synced-at header carries the cursor"
        );

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // The sync info is flattened into the body (serde(flatten)), not under a `sync` key.
        assert!(
            json.get("synced_at").is_some(),
            "synced_at carries the cursor"
        );
        assert_eq!(
            json.get("deletions_tracked"),
            Some(&serde_json::json!(true)),
            "a first load with include_deleted tracks deletions from the start"
        );
    }

    // ====================================================================
    // GET /api/workspace-milestones/{id}/tasks
    // ====================================================================

    #[tokio::test]
    async fn test_list_workspace_milestone_tasks_returns_linked_tasks() {
        let (app, milestone_id, task1_id, task2_id) = test_app_with_milestone_tasks().await;
        let uri = format!("/api/workspace-milestones/{}/tasks", milestone_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let tasks: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();

        // Should return exactly 2 linked tasks, not the unlinked one
        assert_eq!(tasks.len(), 2);
        let ids: Vec<String> = tasks
            .iter()
            .map(|t| t["id"].as_str().unwrap().to_string())
            .collect();
        assert!(ids.contains(&task1_id.to_string()));
        assert!(ids.contains(&task2_id.to_string()));
    }

    #[tokio::test]
    async fn test_list_workspace_milestone_tasks_empty_milestone() {
        let app = test_app().await;
        // Use a random UUID for a milestone with no tasks
        let milestone_id = Uuid::new_v4();
        let uri = format!("/api/workspace-milestones/{}/tasks", milestone_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let tasks: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
        assert!(tasks.is_empty());
    }

    #[tokio::test]
    async fn test_list_workspace_milestone_tasks_invalid_id() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/workspace-milestones/not-a-uuid/tasks"))
            .await
            .unwrap();

        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_list_workspace_milestone_tasks_response_contains_task_fields() {
        let (app, milestone_id, _, _) = test_app_with_milestone_tasks().await;
        let uri = format!("/api/workspace-milestones/{}/tasks", milestone_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let tasks: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();

        // Verify task structure includes expected fields (now returns TaskWithPlan)
        for task in &tasks {
            assert!(task["id"].is_string());
            assert!(task["description"].is_string());
            assert!(task["status"].is_string());
            assert!(task.get("created_at").is_some());
            // TaskWithPlan adds plan_id and plan_title
            assert!(task["plan_id"].is_string());
            assert!(task["plan_title"].is_string());
        }
    }

    // ================================================================
    // Async CRUD integration tests (mock backends)
    // ================================================================

    fn auth_post_json(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", test_bearer_token())
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&body).unwrap()))
            .unwrap()
    }

    fn auth_delete(uri: &str) -> Request<Body> {
        Request::builder()
            .method("DELETE")
            .uri(uri)
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap()
    }

    async fn body_json(resp: axum::http::Response<Body>) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn test_list_workspaces_empty() {
        let app = test_app().await;
        let resp = app.oneshot(auth_get("/api/workspaces")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = body_json(resp).await;
        assert_eq!(json["total"], 0);
    }

    #[tokio::test]
    async fn test_create_workspace() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_post_json(
                "/api/workspaces",
                serde_json::json!({
                    "name": "Test Workspace",
                    "description": "A test workspace"
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::CREATED);
        let json = body_json(resp).await;
        assert_eq!(json["name"], "Test Workspace");
        assert!(!json["slug"].as_str().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_get_workspace() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        let slug = ws.slug.clone();
        app_state.neo4j.create_workspace(&ws).await.unwrap();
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
        let app = create_router(state);

        let resp = app
            .oneshot(auth_get(&format!("/api/workspaces/{}", slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = body_json(resp).await;
        assert_eq!(json["slug"], slug);
    }

    #[tokio::test]
    async fn test_get_workspace_not_found() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/workspaces/nonexistent"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_delete_workspace() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        let slug = ws.slug.clone();
        app_state.neo4j.create_workspace(&ws).await.unwrap();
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
        let app = create_router(state);

        let resp = app
            .oneshot(auth_delete(&format!("/api/workspaces/{}", slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
    }

    #[tokio::test]
    async fn test_get_workspace_overview() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        let slug = ws.slug.clone();
        app_state.neo4j.create_workspace(&ws).await.unwrap();
        // Add a project so the ProjectSummary mapping (incl. root_path) is exercised
        let project = crate::test_helpers::test_project();
        app_state.neo4j.create_project(&project).await.unwrap();
        app_state
            .neo4j
            .add_project_to_workspace(ws.id, project.id)
            .await
            .unwrap();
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
        let app = create_router(state);

        let resp = app
            .oneshot(auth_get(&format!("/api/workspaces/{}/overview", slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let projects = json["projects"].as_array().unwrap();
        assert_eq!(projects.len(), 1);
        assert!(projects[0].get("root_path").is_some());
    }

    #[tokio::test]
    async fn test_list_resources_empty() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        let slug = ws.slug.clone();
        app_state.neo4j.create_workspace(&ws).await.unwrap();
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
        let app = create_router(state);

        let resp = app
            .oneshot(auth_get(&format!("/api/workspaces/{}/resources", slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = body_json(resp).await;
        assert!(json.as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_list_components_empty() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        let slug = ws.slug.clone();
        app_state.neo4j.create_workspace(&ws).await.unwrap();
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
        let app = create_router(state);

        let resp = app
            .oneshot(auth_get(&format!("/api/workspaces/{}/components", slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = body_json(resp).await;
        assert!(json.as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_get_workspace_topology() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        let slug = ws.slug.clone();
        app_state.neo4j.create_workspace(&ws).await.unwrap();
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
        let app = create_router(state);

        let resp = app
            .oneshot(auth_get(&format!("/api/workspaces/{}/topology", slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    #[tokio::test]
    async fn test_list_workspace_milestones_empty() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        let slug = ws.slug.clone();
        app_state.neo4j.create_workspace(&ws).await.unwrap();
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
        let app = create_router(state);

        let resp = app
            .oneshot(auth_get(&format!("/api/workspaces/{}/milestones", slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = body_json(resp).await;
        assert_eq!(json["total"], 0);
    }

    // ========================================================================
    // Slug validation tests
    // ========================================================================

    #[test]
    fn test_validate_slug_valid() {
        // Basic valid slugs
        assert!(validate_slug("my-workspace").is_ok());
        assert!(validate_slug("ab").is_ok());
        assert!(validate_slug("a1").is_ok());
        assert!(validate_slug("test-workspace-123").is_ok());
        assert!(validate_slug("my-long-workspace-name-with-many-parts").is_ok());
        assert!(validate_slug("a0").is_ok());
        assert!(validate_slug("00").is_ok());
    }

    #[test]
    fn test_validate_slug_invalid_format() {
        // Too short
        assert!(validate_slug("a").is_err());
        assert!(validate_slug("").is_err());

        // Leading/trailing hyphens
        assert!(validate_slug("-bad").is_err());
        assert!(validate_slug("bad-").is_err());
        assert!(validate_slug("-bad-").is_err());

        // Uppercase
        assert!(validate_slug("My-Workspace").is_err());
        assert!(validate_slug("UPPER").is_err());

        // Spaces and special characters
        assert!(validate_slug("my workspace").is_err());
        assert!(validate_slug("my_workspace").is_err());
        assert!(validate_slug("my.workspace").is_err());
        assert!(validate_slug("my@workspace").is_err());
        assert!(validate_slug("my/workspace").is_err());

        // Too long (65 chars)
        let long_slug = format!("a{}", "b".repeat(64));
        assert!(validate_slug(&long_slug).is_err());
    }

    #[tokio::test]
    async fn test_workspace_slug_update_valid() {
        let app_state = mock_app_state();
        let ws = test_workspace(); // slug = "test-workspace"
        app_state.neo4j.create_workspace(&ws).await.unwrap();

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
        let app = create_router(state);

        // Update with a valid new slug
        let req = Request::builder()
            .method("PATCH")
            .uri("/api/workspaces/test-workspace")
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(r#"{"slug": "new-slug"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = body_json(resp).await;
        assert_eq!(json["slug"], "new-slug");
    }

    #[tokio::test]
    async fn test_workspace_slug_update_invalid_format_400() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        app_state.neo4j.create_workspace(&ws).await.unwrap();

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
        let app = create_router(state);

        // Try invalid slug (uppercase + spaces)
        let req = Request::builder()
            .method("PATCH")
            .uri("/api/workspaces/test-workspace")
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(r#"{"slug": "My Workspace!"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_workspace_slug_update_too_short_400() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        app_state.neo4j.create_workspace(&ws).await.unwrap();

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
        let app = create_router(state);

        // Try single-char slug
        let req = Request::builder()
            .method("PATCH")
            .uri("/api/workspaces/test-workspace")
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(r#"{"slug": "a"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_workspace_slug_update_leading_hyphen_400() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        app_state.neo4j.create_workspace(&ws).await.unwrap();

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
        let app = create_router(state);

        let req = Request::builder()
            .method("PATCH")
            .uri("/api/workspaces/test-workspace")
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(r#"{"slug": "-bad"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_workspace_slug_duplicate_409() {
        let app_state = mock_app_state();

        // Create two workspaces
        let ws1 = test_workspace(); // slug = "test-workspace"
        app_state.neo4j.create_workspace(&ws1).await.unwrap();

        let mut ws2 = test_workspace();
        ws2.id = Uuid::new_v4();
        ws2.slug = "other-workspace".to_string();
        ws2.name = "Other Workspace".to_string();
        app_state.neo4j.create_workspace(&ws2).await.unwrap();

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
        let app = create_router(state);

        // Try to rename ws2's slug to ws1's slug → 409
        let req = Request::builder()
            .method("PATCH")
            .uri("/api/workspaces/other-workspace")
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(r#"{"slug": "test-workspace"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::CONFLICT);
    }

    #[tokio::test]
    async fn test_workspace_slug_update_same_slug_ok() {
        let app_state = mock_app_state();
        let ws = test_workspace();
        app_state.neo4j.create_workspace(&ws).await.unwrap();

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
        let app = create_router(state);

        // Update with the same slug should succeed (not a conflict with itself)
        let req = Request::builder()
            .method("PATCH")
            .uri("/api/workspaces/test-workspace")
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(r#"{"slug": "test-workspace"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    // ================================================================
    // couac2: PATCH on an unknown id must answer 404, not a silent 204
    // ================================================================

    fn auth_patch_json(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("PATCH")
            .uri(uri)
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    }

    /// Create a workspace through the API and return its slug.
    async fn create_ws_via_api(app: &axum::Router) -> String {
        let resp = app
            .clone()
            .oneshot(auth_post_json(
                "/api/workspaces",
                serde_json::json!({"name": "Couac2 WS"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::CREATED);
        body_json(resp).await["slug"].as_str().unwrap().to_string()
    }

    #[tokio::test]
    async fn test_patch_component_unknown_id_returns_404() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/components/{}", Uuid::new_v4()),
                serde_json::json!({"name": "ghost"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_patch_component_unknown_id_empty_body_returns_404() {
        // No field to set used to early-return Ok -> 204 without even
        // checking that the component exists.
        let app = test_app().await;
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/components/{}", Uuid::new_v4()),
                serde_json::json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_patch_component_existing_returns_204_and_writes() {
        let app = test_app().await;
        let slug = create_ws_via_api(&app).await;
        let resp = app
            .clone()
            .oneshot(auth_post_json(
                &format!("/api/workspaces/{}/components", slug),
                serde_json::json!({"name": "api", "component_type": "service"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::CREATED);
        let id = body_json(resp).await["id"].as_str().unwrap().to_string();

        let resp = app
            .clone()
            .oneshot(auth_patch_json(
                &format!("/api/components/{}", id),
                serde_json::json!({"name": "api-v2"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);

        let resp = app
            .oneshot(auth_get(&format!("/api/components/{}", id)))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        assert_eq!(body_json(resp).await["name"], "api-v2");
    }

    #[tokio::test]
    async fn test_patch_resource_unknown_id_returns_404() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/resources/{}", Uuid::new_v4()),
                serde_json::json!({"name": "ghost"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_patch_resource_existing_returns_204() {
        let app = test_app().await;
        let slug = create_ws_via_api(&app).await;
        let resp = app
            .clone()
            .oneshot(auth_post_json(
                &format!("/api/workspaces/{}/resources", slug),
                serde_json::json!({
                    "name": "spec",
                    "resource_type": "api_contract",
                    "file_path": "api.yaml"
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::CREATED);
        let id = body_json(resp).await["id"].as_str().unwrap().to_string();

        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/resources/{}", id),
                serde_json::json!({"version": "2.0"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
    }

    #[tokio::test]
    async fn test_patch_workspace_milestone_unknown_id_returns_404_not_panic() {
        // Before couac2 the handler did get_workspace_milestone(id).unwrap()
        // after the silent update: an unknown id panicked the request task.
        let app = test_app().await;
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/workspace-milestones/{}", Uuid::new_v4()),
                serde_json::json!({"title": "ghost"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_patch_workspace_milestone_existing_returns_200() {
        let (app, milestone_id, _, _) = test_app_with_milestone_tasks().await;
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/workspace-milestones/{}", milestone_id),
                serde_json::json!({"title": "renamed"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        assert_eq!(body_json(resp).await["title"], "renamed");
    }
    /// The overview page mounts this summary on every load, and computing it runs
    /// the whole workspace fan-out (14 queries per project). That recomputation is
    /// exactly what starved the Neo4j pool and made `/auth/refresh` wait 57 s, so
    /// the second call inside the TTL must be answered from the cache: a project
    /// added between the two calls does not appear, which is what proves the
    /// fan-out did NOT run again.
    #[tokio::test]
    async fn workspace_intelligence_summary_is_cached_within_the_ttl() {
        let app_state = mock_app_state();

        // A slug of its own: the cache is a process-wide static keyed by slug,
        // and tests run in parallel.
        let mut ws = test_workspace();
        ws.slug = format!("intel-cache-{}", Uuid::new_v4());
        app_state.neo4j.create_workspace(&ws).await.unwrap();

        let first_project = test_project();
        app_state
            .neo4j
            .create_project(&first_project)
            .await
            .unwrap();
        app_state
            .neo4j
            .add_project_to_workspace(ws.id, first_project.id)
            .await
            .unwrap();

        let (app, first_body) = {
            let app = test_app_with(app_state.clone()).await;
            let uri = format!("/api/workspaces/{}/intelligence/summary", ws.slug);
            let resp = app.clone().oneshot(auth_get(&uri)).await.unwrap();
            assert_eq!(resp.status(), HttpStatus::OK);
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                json["per_project"].as_array().map(|a| a.len()),
                Some(1),
                "the summary must report the one project of the workspace"
            );
            (app, json)
        };

        // A project joined the workspace after the summary was computed.
        let second_project = test_project();
        app_state
            .neo4j
            .create_project(&second_project)
            .await
            .unwrap();
        app_state
            .neo4j
            .add_project_to_workspace(ws.id, second_project.id)
            .await
            .unwrap();

        let uri = format!("/api/workspaces/{}/intelligence/summary", ws.slug);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let second_body: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(
            second_body, first_body,
            "within the TTL the summary comes from the cache: the fan-out did not run again"
        );
    }
}
