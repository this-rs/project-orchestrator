//! Project API handlers
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::api::{PaginatedResponse, PaginationParams, SearchFilter};
use crate::events::{EntityType, EventEmitter};
use crate::neo4j::models::{ProjectNode, ProjectProfile};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

use crate::expand_tilde;

use super::graph_types::{parse_layers, GraphQuery, IntelligenceSummaryResponse};
use super::handlers::{AppError, OrchestratorState};

// ============================================================================
// Request/Response types
// ============================================================================

#[derive(Deserialize)]
pub struct CreateProjectRequest {
    pub name: String,
    pub slug: Option<String>,
    /// Codebase directory. Optional: a `work` project has none.
    #[serde(default)]
    pub root_path: Option<String>,
    pub description: Option<String>,
    /// `software` (default) or `work`.
    #[serde(default)]
    pub profile: Option<ProjectProfile>,
}

#[derive(Serialize)]
pub struct ProjectResponse {
    pub id: String,
    pub name: String,
    pub slug: String,
    /// `null` when the project has no codebase.
    pub root_path: Option<String>,
    pub profile: ProjectProfile,
    pub description: Option<String>,
    pub created_at: String,
    pub last_synced: Option<String>,
    pub file_count: usize,
    pub plan_count: usize,
}

impl ProjectResponse {
    fn from_node(project: &ProjectNode, file_count: usize, plan_count: usize) -> Self {
        Self {
            id: project.id.to_string(),
            name: project.name.clone(),
            slug: project.slug.clone(),
            root_path: project.root_path_opt().map(str::to_string),
            profile: project.profile,
            description: project.description.clone(),
            created_at: project.created_at.to_rfc3339(),
            last_synced: project.last_synced.map(|dt| dt.to_rfc3339()),
            file_count,
            plan_count,
        }
    }
}

#[derive(Serialize)]
pub struct ProjectListResponse {
    pub projects: Vec<ProjectResponse>,
    pub total: usize,
}

// ============================================================================
// Handlers
// ============================================================================

/// Query parameters for listing projects
#[derive(Debug, Deserialize, Default)]
pub struct ProjectsListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub search_filter: SearchFilter,
}

/// List all projects with optional pagination and search
pub async fn list_projects(
    State(state): State<OrchestratorState>,
    Query(query): Query<ProjectsListQuery>,
) -> Result<Json<PaginatedResponse<ProjectResponse>>, AppError> {
    query.pagination.validate().map_err(AppError::BadRequest)?;

    let (projects, total) = state
        .orchestrator
        .neo4j()
        .list_projects_filtered(
            query.search_filter.search.as_deref(),
            query.pagination.validated_limit(),
            query.pagination.offset,
            query.pagination.sort_by.as_deref(),
            &query.pagination.sort_order,
        )
        .await?;

    let mut responses = Vec::new();
    for project in &projects {
        // A refusal must not become 0: 0 files and "cannot count" are two
        // different answers, and the second one hides a hole in the portage.
        let file_count = state
            .orchestrator
            .neo4j()
            .count_project_files(project.id)
            .await?;
        let plan_count = state
            .orchestrator
            .neo4j()
            .count_project_plans(project.id)
            .await?;

        responses.push(ProjectResponse::from_node(
            project,
            file_count as usize,
            plan_count as usize,
        ));
    }

    Ok(Json(PaginatedResponse::new(
        responses,
        total,
        query.pagination.validated_limit(),
        query.pagination.offset,
    )))
}

/// Create a new project
pub async fn create_project(
    State(state): State<OrchestratorState>,
    Json(req): Json<CreateProjectRequest>,
) -> Result<Json<ProjectResponse>, AppError> {
    // Generate slug from name if not provided
    let slug = req.slug.unwrap_or_else(|| slugify(&req.name));

    // Check if slug already exists
    if state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&slug)
        .await?
        .is_some()
    {
        return Err(AppError::BadRequest(format!(
            "Project with slug '{}' already exists",
            slug
        )));
    }

    let project = ProjectNode {
        id: Uuid::new_v4(),
        name: req.name,
        slug: slug.clone(),
        root_path: req
            .root_path
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(expand_tilde)
            .unwrap_or_default(),
        description: req.description,
        created_at: chrono::Utc::now(),
        last_synced: None,
        analytics_computed_at: None,
        last_co_change_computed_at: None,
        default_note_energy: None,
        scaffolding_override: None,
        sharing_policy: None,
        watch_enabled: true,
        profile: req.profile.unwrap_or_default(),
    };

    state.orchestrator.create_project(&project).await?;
    // Auto-registration on the file watcher is handled by the ProjectWatcherBridge
    // which listens to CrudEvent::Created events emitted by the orchestrator.

    // Seed the default behavioural protocols (the session-lifecycle navigation
    // ritual: warm-up -> reason -> act -> feedback) so EVERY project — including
    // fresh installs — gets it without any external seed script. Idempotent,
    // best-effort, non-blocking.
    {
        let neo4j = state.orchestrator.neo4j_arc();
        let pid = project.id;
        tokio::spawn(async move {
            if let Err(e) =
                crate::protocol::seed_runner::ensure_default_protocols(neo4j.as_ref(), pid).await
            {
                tracing::warn!(project_id = %pid, error = %e, "Failed to seed default protocols for new project");
            }
        });
    }

    Ok(Json(ProjectResponse::from_node(&project, 0, 0)))
}

/// Get a project by slug
pub async fn get_project(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<ProjectResponse>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", slug)))?;

    // Same rule as the list route: a refusal is an error, not a 0.
    let file_count = state
        .orchestrator
        .neo4j()
        .count_project_files(project.id)
        .await?;
    let plan_count = state
        .orchestrator
        .neo4j()
        .count_project_plans(project.id)
        .await?;

    Ok(Json(ProjectResponse::from_node(
        &project,
        file_count as usize,
        plan_count as usize,
    )))
}

/// Request to update a project
#[derive(Deserialize)]
pub struct UpdateProjectRequest {
    pub name: Option<String>,
    pub description: Option<Option<String>>,
    /// Set the codebase directory; an empty string clears it.
    pub root_path: Option<String>,
    pub profile: Option<ProjectProfile>,
}

/// Update a project
pub async fn update_project(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Json(req): Json<UpdateProjectRequest>,
) -> Result<StatusCode, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", slug)))?;

    // Use orchestrator.update_project() instead of neo4j() directly so that
    // a CrudEvent::Updated is emitted — the ProjectWatcherBridge listens for
    // root_path changes to re-register the project on the file watcher.
    state
        .orchestrator
        .update_project(
            project.id,
            req.name,
            req.description,
            req.root_path.map(|p| {
                let p = p.trim();
                if p.is_empty() {
                    String::new()
                } else {
                    expand_tilde(p)
                }
            }),
            req.profile,
        )
        .await?;

    Ok(StatusCode::NO_CONTENT)
}

/// Delete a project
pub async fn delete_project(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<StatusCode, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", slug)))?;

    // Auto-unregistration from the file watcher is handled by the ProjectWatcherBridge
    // which listens to CrudEvent::Deleted events emitted by the orchestrator.
    state.orchestrator.delete_project(project.id).await?;

    Ok(StatusCode::NO_CONTENT)
}

/// Sync a project's codebase
#[derive(Serialize)]
pub struct SyncProjectResponse {
    pub files_synced: usize,
    pub files_skipped: usize,
    pub files_deleted: usize,
    pub symbols_deleted: usize,
    pub errors: usize,
    /// Set when nothing was synced on purpose (e.g. the project has no root path).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

/// Query parameters for sync_project
#[derive(Debug, Deserialize, Default)]
pub struct SyncProjectQuery {
    pub force: Option<bool>,
}

pub async fn sync_project(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Query(query): Query<SyncProjectQuery>,
) -> Result<Json<SyncProjectResponse>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", slug)))?;

    // A project with no codebase (a `work` profile, or one not yet bound to a
    // checkout) has nothing to index: report that instead of failing.
    let Some(expanded) = project.expanded_root_path() else {
        return Ok(Json(SyncProjectResponse {
            files_synced: 0,
            files_skipped: 0,
            files_deleted: 0,
            symbols_deleted: 0,
            errors: 0,
            skipped_reason: Some("project has no root_path; nothing to sync".to_string()),
        }));
    };

    let is_first_sync = project.last_synced.is_none();
    let force = query.force.unwrap_or(false);
    let path = std::path::Path::new(&expanded);

    let sync_start = std::time::Instant::now();
    let result = state
        .orchestrator
        .sync_directory_for_project_with_options(path, Some(project.id), Some(&project.slug), force)
        .await?;
    let duration_ms = sync_start.elapsed().as_millis() as u64;

    // Update last_synced timestamp
    state
        .orchestrator
        .neo4j()
        .update_project_synced(project.id)
        .await?;

    // Emit CrudEvent(Project, Synced) after successful sync
    let project_id_str = project.id.to_string();
    state.event_bus.emit_synced(
        EntityType::Project,
        &project_id_str,
        serde_json::json!({
            "files_parsed": result.files_synced,
            "duration_ms": duration_ms,
            "is_first_sync": is_first_sync,
            "files_skipped": result.files_skipped,
            "files_deleted": result.files_deleted,
            "errors": result.errors,
        }),
        Some(project_id_str.clone()),
    );

    // Compute graph analytics (PageRank, communities, etc.) — best-effort, background
    state.orchestrator.spawn_analyze_project(project.id);

    // Refresh auto-built feature graphs in background (best-effort)
    state.orchestrator.spawn_refresh_feature_graphs(project.id);

    // Re-derive the architecture from the source tree (best-effort).
    // Attached to all three sync paths, which do not otherwise run the same
    // hooks: wiring it to only one would leave the topology stale depending on
    // what triggered the sync, which is the failure this whole thing removes.
    crate::architecture::sync::spawn_derive_architecture(
        state.orchestrator.neo4j_arc(),
        project.id,
    );

    // Spawn event-triggered protocol runs (post_sync)
    crate::protocol::hooks::spawn_event_triggered_protocols(
        state.orchestrator.neo4j_arc(),
        project.id,
        "post_sync",
        Some(state.event_bus.clone() as std::sync::Arc<dyn crate::events::EventEmitter>),
    );

    Ok(Json(SyncProjectResponse {
        files_synced: result.files_synced,
        files_skipped: result.files_skipped,
        files_deleted: result.files_deleted,
        symbols_deleted: result.symbols_deleted,
        errors: result.errors,
        skipped_reason: None,
    }))
}

/// Query parameters for list_project_plans
#[derive(Debug, Deserialize, Default)]
pub struct ProjectPlansQuery {
    pub status: Option<String>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

/// List plans for a project with optional status filter and pagination
pub async fn list_project_plans(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Query(query): Query<ProjectPlansQuery>,
) -> Result<Json<PaginatedResponse<crate::neo4j::models::PlanNode>>, AppError> {
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", slug)))?;

    let limit = query.limit.unwrap_or(50);
    let offset = query.offset.unwrap_or(0);
    let status_filter: Option<Vec<String>> = query
        .status
        .map(|s| s.split(',').map(|s| s.trim().to_string()).collect());

    let (plans, total) = state
        .orchestrator
        .neo4j()
        .list_plans_for_project(project.id, status_filter, limit, offset)
        .await?;

    Ok(Json(PaginatedResponse::new(plans, total, limit, offset)))
}

/// Search code in a project
#[derive(Deserialize)]
pub struct ProjectCodeSearchQuery {
    pub q: String,
    pub limit: Option<usize>,
    pub language: Option<String>,
}

pub async fn search_project_code(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    axum::extract::Query(query): axum::extract::Query<ProjectCodeSearchQuery>,
) -> Result<Json<Vec<crate::meilisearch::indexes::CodeDocument>>, AppError> {
    // Verify project exists
    let _project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project '{}' not found", slug)))?;

    let results = state
        .orchestrator
        .meili()
        .search_code_in_project(
            &query.q,
            query.limit.unwrap_or(10),
            query.language.as_deref(),
            Some(&slug),
        )
        .await?;

    Ok(Json(results))
}

// ============================================================================
// Graph Visualization Endpoint
// ============================================================================

/// GET /api/projects/:slug/graph — Multi-layer graph export for visualization
///
/// Returns a unified {nodes, edges, communities, stats} response.
/// Delegates to `build_project_graph_data()` in graph_types.rs.
pub async fn get_project_graph(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Query(params): Query<GraphQuery>,
) -> Result<impl IntoResponse, AppError> {
    let neo4j = state.orchestrator.neo4j();

    let project = neo4j
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;

    let requested_layers = parse_layers(&params.layers);
    // Clamped: `limit` is user input and this endpoint materialises every layer.
    let limit = params.effective_limit();

    let live: Vec<_> = match state.chat_manager.as_ref() {
        Some(cm) => cm.live_session_snapshot().await.live.into_iter().collect(),
        None => Vec::new(),
    };
    let sync = super::graph_sync::SyncParams::from_query(&params)?;
    let cursor = super::graph_sync::new_cursor();
    let body = super::graph_sync::project_graph_response(
        neo4j,
        &project,
        &requested_layers,
        limit,
        params.community,
        &live,
        &sync,
        cursor,
    )
    .await?;

    Ok((
        [(
            super::graph_sync::SYNCED_AT_HEADER,
            super::graph_sync::format_cursor(cursor),
        )],
        Json(body),
    ))
}

// ============================================================================
// Intelligence Summary endpoint
// ============================================================================

/// GET /api/projects/:slug/intelligence/summary
///
/// Returns an aggregated dashboard of intelligence metrics across all 6 layers.
/// Delegates to `build_intelligence_summary()` in graph_types.rs.
pub async fn get_intelligence_summary(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<IntelligenceSummaryResponse>, AppError> {
    let neo4j = state.orchestrator.neo4j();

    let project = neo4j
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;

    let summary = super::graph_types::build_intelligence_summary(neo4j, project.id).await?;

    Ok(Json(summary))
}

// ============================================================================
// Embeddings 2D projection (UMAP)
// ============================================================================

/// Query parameters for the embeddings projection endpoint
#[derive(Debug, Deserialize)]
pub struct ProjectionQuery {
    /// Projection dimensions: 2 (default) or 3
    pub dimensions: Option<usize>,
}

/// A point in the UMAP projection (note or decision)
#[derive(Serialize)]
pub struct ProjectionPoint {
    pub id: String,
    #[serde(rename = "type")]
    pub point_type: String,
    pub x: f64,
    pub y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z: Option<f64>,
    pub energy: f64,
    pub importance: String,
    pub tags: Vec<String>,
    pub content_preview: String,
}

/// A synapse edge between two notes
#[derive(Serialize)]
pub struct ProjectionSynapse {
    pub source: String,
    pub target: String,
    pub weight: f64,
}

/// A skill cluster with centroid coordinates
#[derive(Serialize)]
pub struct ProjectionSkill {
    pub id: String,
    pub name: String,
    pub member_ids: Vec<String>,
    pub centroid_x: f64,
    pub centroid_y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centroid_z: Option<f64>,
}

/// Response for GET /api/projects/:slug/embeddings/projection
#[derive(Serialize)]
pub struct EmbeddingsProjectionResponse {
    pub points: Vec<ProjectionPoint>,
    pub synapses: Vec<ProjectionSynapse>,
    pub skills: Vec<ProjectionSkill>,
    pub dimensions: usize,
    pub projection_dimensions: usize,
    pub method: String,
    /// Ceiling applied to the number of notes projected. Reported so a client can tell
    /// a small project from a truncated sample instead of guessing from `points.len()`.
    pub point_limit: usize,
}

/// Notes a projection shows, at most.
///
/// Every projected note carries a full vector: it is read as `f32` (768 × 4 B), copied
/// as `f64` for UMAP (768 × 8 B) and rows in the distance matrix. Unbounded, a project
/// of 20 000 notes meant ~60 MB stored plus a few hundred MB transients for a picture
/// that a canvas cannot render anyway.
pub const MAX_PROJECTION_POINTS: usize = 5_000;

/// Log that a projection was capped: a read that came back exactly at the limit may have
/// dropped notes, so the operator is told rather than shown a silently partial picture.
fn warn_if_projection_truncated(slug: &str, returned: usize, limit: usize) -> bool {
    let truncated = returned >= limit;
    if truncated {
        tracing::warn!(
            project = %slug,
            limit,
            "embeddings projection truncated: the project has more notes than the cap"
        );
    }
    truncated
}

/// GET /api/projects/:slug/embeddings/projection?dimensions=2|3
///
/// Projects note embeddings from high-dimensional space (768d) to 2D or 3D
/// using UMAP for visualization. Returns points, synapses, and skill clusters.
pub async fn get_embeddings_projection(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Query(query): Query<ProjectionQuery>,
) -> Result<Json<EmbeddingsProjectionResponse>, AppError> {
    let proj_dims = query.dimensions.unwrap_or(2);
    if proj_dims != 2 && proj_dims != 3 {
        return Err(AppError::BadRequest(
            "dimensions must be 2 or 3".to_string(),
        ));
    }
    let neo4j = state.orchestrator.neo4j();

    // 1. Resolve project
    let project = neo4j
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;
    let pid = project.id;

    // 2. Get note embeddings for the project, capped: a projection is a picture, and
    // every point carries a full vector (see MAX_PROJECTION_POINTS).
    let embedding_points = neo4j
        .get_note_embeddings_for_project(pid, MAX_PROJECTION_POINTS)
        .await?;
    warn_if_projection_truncated(&slug, embedding_points.len(), MAX_PROJECTION_POINTS);

    if embedding_points.is_empty() {
        return Ok(Json(EmbeddingsProjectionResponse {
            points: vec![],
            synapses: vec![],
            skills: vec![],
            dimensions: 0,
            projection_dimensions: proj_dims,
            method: "none".to_string(),
            point_limit: MAX_PROJECTION_POINTS,
        }));
    }

    // 3. Extract embeddings as Vec<Vec<f64>> for UMAP
    let embeddings_f64: Vec<Vec<f64>> = embedding_points
        .iter()
        .map(|p| p.embedding.iter().map(|&x| x as f64).collect())
        .collect();

    let dimensions = embeddings_f64.first().map(|v| v.len()).unwrap_or(0);

    // 4. Run UMAP projection (requires >= 4 points for n_neighbors=15)
    let circular_fallback = |n: usize, dims: usize| -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
                let mut coords = vec![angle.cos() * 10.0, angle.sin() * 10.0];
                if dims == 3 {
                    coords.push(0.0);
                }
                coords
            })
            .collect()
    };

    let projected = if embedding_points.len() < 4 {
        // Too few points for UMAP — use simple circular layout
        circular_fallback(embedding_points.len(), proj_dims)
    } else if proj_dims == 3 {
        match rag_umap::convert_to_3d(embeddings_f64) {
            Ok(coords) => coords,
            Err(e) => {
                tracing::warn!(
                    "UMAP 3D projection failed, falling back to circular layout: {}",
                    e
                );
                circular_fallback(embedding_points.len(), 3)
            }
        }
    } else {
        match rag_umap::convert_to_2d(embeddings_f64) {
            Ok(coords) => coords,
            Err(e) => {
                tracing::warn!(
                    "UMAP 2D projection failed, falling back to circular layout: {}",
                    e
                );
                circular_fallback(embedding_points.len(), 2)
            }
        }
    };

    // 4b. Validate UMAP output — NaN/Inf coordinates crash serde_json serialization (500)
    let projected = if projected
        .iter()
        .any(|coords| coords.iter().any(|c| !c.is_finite()))
    {
        tracing::warn!("UMAP produced NaN/Inf coordinates, falling back to circular layout");
        circular_fallback(embedding_points.len(), proj_dims)
    } else {
        projected
    };

    // 5. Build projection points
    let points: Vec<ProjectionPoint> = embedding_points
        .iter()
        .zip(projected.iter())
        .map(|(ep, coords)| ProjectionPoint {
            id: ep.id.to_string(),
            point_type: "note".to_string(),
            x: coords.first().copied().unwrap_or(0.0),
            y: coords.get(1).copied().unwrap_or(0.0),
            z: if proj_dims == 3 {
                Some(coords.get(2).copied().unwrap_or(0.0))
            } else {
                None
            },
            energy: ep.energy,
            importance: ep.importance.clone(),
            tags: ep.tags.clone(),
            content_preview: ep.content_preview.clone(),
        })
        .collect();

    // 6. Get synapses and skills in parallel
    let point_ids: HashSet<String> = points.iter().map(|p| p.id.clone()).collect();

    let (synapse_res, skills_res) = tokio::join!(
        neo4j.get_synapse_graph(pid, 0.0),
        neo4j.list_skills(Some(pid), None, 1000, 0),
    );

    // 7. Build synapses (filter to only include projected points)
    let synapses: Vec<ProjectionSynapse> = synapse_res
        .unwrap_or_default()
        .into_iter()
        .filter(|(src, tgt, _)| point_ids.contains(src) && point_ids.contains(tgt))
        .map(|(source, target, weight)| ProjectionSynapse {
            source,
            target,
            weight,
        })
        .collect();

    // 8. Build skills with centroids
    let id_to_coords: HashMap<String, (f64, f64, Option<f64>)> = points
        .iter()
        .map(|p| (p.id.clone(), (p.x, p.y, p.z)))
        .collect();

    let all_skills = skills_res.map(|(s, _)| s).unwrap_or_default();
    let mut skills = Vec::new();

    for skill in &all_skills {
        // Get member note IDs for this skill
        let members = neo4j.get_skill_members(skill.id).await;
        let member_notes = members.map(|(notes, _decs)| notes).unwrap_or_default();
        let member_ids: Vec<String> = member_notes
            .iter()
            .map(|n| n.id.to_string())
            .filter(|id| point_ids.contains(id))
            .collect();

        if member_ids.is_empty() {
            continue;
        }

        // Compute centroid from projected coordinates
        let (sum_x, sum_y, sum_z, count) = member_ids.iter().fold(
            (0.0_f64, 0.0_f64, 0.0_f64, 0usize),
            |(sx, sy, sz, c), id| {
                if let Some(&(x, y, z)) = id_to_coords.get(id) {
                    (sx + x, sy + y, sz + z.unwrap_or(0.0), c + 1)
                } else {
                    (sx, sy, sz, c)
                }
            },
        );

        let centroid_x = if count > 0 { sum_x / count as f64 } else { 0.0 };
        let centroid_y = if count > 0 { sum_y / count as f64 } else { 0.0 };
        let centroid_z = if proj_dims == 3 && count > 0 {
            Some(sum_z / count as f64)
        } else {
            None
        };

        skills.push(ProjectionSkill {
            id: skill.id.to_string(),
            name: skill.name.clone(),
            member_ids,
            centroid_x,
            centroid_y,
            centroid_z,
        });
    }

    Ok(Json(EmbeddingsProjectionResponse {
        points,
        synapses,
        skills,
        dimensions,
        projection_dimensions: proj_dims,
        method: if embedding_points.len() < 4 {
            "circular_fallback".to_string()
        } else {
            "umap".to_string()
        },
        point_limit: MAX_PROJECTION_POINTS,
    }))
}

// ============================================================================
// Utilities
// ============================================================================

/// Convert a name to a URL-safe slug
fn slugify(name: &str) -> String {
    name.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

/// The instance-level graph: what belongs to no project.
///
/// Composed from existing reads rather than a new query: a transverse note is a
/// note, a transverse skill is a skill. `MEASURED_IN` is counted from the
/// SYNAPSE links of each transverse skill's member notes to notes that belong to
/// a project — "where has this competence served", not "where is it mentioned".
pub async fn get_transverse_graph(
    State(state): State<OrchestratorState>,
) -> Result<Json<crate::api::graph_types::TransverseGraph>, AppError> {
    let graph = crate::api::graph_types::collect_transverse_graph(state.orchestrator.neo4j())
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(graph))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use std::sync::Arc;

    /// On obrain the file domain is refused by name (`src/obrain/code.rs`). A sync
    /// must then FAIL, visibly: an error answer, no `last_synced`, nothing indexed in
    /// Meilisearch — not a 200 that counts N "errors" and indexes files the graph will
    /// never hold.
    #[cfg(feature = "obrain-backend")]
    #[tokio::test]
    async fn a_sync_on_obrain_stops_on_the_named_refusal_before_meilisearch() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("main.rs"), "fn main() {}\n").unwrap();
        let graph = Arc::new(crate::obrain::ObrainGraphStore::open_temporary().unwrap());
        let meili = Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let mut app = crate::test_helpers::mock_app_state();
        app.neo4j = graph.clone();
        app.meili = meili.clone();
        let mut project = crate::test_helpers::test_project_named("obrain sync");
        project.root_path = dir.path().to_string_lossy().into_owned();
        graph.create_project(&project).await.unwrap();
        let state = crate::api::handlers::tests::mock_server_state_from(app).await;

        let answer = sync_project(
            State(state),
            Path(project.slug.clone()),
            Query(SyncProjectQuery::default()),
        )
        .await;
        let Err(AppError::Internal(err)) = answer else {
            panic!(
                "a sync on obrain must fail, got {:?}",
                answer.map(|j| j.0.files_synced)
            );
        };
        assert_eq!(
            err.chain()
                .find_map(|c| c.downcast_ref::<crate::obrain::NonPorte>())
                .copied(),
            Some(crate::obrain::NonPorte("CodeStore::batch_upsert_files")),
            "the refusal is named: {err:#}"
        );
        assert!(
            meili.code_documents.read().await.is_empty(),
            "nothing indexed in Meilisearch"
        );
        assert_eq!(
            graph
                .get_project(project.id)
                .await
                .unwrap()
                .unwrap()
                .last_synced,
            None,
            "last_synced not set"
        );
    }

    /// A count that cannot be read must not be displayed as 0. On obrain the file
    /// domain refuses by name (`src/obrain/code.rs`), so `count_project_files`
    /// answers a named refusal — and the list route must ANSWER IT, not render a
    /// project with "0 files" that hides a hole in the portage.
    ///
    /// Red without the fix: the route returned 200 with `file_count == 0`.
    #[cfg(feature = "obrain-backend")]
    #[tokio::test]
    async fn a_project_count_that_obrain_refuses_is_an_error_not_a_zero() {
        let graph = Arc::new(crate::obrain::ObrainGraphStore::open_temporary().unwrap());
        let mut app = crate::test_helpers::mock_app_state();
        app.neo4j = graph.clone();
        let project = crate::test_helpers::test_project_named("obrain counts");
        graph.create_project(&project).await.unwrap();
        let state = crate::api::handlers::tests::mock_server_state_from(app).await;

        let answer = list_projects(State(state), Query(ProjectsListQuery::default())).await;
        let Err(AppError::Internal(err)) = answer else {
            panic!("un comptage refusé doit être une erreur, jamais 0");
        };
        assert_eq!(
            err.chain()
                .find_map(|c| c.downcast_ref::<crate::obrain::NonPorte>())
                .copied(),
            Some(crate::obrain::NonPorte("CodeStore::count_project_files")),
            "le refus est nommé : {err:#}"
        );
    }

    #[test]
    fn test_slugify() {
        assert_eq!(slugify("My Project"), "my-project");
        assert_eq!(slugify("Test  Project!"), "test-project");
        assert_eq!(slugify("embryon-neural"), "embryon-neural");
        assert_eq!(slugify("Project 123"), "project-123");
    }

    #[test]
    fn test_update_project_request_all_fields() {
        let json = r#"{"name":"New Name","description":"New desc","root_path":"/new"}"#;
        let req: UpdateProjectRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.name, Some("New Name".to_string()));
        assert_eq!(req.description, Some(Some("New desc".to_string())));
        assert_eq!(req.root_path, Some("/new".to_string()));
    }

    #[test]
    fn test_update_project_request_empty() {
        let json = r#"{}"#;
        let req: UpdateProjectRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.name, None);
        assert_eq!(req.description, None);
        assert_eq!(req.root_path, None);
    }

    #[test]
    fn test_update_project_request_null_description() {
        // With default serde, null on Option<Option<String>> deserializes to None (absent)
        // To distinguish "field absent" from "field = null", a custom deserializer is needed
        let json = r#"{"description":null}"#;
        let req: UpdateProjectRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.description, None);
    }

    #[test]
    fn test_update_project_request_explicit_description() {
        // Explicit string value -> Some(Some("..."))
        let json = r#"{"description":"hello"}"#;
        let req: UpdateProjectRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.description, Some(Some("hello".to_string())));
    }

    #[test]
    fn test_update_project_request_only_name() {
        let json = r#"{"name":"Renamed"}"#;
        let req: UpdateProjectRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.name, Some("Renamed".to_string()));
        assert_eq!(req.description, None);
        assert_eq!(req.root_path, None);
    }

    // ====================================================================
    // Handler integration tests (axum + mock backends)
    // ====================================================================

    use axum::{
        body::Body,
        http::{Request, StatusCode as AxumStatus},
    };
    use tower::ServiceExt;

    use crate::api::handlers::ServerState;
    use crate::api::routes::create_router;
    use crate::neo4j::models::FileNode;
    use crate::orchestrator::watcher::FileWatcher;
    use crate::orchestrator::Orchestrator;
    use crate::test_helpers::{
        mock_app_state, test_auth_config, test_bearer_token, test_project_named,
    };

    /// Build a mock OrchestratorState for project handler tests
    async fn mock_server_state() -> super::OrchestratorState {
        let app_state = mock_app_state();
        let orchestrator = std::sync::Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = std::sync::Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        std::sync::Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: std::sync::Arc::new(crate::events::HybridEmitter::new(std::sync::Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: std::sync::Arc::new(crate::api::ws_auth::WsTicketStore::new()),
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
        })
    }

    fn authed_get(uri: &str) -> Request<Body> {
        Request::builder()
            .uri(uri)
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap()
    }

    fn authed_post(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn test_list_projects_empty() {
        let state = mock_server_state().await;
        let app = create_router(state);

        let resp = app.oneshot(authed_get("/api/projects")).await.unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["total"], 0);
        assert_eq!(json["items"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_list_projects_with_counts() {
        let app_state = mock_app_state();

        // Seed a project with files and plans
        let project = test_project_named("my-proj");
        app_state.neo4j.create_project(&project).await.unwrap();

        // Add 2 files
        for i in 0..2 {
            let path = format!("/tmp/my-proj/file_{}.rs", i);
            let file = FileNode {
                path: path.clone(),
                language: "rust".to_string(),
                hash: format!("h{}", i),
                last_parsed: chrono::Utc::now(),
                project_id: Some(project.id),
            };
            app_state.neo4j.upsert_file(&file).await.unwrap();
            app_state
                .neo4j
                .link_file_to_project(&path, project.id)
                .await
                .unwrap();
        }

        // Add 1 plan (Draft)
        let plan = crate::test_helpers::test_plan_for_project(project.id);
        app_state.neo4j.create_plan(&plan).await.unwrap();
        app_state
            .neo4j
            .link_plan_to_project(plan.id, project.id)
            .await
            .unwrap();

        let orchestrator = std::sync::Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = std::sync::Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let state = std::sync::Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: std::sync::Arc::new(crate::events::HybridEmitter::new(std::sync::Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: std::sync::Arc::new(crate::api::ws_auth::WsTicketStore::new()),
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

        let resp = app.oneshot(authed_get("/api/projects")).await.unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["total"], 1);
        let proj = &json["items"][0];
        assert_eq!(proj["file_count"], 2);
        assert_eq!(proj["plan_count"], 1);
    }

    #[tokio::test]
    async fn test_get_project_with_counts() {
        let app_state = mock_app_state();

        let project = test_project_named("detail-proj");
        app_state.neo4j.create_project(&project).await.unwrap();

        // Add 3 files
        for i in 0..3 {
            let path = format!("/tmp/detail-proj/f{}.rs", i);
            let file = FileNode {
                path: path.clone(),
                language: "rust".to_string(),
                hash: format!("d{}", i),
                last_parsed: chrono::Utc::now(),
                project_id: Some(project.id),
            };
            app_state.neo4j.upsert_file(&file).await.unwrap();
            app_state
                .neo4j
                .link_file_to_project(&path, project.id)
                .await
                .unwrap();
        }

        let orchestrator = std::sync::Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = std::sync::Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let state = std::sync::Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: std::sync::Arc::new(crate::events::HybridEmitter::new(std::sync::Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: std::sync::Arc::new(crate::api::ws_auth::WsTicketStore::new()),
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
            .oneshot(authed_get(&format!("/api/projects/{}", project.slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["file_count"], 3);
        assert_eq!(json["plan_count"], 0);
        assert_eq!(json["slug"], "detail-proj");
    }

    #[tokio::test]
    async fn test_get_project_not_found() {
        let state = mock_server_state().await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get("/api/projects/nonexistent"))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_create_project_handler() {
        let state = mock_server_state().await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_post(
                "/api/projects",
                serde_json::json!({
                    "name": "New Project",
                    "root_path": "/tmp/new-proj"
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["name"], "New Project");
        assert_eq!(json["slug"], "new-project");
        assert_eq!(json["file_count"], 0);
        assert_eq!(json["plan_count"], 0);
    }

    fn authed_patch(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("PATCH")
            .uri(uri)
            .header("content-type", "application/json")
            .header("authorization", test_bearer_token())
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    async fn json_of(resp: axum::response::Response) -> serde_json::Value {
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    #[tokio::test]
    async fn test_create_project_defaults_to_software_profile() {
        let state = mock_server_state().await;
        let resp = create_router(state)
            .oneshot(authed_post(
                "/api/projects",
                serde_json::json!({"name": "Code", "root_path": "/tmp/code"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);
        let json = json_of(resp).await;
        assert_eq!(json["profile"], "software");
        assert_eq!(json["root_path"], "/tmp/code");
    }

    #[tokio::test]
    async fn test_create_work_project_without_root_path() {
        let state = mock_server_state().await;
        let resp = create_router(state.clone())
            .oneshot(authed_post(
                "/api/projects",
                serde_json::json!({"name": "Q3 Marketing", "profile": "work"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);
        let json = json_of(resp).await;
        assert_eq!(json["profile"], "work");
        assert!(json["root_path"].is_null());

        // GET returns the same shape
        let resp = create_router(state.clone())
            .oneshot(authed_get("/api/projects/q3-marketing"))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);
        let json = json_of(resp).await;
        assert_eq!(json["profile"], "work");
        assert!(json["root_path"].is_null());

        // and so does the list
        let resp = create_router(state)
            .oneshot(authed_get("/api/projects"))
            .await
            .unwrap();
        let json = json_of(resp).await;
        assert_eq!(json["items"][0]["profile"], "work");
        assert!(json["items"][0]["root_path"].is_null());
    }

    #[tokio::test]
    async fn test_create_project_blank_root_path_is_none() {
        let state = mock_server_state().await;
        let resp = create_router(state)
            .oneshot(authed_post(
                "/api/projects",
                serde_json::json!({"name": "Blank", "root_path": "  ", "profile": "work"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);
        assert!(json_of(resp).await["root_path"].is_null());
    }

    #[tokio::test]
    async fn test_create_project_unknown_profile_rejected() {
        let state = mock_server_state().await;
        let resp = create_router(state)
            .oneshot(authed_post(
                "/api/projects",
                serde_json::json!({"name": "Bad", "profile": "hobby"}),
            ))
            .await
            .unwrap();
        assert!(resp.status().is_client_error());
    }

    #[tokio::test]
    async fn test_update_project_profile_and_root_path() {
        let state = mock_server_state().await;
        create_router(state.clone())
            .oneshot(authed_post(
                "/api/projects",
                serde_json::json!({"name": "Flip", "root_path": "/tmp/flip"}),
            ))
            .await
            .unwrap();

        let resp = create_router(state.clone())
            .oneshot(authed_patch(
                "/api/projects/flip",
                serde_json::json!({"profile": "work", "root_path": ""}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::NO_CONTENT);

        let json = json_of(
            create_router(state.clone())
                .oneshot(authed_get("/api/projects/flip"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(json["profile"], "work");
        assert!(json["root_path"].is_null());

        // A patch that omits both leaves them alone.
        create_router(state.clone())
            .oneshot(authed_patch(
                "/api/projects/flip",
                serde_json::json!({"name": "Flop"}),
            ))
            .await
            .unwrap();
        let json = json_of(
            create_router(state)
                .oneshot(authed_get("/api/projects/flip"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(json["profile"], "work");
        assert_eq!(json["name"], "Flop");
    }

    #[tokio::test]
    async fn test_sync_project_without_root_path_is_a_clean_skip() {
        let state = mock_server_state().await;
        create_router(state.clone())
            .oneshot(authed_post(
                "/api/projects",
                serde_json::json!({"name": "Docs Only", "profile": "work"}),
            ))
            .await
            .unwrap();

        let resp = create_router(state.clone())
            .oneshot(authed_post(
                "/api/projects/docs-only/sync",
                serde_json::json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);
        let json = json_of(resp).await;
        assert_eq!(json["files_synced"], 0);
        assert_eq!(json["errors"], 0);
        assert!(json["skipped_reason"]
            .as_str()
            .unwrap()
            .contains("root_path"));

        // last_synced stays unset: nothing was synced.
        let json = json_of(
            create_router(state)
                .oneshot(authed_get("/api/projects/docs-only"))
                .await
                .unwrap(),
        )
        .await;
        assert!(json["last_synced"].is_null());
    }

    #[tokio::test]
    async fn test_legacy_project_json_without_profile_is_software() {
        // Nodes and serialized payloads from before profiles existed.
        let mut v = serde_json::to_value(crate::test_helpers::test_project()).unwrap();
        let obj = v.as_object_mut().unwrap();
        obj.remove("profile");
        let p: ProjectNode = serde_json::from_value(v).unwrap();
        assert_eq!(p.profile, ProjectProfile::Software);

        // Missing or null root_path both mean "none".
        let mut v = serde_json::to_value(crate::test_helpers::test_project()).unwrap();
        v["root_path"] = serde_json::Value::Null;
        let p: ProjectNode = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(p.root_path_opt(), None);
        v.as_object_mut().unwrap().remove("root_path");
        let p: ProjectNode = serde_json::from_value(v).unwrap();
        assert_eq!(p.root_path_opt(), None);

        // An empty path serializes as null.
        let mut p = crate::test_helpers::test_project();
        p.root_path = String::new();
        assert!(serde_json::to_value(&p).unwrap()["root_path"].is_null());
    }

    #[test]
    fn test_project_profile_parse() {
        assert_eq!("work".parse::<ProjectProfile>(), Ok(ProjectProfile::Work));
        assert_eq!(
            " Software ".parse::<ProjectProfile>(),
            Ok(ProjectProfile::Software)
        );
        assert!("nope".parse::<ProjectProfile>().is_err());
    }

    // ====================================================================
    // GET /api/projects/:slug/graph tests
    // ====================================================================

    use crate::graph::models::FileAnalyticsUpdate;

    /// Helper: seed a project with files, import edges, and analytics
    async fn seed_graph_project(app_state: &crate::AppState) -> ProjectNode {
        let project = test_project_named("graph-proj");
        app_state.neo4j.create_project(&project).await.unwrap();

        // Create 3 files
        let paths = [
            "/tmp/graph-proj/src/main.rs",
            "/tmp/graph-proj/src/lib.rs",
            "/tmp/graph-proj/src/utils.rs",
        ];
        for (i, path) in paths.iter().enumerate() {
            let file = FileNode {
                path: path.to_string(),
                language: "rust".to_string(),
                hash: format!("gh{}", i),
                last_parsed: chrono::Utc::now(),
                project_id: Some(project.id),
            };
            app_state.neo4j.upsert_file(&file).await.unwrap();
            app_state
                .neo4j
                .link_file_to_project(path, project.id)
                .await
                .unwrap();
        }

        // Create import edges: main.rs -> lib.rs, main.rs -> utils.rs
        app_state
            .neo4j
            .create_import_relationship(paths[0], paths[1], "crate::lib")
            .await
            .unwrap();
        app_state
            .neo4j
            .create_import_relationship(paths[0], paths[2], "crate::utils")
            .await
            .unwrap();

        // Seed file analytics (pagerank, betweenness, community)
        let analytics = vec![
            FileAnalyticsUpdate {
                path: paths[0].to_string(),
                pagerank: 0.5,
                betweenness: 0.3,
                community_id: 0,
                community_label: "core".to_string(),
                clustering_coefficient: 0.0,
                component_id: 0,
            },
            FileAnalyticsUpdate {
                path: paths[1].to_string(),
                pagerank: 0.3,
                betweenness: 0.1,
                community_id: 0,
                community_label: "core".to_string(),
                clustering_coefficient: 0.0,
                component_id: 0,
            },
            FileAnalyticsUpdate {
                path: paths[2].to_string(),
                pagerank: 0.2,
                betweenness: 0.05,
                community_id: 1,
                community_label: "utilities".to_string(),
                clustering_coefficient: 0.0,
                component_id: 0,
            },
        ];
        app_state
            .neo4j
            .batch_update_file_analytics(&analytics)
            .await
            .unwrap();

        project
    }

    /// Helper: build OrchestratorState from pre-seeded AppState
    async fn state_from_app(app_state: crate::AppState) -> super::OrchestratorState {
        let orchestrator = std::sync::Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = std::sync::Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        std::sync::Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: std::sync::Arc::new(crate::events::HybridEmitter::new(std::sync::Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: std::sync::Arc::new(crate::api::ws_auth::WsTicketStore::new()),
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
        })
    }

    #[tokio::test]
    async fn test_project_graph_default_code_layer() {
        let app_state = mock_app_state();
        let project = seed_graph_project(&app_state).await;
        let state = state_from_app(app_state).await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(&format!("/api/projects/{}/graph", project.slug)))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Should have 3 file nodes (code layer)
        let nodes = json["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 3);

        // All nodes should be file type, code layer
        for node in nodes {
            assert_eq!(node["type"], "file");
            assert_eq!(node["layer"], "code");
        }

        // Should have 2 IMPORTS edges (main->lib, main->utils)
        let edges = json["edges"].as_array().unwrap();
        assert_eq!(edges.len(), 2);
        for edge in edges {
            assert_eq!(edge["type"], "IMPORTS");
            assert_eq!(edge["layer"], "code");
        }

        // Stats should show code layer
        let stats = &json["stats"];
        assert_eq!(stats["code"]["nodes"], 3);
        assert_eq!(stats["code"]["edges"], 2);

        // Communities should be present (2 communities: core + utilities)
        let communities = json["communities"].as_array().unwrap();
        assert_eq!(communities.len(), 2);

        // Check node attributes include analytics
        let main_node = nodes
            .iter()
            .find(|n| n["id"].as_str().unwrap().ends_with("main.rs"))
            .unwrap();
        let attrs = &main_node["attributes"];
        assert_eq!(attrs["language"], "rust");
        assert_eq!(attrs["pagerank"], 0.5);
        assert_eq!(attrs["community_id"], 0);
    }

    #[tokio::test]
    async fn test_project_graph_not_found() {
        let state = mock_server_state().await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get("/api/projects/nonexistent/graph"))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_project_graph_community_filter() {
        let app_state = mock_app_state();
        let project = seed_graph_project(&app_state).await;
        let state = state_from_app(app_state).await;
        let app = create_router(state);

        // Filter to community 0 (core) — should get main.rs + lib.rs only
        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/graph?community=0",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        let nodes = json["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 2);
        for node in nodes {
            assert_eq!(node["attributes"]["community_id"], 0);
        }

        // Edges: only main->lib should remain (main->utils filtered out because utils is community 1)
        let edges = json["edges"].as_array().unwrap();
        assert_eq!(edges.len(), 1);
        assert!(edges[0]["target"].as_str().unwrap().ends_with("lib.rs"));
    }

    #[tokio::test]
    async fn test_project_graph_multiple_layers() {
        let app_state = mock_app_state();
        let project = seed_graph_project(&app_state).await;
        let state = state_from_app(app_state).await;
        let app = create_router(state);

        // Request code + fabric layers
        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/graph?layers=code,fabric",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Stats should have both code and fabric layers
        let stats = &json["stats"];
        assert!(stats["code"].is_object());
        assert!(stats["fabric"].is_object());
        // Fabric edges: mock returns empty vec, so 0 edges
        assert_eq!(stats["fabric"]["edges"], 0);
    }

    #[tokio::test]
    async fn test_project_graph_invalid_layer_ignored() {
        let app_state = mock_app_state();
        let project = seed_graph_project(&app_state).await;
        let state = state_from_app(app_state).await;
        let app = create_router(state);

        // "bogus" should be silently ignored, only "code" processed
        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/graph?layers=code,bogus",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Only code layer should be in stats
        let stats = &json["stats"];
        assert!(stats["code"].is_object());
        assert!(stats["bogus"].is_null());
    }

    // ====================================================================
    // GET /api/projects/:slug/intelligence/summary tests
    // ====================================================================

    #[tokio::test]
    async fn test_intelligence_summary_empty_project() {
        let app_state = mock_app_state();
        let project = test_project_named("intel-proj");
        app_state.neo4j.create_project(&project).await.unwrap();

        let state = state_from_app(app_state).await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/intelligence/summary",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Empty project should have all zeros
        assert_eq!(json["code"]["files"], 0);
        assert_eq!(json["code"]["communities"], 0);
        assert_eq!(json["code"]["orphans"], 0);
        assert_eq!(json["knowledge"]["notes"], 0);
        assert_eq!(json["knowledge"]["stale_count"], 0);
        assert_eq!(json["fabric"]["co_changed_pairs"], 0);
        assert_eq!(json["neural"]["active_synapses"], 0);
        assert_eq!(json["neural"]["avg_energy"], 0.0);
        assert_eq!(json["skills"]["total"], 0);
        assert_eq!(json["skills"]["active"], 0);
        assert_eq!(json["skills"]["avg_cohesion"], 0.0);
    }

    #[tokio::test]
    async fn test_intelligence_summary_with_data() {
        let app_state = mock_app_state();
        let project = seed_graph_project(&app_state).await;

        let state = state_from_app(app_state).await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/intelligence/summary",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Code layer should reflect seeded data
        assert_eq!(json["code"]["files"], 3);
        assert_eq!(json["code"]["communities"], 2);

        // All 5 top-level sections should be present
        assert!(json["code"].is_object());
        assert!(json["knowledge"].is_object());
        assert!(json["fabric"].is_object());
        assert!(json["neural"].is_object());
        assert!(json["skills"].is_object());
    }

    #[tokio::test]
    async fn test_intelligence_summary_not_found() {
        let state = mock_server_state().await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get("/api/projects/nonexistent/intelligence/summary"))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::NOT_FOUND);
    }

    // ====================================================================
    // Embeddings projection tests
    // ====================================================================

    use crate::notes::NoteType;
    use crate::test_helpers::test_note;

    /// Helper: seed a project with notes that have embeddings
    async fn seed_projection_project(app_state: &crate::AppState) -> ProjectNode {
        let project = test_project_named("embed-proj");
        app_state.neo4j.create_project(&project).await.unwrap();

        // Create 5 notes with fake 4-dimensional embeddings (small for testing)
        for i in 0..5 {
            let note = test_note(
                project.id,
                NoteType::Context,
                &format!("Note content {} about some topic", i),
            );
            app_state.neo4j.create_note(&note).await.unwrap();

            // Generate a simple embedding: [i, i+1, i+2, i+3] normalized
            let base = i as f32;
            let emb = vec![base, base + 1.0, base + 2.0, base + 3.0];
            app_state
                .neo4j
                .set_note_embedding(note.id, &emb, "test-model")
                .await
                .unwrap();
        }

        project
    }

    #[tokio::test]
    async fn test_embeddings_projection_empty_project() {
        let app_state = mock_app_state();
        let project = test_project_named("empty-embed");
        app_state.neo4j.create_project(&project).await.unwrap();

        let state = state_from_app(app_state).await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/embeddings/projection",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["points"].as_array().unwrap().len(), 0);
        assert_eq!(json["method"], "none");
    }

    #[tokio::test]
    async fn test_embeddings_projection_with_notes() {
        let app_state = mock_app_state();
        let project = seed_projection_project(&app_state).await;

        let state = state_from_app(app_state).await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/embeddings/projection",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Should have 5 projected points
        let points = json["points"].as_array().unwrap();
        assert_eq!(points.len(), 5);

        // Each point should have x, y coordinates and metadata
        for point in points {
            assert!(point["x"].is_f64() || point["x"].is_i64());
            assert!(point["y"].is_f64() || point["y"].is_i64());
            assert_eq!(point["type"], "note");
            assert!(point["content_preview"]
                .as_str()
                .unwrap()
                .contains("Note content"));
        }

        // Method should be umap (5 points > 4 threshold)
        assert_eq!(json["method"], "umap");
        assert_eq!(json["dimensions"], 4);

        // Synapses array should exist (empty since mock has none)
        assert!(json["synapses"].is_array());

        // Skills array should exist
        assert!(json["skills"].is_array());
    }

    #[tokio::test]
    async fn test_embeddings_projection_not_found() {
        let state = mock_server_state().await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(
                "/api/projects/nonexistent/embeddings/projection",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::NOT_FOUND);
    }

    /// A read that comes back at the limit is reported as truncated; a smaller one is not.
    #[test]
    fn a_read_at_the_limit_is_reported_as_truncated_and_a_smaller_one_is_not() {
        assert!(warn_if_projection_truncated("p", 5, 5));
        assert!(warn_if_projection_truncated("p", 6, 5));
        assert!(!warn_if_projection_truncated("p", 4, 5));
    }

    #[tokio::test]
    async fn test_embeddings_projection_refuses_any_dimension_but_2_or_3() {
        let app_state = mock_app_state();
        let project = seed_projection_project(&app_state).await;

        let state = state_from_app(app_state).await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/embeddings/projection?dimensions=4",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::BAD_REQUEST);
    }

    /// The cap is part of the contract: a client must be able to tell a small project
    /// from a truncated sample, and a project under the cap must come back WHOLE.
    #[tokio::test]
    async fn test_embeddings_projection_announces_its_cap_and_keeps_small_projects_whole() {
        let app_state = mock_app_state();
        let project = seed_projection_project(&app_state).await;

        let state = state_from_app(app_state).await;
        let app = create_router(state);

        let resp = app
            .oneshot(authed_get(&format!(
                "/api/projects/{}/embeddings/projection",
                project.slug
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), AxumStatus::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(
            json["point_limit"].as_u64().unwrap(),
            MAX_PROJECTION_POINTS as u64,
            "the response must say which ceiling was applied"
        );
        // 5 notes are far below the ceiling: nothing may be dropped.
        assert_eq!(json["points"].as_array().unwrap().len(), 5);
    }

    /// The read itself honours `limit` (the Neo4j query carries `LIMIT $limit`; the mock
    /// mirrors it), including the degenerate 0, and returns everything when the limit
    /// is larger than the project.
    #[tokio::test]
    async fn test_note_embeddings_read_honours_the_limit() {
        let app_state = mock_app_state();
        let project = seed_projection_project(&app_state).await; // 5 notes with embeddings

        let neo4j = &app_state.neo4j;
        assert_eq!(
            neo4j
                .get_note_embeddings_for_project(project.id, 3)
                .await
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            neo4j
                .get_note_embeddings_for_project(project.id, 0)
                .await
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            neo4j
                .get_note_embeddings_for_project(project.id, MAX_PROJECTION_POINTS)
                .await
                .unwrap()
                .len(),
            5,
            "a limit above the project size must not drop anything"
        );
    }
}

// ============================================================================
// Scaffolding Level (biomimicry T8)
// ============================================================================

/// GET /api/projects/:slug/scaffolding — Get scaffolding level for adaptive task complexity
pub async fn get_scaffolding_level(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let neo4j = state.orchestrator.neo4j();
    let project = neo4j
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;

    let level = neo4j
        .compute_scaffolding_level(project.id, project.scaffolding_override)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!(level)))
}

/// Request to set scaffolding override
#[derive(serde::Deserialize)]
pub struct SetScaffoldingRequest {
    /// Level 0-4, or null to clear override
    pub level: Option<u8>,
}

/// PUT /api/projects/:slug/scaffolding — Set or clear scaffolding override
pub async fn set_scaffolding_level(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
    Json(body): Json<SetScaffoldingRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let neo4j = state.orchestrator.neo4j();
    let project = neo4j
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;

    if let Some(lvl) = body.level {
        if lvl > 4 {
            return Err(AppError::BadRequest(
                "Scaffolding level must be 0-4".to_string(),
            ));
        }
    }

    neo4j
        .set_scaffolding_override(project.id, body.level)
        .await
        .map_err(AppError::Internal)?;

    // Return the new computed level
    let level = neo4j
        .compute_scaffolding_level(project.id, body.level)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!(level)))
}

// ============================================================================
// Health Dashboard — Aggregated health overview
// ============================================================================

#[derive(Serialize, Deserialize)]
pub struct HealthDashboardResponse {
    /// Homeostasis pain score, ratios, and recommendations
    pub homeostasis: Option<serde_json::Value>,
    /// Audit gaps summary: total gaps, orphan notes, skills without members, etc.
    pub audit_gaps: Option<AuditGapsSummary>,
    /// Top 10 risk files from risk assessment
    pub risk_top10: Option<Vec<serde_json::Value>>,
    /// Latest note with tag "health-check"
    pub latest_health_report: Option<HealthReportSummary>,
    /// Last auto-maintenance protocol run
    pub auto_maintenance_status: Option<AutoMaintenanceStatus>,
    /// ISO 8601 timestamp when this response was generated
    pub generated_at: String,
}

#[derive(Serialize, Deserialize)]
pub struct AuditGapsSummary {
    pub total_gaps: i64,
    pub orphan_notes_count: i64,
    pub skills_without_members_count: i64,
    pub commits_without_touches_count: i64,
    pub decisions_without_affects_count: i64,
}

#[derive(Serialize, Deserialize)]
pub struct HealthReportSummary {
    pub note_id: String,
    pub created_at: String,
    /// First 500 chars of the note content
    pub content_preview: String,
}

#[derive(Serialize, Deserialize)]
pub struct AutoMaintenanceStatus {
    pub protocol_id: String,
    pub last_run_id: Option<String>,
    pub last_run_status: Option<String>,
    pub last_run_date: Option<String>,
}

/// GET /api/projects/:slug/health-dashboard — Aggregated health dashboard
///
/// Returns homeostasis, audit gaps, risk top-10, latest health report, and
/// auto-maintenance status in a single response. All sub-queries run in
/// parallel via `tokio::join!`; individual failures degrade gracefully to None.
pub async fn get_health_dashboard(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<HealthDashboardResponse>, AppError> {
    let neo4j = state.orchestrator.neo4j();

    // 1. Resolve slug -> project
    let project = neo4j
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;

    let pid = project.id;

    // 2. Launch all queries in parallel
    let health_note_filters = crate::notes::NoteFilters {
        tags: Some(vec!["health-check".to_string()]),
        limit: Some(1),
        sort_by: Some("created_at".to_string()),
        sort_order: Some("desc".to_string()),
        ..Default::default()
    };
    let auto_maintenance_protocol_id =
        uuid::Uuid::parse_str("efadbe82-0bba-4a76-9d15-aec57bc66ea1").unwrap();

    let (homeostasis_res, audit_res, risk_res, report_res, maintenance_res) = tokio::join!(
        // a) homeostasis
        neo4j.compute_homeostasis(pid, None),
        // b) audit gaps
        neo4j.audit_knowledge_gaps(pid),
        // c) risk assessment (top 10)
        neo4j.compute_risk_scores(pid),
        // d) latest health report note
        neo4j.list_notes(Some(pid), None, &health_note_filters),
        // e) auto-maintenance protocol runs
        neo4j.list_protocol_runs(auto_maintenance_protocol_id, None, 1, 0),
    );

    // 3. Build response — best-effort: each failure -> None
    let homeostasis = homeostasis_res.ok().map(|h| {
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

    let audit_gaps = audit_res.ok().map(|report| AuditGapsSummary {
        total_gaps: report.total_gaps as i64,
        orphan_notes_count: report.orphan_notes_total as i64,
        skills_without_members_count: report.skills_without_members_total as i64,
        commits_without_touches_count: report.commits_without_touches_total as i64,
        decisions_without_affects_count: report.decisions_without_affects_total as i64,
    });

    let risk_top10 = risk_res.ok().map(|scores| {
        scores
            .iter()
            .take(10)
            .map(|s| serde_json::to_value(s).unwrap_or_default())
            .collect()
    });

    let latest_health_report = report_res.ok().and_then(|(notes, _total)| {
        notes.into_iter().next().map(|note| {
            let preview = if note.content.len() > 500 {
                format!(
                    "{}...",
                    &note.content[..crate::utils::floor_char_boundary(&note.content, 500)]
                )
            } else {
                note.content.clone()
            };
            HealthReportSummary {
                note_id: note.id.to_string(),
                created_at: note.created_at.to_rfc3339(),
                content_preview: preview,
            }
        })
    });

    let auto_maintenance_status = maintenance_res.ok().map(|(runs, _total)| {
        let protocol_id_str = auto_maintenance_protocol_id.to_string();
        if let Some(run) = runs.into_iter().next() {
            AutoMaintenanceStatus {
                protocol_id: protocol_id_str,
                last_run_id: Some(run.id.to_string()),
                last_run_status: Some(format!("{:?}", run.status)),
                last_run_date: Some(run.started_at.to_rfc3339()),
            }
        } else {
            AutoMaintenanceStatus {
                protocol_id: protocol_id_str,
                last_run_id: None,
                last_run_status: None,
                last_run_date: None,
            }
        }
    });

    Ok(Json(HealthDashboardResponse {
        homeostasis,
        audit_gaps,
        risk_top10,
        latest_health_report,
        auto_maintenance_status,
        generated_at: chrono::Utc::now().to_rfc3339(),
    }))
}

// ============================================================================
// Auto-Roadmap — Self-generated roadmap from live graph data
// ============================================================================

/// Actionability level for a roadmap issue.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Actionability {
    /// Can be fixed automatically by the system (e.g. backfill synapses)
    AutoFix,
    /// Can be fixed by an AI agent (e.g. add missing notes)
    AgentFix,
    /// Requires human decision or intervention
    HumanRequired,
}

/// Severity level for a roadmap issue.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum IssueSeverity {
    Critical = 3,
    High = 2,
    Medium = 1,
    Low = 0,
}

/// A single issue identified in the codebase.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoadmapIssue {
    pub issue_type: String,
    pub severity: IssueSeverity,
    pub description: String,
    pub affected_files: Vec<String>,
    pub recommended_action: String,
    pub actionability: Actionability,
}

/// A remediation plan with progress.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemediationPlanSummary {
    pub plan_id: String,
    pub title: String,
    pub status: String,
    pub progress_pct: f64,
    pub task_count: usize,
    pub completed_count: usize,
}

/// A single health trend data point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthTrendPoint {
    pub date: String,
    pub pain_score: Option<f64>,
    pub total_gaps: Option<i64>,
    pub content_preview: String,
}

/// Full auto-generated roadmap response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoRoadmapResponse {
    /// Issues sorted by severity (critical first)
    pub issues: Vec<RoadmapIssue>,
    /// Active remediation plans with progress
    pub remediation_plans: Vec<RemediationPlanSummary>,
    /// Last N health reports showing trend
    pub health_trend: Vec<HealthTrendPoint>,
    /// Next scheduled auto-maintenance run
    pub next_scheduled_run: Option<String>,
    /// Total issue count by severity
    pub issue_counts: HashMap<String, usize>,
    /// ISO 8601 timestamp
    pub generated_at: String,
}

/// GET /api/projects/:slug/auto-roadmap — Self-generated roadmap
///
/// Transforms live health data into a classified list of issues with severity,
/// actionability, and remediation plans. All sub-queries run in parallel.
pub async fn get_auto_roadmap(
    State(state): State<OrchestratorState>,
    Path(slug): Path<String>,
) -> Result<Json<AutoRoadmapResponse>, AppError> {
    let neo4j = state.orchestrator.neo4j();

    // 1. Resolve slug -> project
    let project = neo4j
        .get_project_by_slug(&slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;

    let pid = project.id;

    // 2. Parallel queries: health data + plans + historical reports
    let health_note_filters = crate::notes::NoteFilters {
        tags: Some(vec!["health-check".to_string()]),
        limit: Some(5),
        sort_by: Some("created_at".to_string()),
        sort_order: Some("desc".to_string()),
        ..Default::default()
    };

    let auto_maintenance_protocol_id =
        uuid::Uuid::parse_str("efadbe82-0bba-4a76-9d15-aec57bc66ea1").unwrap();

    let (homeostasis_res, audit_res, risk_res, reports_res, plans_res, triggers_res) = tokio::join!(
        neo4j.compute_homeostasis(pid, None),
        neo4j.audit_knowledge_gaps(pid),
        neo4j.compute_risk_scores(pid),
        neo4j.list_notes(Some(pid), None, &health_note_filters),
        neo4j.list_plans_for_project(pid, None, 50, 0),
        neo4j.list_all_triggers(Some("schedule")),
    );

    let mut issues: Vec<RoadmapIssue> = Vec::new();

    // 3a. Transform risk scores into issues (high-risk files)
    if let Ok(risk_scores) = &risk_res {
        for score in risk_scores.iter().take(20) {
            let severity = if score.risk_score >= 0.8 {
                IssueSeverity::Critical
            } else if score.risk_score >= 0.6 {
                IssueSeverity::High
            } else if score.risk_score >= 0.4 {
                IssueSeverity::Medium
            } else {
                continue; // skip low-risk files
            };

            let actionability = if score.factors.knowledge_gap >= 0.8 {
                Actionability::AgentFix
            } else {
                Actionability::HumanRequired
            };

            let mut desc_parts = Vec::new();
            if score.factors.knowledge_gap >= 0.8 {
                desc_parts.push(format!("knowledge_gap={:.2}", score.factors.knowledge_gap));
            }
            if score.factors.churn >= 0.5 {
                desc_parts.push(format!("churn={:.2}", score.factors.churn));
            }
            if score.factors.pagerank >= 0.01 {
                desc_parts.push(format!("pagerank={:.3}", score.factors.pagerank));
            }

            issues.push(RoadmapIssue {
                issue_type: "high_risk_file".to_string(),
                severity,
                description: format!(
                    "High-risk file: {} (score={:.2}, {})",
                    score.path,
                    score.risk_score,
                    desc_parts.join(", ")
                ),
                affected_files: vec![score.path.clone()],
                recommended_action: if score.factors.knowledge_gap >= 0.8 {
                    "Add documentation notes and architectural decisions for this file".to_string()
                } else {
                    "Review and consider refactoring to reduce complexity".to_string()
                },
                actionability,
            });
        }
    }

    // 3b. Transform audit gaps into issues
    if let Ok(ref audit) = audit_res {
        if !audit.orphan_notes.is_empty() {
            issues.push(RoadmapIssue {
                issue_type: "orphan_notes".to_string(),
                severity: IssueSeverity::Low,
                description: format!(
                    "{} orphan notes without linked entities",
                    audit.orphan_notes.len()
                ),
                affected_files: vec![],
                recommended_action: "Link orphan notes to relevant files/functions or archive them"
                    .to_string(),
                actionability: Actionability::AutoFix,
            });
        }

        if !audit.decisions_without_affects.is_empty() {
            issues.push(RoadmapIssue {
                issue_type: "unlinked_decisions".to_string(),
                severity: IssueSeverity::Medium,
                description: format!(
                    "{} architectural decisions without AFFECTS relations",
                    audit.decisions_without_affects.len()
                ),
                affected_files: vec![],
                recommended_action: "Add AFFECTS relations to link decisions to impacted files"
                    .to_string(),
                actionability: Actionability::AgentFix,
            });
        }

        if !audit.skills_without_members.is_empty() {
            issues.push(RoadmapIssue {
                issue_type: "empty_skills".to_string(),
                severity: IssueSeverity::Low,
                description: format!(
                    "{} skills without members (notes/decisions)",
                    audit.skills_without_members.len()
                ),
                affected_files: vec![],
                recommended_action: "Add members to skills or archive empty ones".to_string(),
                actionability: Actionability::AutoFix,
            });
        }

        if !audit.commits_without_touches.is_empty() {
            issues.push(RoadmapIssue {
                issue_type: "commits_without_touches".to_string(),
                severity: IssueSeverity::Low,
                description: format!(
                    "{} commits without TOUCHES relations",
                    audit.commits_without_touches.len()
                ),
                affected_files: vec![],
                recommended_action: "Run backfill_touches to create missing relations".to_string(),
                actionability: Actionability::AutoFix,
            });
        }
    }

    // 3c. Transform homeostasis into issues
    if let Ok(ref homeo) = homeostasis_res {
        if homeo.pain_score >= 0.7 {
            issues.push(RoadmapIssue {
                issue_type: "high_pain_score".to_string(),
                severity: IssueSeverity::High,
                description: format!(
                    "Homeostasis pain score is {:.2} (threshold: 0.7). System health is degraded.",
                    homeo.pain_score
                ),
                affected_files: vec![],
                recommended_action: "Run auto-maintenance protocol to address imbalances"
                    .to_string(),
                actionability: Actionability::AutoFix,
            });
        }

        for ratio in &homeo.ratios {
            if ratio.distance_to_equilibrium >= 0.5 {
                issues.push(RoadmapIssue {
                    issue_type: "homeostasis_imbalance".to_string(),
                    severity: if ratio.distance_to_equilibrium >= 0.8 {
                        IssueSeverity::High
                    } else {
                        IssueSeverity::Medium
                    },
                    description: format!(
                        "Homeostasis ratio '{}' is out of balance: value={:.2}, distance_to_equilibrium={:.2}",
                        ratio.name, ratio.value, ratio.distance_to_equilibrium
                    ),
                    affected_files: vec![],
                    recommended_action: format!("Address '{}' imbalance: {:?}", ratio.name, ratio.severity),
                    actionability: Actionability::AgentFix,
                });
            }
        }
    }

    // 4. Sort issues by severity (critical first)
    issues.sort_by(|a, b| b.severity.cmp(&a.severity));

    // 5. Issue counts
    let mut issue_counts: HashMap<String, usize> = HashMap::new();
    for issue in &issues {
        let key = format!("{:?}", issue.severity).to_lowercase();
        *issue_counts.entry(key).or_insert(0) += 1;
    }

    // 6. Remediation plans — active/approved plans for this project
    let remediation_plans = if let Ok((plans, _total)) = plans_res {
        use crate::neo4j::models::TaskStatus;

        let active_plans: Vec<_> = plans
            .iter()
            .filter(|p| {
                matches!(
                    p.status,
                    crate::neo4j::models::PlanStatus::InProgress
                        | crate::neo4j::models::PlanStatus::Approved
                )
            })
            .collect();

        let mut summaries = Vec::new();
        for p in active_plans {
            // Best-effort: try to get task counts for each plan
            let (task_count, completed_count) = if let Ok(tasks) = neo4j.get_plan_tasks(p.id).await
            {
                let total = tasks.len();
                let completed = tasks
                    .iter()
                    .filter(|t| t.status == TaskStatus::Completed)
                    .count();
                (total, completed)
            } else {
                (0, 0)
            };
            let progress = if task_count > 0 {
                (completed_count as f64 / task_count as f64) * 100.0
            } else {
                0.0
            };
            summaries.push(RemediationPlanSummary {
                plan_id: p.id.to_string(),
                title: p.title.clone(),
                status: format!("{:?}", p.status),
                progress_pct: progress,
                task_count,
                completed_count,
            });
        }
        summaries
    } else {
        vec![]
    };

    // 7. Health trend — last 5 health reports
    let health_trend = if let Ok((notes, _total)) = reports_res {
        notes
            .iter()
            .map(|note| {
                // Try to extract pain_score from note content (it's a persisted health report)
                let pain_score = extract_pain_score_from_content(&note.content);
                let total_gaps = extract_total_gaps_from_content(&note.content);
                let preview = if note.content.len() > 200 {
                    format!(
                        "{}...",
                        &note.content[..crate::utils::floor_char_boundary(&note.content, 200)]
                    )
                } else {
                    note.content.clone()
                };
                HealthTrendPoint {
                    date: note.created_at.to_rfc3339(),
                    pain_score,
                    total_gaps,
                    content_preview: preview,
                }
            })
            .collect()
    } else {
        vec![]
    };

    // 8. Next scheduled run — find the next schedule trigger for auto-maintenance
    let next_scheduled_run = triggers_res.ok().and_then(|triggers| {
        triggers
            .iter()
            .find(|t| t.plan_id == auto_maintenance_protocol_id && t.enabled)
            .map(|t| {
                // Return info about when it last fired + cooldown to estimate next run
                if let Some(last) = &t.last_fired {
                    let next = *last + chrono::Duration::seconds(t.cooldown_secs.max(86400) as i64);
                    next.to_rfc3339()
                } else {
                    "pending (never fired)".to_string()
                }
            })
    });

    Ok(Json(AutoRoadmapResponse {
        issues,
        remediation_plans,
        health_trend,
        next_scheduled_run,
        issue_counts,
        generated_at: chrono::Utc::now().to_rfc3339(),
    }))
}

/// Extract pain_score from a health report note content.
fn extract_pain_score_from_content(content: &str) -> Option<f64> {
    // Health reports contain "pain_score: 0.62" or similar
    for line in content.lines() {
        let lower = line.to_lowercase();
        if lower.contains("pain_score") || lower.contains("pain score") {
            // Try to find a float number after the key
            for word in line.split_whitespace() {
                let cleaned = word.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
                if let Ok(val) = cleaned.parse::<f64>() {
                    if (0.0..=1.0).contains(&val) {
                        return Some(val);
                    }
                }
            }
        }
    }
    None
}

/// Extract total_gaps from a health report note content.
fn extract_total_gaps_from_content(content: &str) -> Option<i64> {
    for line in content.lines() {
        let lower = line.to_lowercase();
        if lower.contains("total_gaps") || lower.contains("total gaps") {
            for word in line.split_whitespace() {
                let cleaned = word.trim_matches(|c: char| !c.is_ascii_digit());
                if let Ok(val) = cleaned.parse::<i64>() {
                    return Some(val);
                }
            }
        }
    }
    None
}
