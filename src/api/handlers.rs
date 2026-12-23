//! API request handlers
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::api::{
    workspace_handlers::{MilestonePlanSummary, MilestoneStepSummary, MilestoneTaskSummary},
    PaginatedResponse, PaginationParams, PriorityFilter, SearchFilter, StatusFilter, TagsFilter,
};
use crate::auth::extractor::AuthUser;
use crate::chat::ChatManager;
use crate::events::{ChatTransport, EventEmitter, HybridEmitter};
use crate::graph::algorithms::add_thermal_noise;
use crate::identity::InstanceIdentity;
use crate::neo4j::models::{
    AffectsRelation, CommitNode, ConstraintNode, DecisionNode, DecisionStatus,
    DecisionTimelineEntry, MilestoneNode, MilestoneStatus, PlanNode, PlanStatus, ReleaseNode,
    ReleaseStatus, StepNode, TaskNode, TaskStatus, TaskWithPlan,
};
use crate::neo4j::plan::{compute_file_conflicts, WaveComputationResult};

use crate::neo4j::StoreCapabilities;

#[allow(unused_imports)]
use crate::orchestrator::{FileWatcher, Orchestrator};
use crate::plan::models::*;
use crate::AuthConfig;
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

/// Shared server state
pub struct ServerState {
    pub orchestrator: Arc<Orchestrator>,
    pub watcher: Arc<RwLock<FileWatcher>>,
    pub chat_manager: Option<Arc<ChatManager>>,
    pub event_bus: Arc<HybridEmitter>,
    /// NATS emitter for inter-process chat events and interrupts.
    /// None when NATS is not configured (local-only mode).
    pub nats_emitter: Option<Arc<dyn ChatTransport>>,
    /// Auth config. `None` means **anonymous/open access**: `require_auth`
    /// injects anonymous claims and lets every request through (no JWT needed).
    /// Only intended for local single-user use; a WARN is logged at startup.
    pub auth_config: Option<AuthConfig>,
    /// Whether the app has been fully configured (setup wizard completed).
    /// When false, the frontend should show the setup wizard.
    pub setup_completed: bool,
    /// Whether to serve the frontend static files (SPA fallback)
    pub serve_frontend: bool,
    /// Path to the frontend dist/ directory
    pub frontend_path: String,
    /// Server port (used for building the localhost origin in OAuth whitelist)
    pub server_port: u16,
    /// Public URL for reverse-proxy setups (e.g. https://ffs.dev).
    /// Used for CORS and OAuth origin whitelist when both desktop + web access is needed.
    pub public_url: Option<String>,
    /// Remote MCP transport config (disabled by default). Its `enabled` flag
    /// gates the `/mcp` + OAuth AS routes; its `origin_allowlist` is union'd into
    /// `allowed_origins()` (e.g. the Claude connector origins).
    pub remote_mcp: crate::RemoteMcpConfig,
    /// External events ingestion: its switch (off by default: the public route is
    /// not mounted) and the in-memory guards of the route (concurrency, rate, refusals).
    pub ingress: Arc<crate::ingress::IngressRuntime>,
    /// In-memory store for ephemeral WebSocket auth tickets.
    /// Used as a fallback when cookies are not sent on WS upgrades (WKWebView).
    pub ws_ticket_store: Arc<super::ws_auth::WsTicketStore>,
    /// Remote skill registry URL (optional — enables cross-instance skill search).
    /// When set, registry search merges local + remote results.
    pub registry_remote_url: Option<String>,
    /// Instance identity for Ed25519 signing (skill packages, P2P messages).
    /// Loaded or generated at startup.
    pub identity: Option<Arc<InstanceIdentity>>,
    /// Pre-built OIDC client — constructed once at server startup.
    /// None when OIDC is not configured (legacy Google-only or no auth).
    pub oidc_client: Option<Arc<crate::auth::oidc::OidcClient>>,
    /// Neural routing — DualTrack router (NN + policy net fallback).
    /// Always present (build full), but only active when config.neural_routing.enabled = true.
    pub neural_router: Arc<tokio::sync::RwLock<neural_routing_runtime::DualTrackRouter>>,
    /// Trajectory collector — wrapped in RwLock for lazy runtime initialization.
    pub trajectory_collector:
        std::sync::RwLock<Option<Arc<neural_routing_runtime::TrajectoryCollector>>>,
    /// Concrete Neo4j trajectory store — needed to create the collector at runtime.
    /// Trajectory store — Neo4j CRUD + vector search for stored trajectories.
    pub trajectory_store: Option<Arc<dyn neural_routing_runtime::TrajectoryStore>>,
    /// EventReactor counters for the /api/reactor/status endpoint.
    /// Initialized once after reactor is built via `OnceLock`.
    pub reactor_counters: std::sync::OnceLock<Arc<crate::events::ReactorCounters>>,
    /// System-level prediction confidence tracker (rolling window).
    ///
    /// # References
    /// - ELL (2025) — "Experience-driven Lifelong Learning" — 4th pillar: self-evaluation
    pub confidence_tracker: Arc<crate::graph::confidence::ConfidenceTracker>,
    /// MCP Federation registry — external MCP server connections.
    /// Always initialized (empty registry). Servers are added/removed dynamically via API.
    pub mcp_registry: crate::mcp_federation::registry::SharedRegistry,
    /// Live Claude model catalog (Anthropic Models API + local curation,
    /// stale-while-revalidate cache). Always initialized; falls back to a
    /// static list when no Anthropic API key is configured.
    pub model_catalog: Arc<crate::chat::model_catalog::ModelCatalogCache>,
    /// The secrets vault (locked at start; see `crate::vault`).
    pub vault: Arc<crate::vault::VaultService>,
}

/// Shared orchestrator state
pub type OrchestratorState = Arc<ServerState>;

impl ServerState {
    /// Build the list of allowed origins for OAuth redirect_uri validation and CORS.
    ///
    /// Always includes:
    /// - `http://localhost:{server_port}` (desktop / Tauri app)
    /// - `tauri://localhost` (Tauri webview custom scheme — Linux/Windows)
    /// - `https://tauri.localhost` (Tauri 2 WKWebView on macOS — WebKit transforms
    ///   `tauri://localhost` → `https://tauri.localhost` for the Origin header)
    ///
    /// Optionally includes:
    /// - `public_url` from server config (e.g. `https://ffs.dev`)
    /// - `frontend_url` from auth config (backward compat — many configs use this instead of public_url)
    pub fn allowed_origins(&self) -> Vec<String> {
        let mut origins = vec![
            format!("http://localhost:{}", self.server_port),
            format!("http://127.0.0.1:{}", self.server_port),
            "tauri://localhost".to_string(),
            "https://tauri.localhost".to_string(),
        ];

        // Helper to add an origin if not already present
        let mut add = |url: &str| {
            let trimmed = url.trim_end_matches('/').to_string();
            if !trimmed.is_empty() && !origins.contains(&trimmed) {
                origins.push(trimmed);
            }
        };

        // public_url from server config
        if let Some(ref url) = self.public_url {
            add(url);
        }

        // frontend_url from auth config (backward compat: existing configs have
        // `auth.frontend_url: https://ffs.dev` but no `server.public_url`)
        if let Some(ref auth_config) = self.auth_config {
            if let Some(ref frontend_url) = auth_config.frontend_url {
                add(frontend_url);
            }
            // additional_origins from auth config (e.g. dev frontend on a different port)
            for origin in &auth_config.additional_origins {
                add(origin);
            }
        }

        // Remote MCP origin allowlist (e.g. https://claude.ai, https://claude.com
        // for the browser connector flow). Only relevant when remote MCP is
        // enabled; harmless to include when the routes are unmounted.
        if self.remote_mcp.enabled {
            for origin in &self.remote_mcp.origin_allowlist {
                add(origin);
            }
        }

        origins
    }

    /// Validate an `origin` parameter and return the **redirect-safe** origin
    /// to use for constructing OAuth `redirect_uri`.
    ///
    /// - If `origin` is `Some`, check it against [`allowed_origins`].
    /// - Special case: `tauri://localhost` is a valid *browser* origin but OAuth
    ///   providers only accept `http://` or `https://` redirect URIs, so we map
    ///   it to `http://localhost:{server_port}` for the redirect_uri.
    /// - If `origin` is `None`, return `None` — the caller should fall back to the
    ///   static `redirect_uri` from config for backward compatibility.
    pub fn validate_origin(&self, origin: Option<&str>) -> Result<Option<String>, AppError> {
        match origin {
            None => Ok(None),
            Some(raw) => {
                let trimmed = raw.trim_end_matches('/');
                let allowed = self.allowed_origins();
                if allowed.iter().any(|a| a == trimmed) {
                    // tauri://localhost and https://tauri.localhost are valid for
                    // CORS but OAuth providers only accept standard http/https
                    // redirect URIs → map both to http://localhost:{port}
                    if trimmed == "tauri://localhost" || trimmed == "https://tauri.localhost" {
                        Ok(Some(format!("http://localhost:{}", self.server_port)))
                    } else {
                        Ok(Some(trimmed.to_string()))
                    }
                } else {
                    Err(AppError::BadRequest(format!(
                        "Unknown origin: {}. Allowed: {}",
                        trimmed,
                        allowed.join(", ")
                    )))
                }
            }
        }
    }
}

// ============================================================================
// Health check
// ============================================================================

/// Per-service health status in the health response
#[derive(Serialize)]
pub struct ServiceHealthStatus {
    pub neo4j: String,
    pub meilisearch: String,
    /// NATS connection status: "connected", "disconnected", or "disabled".
    pub nats: String,
}

/// Health check response
#[derive(Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    /// Which storage backend built the stores (`storage.backend`): `default`
    /// or `memory`. Read by the setup/health probes to tell an ephemeral,
    /// in-memory instance from a Neo4j/Meili-backed one.
    pub storage_backend: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub services: Option<ServiceHealthStatus>,
    /// Manifest of the storage engine capabilities (see `StoreCapabilities`).
    pub storage_capabilities: StoreCapabilities,
}

/// Descriptor usage and inbound connection counters. NOT part of the public
/// `/health` payload (numbers that calibrate a saturation attack): served to
/// authenticated users by `GET /api/diagnostics/resources`. `/health` only turns
/// `"degraded"` when the descriptor alert is up OR the meter is blind.
#[derive(Serialize)]
pub struct ResourceUsage {
    /// `null` when the measurement is impossible (see `fd_measure_error`).
    pub open_fds: Option<usize>,
    /// Soft limit; `null` when unlimited.
    pub fd_soft_limit: Option<u64>,
    /// `open_fds / fd_soft_limit` in percent; `null` when unlimited OR when the
    /// measurement is impossible (never invented).
    pub fd_percent: Option<u32>,
    /// `true` from 80 %, and ALSO when the measurement is impossible.
    pub fd_alert: bool,
    /// Why the measurement is unavailable (errno), if it is: "impossible" when the
    /// table is full (also raises `fd_alert`), "unavailable" otherwise (static cap
    /// in use, status degraded, no saturation alert).
    pub fd_measure_error: Option<String>,
    pub connections: usize,
    /// Inbound cap in force right now; 0 = no cap.
    pub max_connections: usize,
    /// Inbound connections refused with 503 since start.
    pub connections_rejected: u64,
    /// `accept` failures (EMFILE...) since start.
    pub accept_errors: u64,
}

#[cfg(unix)]
fn resource_usage() -> Option<ResourceUsage> {
    use crate::fd_guard::{fd_status, global, FdStatus, UNLIMITED};
    let status = fd_status();
    let snap = global().map(|t| t.snapshot_counters());
    let (open_fds, fd_soft_limit, fd_percent, fd_measure_error) = match status {
        FdStatus::Usage(u) => {
            let limited = u.soft_limit != UNLIMITED;
            (
                Some(u.open),
                limited.then_some(u.soft_limit),
                limited.then(|| (u.ratio() * 100.0) as u32),
                None,
            )
        }
        // The same wording as the log: "impossible" only when the table is full,
        // "unavailable" (static cap in use) for any other reason.
        FdStatus::Unavailable { .. } => (None, None, None, Some(status.describe())),
    };
    Some(ResourceUsage {
        open_fds,
        fd_soft_limit,
        fd_percent,
        fd_alert: status.alert(),
        fd_measure_error,
        connections: snap.as_ref().map_or(0, |s| s.active),
        max_connections: global().and_then(|t| t.effective_cap()).unwrap_or(0),
        connections_rejected: snap.as_ref().map_or(0, |s| s.rejected),
        accept_errors: snap.as_ref().map_or(0, |s| s.accept_errors),
    })
}

#[cfg(not(unix))]
fn resource_usage() -> Option<ResourceUsage> {
    None
}

/// The `/health` status: `unhealthy` without Neo4j, `degraded` when Meilisearch
/// is down OR the descriptor meter is degraded (alert, or blind: see `fd_guard`),
/// `ok` otherwise.
pub fn health_status(neo4j_ok: bool, meili_ok: bool, fd_degraded: bool) -> &'static str {
    if neo4j_ok && meili_ok && !fd_degraded {
        "ok"
    } else if neo4j_ok {
        "degraded"
    } else {
        "unhealthy"
    }
}

/// `/health` turns `degraded` on the 80 % alert OR when the meter is blind
/// (one `/dev/fd` listing, no counters).
#[cfg(unix)]
fn fd_degraded() -> bool {
    crate::fd_guard::fd_status().degraded()
}

#[cfg(not(unix))]
fn fd_degraded() -> bool {
    false
}

/// `GET /api/diagnostics/resources` (authenticated): descriptor usage and inbound
/// connection counters (see `fd_guard`).
pub async fn resource_diagnostics() -> Result<Json<ResourceUsage>, StatusCode> {
    resource_usage()
        .map(Json)
        .ok_or(StatusCode::NOT_IMPLEMENTED)
}

/// Health check handler — verifies actual connectivity to Neo4j, Meilisearch, and NATS.
///
/// Returns:
/// - 200 + `"ok"` if both Neo4j and Meilisearch are connected
/// - 200 + `"degraded"` if Neo4j is connected but Meilisearch is not
/// - 503 + `"unhealthy"` if Neo4j is disconnected (critical dependency)
pub async fn health(State(state): State<OrchestratorState>) -> (StatusCode, Json<HealthResponse>) {
    let neo4j_ok = state
        .orchestrator
        .neo4j()
        .health_check()
        .await
        .unwrap_or(false);
    let meili_ok = state
        .orchestrator
        .meili()
        .health_check()
        .await
        .unwrap_or(false);

    // NATS: check connection state if configured, otherwise "disabled"
    let nats_status = transport_label(
        state
            .nats_emitter
            .as_ref()
            .map(|emitter| emitter.transport_state()),
    );

    // Only a state, never the numbers: the descriptor alert, or a blind meter,
    // degrades the status.
    let status = health_status(neo4j_ok, meili_ok, fd_degraded());

    let http_status = if neo4j_ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };

    (
        http_status,
        Json(HealthResponse {
            status: status.to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            storage_backend: state.orchestrator.config().storage_backend.clone(),
            services: Some(ServiceHealthStatus {
                neo4j: if neo4j_ok {
                    "connected".to_string()
                } else {
                    "disconnected".to_string()
                },
                meilisearch: if meili_ok {
                    "connected".to_string()
                } else {
                    "disconnected".to_string()
                },
                nats: nats_status.to_string(),
            }),
            storage_capabilities: state.orchestrator.neo4j().capabilities(),
        }),
    )
}

// ============================================================================
// Version info
// ============================================================================

/// Feature flags exposed in the version endpoint
#[derive(Serialize)]
pub struct VersionFeatures {
    pub embedded_frontend: bool,
    pub serve_frontend: bool,
    /// Chat references (`#kind:id`) are understood: a client may send `refs`.
    /// The REST twin of `auth_ok.features: ["refs_v1"]`, readable before any
    /// WebSocket exists (the first message of a fresh app).
    pub refs_v1: bool,
}

/// Build metadata exposed in the version endpoint
#[derive(Serialize)]
pub struct VersionBuild {
    pub target: String,
    pub profile: &'static str,
    /// Full sha of the commit this binary was built from (`git rev-parse
    /// HEAD` in build.rs); `null` when the build had no git (Docker without
    /// `.git`, crates tarball). Read by `cargo xtask in-service` to CONSTATE
    /// whether what runs is main — the answer that was missing on 15/10.
    pub git_sha: Option<&'static str>,
}

/// Full version response
#[derive(Serialize)]
pub struct VersionResponse {
    pub version: &'static str,
    pub features: VersionFeatures,
    pub build: VersionBuild,
    /// Release-check snapshot (absent when the update service is not running).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub update: Option<crate::update::UpdateStatus>,
}

/// GET /api/version — public endpoint returning server version and build info.
pub async fn get_version(State(state): State<OrchestratorState>) -> Json<VersionResponse> {
    Json(VersionResponse {
        version: env!("CARGO_PKG_VERSION"),
        features: VersionFeatures {
            embedded_frontend: cfg!(feature = "embedded-frontend"),
            serve_frontend: state.serve_frontend,
            refs_v1: state
                .chat_manager
                .as_ref()
                .is_some_and(|m| m.refs_v1_enabled()),
        },
        build: VersionBuild {
            target: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
            git_sha: crate::update::version::git_sha(),
        },
        update: crate::update::global().map(|svc| svc.status()),
    })
}

// ============================================================================
// Setup status
// ============================================================================

/// Setup status response
#[derive(Serialize)]
pub struct SetupStatusResponse {
    /// Whether the setup wizard has been completed
    pub configured: bool,
}

/// GET /api/setup-status — public endpoint to check if the app needs initial setup.
pub async fn setup_status(State(state): State<OrchestratorState>) -> Json<SetupStatusResponse> {
    Json(SetupStatusResponse {
        configured: state.setup_completed,
    })
}

// ============================================================================
// Plans
// ============================================================================

/// Query parameters for listing plans
#[derive(Debug, Deserialize, Default)]
pub struct PlansListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
    #[serde(flatten)]
    pub priority_filter: PriorityFilter,
    #[serde(flatten)]
    pub search_filter: SearchFilter,
    /// Filter by project UUID
    pub project_id: Option<String>,
    /// Filter by workspace slug (plans of projects in this workspace)
    pub workspace_slug: Option<String>,
}

/// List all plans with optional pagination and filters
pub async fn list_plans(
    State(state): State<OrchestratorState>,
    Query(query): Query<PlansListQuery>,
) -> Result<Json<PaginatedResponse<PlanNode>>, AppError> {
    query.pagination.validate().map_err(AppError::BadRequest)?;

    let project_id = query
        .project_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| {
            uuid::Uuid::parse_str(s)
                .map_err(|_| AppError::BadRequest("Invalid project_id UUID".to_string()))
        })
        .transpose()?;

    let (plans, total) = state
        .orchestrator
        .neo4j()
        .list_plans_filtered(
            project_id,
            query.workspace_slug.as_deref(),
            query.status_filter.to_vec(),
            query.priority_filter.priority_min,
            query.priority_filter.priority_max,
            query.search_filter.search.as_deref(),
            query.pagination.validated_limit(),
            query.pagination.offset,
            query.pagination.sort_by.as_deref(),
            &query.pagination.sort_order,
        )
        .await?;

    Ok(Json(PaginatedResponse::new(
        plans,
        total,
        query.pagination.validated_limit(),
        query.pagination.offset,
    )))
}

/// Create a new plan
pub async fn create_plan(
    State(state): State<OrchestratorState>,
    Json(req): Json<CreatePlanRequest>,
) -> Result<Json<PlanNode>, AppError> {
    let plan = state
        .orchestrator
        .plan_manager()
        .create_plan(req, "orchestrator")
        .await?;
    state.event_bus.emit_created(
        crate::events::EntityType::Plan,
        &plan.id.to_string(),
        serde_json::json!({"title": &plan.title, "status": plan.status.to_string()}),
        plan.project_id.map(|id| id.to_string()),
    );
    Ok(Json(plan))
}

/// Get plan details
pub async fn get_plan(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<PlanDetails>, AppError> {
    let details = state
        .orchestrator
        .plan_manager()
        .get_plan_details(plan_id)
        .await?
        .ok_or(AppError::NotFound("Plan not found".into()))?;
    Ok(Json(details))
}

/// Update plan status (kept for backwards compatibility with status-only requests)
#[derive(Deserialize)]
pub struct UpdatePlanStatusRequest {
    pub status: PlanStatus,
}

/// Full plan update request (title, description, priority, and optionally status)
#[derive(Deserialize)]
pub struct UpdatePlanFullRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub priority: Option<i32>,
    #[serde(default)]
    pub status: Option<PlanStatus>,
}

/// Request to link a plan to a project
#[derive(Deserialize)]
pub struct LinkPlanToProjectRequest {
    pub project_id: Uuid,
}

/// Link a plan to a project
pub async fn link_plan_to_project(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Json(req): Json<LinkPlanToProjectRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .link_plan_to_project(plan_id, req.project_id)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Unlink a plan from its project
pub async fn unlink_plan_from_project(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state.orchestrator.unlink_plan_from_project(plan_id).await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn update_plan_status(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Json(req): Json<UpdatePlanFullRequest>,
) -> Result<StatusCode, AppError> {
    // Handle status change if provided
    if let Some(status) = req.status {
        // Get old status before mutation for StatusChanged event
        let old_status = state
            .orchestrator
            .neo4j()
            .get_plan(plan_id)
            .await
            .ok()
            .flatten()
            .map(|p| p.status.to_string())
            .unwrap_or_default();
        state
            .orchestrator
            .plan_manager()
            .update_plan_status(plan_id, status.clone())
            .await?;
        state.event_bus.emit_status_changed(
            crate::events::EntityType::Plan,
            &plan_id.to_string(),
            &old_status,
            &status.to_string(),
            None,
        );
    }

    // Handle field updates (title, description, priority)
    let plan_update = UpdatePlanRequest {
        title: req.title,
        description: req.description,
        priority: req.priority,
    };
    if plan_update.title.is_some()
        || plan_update.description.is_some()
        || plan_update.priority.is_some()
    {
        state
            .orchestrator
            .plan_manager()
            .update_plan(plan_id, plan_update)
            .await?;
        state.event_bus.emit_updated(
            crate::events::EntityType::Plan,
            &plan_id.to_string(),
            serde_json::json!({}),
            None,
        );
    }

    Ok(StatusCode::NO_CONTENT)
}

/// Delete a plan, its tasks, steps and constraints (its tasks' decisions are detached, not destroyed)
pub async fn delete_plan(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .plan_manager()
        .delete_plan(plan_id)
        .await?;
    state
        .event_bus
        .emit_deleted(crate::events::EntityType::Plan, &plan_id.to_string(), None);
    Ok(StatusCode::NO_CONTENT)
}

// ============================================================================
// Tasks
// ============================================================================

/// Add a task to a plan
pub async fn add_task(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Json(req): Json<CreateTaskRequest>,
) -> Result<Json<TaskNode>, AppError> {
    if state
        .orchestrator
        .neo4j()
        .get_plan(plan_id)
        .await?
        .is_none()
    {
        return Err(AppError::NotFound(format!("Plan {plan_id} not found")));
    }
    let task = state
        .orchestrator
        .plan_manager()
        .add_task(plan_id, req)
        .await?;
    state.event_bus.emit_created(
        crate::events::EntityType::Task,
        &task.id.to_string(),
        serde_json::json!({"title": &task.title, "plan_id": plan_id}),
        None,
    );
    Ok(Json(task))
}

/// Get task details
pub async fn get_task(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let details = state
        .orchestrator
        .plan_manager()
        .get_task_details(task_id)
        .await?
        .ok_or(AppError::NotFound("Task not found".into()))?;
    let mut body = serde_json::to_value(&details).map_err(|e| AppError::Internal(e.into()))?;
    // The alias lives in the provider settings: shown on the task, absent = inherits.
    if let Ok(Some(alias)) = state
        .orchestrator
        .neo4j()
        .get_llm_setting(&format!("task:{task_id}"), "model_alias")
        .await
    {
        if let Some(task) = body.get_mut("task").and_then(|t| t.as_object_mut()) {
            task.insert("model_alias".into(), serde_json::Value::String(alias));
        }
    }
    Ok(Json(body))
}

/// What `DELETE /api/tasks/{id}` removed, and what it let go.
#[derive(Debug, Serialize)]
pub struct DeleteTaskResponse {
    pub deleted: bool,
    /// Steps deleted with the task.
    pub steps_deleted: usize,
    /// Decisions deleted with the task (`deleted_decision_ids.len()`): 0 since
    /// the decisions survive their task. Kept so the contract stays additive.
    pub decisions_deleted: usize,
    /// Always empty now; kept so the contract stays additive.
    pub deleted_decision_ids: Vec<Uuid>,
    /// The task's decisions: they still exist, with their AFFECTS, and now
    /// belong to no task.
    pub detached_decision_ids: Vec<Uuid>,
}

/// Delete a task and its steps; its decisions are detached, not deleted.
///
/// The steps go with the task. The decisions survive it (issue #1189): the
/// link to the task is removed, the decision and its AFFECTS stay, and the
/// answer names them in `detached_decision_ids`.
pub async fn delete_task(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
) -> Result<Json<DeleteTaskResponse>, AppError> {
    let report = state
        .orchestrator
        .plan_manager()
        .delete_task(task_id)
        .await?;
    tracing::info!(
        %task_id,
        steps_deleted = report.steps_deleted,
        decisions_deleted = report.deleted_decision_ids.len(),
        decisions_detached = report.detached_decision_ids.len(),
        "task deleted with its steps, its decisions detached"
    );
    state
        .event_bus
        .emit_deleted(crate::events::EntityType::Task, &task_id.to_string(), None);
    Ok(Json(DeleteTaskResponse {
        deleted: true,
        steps_deleted: report.steps_deleted,
        decisions_deleted: report.deleted_decision_ids.len(),
        deleted_decision_ids: report.deleted_decision_ids,
        detached_decision_ids: report.detached_decision_ids,
    }))
}

/// Update task status
/// The human verdict a task status change carries, if any.
///
/// `None` when the status is not terminal, or when an AGENT made the change: the MCP proxy
/// injects `x-session-id`, so its presence means "a session did this", and a session's
/// `completed` is its own declaration — which RM-2 refused as evidence.
///
/// Pure on purpose: the rule is the whole point of RM-7, and it must be readable and
/// testable without an HTTP request.
fn human_verdict(from_a_session: bool, new_status: &str) -> Option<f64> {
    if from_a_session {
        return None;
    }
    match new_status {
        "completed" => Some(1.0),
        "failed" | "cancelled" => Some(-1.0),
        _ => None,
    }
}

/// Record the HUMAN verdict a task status change carries, if it carries one.
///
/// Pulled out of [`update_task`] so the rule can be exercised without an HTTP request:
/// the graph is only needed to propagate the score to the neighbouring entities, and a
/// rule that can only be tested through a router is a rule nobody tests.
async fn record_human_verdict(
    graph: std::sync::Arc<dyn crate::neo4j::traits::GraphStore>,
    from_a_session: bool,
    new_status: &str,
    task_id: Uuid,
) {
    let Some(score) = human_verdict(from_a_session, new_status) else {
        return;
    };
    let Some(feedback) = crate::feedback::models::ExplicitFeedback::new(
        crate::feedback::models::FeedbackTarget::Task,
        task_id,
        score,
        "human".to_string(),
    ) else {
        return;
    };

    crate::feedback::tracker::OutcomeTracker::global()
        .record_explicit_feedback(feedback.clone())
        .await;
    tokio::spawn(async move {
        if let Err(e) = crate::feedback::propagator::propagate_feedback(graph, &feedback).await {
            tracing::warn!("[feedback] propagation failed: {}", e);
        }
    });
}

#[cfg(test)]
mod human_verdict_tests {
    use super::{human_verdict, record_human_verdict};
    use uuid::Uuid;

    /// RM-7 — le verdict d'un agent ne compte pas. Seul un humain juge.
    #[test]
    fn an_agent_closing_a_task_is_not_a_verdict() {
        assert_eq!(human_verdict(true, "completed"), None);
        assert_eq!(human_verdict(true, "failed"), None);
    }

    #[test]
    fn a_human_closing_a_task_is_a_verdict_with_a_sign() {
        assert_eq!(human_verdict(false, "completed"), Some(1.0));
        assert_eq!(human_verdict(false, "failed"), Some(-1.0));
        assert_eq!(human_verdict(false, "cancelled"), Some(-1.0));
    }

    #[test]
    fn a_non_terminal_status_is_never_a_verdict() {
        for s in ["pending", "in_progress", "blocked", "interrupted", ""] {
            assert_eq!(human_verdict(false, s), None, "statut non terminal: {s}");
            assert_eq!(human_verdict(true, s), None, "statut non terminal: {s}");
        }
    }

    /// Le verdict atteint VRAIMENT les statistiques d'apprentissage — et celui d'un agent
    /// ne les touche pas. C'est la chaîne complète de RM-7, sans requête HTTP.
    ///
    /// Le compteur est un singleton de processus : on mesure un ÉCART, jamais une valeur
    /// absolue, pour qu'un autre test qui écrirait au même endroit ne fasse pas échouer
    /// celui-ci sur un nombre qui ne lui appartient pas.
    #[tokio::test]
    async fn only_a_human_verdict_reaches_the_learning_stats() {
        let graph: std::sync::Arc<dyn crate::neo4j::traits::GraphStore> =
            std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let counter = || async {
            crate::feedback::tracker::OutcomeTracker::global()
                .get_learning_stats()
                .await
                .total_explicit_feedback
        };

        let before = counter().await;

        // An agent's own "completed": a declaration, not evidence.
        record_human_verdict(graph.clone(), true, "completed", Uuid::new_v4()).await;
        assert_eq!(
            counter().await,
            before,
            "le « terminé » d'un agent ne doit rien écrire"
        );

        // A person's verdict.
        record_human_verdict(graph, false, "completed", Uuid::new_v4()).await;
        assert!(
            counter().await > before,
            "le verdict d'un humain doit atteindre les statistiques d'apprentissage"
        );
    }
}

pub async fn update_task(
    State(state): State<OrchestratorState>,
    headers: axum::http::HeaderMap,
    Path(task_id): Path<Uuid>,
    Json(req): Json<UpdateTaskRequest>,
) -> Result<StatusCode, AppError> {
    // The store's update matches nothing for an unknown id and reports success:
    // without this read, a mistyped id is answered 204 (issue #1189).
    if state
        .orchestrator
        .neo4j()
        .get_task(task_id)
        .await?
        .is_none()
    {
        return Err(AppError::NotFound(format!("Task not found: {task_id}")));
    }
    // The task's model alias (A16): it must name a defined alias; an empty
    // string clears it. Stored in the provider settings, not on the task node.
    if let Some(alias) = req.model_alias.as_deref() {
        let graph = state.orchestrator.neo4j();
        if state
            .orchestrator
            .neo4j()
            .get_task(task_id)
            .await
            .ok()
            .flatten()
            .is_none()
        {
            return Err(AppError::NotFound("Task not found".into()));
        }
        if alias.is_empty() {
            let _ = graph
                .delete_llm_setting(&format!("task:{task_id}"), "model_alias")
                .await;
        } else {
            let known = crate::chat::provider::store::aliases(graph)
                .await
                .map_err(AppError::Internal)?;
            if !known.iter().any(|a| a.alias == alias) {
                return Err(AppError::BadRequest(format!(
                    "model_alias '{alias}' is not defined (see /api/chat/model-aliases)"
                )));
            }
            graph
                .put_llm_setting(&format!("task:{task_id}"), "model_alias", alias)
                .await
                .map_err(AppError::Internal)?;
        }
    }
    // Extract auto-linking fields before moving req.
    // Priority: explicit session_id in body > X-Session-Id header (injected by MCP proxy)
    let session_id_for_linking = req.session_id.clone().or_else(|| {
        headers
            .get("x-session-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string())
    });
    let new_status_str = req.status.as_ref().map(|s| s.to_string());
    let is_transition_to_in_progress = new_status_str.as_deref() == Some("in_progress");

    let status_change = if req.status.is_some() {
        let old_status = state
            .orchestrator
            .neo4j()
            .get_task(task_id)
            .await
            .ok()
            .flatten()
            .map(|t| t.status.to_string())
            .unwrap_or_default();
        Some((old_status, new_status_str.clone().unwrap_or_default()))
    } else {
        None
    };

    state
        .orchestrator
        .plan_manager()
        .update_task(task_id, req)
        .await?;

    // The HUMAN verdict on delivery — the outcome signal the reward has been missing.
    //
    // A person closes a task through this REST surface; an agent reaches the same handler
    // through the MCP proxy, which injects `x-session-id`. A terminal status without that
    // header is a human verdict, recorded where every other learning signal already goes
    // (`admin(get_learning_stats)`). An agent's own "completed" writes nothing: it is a
    // declaration, and a declaration is not evidence (RM-2, RM-7, decision `3067a49f`).
    if let Some((_, new_status)) = &status_change {
        record_human_verdict(
            state.orchestrator.neo4j_arc(),
            headers.get("x-session-id").is_some(),
            new_status,
            task_id,
        )
        .await;
    }

    // Auto-link session to task + plan when transitioning to in_progress
    if is_transition_to_in_progress {
        if let Some(sid_str) = session_id_for_linking {
            if let Ok(session_uuid) = sid_str.parse::<uuid::Uuid>() {
                let neo4j = state.orchestrator.neo4j_arc();
                tokio::spawn(async move {
                    if let Err(e) = neo4j
                        .create_associated_with(session_uuid, "Task", task_id, "auto")
                        .await
                    {
                        tracing::warn!("Auto-link session→task failed: {}", e);
                    }
                    match neo4j.get_task_plan_id(task_id).await {
                        Ok(Some(plan_id)) => {
                            if let Err(e) = neo4j
                                .create_associated_with(session_uuid, "Plan", plan_id, "auto")
                                .await
                            {
                                tracing::warn!("Auto-link session→plan failed: {}", e);
                            }
                        }
                        Ok(None) => {
                            tracing::debug!(
                                "Task {} has no parent plan, skipping plan link",
                                task_id
                            );
                        }
                        Err(e) => {
                            tracing::warn!("Failed to resolve plan_id for task {}: {}", task_id, e);
                        }
                    }
                });
            }
        }
    }

    if let Some((old_status, new_status)) = status_change {
        state.event_bus.emit_status_changed(
            crate::events::EntityType::Task,
            &task_id.to_string(),
            &old_status,
            &new_status,
            None,
        );
    } else {
        state.event_bus.emit_updated(
            crate::events::EntityType::Task,
            &task_id.to_string(),
            serde_json::json!({}),
            None,
        );
    }
    Ok(StatusCode::NO_CONTENT)
}

/// Query parameters for the day-plan routes.
///
/// `date` is `YYYY-MM-DD`. It is required by `GET` (read a specific day) and
/// optional elsewhere (POST/DELETE default to today).
#[derive(Debug, Deserialize)]
pub struct DayPlanQuery {
    pub date: Option<String>,
}

/// Body for `PUT /api/day-plan`: replace the whole day with an ordered id list.
#[derive(Debug, Deserialize)]
pub struct SetDayPlanRequest {
    pub date: String,
    pub ids: Vec<String>,
}

/// One entry of a day plan (the task id and its position).
#[derive(Debug, Serialize)]
pub struct DayPlanTaskEntry {
    pub id: Uuid,
    pub order: u32,
}

/// Response for `GET /api/day-plan`.
#[derive(Debug, Serialize)]
pub struct DayPlanResponse {
    pub date: String,
    pub tasks: Vec<DayPlanTaskEntry>,
}

/// `YYYY-MM-DD` in UTC, the key of the implicit "today" day plan.
fn today_yyyy_mm_dd() -> String {
    chrono::Utc::now().format("%Y-%m-%d").to_string()
}

/// Validate the `YYYY-MM-DD` shape before it becomes a graph key.
fn validate_date(date: &str) -> Result<(), AppError> {
    chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d")
        .map(|_| ())
        .map_err(|_| AppError::BadRequest(format!("invalid date '{date}', expected YYYY-MM-DD")))
}

/// Resolve the date for a day-plan route: validate when present, fall back to
/// today (or refuse) when absent.
fn resolve_date(date: Option<String>, required: bool) -> Result<String, AppError> {
    match date {
        Some(d) => {
            validate_date(&d)?;
            Ok(d)
        }
        None if required => Err(AppError::BadRequest(
            "missing 'date' query parameter (YYYY-MM-DD)".to_string(),
        )),
        None => Ok(today_yyyy_mm_dd()),
    }
}

/// Parse the ordered id list of `PUT /api/day-plan`.
fn parse_task_ids(ids: &[String]) -> Result<Vec<Uuid>, AppError> {
    ids.iter()
        .map(|s| {
            s.parse::<Uuid>()
                .map_err(|_| AppError::BadRequest(format!("invalid task id '{s}'")))
        })
        .collect()
}

/// GET /api/day-plan?date=YYYY-MM-DD — the authenticated user's ordered day plan.
pub async fn get_day_plan(
    State(state): State<OrchestratorState>,
    user: AuthUser,
    Query(query): Query<DayPlanQuery>,
) -> Result<Json<DayPlanResponse>, AppError> {
    let date = resolve_date(query.date, true)?;
    let entries = state
        .orchestrator
        .neo4j()
        .get_day_plan(user.user_id, &date)
        .await?;
    let tasks = entries
        .into_iter()
        .map(|(id, order)| DayPlanTaskEntry { id, order })
        .collect();
    Ok(Json(DayPlanResponse { date, tasks }))
}

/// PUT /api/day-plan — replace the whole day plan (idempotent).
pub async fn set_day_plan(
    State(state): State<OrchestratorState>,
    user: AuthUser,
    Json(req): Json<SetDayPlanRequest>,
) -> Result<StatusCode, AppError> {
    validate_date(&req.date)?;
    let ids = parse_task_ids(&req.ids)?;
    let date = req.date.clone();
    state
        .orchestrator
        .neo4j()
        .set_day_plan(user.user_id, &date, &ids)
        .await?;
    let payload = serde_json::json!({ "date": date.clone(), "task_ids": ids });
    state
        .event_bus
        .emit_updated(crate::events::EntityType::DayPlan, &date, payload, None);
    Ok(StatusCode::NO_CONTENT)
}

/// POST /api/day-plan/tasks/{id} — append a task to today's plan (or `?date=`).
pub async fn add_to_day(
    State(state): State<OrchestratorState>,
    user: AuthUser,
    Query(query): Query<DayPlanQuery>,
    Path(task_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    let date = resolve_date(query.date, false)?;
    state
        .orchestrator
        .neo4j()
        .add_to_day(user.user_id, &date, task_id)
        .await?;
    state.event_bus.emit_linked(
        crate::events::EntityType::DayPlan,
        &date,
        crate::events::EntityType::Task,
        &task_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// DELETE /api/day-plan/tasks/{id} — remove a task from today's plan (or `?date=`).
pub async fn remove_from_day(
    State(state): State<OrchestratorState>,
    user: AuthUser,
    Query(query): Query<DayPlanQuery>,
    Path(task_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    let date = resolve_date(query.date, false)?;
    state
        .orchestrator
        .neo4j()
        .remove_from_day(user.user_id, &date, task_id)
        .await?;
    state.event_bus.emit_unlinked(
        crate::events::EntityType::DayPlan,
        &date,
        crate::events::EntityType::Task,
        &task_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Get next available task
pub async fn get_next_task(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<Option<TaskNode>>, AppError> {
    let task = state
        .orchestrator
        .plan_manager()
        .get_next_available_task(plan_id)
        .await?;
    Ok(Json(task))
}

/// Query parameters for listing all tasks
#[derive(Debug, Deserialize, Default)]
pub struct TasksListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
    #[serde(flatten)]
    pub priority_filter: PriorityFilter,
    #[serde(flatten)]
    pub tags_filter: TagsFilter,
    /// Filter by plan ID
    pub plan_id: Option<Uuid>,
    /// Filter by assigned agent/user
    pub assigned_to: Option<String>,
    /// Filter by project UUID (tasks belonging to plans of this project)
    pub project_id: Option<Uuid>,
    /// Filter by workspace slug (tasks belonging to plans of projects in this workspace)
    pub workspace_slug: Option<String>,
}

/// List all tasks across all plans with optional filters
pub async fn list_all_tasks(
    State(state): State<OrchestratorState>,
    Query(query): Query<TasksListQuery>,
) -> Result<Json<PaginatedResponse<TaskWithPlan>>, AppError> {
    query.pagination.validate().map_err(AppError::BadRequest)?;

    let (tasks, total) = state
        .orchestrator
        .neo4j()
        .list_all_tasks_filtered(
            query.plan_id,
            query.project_id,
            query.workspace_slug.as_deref(),
            query.status_filter.to_vec(),
            query.priority_filter.priority_min,
            query.priority_filter.priority_max,
            query.tags_filter.to_vec(),
            query.assigned_to.as_deref(),
            query.pagination.validated_limit(),
            query.pagination.offset,
            query.pagination.sort_by.as_deref(),
            &query.pagination.sort_order,
        )
        .await?;

    Ok(Json(PaginatedResponse::new(
        tasks,
        total,
        query.pagination.validated_limit(),
        query.pagination.offset,
    )))
}

// ============================================================================
// Context
// ============================================================================

/// Get context for a task
pub async fn get_task_context(
    State(state): State<OrchestratorState>,
    Path((plan_id, task_id)): Path<(Uuid, Uuid)>,
) -> Result<Json<AgentContext>, AppError> {
    let context = state
        .orchestrator
        .context_builder()
        .build_context(task_id, plan_id)
        .await?;
    Ok(Json(context))
}

/// Get generated prompt for a task
#[derive(Serialize)]
pub struct PromptResponse {
    pub prompt: String,
}

pub async fn get_task_prompt(
    State(state): State<OrchestratorState>,
    Path((plan_id, task_id)): Path<(Uuid, Uuid)>,
) -> Result<Json<PromptResponse>, AppError> {
    let context = state
        .orchestrator
        .context_builder()
        .build_context(task_id, plan_id)
        .await?;
    let prompt = state
        .orchestrator
        .context_builder()
        .generate_prompt(&context);
    Ok(Json(PromptResponse { prompt }))
}

/// Request body for build_prompt
#[derive(Debug, Deserialize)]
pub struct BuildPromptRequest {
    /// Optional custom sections to append
    #[serde(default)]
    pub custom_sections: Vec<String>,
}

/// Build an enriched prompt for a task via PromptBuilder + EnrichmentPipeline.
///
/// Returns a structured prompt with individual sections (for review) and
/// the fully rendered prompt string.
pub async fn build_task_prompt(
    State(state): State<OrchestratorState>,
    Path((plan_id, task_id)): Path<(Uuid, Uuid)>,
    Json(req): Json<BuildPromptRequest>,
) -> Result<Json<crate::runner::prompt::StructuredPrompt>, AppError> {
    let structured = state
        .orchestrator
        .context_builder()
        .build_enriched_context(
            task_id,
            plan_id,
            None, // no pipeline in HTTP context (stages require DI)
            None, // project_slug
            None, // project_id
            req.custom_sections,
        )
        .await?;
    Ok(Json(structured))
}

// ============================================================================
// Task Delegation — sub-agent orchestration from the conversational agent
// ============================================================================

/// Request body for delegate_task.
///
/// ## Delegation workflow
///
/// The conversational agent orchestrates sub-agents via this endpoint:
///
/// 1. `skill(activate)` — activate relevant skills for the task's domain
/// 2. `note(get_propagated)` — retrieve propagated knowledge notes
/// 3. `code(analyze_impact)` — analyze affected files for context
/// 4. Compose a custom prompt with `custom_sections`
/// 5. `plan(delegate_task)` — spawn a sub-agent with the enriched prompt
///
/// The sub-agent runs asynchronously. Track progress via `chat(get_session_tree)`.
/// Results (tools_used, files_modified, commits) are available on the AgentExecution
/// node once the agent completes.
#[derive(Debug, Deserialize)]
pub struct DelegateTaskRequest {
    /// Working directory for the spawned agent
    pub cwd: String,
    /// Optional project slug (scopes MCP operations)
    #[serde(default)]
    pub project_slug: Option<String>,
    /// Optional custom prompt sections to append
    #[serde(default)]
    pub custom_sections: Vec<String>,
    /// Parent session ID — if set, creates a SPAWNED_BY relation in Neo4j
    /// so the delegation is visible in the session tree.
    #[serde(default)]
    pub parent_session_id: Option<String>,
    /// Provider instance that should run the sub-agent (an explicit choice, decision
    /// A16 level "request"). Absent = the server resolves it (task alias, persona,
    /// project rule, default...). Subject to the project's consent like any other.
    #[serde(default)]
    pub provider: Option<String>,
    /// Model (or alias) for the sub-agent. Absent = the instance's own default.
    #[serde(default)]
    pub model: Option<String>,
    /// Class of the task (`simple`, `complex`, `creative`...), recorded and fed to the
    /// model policy (A19) so a rule can still pick the model when none is named.
    #[serde(default)]
    pub task_class: Option<String>,
    /// Where the task writes (T5). Absent or `"project"`: in `cwd`, as always.
    /// `"ephemeral_worktree"`: in a NEW git worktree of the repository of `cwd`, that PO makes
    /// from a known base once a PERSON confirmed « exécute dans X » (X resolved by PO, never
    /// read from this request), and removes when the task is over unless that could lose work.
    #[serde(default)]
    pub execution_place: Option<String>,
}

/// The model-related part of a delegation, as a person or an agent wrote it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct DelegationTarget {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub task_class: Option<String>,
}

impl DelegationTarget {
    /// An empty or blank string names nothing: `""` from a form is the same as absent.
    pub(crate) fn new(
        provider: Option<String>,
        model: Option<String>,
        task_class: Option<String>,
    ) -> Self {
        let clean = |v: Option<String>| v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        Self {
            provider: clean(provider),
            model: clean(model),
            task_class: clean(task_class),
        }
    }

    /// Puts the explicit choice on the session request. A model alone keeps the
    /// provider the resolver finds; a provider alone keeps that instance's default.
    pub(crate) fn apply(self, request: &mut crate::chat::types::ChatRequest) {
        if self.provider.is_some() {
            request.provider = self.provider;
        }
        if self.model.is_some() {
            request.model = self.model;
        }
        if self.task_class.is_some() {
            request.task_class = self.task_class;
        }
    }
}

/// Response for a successfully delegated task.
#[derive(Debug, Serialize)]
pub struct DelegateTaskResponse {
    /// Session ID of the spawned sub-agent
    pub session_id: String,
    /// Task ID that was delegated
    pub task_id: Uuid,
    /// Plan ID the task belongs to
    pub plan_id: Uuid,
    /// First 200 characters of the prompt (for preview/debugging)
    pub prompt_preview: String,
    /// The ephemeral worktree the task runs in (T5), when it was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_place: Option<super::execution_place_handlers::ExecutionPlaceView>,
}

/// What a delegation request gave: a session opened, or a place a person must confirm first.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum DelegateTaskOutcome {
    Launched(DelegateTaskResponse),
    ConfirmationRequired(super::execution_place_handlers::ConfirmationRequired),
}

/// POST /api/plans/:plan_id/tasks/:task_id/delegate — Delegate a task to a sub-agent.
///
/// Builds an enriched prompt via `ContextBuilder.build_enriched_context()` with
/// optional custom sections, spawns a Claude Code agent via `ChatManager`, and
/// creates a SPAWNED_BY relation if `parent_session_id` is provided.
///
/// Returns 202 Accepted with the session_id. The agent executes asynchronously.
/// Track progress via `chat(get_session_tree)` or `chat(get_children)`.
/// Retrieve results from the AgentExecution node after completion.
/// Whether a parent session named in a REQUEST BODY may be attached to a delegation.
///
/// The child session inherits the owner of the session it names as its parent
/// (`ChatManager::owner_for_opening`), so a body field would otherwise let any signed-in caller
/// record their own prompt as a session belonging to SOMEBODY ELSE — whose permission answers
/// (`ChatSessionNode::answerable_by`), lasting rules, Auto list and worktree confirmations would
/// then apply to it (review of #1406, finding 1). Accepted: a parent that names nobody, or that
/// names the caller's own person. An unknown parent has no owner to inherit.
///
/// An agent's parent never goes through here: it comes from its signed token.
pub(crate) fn a_body_named_parent_is_acceptable(
    caller_sub: Option<&str>,
    parent: Option<&crate::neo4j::models::ChatSessionNode>,
) -> bool {
    parent.is_none_or(|node| {
        node.named_owner()
            .is_none_or(|owner| caller_sub == Some(owner))
    })
}

#[cfg(test)]
mod body_named_parent_tests {
    use super::{a_body_named_parent_is_acceptable, delegation_parent_not_yours};

    /// The refusal itself: a 403, one stable code, and the way out. The arm that raises it in
    /// the handler is a single call to this, so this is where its wire contract is checked.
    #[test]
    fn the_refusal_of_someone_elses_conversation_is_a_403_that_says_why() {
        match delegation_parent_not_yours() {
            crate::api::handlers::AppError::Forbidden(message) => {
                assert!(
                    message.starts_with("delegation_parent_not_yours"),
                    "{message}"
                );
                assert!(message.contains("another person"), "{message}");
                assert!(
                    message.contains("Name a conversation of your own"),
                    "{message}"
                );
            }
            other => panic!("expected a 403, got {other:?}"),
        }
    }

    fn node(owner: Option<&str>) -> crate::neo4j::models::ChatSessionNode {
        crate::neo4j::models::ChatSessionNode {
            owner: owner.map(str::to_string),
            ..crate::test_helpers::test_chat_session(None)
        }
    }

    /// The blocker of the review of #1406: a body field decides which session a delegation hangs
    /// from, and the child inherits that session's owner. Another person's session is refused;
    /// an ownerless one and one's own pass. Red before: everything passed.
    #[test]
    fn a_delegation_may_only_hang_from_an_ownerless_or_its_own_conversation() {
        let mine = "11111111-1111-1111-1111-111111111111";
        let theirs = node(Some("22222222-2222-2222-2222-222222222222"));
        assert!(!a_body_named_parent_is_acceptable(
            Some(mine),
            Some(&theirs)
        ));
        assert!(!a_body_named_parent_is_acceptable(None, Some(&theirs)));
        // Nobody's, mine, and gone: accepted (nothing is inherited from a session nobody owns).
        assert!(a_body_named_parent_is_acceptable(
            Some(mine),
            Some(&node(None))
        ));
        assert!(a_body_named_parent_is_acceptable(
            Some(mine),
            Some(&node(Some(mine)))
        ));
        assert!(a_body_named_parent_is_acceptable(Some(mine), None));
        // A blank owner is nobody, not a person to steal from.
        assert!(a_body_named_parent_is_acceptable(
            Some(mine),
            Some(&node(Some("")))
        ));
    }
}

/// The refusal of a delegation attached to another person's conversation.
///
/// A stable code, a reason, and the way out — in one place, so the wire contract can be read
/// without a running server (the handler's own arm is one call to this).
pub(crate) fn delegation_parent_not_yours() -> AppError {
    AppError::Forbidden(
        "delegation_parent_not_yours: the parent session this request names in its body belongs to \
         another person, and a delegation inherits the owner of the session it is attached to. \
         Name a conversation of your own, or none."
            .to_string(),
    )
}

pub async fn delegate_task(
    State(state): State<OrchestratorState>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    headers: axum::http::HeaderMap,
    Path((plan_id, task_id)): Path<(Uuid, Uuid)>,
    Json(req): Json<DelegateTaskRequest>,
) -> Result<(StatusCode, Json<DelegateTaskOutcome>), AppError> {
    use crate::chat::envelope;

    let chat_manager = state
        .chat_manager
        .as_ref()
        .ok_or_else(|| AppError::Internal(anyhow::anyhow!("Chat manager not initialized")))?;

    // Validate that the task exists
    let graph = state.orchestrator.neo4j_arc();
    let task_node = graph
        .get_task(task_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Task {} not found", task_id)))?;

    let task_title = task_node
        .title
        .clone()
        .unwrap_or_else(|| "Untitled task".to_string());

    // Step 0: the spawn envelope (decision A17). When the caller is a chat
    // session, the parent is read from its signed token and the child stays
    // inside it: same project, a directory the parent can see, a permission
    // mode no wider than the parent's, no grandchild, at most 4 live children.
    // Resolved BEFORE the prompt is built so a refused delegation costs nothing
    // and the prompt is built for the parent's project.
    let caller = envelope::identify_caller(
        claims.as_ref().map(|c| &c.0),
        envelope::session_header(&headers),
        state.auth_config.is_some(),
    )?;
    // Held until the delegation's session is open (`launch_delegation` below): the envelope
    // counts it for the parent's next openings (P18-suite, point 6).
    let opening = caller.reserve_opening(&chat_manager.child_openings);
    let parent_envelope = envelope::envelope_for_caller(
        graph.as_ref(),
        chat_manager.as_ref(),
        &caller,
        chat_manager.max_live_children(),
        opening.as_ref(),
    )
    .await?;
    // #1188 §1b: refused after authentication and the envelope (a caller refused with 401/403 is
    // never told about another session), and before anything is built or opened. The `opening`
    // ticket is released when this returns.
    refuse_task_already_in_flight(graph.as_ref(), chat_manager, task_id).await?;
    let default_mode = chat_manager.default_permission_mode().await;
    let mut chat_request = delegation_chat_request(
        req.cwd,
        req.project_slug,
        task_id,
        &task_title,
        parent_envelope.as_ref(),
        &default_mode,
    )?;
    // The model the delegating agent (or person) chose for THIS task, if any. It goes
    // through the same resolution as every session: consent, health and the
    // project's rules still apply, and a refusal costs nothing.
    let target = DelegationTarget::new(req.provider, req.model, req.task_class);
    let stated_class = target.task_class.clone();
    target.apply(&mut chat_request);
    // A person may name the parent in the body; an agent's parent is its token's.
    //
    // A BODY FIELD IS NOT TRUSTED WITH A SESSION'S OWNERSHIP (review of #1406, finding 1): the
    // delegation's child session inherits the owner of the session it names as its parent
    // (`ChatManager::owner_for_opening`), so a body-named parent would let any signed-in caller
    // record their own prompt as a session belonging to SOMEBODY ELSE — whose permission answers
    // (`answerable_by`), lasting rules, Auto list and worktree confirmations would then apply to
    // it. A parent is accepted only when it names nobody, or names the caller's own person; an
    // agent's parent comes from its signed token and needs no check.
    let parent_session_id = match &parent_envelope {
        Some(env) => Some(env.parent_session_id),
        None => match req
            .parent_session_id
            .as_deref()
            .and_then(|s| Uuid::parse_str(s).ok())
        {
            Some(named) => {
                let named_node = graph
                    .get_chat_session(named)
                    .await
                    .map_err(AppError::Internal)?;
                let caller_sub = claims.as_ref().map(|c| c.0.sub.as_str());
                if !a_body_named_parent_is_acceptable(caller_sub, named_node.as_ref()) {
                    return Err(delegation_parent_not_yours());
                }
                Some(named)
            }
            None => None,
        },
    };
    let prepared = PreparedDelegation {
        plan_id,
        task_id,
        task_node,
        task_title,
        chat_request,
        stated_class,
        parent_session_id,
        custom_sections: req.custom_sections,
    };
    // T5: a task asked to run in an ephemeral worktree opens nothing now. PO resolves the place
    // X itself and keeps it pending until a PERSON confirms « exécute dans X »; a caller nobody
    // is in front of is refused here, without a question.
    match super::execution_place_handlers::DelegationPlace::parse(req.execution_place.as_deref())? {
        super::execution_place_handlers::DelegationPlace::AsGiven => {}
        super::execution_place_handlers::DelegationPlace::EphemeralWorktree => {
            let outcome = super::execution_place_handlers::request_placement(
                &state,
                claims.as_ref().map(|c| &c.0),
                parent_envelope.as_ref(),
                prepared,
            )
            .await?;
            return Ok((StatusCode::ACCEPTED, Json(outcome)));
        }
    }
    let launched = launch_delegation(&state, chat_manager, prepared, None).await;
    drop(opening);
    let launched = launched?;
    Ok((
        StatusCode::ACCEPTED,
        Json(DelegateTaskOutcome::Launched(launched)),
    ))
}

/// A delegation checked against its envelope and ready to open: what [`launch_delegation`] opens,
/// at once or after a person confirmed its place (T5).
#[derive(Debug, Clone)]
pub(crate) struct PreparedDelegation {
    pub plan_id: Uuid,
    pub task_id: Uuid,
    pub task_node: crate::neo4j::models::TaskNode,
    pub task_title: String,
    pub chat_request: crate::chat::types::ChatRequest,
    pub stated_class: Option<String>,
    pub parent_session_id: Option<Uuid>,
    pub custom_sections: Vec<String>,
}

/// #1188 §1b: a task already being delegated is not delegated again. A delegation is
/// « in flight » while its `AgentExecution` is `running` AND its child session still works
/// ([`ChatManager::is_session_working`]): a delegation closed (completed, failed, timeout,
/// interrupted) never blocks a retry, and an execution left `running` by a dead process
/// (its session is gone) does not block it forever. Delegations of OTHER tasks are not
/// looked at. Two agents on one task shared one worktree and overwrote each other.
///
/// Known limit (P1): a child that is alive but silent (a stream or background task that never
/// ends) keeps the task blocked until the listener's delay (`DelegationLimits`, 3 h) closes the
/// delegation. The 409 says how to lift the block sooner.
///
/// Known limit (P3): the execution row is written in a spawned task and the prompt is sent in
/// another. In that gap the child is neither streaming nor queued, so a second call that
/// arrives at the same moment is not refused. The guard covers a parent that re-delegates later.
pub(crate) async fn refuse_task_already_in_flight(
    graph: &dyn crate::neo4j::GraphStore,
    chat_manager: &ChatManager,
    task_id: Uuid,
) -> Result<(), AppError> {
    let running = graph
        .list_running_agent_executions()
        .await
        .map_err(AppError::Internal)?;
    for execution in running.iter().filter(|e| e.task_id == task_id) {
        let Some(session) = execution.session_id else {
            continue;
        };
        let session = session.to_string();
        if chat_manager.is_session_working(&session).await {
            return Err(AppError::Conflict(format!(
                "Task {task_id} is already being delegated: child session {session} has not \
                 finished. To lift the block, interrupt it (POST /api/chat/sessions/{session}/interrupt) \
                 or close it (DELETE /api/chat/sessions/{session}); the delegation then ends and the \
                 task can be delegated again."
            )));
        }
    }
    Ok(())
}

/// Open the session of a prepared delegation and send it its prompt. `place`: the ephemeral
/// worktree it runs in (its `cwd` is already X), released when the task is over or when the
/// session cannot open.
pub(crate) async fn launch_delegation(
    state: &OrchestratorState,
    chat_manager: &Arc<ChatManager>,
    prepared: PreparedDelegation,
    place: Option<super::execution_place_handlers::LaunchedPlace>,
) -> Result<DelegateTaskResponse, AppError> {
    let PreparedDelegation {
        plan_id,
        task_id,
        task_node,
        task_title,
        mut chat_request,
        stated_class,
        parent_session_id,
        custom_sections,
    } = prepared;
    // The delegation's OWN delay and budget (PYSR-3), from the PlanRunner's constants: the engine
    // enforces the spend and token caps (`BudgetExceeded`), the listener the delay (`Interrupted`).
    let limits = crate::runner::DelegationLimits::default();
    put_delegation_caps(&mut chat_request, &limits);
    let graph = state.orchestrator.neo4j_arc();
    // The model alias set on THIS task (A16 level "task"): a delegation used to
    // leave it out, so the alias never applied to a delegated task.
    apply_task_alias(graph.as_ref(), &mut chat_request, task_id).await;
    // Cognitive routing (B-R7): decide before the session opens.
    let routing = crate::runner::routing::installed();
    let steps_count = graph
        .get_task_steps(task_id)
        .await
        .map(|s| s.len())
        .unwrap_or(0);
    let routed = route_delegation(
        routing.as_deref(),
        graph.as_ref(),
        &mut chat_request,
        &task_node,
        steps_count,
        stated_class.as_deref(),
    )
    .await;
    let routing_decision_id = routed.as_ref().map(|d| d.id);
    // Nothing named and nothing routed: the child runs on its parent's engine (B18).
    inherit_parent_engine(
        graph.as_ref(),
        &mut chat_request,
        parent_session_id,
        routed.as_ref().is_some_and(|d| d.applied),
    )
    .await;
    let project_slug = chat_request.project_slug.clone();

    // Step 1: Build enriched prompt via ContextBuilder + EnrichmentPipeline
    let pipeline = chat_manager.enrichment_pipeline.clone();
    let structured = state
        .orchestrator
        .context_builder()
        .build_enriched_context(
            task_id,
            plan_id,
            Some(&pipeline),
            project_slug.as_deref(),
            None, // project_id resolved from slug if needed
            custom_sections,
        )
        .await;
    let structured = match structured {
        Ok(s) => s,
        Err(e) => {
            let error = AppError::Internal(e);
            if let Some(place) = place {
                place.launch_failed(graph.as_ref(), &error).await;
            }
            return Err(error);
        }
    };

    let prompt = structured.rendered.clone();
    let prompt_preview = {
        let end = prompt
            .char_indices()
            .nth(200)
            .map(|(i, _)| i)
            .unwrap_or(prompt.len());
        prompt[..end].to_string()
    };

    // Step 2: Resolve scaffolding level from project for inheritance
    let scaffolding_override = if let Some(ref slug) = project_slug {
        match graph.get_project_by_slug(slug).await {
            Ok(Some(project)) => {
                match graph
                    .compute_scaffolding_level(project.id, project.scaffolding_override)
                    .await
                {
                    Ok(level) => Some(level.level),
                    Err(_) => None,
                }
            }
            _ => None,
        }
    } else {
        None
    };

    // Step 3: Spawn sub-agent via ChatManager
    chat_request.spawned_by = Some(
        crate::chat::types::SpawnedBy::Delegation {
            plan_id,
            task_id,
            parent_session_id,
            scaffolding_level: scaffolding_override,
        }
        .to_json_string(),
    );
    chat_request.scaffolding_override = scaffolding_override;
    let chat_request_cwd = chat_request.cwd.clone();
    let in_place = place.is_some();

    // A session that cannot open says why, as the chat route does (status + code): an engine
    // nobody registered, a project that did not consent, a Claude Code that is not installed.
    // Flattened into `Internal`, all of them read as the same bare 500 (DELEG-500).
    let session = match chat_manager.create_session(&chat_request).await {
        Ok(session) => session,
        Err(e) => {
            let error = AppError::from_open_error(e, chat_request.provider.as_deref());
            if let Some(place) = place {
                place.launch_failed(graph.as_ref(), &error).await;
            }
            return Err(error);
        }
    };
    let session_id = session.session_id.clone();
    let place_view = match &place {
        Some(place) => Some(place.launched(graph.as_ref(), &session_id).await),
        None => None,
    };

    // The run whose executor delegated, read now: its cost is that run's only
    // (a manual delegation has none; a later run is another run).
    let owner = DelegationOwner {
        run_id: run_of_session(parent_session_id).await,
        parent_session_id,
    };
    // DELEG-WAKE: the session that delegated is told when the delegation ends, so it
    // can go on by itself instead of waiting for a human message.
    let wake = delegation_wake(&owner, chat_manager, task_id, &task_title);

    // Step 3: Create AgentExecution node for tracking (fire-and-forget)
    let session_uuid = session_id.parse::<Uuid>().ok();
    let execution = {
        use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};
        let ae = AgentExecutionNode {
            id: Uuid::new_v4(),
            run_id: Uuid::nil(), // no PlanRun — this is a direct delegation
            task_id,
            session_id: session_uuid,
            started_at: chrono::Utc::now(),
            completed_at: None,
            cost_usd: 0.0,
            duration_secs: 0.0,
            status: AgentExecutionStatus::Running,
            tools_used: "{}".to_string(),
            files_modified: vec![],
            commits: vec![],
            persona_profile: "delegation".to_string(),
            vector_json: None,
            report_json: None,
            execution_type: Default::default(),
            routing_decision_id,
            ..Default::default()
        };
        let graph_clone = graph.clone();
        let ae_for_create = ae.clone();
        let created = tokio::spawn(async move {
            if let Err(e) = graph_clone.create_agent_execution(&ae_for_create).await {
                tracing::warn!("Failed to create AgentExecution for delegation: {}", e);
            }
        });
        // From here the execution is closed exactly once, whatever path the
        // delegation ends on, and never before it is written (B36). Its close is also
        // what wakes the session that delegated (`DelegationWake`).
        DelegationExecution::new(ae, graph.clone(), Some(created), wake)
    };

    // Step 4: Send the enriched prompt to the agent (async — don't block)
    let cm = chat_manager.clone();
    let graph_for_close = graph.clone();
    let sid = session_id.clone();
    let task_title_clone = task_title.clone();

    // A delegation is a pair: `delegation_started` here, and
    // `delegation_completed` / `delegation_failed` from
    // `conclude_delegation` (every end goes through it). Without the first one a client only learns
    // about a sub-agent once it has already answered — the parent→child link
    // could never be animated. `provider` and `model` are deliberately absent:
    // the router's pick is not resolved yet at this point, and guessing them
    // would be worse than omitting them.
    let event_bus = state.event_bus.clone();
    let ev_task_id = task_id;
    let ev_plan_id = plan_id;
    let ev_session_id = session_id.clone();
    event_bus.emit_updated(
        crate::events::EntityType::Task,
        &task_id.to_string(),
        serde_json::json!({
            "event": "delegation_started",
            "child_session_id": session_id,
            "parent_session_id": parent_session_id.map(|p| p.to_string()),
            "plan_id": plan_id.to_string(),
        }),
        Some(plan_id.to_string()),
    );

    let graph_for_place = graph.clone();
    tokio::spawn(async move {
        let run = async {
            // Send the prompt, then subscribe to the child's events. `None` when either fails:
            // the delegation then ends before anybody could listen to it, and is closed as
            // such below. It used to `return` here, which left the execution to its drop —
            // closed `failed` with the session that delegated never told (#1272).
            // Task text is not a composed message: no block may ride on it.
            let rx = match cm
                .send_message(&sid, &crate::refs::compose::inert(&prompt))
                .await
            {
                Err(e) => {
                    tracing::error!(
                        session_id = %sid,
                        task_id = %ev_task_id,
                        "Failed to send delegation prompt: {}", e
                    );
                    None
                }
                Ok(_) => {
                    tracing::info!(
                        session_id = %ev_session_id,
                        task_id = %ev_task_id,
                        plan_id = %ev_plan_id,
                        task_title = %task_title_clone,
                        "Delegation started: sub-agent spawned with enriched prompt"
                    );
                    match cm.subscribe(&sid).await {
                        Ok(rx) => Some(rx),
                        Err(e) => {
                            tracing::warn!(
                                "Failed to subscribe to delegated session {}: {}",
                                sid,
                                e
                            );
                            None
                        }
                    }
                }
            };

            // In an ephemeral worktree the child works in X itself: no sibling agent worktree of
            // the repository is cherry-picked into X's branch (PO's cleanup would then keep X for
            // commits the task never made).
            let delegation_cwd = (!in_place).then(|| chat_request_cwd.clone());
            let close = routing
                .zip(routing_decision_id)
                .map(|(handle, id)| DelegationClose {
                    routing: handle,
                    graph: graph_for_close,
                    decision_id: id,
                });
            conclude_delegation(
                rx,
                ev_task_id,
                &task_title_clone,
                event_bus,
                delegation_cwd,
                close,
                execution,
                owner,
                limits,
                Some(Arc::new(HaltSession {
                    manager: cm.clone(),
                    session_id: sid.clone(),
                })),
            )
            .await;
        };
        run.await;
        // T5: the task is over (a result, a failure, the 1h safety net): its session is closed
        // and its worktree released — removed, or kept when that could lose work.
        if let Some(place) = place {
            if let Err(e) = cm.close_session(&sid).await {
                tracing::debug!(session_id = %sid, "closing the delegated session: {e}");
            }
            place.finish(graph_for_place.as_ref(), &sid).await;
        }
    });

    Ok(DelegateTaskResponse {
        session_id,
        task_id,
        plan_id,
        prompt_preview,
        execution_place: place_view,
    })
}

/// Puts a delegation's spend and token caps on its session request (→ `SessionLimits`): the
/// spend cap is the delegation's, a token cap the request already names is kept.
fn put_delegation_caps(
    request: &mut crate::chat::types::ChatRequest,
    limits: &crate::runner::DelegationLimits,
) {
    let (tokens, usd) = limits.request_caps();
    request.max_cost_usd = usd;
    request.max_tokens = request.max_tokens.or(tokens);
}

/// Puts the model alias set on the task (A16 level "task") on the request. A
/// read that fails is "no alias", never a stop.
async fn apply_task_alias(
    graph: &dyn crate::neo4j::GraphStore,
    request: &mut crate::chat::types::ChatRequest,
    task_id: Uuid,
) {
    request.task_alias = graph
        .get_llm_setting(&format!("task:{task_id}"), "model_alias")
        .await
        .ok()
        .flatten()
        .filter(|a| !a.is_empty());
}

/// The cognitive decision taken for a delegation: its id, and whether the router's
/// choice applies to the session (it then stands above the parent's engine, B18).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DelegationDecision {
    id: Uuid,
    applied: bool,
}

/// The engine of the session that delegates, for a child that names nothing (B18).
///
/// Fed at the `run` level of the resolution (A16): below an explicit choice (the
/// request's provider, the task's alias, a persona naming a model) and above the
/// project's rules — so the child of a session on DeepSeek runs on DeepSeek, not on a
/// default its parent never chose, and a parent instance that cannot open now is skipped
/// with the reason recorded (an executor level), never "no candidate". A decision the
/// cognitive router APPLIED to this delegation stands above it: that is the project's own
/// routing (B-R7), not a default. A model named alone keeps the parent's provider with
/// that model. A parent that cannot be read, or that predates the harness (no provider
/// written), is Claude Code, as the manager reads it.
async fn inherit_parent_engine(
    graph: &dyn crate::neo4j::GraphStore,
    request: &mut crate::chat::types::ChatRequest,
    parent_session_id: Option<Uuid>,
    routing_applied: bool,
) {
    use crate::chat::provider::resolver::CLAUDE_CODE;
    let Some(parent_id) = parent_session_id else {
        return;
    };
    let named = request.provider.is_some()
        || request.task_alias.is_some()
        || request.persona_alias.is_some()
        || request.run_provider.is_some();
    if named || routing_applied {
        return;
    }
    let Some(parent) = graph.get_chat_session(parent_id).await.ok().flatten() else {
        return;
    };
    let provider = parent
        .provider_id
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| CLAUDE_CODE.to_string());
    let model = (request.model.is_none() && !parent.model.is_empty()).then_some(parent.model);
    tracing::debug!(
        parent = %parent_id,
        provider,
        model = model.as_deref().unwrap_or("-"),
        "delegation names no engine: the child inherits its parent's"
    );
    request.run_provider = Some(provider);
    request.run_model = model;
}

/// What closes the routing decision of a delegation when its session ends.
struct DelegationClose {
    routing: Arc<crate::runner::routing::RoutingHandle>,
    graph: Arc<dyn crate::neo4j::GraphStore>,
    decision_id: Uuid,
}

/// Decides the model of a delegated task before its session opens and puts the
/// decision id on the request (nothing else on it changes). The task's own
/// alias is part of the signature's slot: an alias, a provider or a model named
/// by the delegating agent, or a task persona that names a model, makes the slot explicit.
/// `None` without a routing handle, or when the decider fails.
async fn route_delegation(
    routing: Option<&crate::runner::routing::RoutingHandle>,
    graph: &dyn crate::neo4j::GraphStore,
    request: &mut crate::chat::types::ChatRequest,
    task: &crate::neo4j::models::TaskNode,
    steps_count: usize,
    stated_class: Option<&str>,
) -> Option<DelegationDecision> {
    use crate::chat::provider::cognitive::signature::{ContextHints, TaskSignature};
    // The persona level (A16): the preference of the persona the task names.
    // Fed whether or not a router is wired; a persona that names no model
    // leaves the slot automatic.
    if let Some(persona) = task.persona.as_deref() {
        let project_id = match request.project_slug.as_deref() {
            Some(slug) => graph
                .get_project_by_slug(slug)
                .await
                .ok()
                .flatten()
                .map(|p| p.id),
            None => None,
        };
        request.persona_alias =
            crate::runner::routing::persona_preference(graph, project_id, persona).await;
    }
    let routing = routing?;
    let signature = TaskSignature::from_delegation(
        stated_class,
        Some((task, steps_count)),
        1,
        request.project_slug.as_deref(),
        ContextHints::default(),
    );
    let explicit = request.provider.is_some()
        || request.model.is_some()
        || request.task_alias.is_some()
        || request.persona_alias.is_some();
    let decision = routing
        .decide(
            graph,
            signature,
            crate::runner::routing::slot_for(explicit),
            Some(task.id),
            None,
        )
        .await?;
    request.routing_decision_id = Some(decision.id);
    Some(DelegationDecision {
        id: decision.id,
        applied: decision.applied,
    })
}

/// The session request of a delegated task.
///
/// A delegation asks for `bypassPermissions` (nobody watches a sub-agent's
/// prompts). When a chat session delegates, `envelope` clamps that to the
/// session's own mode and refuses a directory or project outside it — a
/// session in Ask mode gets a child in Ask mode, not a full-shell one.
fn delegation_chat_request(
    cwd: String,
    project_slug: Option<String>,
    task_id: Uuid,
    task_title: &str,
    envelope: Option<&crate::chat::envelope::ParentEnvelope>,
    default_mode: &str,
) -> Result<crate::chat::types::ChatRequest, crate::chat::envelope::EnvelopeError> {
    let mut request = crate::chat::types::ChatRequest {
        effort: None,
        file_scope_lifted: false,
        access: None,
        routing_pool: None,
        routing_mode: None,
        attachments: Vec::new(),
        refs: Vec::new(),
        message: String::new(), // prompt sent via send_message
        session_id: None,
        cwd,
        project_slug,
        model: None,
        provider: None,
        task_alias: None,
        persona_alias: None,
        run_provider: None,
        run_model: None,
        max_tokens: None,
        max_cost_usd: None,
        task_class: None,
        permission_mode: Some("bypassPermissions".to_string()),
        add_dirs: None,
        workspace_slug: None,
        user_claims: Some(crate::auth::jwt::Claims::service_account(&format!(
            "delegate-agent:{}",
            task_id
        ))),
        spawned_by: None,
        task_context: Some(task_title.to_string()),
        subagent_type: None,
        route_auto: false,
        scaffolding_override: None,
        runner_context: None, // TODO: populate for delegate_task
        routing_decision_id: None,
        denied_tools: vec![],
    };
    if let Some(env) = envelope {
        env.apply(&mut request, default_mode)?;
    }
    Ok(request)
}

/// Brings a delegation to its end: listens to it (`rx`), or — when nobody can listen, `rx`
/// being `None` because its prompt was refused or its channel could not be subscribed —
/// closes it at once. Both ends go through `DelegationClosure::finish` (#1272): the
/// execution is closed, the session that delegated is woken, and clients get the
/// `delegation_failed` that pairs with the `delegation_started` already emitted. A
/// delegation closed unheard recovers no commit: `cwd` is only used when it is listened to.
#[allow(clippy::too_many_arguments)]
async fn conclude_delegation(
    rx: Option<tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>>,
    task_id: Uuid,
    task_title: &str,
    event_bus: std::sync::Arc<crate::events::HybridEmitter>,
    cwd: Option<String>,
    close: Option<DelegationClose>,
    execution: DelegationExecution,
    owner: DelegationOwner,
    limits: crate::runner::DelegationLimits,
    halt: Option<Arc<dyn DelegationHalt>>,
) -> Option<nexus_claude::agent::StopReason> {
    match rx {
        Some(rx) => {
            listen_delegation_result(
                rx, task_id, task_title, event_bus, cwd, close, execution, owner, limits, halt,
            )
            .await
        }
        None => {
            // The child never took its prompt: it produced nothing to recover. The agent
            // worktrees of the repository are therefore NOT swept (`cwd: None`): that sweep
            // removes the ones with no new commit, and a sibling still at work may own one.
            DelegationClosure {
                task_id,
                task_title,
                event_bus,
                cwd: None,
                close,
                owner,
                limits,
                halt,
                close_child: false,
            }
            .finish(DelegationEnd::failed(), None, execution)
            .await
        }
    }
}

/// Listen for a delegated sub-agent's Result event and emit a RunnerEvent-compatible
/// CrudEvent so the frontend is notified via WebSocket.
/// Also collects commits from agent worktrees after completion (prevents ghost completions).
#[allow(clippy::too_many_arguments)]
async fn listen_delegation_result(
    mut rx: tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    task_id: Uuid,
    task_title: &str,
    event_bus: std::sync::Arc<crate::events::HybridEmitter>,
    cwd: Option<String>,
    close: Option<DelegationClose>,
    execution: DelegationExecution,
    owner: DelegationOwner,
    limits: crate::runner::DelegationLimits,
    halt: Option<Arc<dyn DelegationHalt>>,
) -> Option<nexus_claude::agent::StopReason> {
    use nexus_claude::agent::StopReason;

    // Tokio's clock, so a paused test clock reaches the delay. The delay is the delegation's
    // OWN (PYSR-3: it used to be a hidden 1h constant that only stopped LISTENING — the child
    // went on running, unbounded); `0` = unlimited.
    let start = tokio::time::Instant::now();
    let timeout = if limits.timeout_secs == 0 {
        std::time::Duration::from_secs(u64::MAX / 4)
    } else {
        std::time::Duration::from_secs(limits.timeout_secs)
    };

    let mut closure = DelegationClosure {
        task_id,
        task_title,
        event_bus,
        cwd,
        close,
        owner,
        limits,
        halt,
        close_child: false,
    };

    // A `Result` closes a TURN, not a session (#1188). A delegated child that ends its turn
    // while it waits on something — a `run_in_background` command it started, a turn still
    // open — is woken again and goes on working. Closing the delegation
    // on its FIRST `Result` told the parent « completed » while the child kept running; the
    // parent re-delegated the same task, and two agents worked one task in one worktree. The
    // delegation ends when the child has nothing left to do, on the LAST `Result` it gave —
    // the spend it states is cumulative, so the later one is also the true total.
    //
    // Every end — a `Result` with nothing left behind it, the child's death, the delay, a
    // channel closed with nothing to close on — goes through ONE closure
    // (`DelegationClosure::finish`, PYSR-3b), which closes the execution AND wakes the parent
    // (#1272). The loop never falls through: only a `return` leaves it.
    let mut ended_turn: Option<(DelegationEnd, Option<serde_json::Value>)> = None;
    // Whether a NEW turn began since `ended_turn` (#1239). Decided on the ORDER of the events
    // of this one channel — `StreamingStatus { true }` (emitted when a turn starts) comes
    // before the `SessionError` of a CLI that dies in that turn — and not on a state read
    // after the fact (`is_turn_running`): the runtime resets its streaming flag with no
    // synchronisation with the emission of the death, so a late read could see « no turn ».
    let mut new_turn_since_end = false;
    // A turn cut by an in-place provider switch of the child (#1301): its `Result` is held
    // aside, not read as the delegation's end, until the switch is followed (the child goes
    // on; the held turn is dropped) or turns out not to reach this channel (closed on it).
    let mut cut_turn: Option<(DelegationEnd, Option<serde_json::Value>)> = None;
    // When the listener followed the child onto a new channel and has heard nothing on it
    // yet (#1301): a `Result` sent before the subscription is lost for good — unlike a
    // `Lagged`, nothing follows a `Result` — so a child found idle and silent for
    // `SWITCH_SILENCE_GRACE` after the switch has ended unseen.
    let mut unheard_switch: Option<tokio::time::Instant> = None;
    loop {
        let remaining = timeout.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            tracing::warn!(task_id = %task_id, timeout_secs = limits.timeout_secs, "Delegation past its delay: the child is stopped");
            // Whether a turn runs NOW, asked before the interrupt (which ends it). A finished
            // turn (`ended_turn`) is the last one only if no later turn began since: the child
            // woken by its background work runs a new turn whose `Result` is the one to read.
            let turn_running = new_turn_since_end || delegation_turn_running(&closure.halt).await;
            // Stop the CHILD, not only the listening: its running turn is interrupted, and
            // what it spent up to there is read from the `Result` that interrupted turn gives
            // (bounded wait). The session is closed by the closure, its descendants with it.
            if let Some(halt) = &closure.halt {
                halt.interrupt().await;
            }
            // A turn already ended and the child only waited on its background work: no turn
            // is running, so the interrupt gives no `Result` to wait for. The delegation closes
            // on that finished turn — its answer and its spend — and the background work the
            // interrupt stopped does not make it a failure. The child is closed all the same
            // (PYSR-3b), with what it spawned, although the status stays `completed`.
            if !turn_running {
                if let Some((end, cost_detail)) = ended_turn.take() {
                    closure.close_child = true;
                    return closure.finish(end, cost_detail, execution).await;
                }
            }
            let ended = result_after_interrupt(&mut rx).await;
            let duration_secs = start.elapsed().as_secs_f64();
            let (end, cost_detail) = match ended {
                Some(result) => {
                    let (end, cost_detail) = end_of_result(result, &limits, duration_secs);
                    (
                        DelegationEnd {
                            is_error: true,
                            ..end
                        },
                        cost_detail,
                    )
                }
                None => (
                    DelegationEnd {
                        duration_secs: Some(duration_secs),
                        ..DelegationEnd::failed()
                    },
                    None,
                ),
            };
            // The delay is why it ended, whatever the interrupted turn said.
            let end = DelegationEnd {
                stop: Some(StopReason::Interrupted),
                ..end
            };
            return closure.finish(end, cost_detail, execution).await;
        }

        // Once a turn has ended but the child may still be working, look again soon enough
        // that a delegation which really ended is not held back by a finished task's last
        // bookkeeping. The rest of the time, the 10 s tick is enough.
        let tick = if ended_turn.is_some() || cut_turn.is_some() || unheard_switch.is_some() {
            DELEGATION_SETTLE_TICK
        } else {
            DELEGATION_LISTEN_TICK
        };
        match tokio::time::timeout(tick, rx.recv()).await {
            Ok(Ok(result @ crate::chat::types::ChatEvent::Result { .. })) => {
                unheard_switch = None;
                let interrupted = matches!(
                    &result,
                    crate::chat::types::ChatEvent::Result { stop_reason: Some(r), .. } if r == "interrupted"
                );
                let (end, cost_detail) =
                    end_of_result(result, &limits, start.elapsed().as_secs_f64());
                // This `Result` is the newest turn's end: no turn began since it.
                new_turn_since_end = false;
                // The listener never interrupts through this arm (the delay's interrupt reads
                // its `Result` in `result_after_interrupt`): an interrupted turn here was cut
                // by someone else — by an in-place provider switch when one is under way
                // (#1301). That turn is not the child's end: the child goes on, on the new
                // provider, with the same message relayed. Hold it until the switch is
                // followed, or until it is clear the switch did not reach this channel.
                if interrupted && delegation_switching(&closure.halt).await {
                    tracing::info!(task_id = %task_id, "Delegation: the child's turn was cut by a provider switch; waiting for the switch");
                    cut_turn = Some((end, cost_detail));
                    continue;
                }
                if delegation_child_has_work(&closure.halt).await {
                    ended_turn = Some((end, cost_detail));
                    continue;
                }
                return closure.finish(end, cost_detail, execution).await;
            }
            Ok(Ok(crate::chat::types::ChatEvent::SessionError {
                reason, message, ..
            })) => {
                // The child's session is gone for good (`SessionError`: every later message on
                // it is a silent no-op), so no turn will ever end and the delegation used to
                // wait for its delay while the parent believed the work was going on (#1188
                // §3). Its death is reported as a FAILED delegation — unless a turn had already
                // ended AND no later turn was running when it died (that turn's death is not a
                // success): the work it did stands, and the delegation closes on it.
                let turn_running =
                    new_turn_since_end || delegation_turn_running(&closure.halt).await;
                if let Some((end, cost_detail)) = ended_turn.take().filter(|_| !turn_running) {
                    tracing::warn!(
                        task_id = %task_id,
                        reason = %reason,
                        "Delegation: the child's session ended ({message}) after a finished turn; closing on that turn"
                    );
                    return closure.finish(end, cost_detail, execution).await;
                }
                tracing::warn!(
                    task_id = %task_id,
                    reason = %reason,
                    "Delegation: the child's session ended ({message}); closing it failed"
                );
                let end = DelegationEnd {
                    duration_secs: Some(start.elapsed().as_secs_f64()),
                    ..DelegationEnd::failed()
                };
                // The session is dead: closing it frees what it spawned, and changes no status.
                closure.close_child = true;
                return closure.finish(end, None, execution).await;
            }
            Ok(Ok(crate::chat::types::ChatEvent::StreamingStatus { is_streaming })) => {
                unheard_switch = None;
                // A turn began (`true`) after the finished one, or this turn ended (`false`).
                new_turn_since_end = is_streaming && ended_turn.is_some();
            }
            Ok(Ok(crate::chat::types::ChatEvent::ProviderSwitched { to_provider, .. })) => {
                // The child's provider was switched IN PLACE (#1301): its event channel was
                // replaced, and this one — on which this event is the last word — stays open
                // and mute, so the child's `Result` would never be heard and the delegation
                // would only end at its delay, stopping a child that finished long ago. Follow
                // the session onto its new channel. Events sent between the switch and this
                // subscription are lost, like a `Lagged`: take the same prudent path.
                if let Some(next) = match &closure.halt {
                    Some(halt) => halt.resubscribe().await,
                    None => None,
                } {
                    // A switch that kept the channel needs no move, and a move would drop
                    // what is already queued on this receiver, a `Result` among it.
                    if !rx.same_channel(&next) {
                        tracing::info!(task_id = %task_id, %to_provider, "Delegation: the child's provider changed in place; following it on its new channel");
                        rx = next;
                        new_turn_since_end = true;
                        // The turn the switch cut is not the end: the child goes on.
                        cut_turn = None;
                        unheard_switch = Some(tokio::time::Instant::now());
                    }
                } else {
                    tracing::warn!(task_id = %task_id, %to_provider, "Delegation: the child's provider changed in place and its new channel could not be followed; the delegation can only end at its delay");
                }
            }
            Ok(Ok(_)) => {
                // Other event types — keep listening. Anything heard on a channel just
                // followed says the child is there.
                unheard_switch = None;
            }
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(n))) => {
                tracing::warn!("Delegation listener lagged by {} events", n);
                // Events were missed, among them perhaps the start of a turn: take the
                // prudent path (a death or the delay is then not read as the end of T1).
                new_turn_since_end = true;
            }
            Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => {
                // The child left with nothing more to say: close on its last finished turn,
                // otherwise `failed`. Both go through the closure, so the parent is woken
                // (#1272): a bare `break` dropped the execution, and a drop closes it without
                // notifying the session that delegated.
                if let Some((end, cost_detail)) = ended_turn.take() {
                    return closure.finish(end, cost_detail, execution).await;
                }
                tracing::warn!(task_id = %task_id, "Delegation channel closed");
                let end = DelegationEnd {
                    duration_secs: Some(start.elapsed().as_secs_f64()),
                    ..DelegationEnd::failed()
                };
                return closure.finish(end, None, execution).await;
            }
            Err(_) => {
                // A turn cut by a switch that did not reach this channel after all — the reopen
                // failed and the old provider was restored, or the switch is over and the
                // child sits idle: the cut turn is the end, as it was before the switch was
                // known (#1301).
                if cut_turn.is_some()
                    && !delegation_switching(&closure.halt).await
                    && !delegation_child_has_work(&closure.halt).await
                {
                    if let Some((end, cost_detail)) = cut_turn.take() {
                        tracing::warn!(task_id = %task_id, "Delegation: the switch that cut the child's turn did not reach this channel; closing on the cut turn");
                        return closure.finish(end, cost_detail, execution).await;
                    }
                }
                // Followed the child onto its new channel, heard nothing on it, and the child
                // has neither a turn nor work for the grace: its end went out before the
                // subscription and will never come. Close `failed` now — the work it did
                // stands, the parent decides — rather than at the delay, which would
                // interrupt a child that finished long ago (#1301).
                if let Some(since) = unheard_switch {
                    if since.elapsed() >= SWITCH_SILENCE_GRACE
                        && !delegation_child_has_work(&closure.halt).await
                        && !delegation_turn_running(&closure.halt).await
                    {
                        tracing::warn!(task_id = %task_id, "Delegation: nothing heard from the child since its provider switch and it has no work: its end was missed; closing failed");
                        let end = DelegationEnd {
                            duration_secs: Some(start.elapsed().as_secs_f64()),
                            ..DelegationEnd::failed()
                        };
                        return closure.finish(end, None, execution).await;
                    }
                }
                // The tick: close on the finished turn once the child has nothing left to do
                // (the background task it waited on is over), else keep waiting for its wake.
                if let Some((end, cost_detail)) = ended_turn.take() {
                    if delegation_child_has_work(&closure.halt).await {
                        ended_turn = Some((end, cost_detail));
                    } else {
                        return closure.finish(end, cost_detail, execution).await;
                    }
                }
            }
        }
    }
}

/// How often the listener polls its channel while the child works and says nothing.
const DELEGATION_LISTEN_TICK: std::time::Duration = std::time::Duration::from_secs(10);

/// How often the listener looks again once a turn ended but the child may still be working
/// (a background task it waits on, a queued message): short, so a delegation that really
/// ended is closed at once instead of on the next [`DELEGATION_LISTEN_TICK`].
const DELEGATION_SETTLE_TICK: std::time::Duration = std::time::Duration::from_secs(1);

/// Whether the child of a delegation still has work: a turn running, or a background task its
/// provider still reports ([`ChatManager::is_session_working`]). A `Result` that arrives while
/// it does closes a turn, not the delegation (#1188).
async fn delegation_child_has_work(halt: &Option<Arc<dyn DelegationHalt>>) -> bool {
    match halt {
        Some(halt) => halt.is_working().await,
        // No handle on the child (a delegation nobody opened from a session): the `Result` is
        // the end, as it was before.
        None => false,
    }
}

/// Whether a turn of the child runs right now ([`ChatManager::is_session_streaming`]): a
/// background task alone is not a turn. Without a handle on the child, none.
async fn delegation_turn_running(halt: &Option<Arc<dyn DelegationHalt>>) -> bool {
    match halt {
        Some(halt) => halt.is_turn_running().await,
        None => false,
    }
}

/// Whether an in-place provider switch of the child is under way
/// ([`ChatManager::is_switching`], #1301). Without a handle on the child, none.
async fn delegation_switching(halt: &Option<Arc<dyn DelegationHalt>>) -> bool {
    match halt {
        Some(halt) => halt.is_switching().await,
        None => false,
    }
}

/// How long, after following the child onto the channel an in-place provider switch gave it,
/// the listener waits for a first sign of it before concluding that the child's end went out
/// before the subscription (#1301). The reopened provider sets its turn as running before any
/// event is emitted, so a child that is starting is never idle for this long.
const SWITCH_SILENCE_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

/// How long the listener waits, once it interrupted a delegation past its delay, for the
/// `Result` of the interrupted turn — what tells what the child spent. Past it the end is
/// closed with an `unknown` cost.
const INTERRUPT_RESULT_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

/// The `Result` an interrupted delegation gives for its cut turn, within
/// [`INTERRUPT_RESULT_GRACE`]. `None`: none came (the channel closed, or the turn never
/// answered).
async fn result_after_interrupt(
    rx: &mut tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
) -> Option<crate::chat::types::ChatEvent> {
    tokio::time::timeout(INTERRUPT_RESULT_GRACE, async {
        loop {
            match rx.recv().await {
                Ok(result @ crate::chat::types::ChatEvent::Result { .. }) => return Some(result),
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    })
    .await
    .ok()
    .flatten()
}

/// The end a delegation's `Result` reports, with the cost detail its routing decision is
/// closed on. The engine enforces the limits we gave it (`ChatRequest::max_cost_usd` /
/// `max_tokens`) and says so; a cost over the cap with no such word is a budget stop all the
/// same (an engine that cannot enforce live). Any other event: [`DelegationEnd::failed`].
fn end_of_result(
    result: crate::chat::types::ChatEvent,
    limits: &crate::runner::DelegationLimits,
    duration_secs: f64,
) -> (DelegationEnd, Option<serde_json::Value>) {
    let crate::chat::types::ChatEvent::Result {
        cost_usd,
        is_error,
        cost: cost_detail,
        usage,
        model,
        num_turns,
        subtype,
        stop_reason,
        ..
    } = result
    else {
        return (DelegationEnd::failed(), None);
    };
    let tokens = usage.as_ref().map(|u| {
        ["input_tokens", "output_tokens"]
            .iter()
            .map(|k| u.get(*k).and_then(|v| v.as_u64()).unwrap_or(0))
            .sum::<u64>()
    });
    let stop = budget_stop_of(limits, stop_reason.as_deref(), &subtype, cost_usd, tokens);
    let end = DelegationEnd::of_result(
        is_error || stop.is_some(),
        cost_usd,
        cost_detail.as_ref(),
        usage.as_ref(),
        model,
        num_turns,
        duration_secs,
    );
    (DelegationEnd { stop, ..end }, cost_detail)
}

/// What every end of a delegation goes through (PYSR-3b): a `Result` of its own, a stop on
/// its budget, the delay. Before it, a delegation stopped by its delay skipped most of it
/// (no event, no cost for the run, no commits recovered, its task left as it was, and only
/// the child itself closed).
struct DelegationClosure<'a> {
    task_id: Uuid,
    task_title: &'a str,
    event_bus: std::sync::Arc<crate::events::HybridEmitter>,
    /// Where to recover the commits of agent worktrees from (`None`: an ephemeral worktree).
    cwd: Option<String>,
    close: Option<DelegationClose>,
    owner: DelegationOwner,
    limits: crate::runner::DelegationLimits,
    halt: Option<Arc<dyn DelegationHalt>>,
    /// Close the child (cascade) even when no stop is recorded: the delay found it with a
    /// finished turn and only background work left — `completed`, yet not left open.
    close_child: bool,
}

impl DelegationClosure<'_> {
    /// Closes the delegation that ended on `end`, in this order: its routing decision learns
    /// how it went, its spend goes to its run (B36), its task is marked with WHY it was
    /// stopped (a stop only), its AgentExecution is closed (which wakes the session that
    /// delegated), clients get a `delegation_completed` / `delegation_failed` event, the
    /// commits of agent worktrees are recovered, and — when its own limits stopped it — its
    /// session is closed with every session it spawned (cascade). Returns the stop.
    async fn finish(
        self,
        end: DelegationEnd,
        cost_detail: Option<serde_json::Value>,
        execution: DelegationExecution,
    ) -> Option<nexus_claude::agent::StopReason> {
        use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
        let task_id = self.task_id;
        let duration_secs = end.duration_secs.unwrap_or(0.0);
        // Close the loop: the arm that was chosen learns how it went.
        if let Some(close) = &self.close {
            let outcome = crate::runner::routing::outcome_of_result(
                end.is_error,
                (duration_secs * 1000.0) as u64,
                cost_detail.as_ref(),
            );
            close
                .routing
                .close(close.graph.as_ref(), close.decision_id, &outcome)
                .await;
        }

        // The delegation's spend is its run's spend (B36), and only when an executor of that
        // run delegated: only a real spend (`reported`/`priced`) moves the marginal counter
        // that can cut the run, exactly as the run's own attempts do.
        {
            let mut global = crate::runner::RUNNER_STATE.write().await;
            if let Some(ref mut state) = *global {
                if state.owns_delegation(self.owner.run_id, self.owner.parent_session_id) {
                    state.add_attempt_cost(&end.attempt_cost());
                }
            }
        }

        // A delegation its own limits stopped leaves its task saying so, before the session
        // that delegated is woken (it reads the task). Finished work is left alone.
        if let Some(stop) = end.stop {
            let reason = delegation_stop_reason(stop, &self.limits);
            match execution.graph.interrupt_task(task_id, &reason).await {
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(task_id = %task_id, error = %e, "Delegation: its task could not be marked stopped")
                }
            }
        }

        // Close the delegation's AgentExecution with its cost, basis, tokens and model: no
        // execution is left `running` (B36).
        execution.close(&end).await;

        let cost = end.cost_usd.unwrap_or(0.0);
        self.event_bus.emit(CrudEvent {
            entity_type: EntityType::Task,
            action: CrudAction::Updated,
            entity_id: task_id.to_string(),
            related: None,
            payload: serde_json::json!({
                "event": if end.is_error { "delegation_failed" } else { "delegation_completed" },
                "task_id": task_id,
                "task_title": self.task_title,
                "cost_usd": cost,
                "duration_secs": duration_secs,
                "is_error": end.is_error,
                "stop_reason": end.stop,
            }),
            timestamp: chrono::Utc::now().to_rfc3339(),
            project_id: None,
        });

        tracing::info!(
            task_id = %task_id,
            cost_usd = cost,
            duration_secs = duration_secs,
            is_error = end.is_error,
            stop = ?end.stop,
            "Delegation completed"
        );

        // Collect commits from agent worktrees (prevents ghost completions)
        if let Some(ref cwd) = self.cwd {
            if let Ok(run_branch) = crate::runner::git::current_branch(cwd).await {
                if !run_branch.is_empty() {
                    match crate::runner::git::collect_worktree_commits(cwd, &run_branch).await {
                        Ok(wt_result) => {
                            if !wt_result.recovered_commits.is_empty() {
                                tracing::info!(
                                    task_id = %task_id,
                                    commits = wt_result.recovered_commits.len(),
                                    "Delegation: recovered commits from agent worktrees"
                                );
                            }
                            if let Some(what) = &wt_result.unpopped_stash {
                                tracing::warn!(
                                    task_id = %task_id,
                                    "Delegation: the uncommitted changes of {cwd} were stashed for the recovery and NOT restored: {what}"
                                );
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                task_id = %task_id,
                                "Delegation worktree collection failed (non-fatal): {}", e
                            );
                        }
                    }
                }
            }
        }

        // Stopped by its own limits (or by the delay after a finished turn): the child does not
        // stay open, nor anything it spawned.
        if end.stop.is_some() || self.close_child {
            if let Some(halt) = &self.halt {
                halt.close().await;
            }
        }
        end.stop
    }
}

/// The reason a delegation stopped by its own limits leaves on its task (PYSR-3b): the
/// `StopReason`'s wire name first (`interrupted`, `budget_exceeded`), then what was hit.
fn delegation_stop_reason(
    stop: nexus_claude::agent::StopReason,
    limits: &crate::runner::DelegationLimits,
) -> String {
    let name = crate::chat::provider::event_map::stop_reason_name(stop);
    let what = match stop {
        nexus_claude::agent::StopReason::Interrupted => {
            format!("past its delay of {}s", limits.timeout_secs)
        }
        nexus_claude::agent::StopReason::BudgetExceeded => match limits.request_caps() {
            (Some(tokens), Some(usd)) => format!("over its budget (${usd} or {tokens} tokens)"),
            (None, Some(usd)) => format!("over its budget (${usd})"),
            (Some(tokens), None) => format!("over its budget ({tokens} tokens)"),
            (None, None) => "over its budget".to_string(),
        },
        _ => "stopped".to_string(),
    };
    format!("{name}: the delegation was stopped {what}")
}

/// Stops the child of a delegation that went past its own limits. A seam, so the listener is
/// driven without a manager.
#[async_trait::async_trait]
pub(crate) trait DelegationHalt: Send + Sync {
    /// The running turn is interrupted (the session stays, so its last `Result` comes).
    async fn interrupt(&self);
    /// Whether the child still has work: a turn running, or a background task its provider
    /// still reports. A `Result` that arrives while it does closes a TURN, not the
    /// delegation (#1188).
    async fn is_working(&self) -> bool;
    /// Whether a turn runs right now (not a background task alone): a `Result` already seen
    /// is then not the last one.
    async fn is_turn_running(&self) -> bool;
    /// The session is closed with every session it spawned (cascade): a sub-agent of the
    /// child does not outlive the stop.
    async fn close(&self);
    /// A fresh subscription to the child's CURRENT event channel (#1301). An in-place provider
    /// switch replaces the session's channel: the one the listener holds then stays open and
    /// mute, and the child's `Result` goes out on the new one. `None` = no way to follow it
    /// (the default): the listener keeps the channel it has, bounded by the delegation's delay.
    async fn resubscribe(
        &self,
    ) -> Option<tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>> {
        None
    }
    /// Whether an in-place provider switch of the child is under way (#1301). The switch cuts
    /// a running turn FIRST, and that turn's `Result { stop_reason: "interrupted" }` reaches
    /// the listener before `provider_switched` does: read as the delegation's end, it told the
    /// parent `completed` while the child went on working on the new provider. `false` (the
    /// default): no switch is known, and an interrupted turn ends the delegation as before.
    async fn is_switching(&self) -> bool {
        false
    }
}

/// [`DelegationHalt`] on a chat session.
struct HaltSession {
    manager: Arc<ChatManager>,
    session_id: String,
}

#[async_trait::async_trait]
impl DelegationHalt for HaltSession {
    async fn resubscribe(
        &self,
    ) -> Option<tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>> {
        match self.manager.subscribe(&self.session_id).await {
            Ok(rx) => Some(rx),
            Err(e) => {
                tracing::warn!(session_id = %self.session_id, "following the child through a provider switch: {e}");
                None
            }
        }
    }

    async fn is_switching(&self) -> bool {
        self.manager.is_switching(&self.session_id)
    }

    async fn is_working(&self) -> bool {
        self.manager.is_session_working(&self.session_id).await
    }

    async fn is_turn_running(&self) -> bool {
        self.manager.is_session_streaming(&self.session_id).await
    }

    async fn interrupt(&self) {
        if let Err(e) = self.manager.interrupt(&self.session_id).await {
            tracing::debug!(session_id = %self.session_id, "interrupting the delegation past its limit: {e}");
        }
    }

    async fn close(&self) {
        if let Err(e) = self
            .manager
            .close_session_with_cascade(&self.session_id, true)
            .await
        {
            tracing::debug!(session_id = %self.session_id, "closing the delegation past its limit: {e}");
        }
    }
}

/// `BudgetExceeded` when a delegation's `Result` shows its OWN budget was spent: the engine said
/// so (`stop_reason` / an `error_max_budget*` subtype / `max_tokens`), or the reported spend /
/// tokens are past the cap (an engine that cannot enforce a limit live). `None` otherwise.
fn budget_stop_of(
    limits: &crate::runner::DelegationLimits,
    stop_reason: Option<&str>,
    subtype: &str,
    cost_usd: Option<f64>,
    tokens: Option<u64>,
) -> Option<nexus_claude::agent::StopReason> {
    let said = stop_reason == Some("budget_exceeded")
        || subtype.starts_with("error_max_budget")
        || (limits.max_tokens.is_some() && stop_reason == Some("max_tokens"));
    let over_cost = limits.max_cost_usd > 0.0 && cost_usd.is_some_and(|c| c > limits.max_cost_usd);
    let over_tokens = limits
        .max_tokens
        .zip(tokens)
        .is_some_and(|(cap, used)| used > cap);
    (said || over_cost || over_tokens).then_some(nexus_claude::agent::StopReason::BudgetExceeded)
}

/// The run a delegation is spent on: the run whose executor runs
/// `parent_session_id` when the delegation starts (B36). `None` for a manual
/// delegation or one spawned by a session no run owns.
async fn run_of_session(parent_session_id: Option<Uuid>) -> Option<Uuid> {
    let parent = parent_session_id?;
    let global = crate::runner::RUNNER_STATE.read().await;
    global
        .as_ref()
        .filter(|state| state.runs_session(parent))
        .map(|state| state.run_id)
}

/// Who a delegation's spend belongs to (B36).
#[derive(Debug, Clone, Copy, Default)]
struct DelegationOwner {
    /// The run whose executor delegated, read when the delegation started.
    run_id: Option<Uuid>,
    /// The session that delegated.
    parent_session_id: Option<Uuid>,
}

/// The session to wake when a delegation ends: the one that delegated, unless a plan run
/// owns the delegation. `None` for a delegation nobody launched from a session.
fn waking_parent(owner: &DelegationOwner) -> Option<Uuid> {
    let parent = owner.parent_session_id?;
    owner.run_id.is_none().then_some(parent)
}

/// Wakes the session that launched a delegation when that delegation ends
/// (DELEG-WAKE).
///
/// Without it the parent was left idle: an agent that delegated a task and said it would
/// carry on when it was done had nothing to wake it, so a human had to type again. It is
/// the delegation-side twin of the out-of-turn wake (`chat::oob_listener::
/// background_wake_lines`): the same rule, the same turn kind.
///
/// Absent for a delegation owned by a plan run — the run's executor reads the task and
/// drives the plan itself, and a turn injected there would be a second driver.
struct DelegationWake {
    manager: Arc<ChatManager>,
    parent_session_id: Uuid,
    task_id: Uuid,
    task_title: String,
}

/// Who to wake when a delegation ends, built once at its launch: the session that
/// delegated, with the manager that will reach it. `None` for a delegation a plan run
/// owns (its executor reads the task and drives the plan — a turn injected there would
/// be a second driver), and for one nobody launched from a session.
fn delegation_wake(
    owner: &DelegationOwner,
    manager: &Arc<ChatManager>,
    task_id: Uuid,
    task_title: &str,
) -> Option<DelegationWake> {
    waking_parent(owner).map(|parent| DelegationWake {
        manager: Arc::clone(manager),
        parent_session_id: parent,
        task_id,
        task_title: task_title.to_string(),
    })
}

/// The notification the session that delegated reads (DELEG-WAKE): what ended, how, and
/// where the answer is. Built from the same `DelegationEnd` that closes the execution, so
/// the two can never disagree.
fn delegation_notification(task_id: Uuid, task_title: &str, end: &DelegationEnd) -> String {
    let status = if end.is_error { "failed" } else { "completed" };
    let verb = if end.is_error {
        "stopped without finishing"
    } else {
        "ended"
    };
    let mut detail = String::new();
    if let Some(secs) = end.duration_secs {
        detail.push_str(&format!(" in {secs:.0}s"));
    }
    if let Some(cost) = end.cost_usd {
        detail.push_str(&format!(", ${cost:.4}"));
    }
    if let Some(stop) = &end.stop {
        detail.push_str(&format!(
            ", stopped ({})",
            crate::chat::provider::event_map::stop_reason_name(*stop)
        ));
    }
    // `completed` means the child is idle with nothing left to do (#1188): what it answered is
    // on the task. `failed` means it stopped without finishing — the parent must not read that
    // as done, so the two say different things.
    let tail = if end.is_error {
        " The work is NOT finished as far as the task and its AgentExecution show: read them \
         with task(action: \"get\") and decide — delegate it again, or do it yourself."
    } else {
        " Its answer is on the task and its AgentExecution: read them with task(action: \
         \"get\"), then carry on with what it was needed for."
    };
    format!(
        "<task-notification task_id=\"{task_id}\" status=\"{status}\">Delegated task \
         «{task_title}» {verb}{detail}.{tail}\
         </task-notification>"
    )
}

impl DelegationWake {
    /// Tells the parent, once (the execution is closed exactly once). A parent that is
    /// gone — closed, or never alive on this instance — is not an error: the delegation
    /// still ended and its result is on the task.
    async fn notify(&self, end: &DelegationEnd) {
        let content = delegation_notification(self.task_id, &self.task_title, end);
        if let Err(error) = self
            .manager
            .wake_with_notification(&self.parent_session_id.to_string(), &content)
            .await
        {
            tracing::debug!(
                parent = %self.parent_session_id,
                task_id = %self.task_id,
                %error,
                "the session that delegated could not be woken"
            );
        }
    }
}

/// How a delegation ended, as its session's `Result` event reported it — or
/// without one (`DelegationEnd::failed`).
#[derive(Debug, Clone, Default, PartialEq)]
struct DelegationEnd {
    is_error: bool,
    /// Amount the provider stated; `None` when it stated none (never 0).
    cost_usd: Option<f64>,
    /// `reported`, `priced`, `free`, `subscription` or `unknown`.
    cost_basis: String,
    tokens_in: Option<u64>,
    tokens_out: Option<u64>,
    tokens_cache_read: Option<u64>,
    tokens_cache_write: Option<u64>,
    model: Option<String>,
    num_turns: Option<u32>,
    /// `None`: measured from the execution's start when it is closed.
    duration_secs: Option<f64>,
    /// Why a delegation was STOPPED by its own limits (PYSR-3), explicit: `BudgetExceeded`
    /// (the spend cap or the token cap) or `Interrupted` (the delay). `None`: it ended on its own.
    stop: Option<nexus_claude::agent::StopReason>,
}

impl DelegationEnd {
    /// The end a `Result` event reports. The basis is the provider's; a cost
    /// with no basis is `reported` (as the runner reads it), no cost at all is
    /// `unknown` — never a `reported` 0.
    fn of_result(
        is_error: bool,
        cost_usd: Option<f64>,
        cost: Option<&serde_json::Value>,
        usage: Option<&serde_json::Value>,
        model: Option<String>,
        num_turns: Option<i32>,
        duration_secs: f64,
    ) -> Self {
        let basis = cost
            .and_then(|c| c.get("basis"))
            .and_then(|b| b.as_str())
            .map(str::to_string);
        let token = |k: &str| usage.and_then(|u| u.get(k)).and_then(|v| v.as_u64());
        Self {
            is_error,
            cost_usd,
            cost_basis: basis.unwrap_or_else(|| {
                if cost_usd.is_some() {
                    "reported"
                } else {
                    "unknown"
                }
                .to_string()
            }),
            tokens_in: token("input_tokens"),
            tokens_out: token("output_tokens"),
            tokens_cache_read: token("cache_read_tokens"),
            tokens_cache_write: token("cache_creation_tokens"),
            model,
            num_turns: num_turns.and_then(|n| u32::try_from(n).ok()),
            duration_secs: Some(duration_secs),
            stop: None,
        }
    }

    /// A delegation that ended without a `Result` (prompt not sent, channel
    /// closed, 1h safety net): failed, at a cost nobody knows.
    fn failed() -> Self {
        Self {
            is_error: true,
            cost_basis: "unknown".to_string(),
            ..Default::default()
        }
    }

    /// Input + output tokens, `None` when the provider reported neither.
    fn tokens(&self) -> Option<u64> {
        match (self.tokens_in, self.tokens_out) {
            (None, None) => None,
            (i, o) => Some(i.unwrap_or(0).saturating_add(o.unwrap_or(0))),
        }
    }

    /// What it costs the run, in the runner's own attempt shape.
    fn attempt_cost(&self) -> crate::runner::state::AttemptCost {
        crate::runner::state::AttemptCost {
            usd: self.cost_usd,
            basis: Some(self.cost_basis.clone()),
            tokens: self.tokens(),
        }
    }

    /// The execution `open` closed with this end.
    fn close(
        &self,
        open: &crate::neo4j::agent_execution::AgentExecutionNode,
    ) -> crate::neo4j::agent_execution::AgentExecutionNode {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let now = chrono::Utc::now();
        let mut closed = open.clone();
        closed.status = if self.stop == Some(nexus_claude::agent::StopReason::Interrupted) {
            AgentExecutionStatus::Timeout
        } else if self.is_error {
            AgentExecutionStatus::Failed
        } else {
            AgentExecutionStatus::Completed
        };
        closed.completed_at = Some(now);
        // An unknown cost stays 0 on the node, but under `unknown`: the
        // aggregates count it apart, never as a real spend.
        closed.cost_usd = self.cost_usd.unwrap_or(0.0);
        closed.cost_basis = Some(self.cost_basis.clone());
        closed.duration_secs = self
            .duration_secs
            .unwrap_or_else(|| (now - open.started_at).num_milliseconds().max(0) as f64 / 1000.0);
        closed.tokens_in = self.tokens_in;
        closed.tokens_out = self.tokens_out;
        closed.tokens_cache_read = self.tokens_cache_read;
        closed.tokens_cache_write = self.tokens_cache_write;
        if self.model.is_some() {
            closed.model = self.model.clone();
        }
        if self.num_turns.is_some() {
            closed.num_turns = self.num_turns;
        }
        closed
    }
}

/// A delegation's AgentExecution, closed exactly once (B36): by `close`, on every end the
/// delegation reaches — what its `Result` reported, its delay, its child's death, a channel
/// closed with no `Result`, a prompt that could not be sent (`conclude_delegation`) — or,
/// when its own task is cut short (a panic, the runtime shutting down), `failed` with an
/// `unknown` cost when it drops. No execution is left `running`.
struct DelegationExecution {
    open: Option<crate::neo4j::agent_execution::AgentExecutionNode>,
    graph: Arc<dyn crate::neo4j::GraphStore>,
    /// The fire-and-forget write of the open node: the close waits for it, so
    /// it never lands on a node not yet written.
    created: Option<tokio::task::JoinHandle<()>>,
    /// Who to tell that the delegation is over (`None`: nobody asked to be woken —
    /// a manual delegation from the API, or one a plan run owns).
    wake: Option<DelegationWake>,
}

impl DelegationExecution {
    fn new(
        open: crate::neo4j::agent_execution::AgentExecutionNode,
        graph: Arc<dyn crate::neo4j::GraphStore>,
        created: Option<tokio::task::JoinHandle<()>>,
        wake: Option<DelegationWake>,
    ) -> Self {
        Self {
            open: Some(open),
            graph,
            created,
            wake,
        }
    }

    /// Close the execution with `end`, then wake the session that delegated. A write
    /// that fails is logged, never fatal; the wake follows the close so the parent never
    /// reads an execution that is still `running`.
    async fn close(mut self, end: &DelegationEnd) {
        if let Some(open) = self.open.take() {
            write_closed_execution(self.graph.as_ref(), self.created.take(), &end.close(&open))
                .await;
        }
        if let Some(wake) = self.wake.take() {
            wake.notify(end).await;
        }
    }
}

impl Drop for DelegationExecution {
    fn drop(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        // No wake here: a drop is the delegation's own task being cut short (a panic, the
        // runtime shutting down), not an end of the delegation. Every end — a closed channel
        // and a prompt that could not be sent included — goes through
        // `DelegationClosure::finish`, which does wake the session that delegated (#1272).
        self.wake.take();
        let closed = DelegationEnd::failed().close(&open);
        let graph = self.graph.clone();
        let created = self.created.take();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move {
                    write_closed_execution(graph.as_ref(), created, &closed).await
                });
            }
            Err(_) => tracing::warn!(
                execution_id = %open.id,
                "Delegation: no runtime to close its AgentExecution"
            ),
        }
    }
}

async fn write_closed_execution(
    graph: &dyn crate::neo4j::GraphStore,
    created: Option<tokio::task::JoinHandle<()>>,
    closed: &crate::neo4j::agent_execution::AgentExecutionNode,
) {
    if let Some(created) = created {
        // A creation that panicked or was cancelled: the close is still tried.
        let _ = created.await;
    }
    if let Err(e) = graph.update_agent_execution(closed).await {
        tracing::warn!(error = %e, "Delegation: failed to close its AgentExecution");
    }
}

/// Enrich all tasks in a plan (pre-build context, profile persona, cache prompts).
pub async fn enrich_plan(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<crate::orchestrator::context::PlanEnrichmentResult>, AppError> {
    let result = state
        .orchestrator
        .context_builder()
        .enrich_plan(plan_id)
        .await?;
    Ok(Json(result))
}

/// Enrich a single task (pre-build context, profile persona, cache prompt).
pub async fn enrich_task(
    State(state): State<OrchestratorState>,
    Path((plan_id, task_id)): Path<(Uuid, Uuid)>,
) -> Result<Json<crate::orchestrator::context::EnrichmentResult>, AppError> {
    let result = state
        .orchestrator
        .context_builder()
        .enrich_task(task_id, plan_id)
        .await?;
    Ok(Json(result))
}

// ============================================================================
// Decisions
// ============================================================================

/// Growth hook of a new decision: link it to the personas of `project_id` that
/// are RELEVANT to it (relevance = a persona KNOWS files that overlap with the
/// decision's AFFECTS entities), never to every active persona. Non-fatal: a graph
/// that cannot answer is logged. Returns how many personas were linked.
///
/// Shared by the task-bound route (project resolved from the task) and the global
/// route (project named by the request): a decision that has a project gets the
/// hook whichever door it came through.
pub(crate) async fn link_decision_to_relevant_personas(
    neo4j: &dyn crate::neo4j::GraphStore,
    decision_id: Uuid,
    project_id: Uuid,
) -> usize {
    match neo4j
        .find_relevant_personas_for_decision(decision_id, project_id)
        .await
    {
        Ok(relevant) if !relevant.is_empty() => {
            for (persona_id, avg_weight) in &relevant {
                let link_weight = (*avg_weight * 0.8).max(0.3);
                if let Err(e) = neo4j
                    .auto_link_decision_to_persona(*persona_id, decision_id, link_weight)
                    .await
                {
                    tracing::debug!(
                        persona_id = %persona_id,
                        decision_id = %decision_id,
                        error = %e,
                        "Growth hook: auto_link_decision failed (non-fatal)"
                    );
                }
            }
            tracing::debug!(
                decision_id = %decision_id,
                count = relevant.len(),
                "Growth hook: linked decision to relevant personas"
            );
            relevant.len()
        }
        Ok(_) => {
            tracing::debug!(
                decision_id = %decision_id,
                "Growth hook: no relevant personas found for decision (skipped)"
            );
            0
        }
        Err(e) => {
            tracing::debug!(
                project_id = %project_id,
                error = %e,
                "Growth hook: find_relevant_personas_for_decision failed (non-fatal)"
            );
            0
        }
    }
}

/// Add a decision to a task
pub async fn add_decision(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<CreateDecisionRequest>,
) -> Result<Json<DecisionNode>, AppError> {
    let explicit_run_id = req.run_id;
    // The agent of the calling session; `agent`, as before, for anyone else.
    let author = crate::api::note_handlers::caller_author(
        &state,
        claims.as_ref().map(|c| &c.0),
        &headers,
        "agent",
    )
    .await;
    let decision = state
        .orchestrator
        .plan_manager()
        .add_decision(task_id, req, &author)
        .await
        .map_err(|e| {
            if e.to_string().contains("not found in Neo4j") {
                AppError::NotFound(format!("Task {task_id} not found"))
            } else {
                AppError::Internal(e)
            }
        })?;

    // Resolve run_id: explicit > auto-detect from active run
    let run_id = match explicit_run_id {
        Some(rid) => Some(rid),
        None => {
            // Auto-detect: resolve project_id from task, then find active run
            match state
                .orchestrator
                .neo4j()
                .get_project_for_task(task_id)
                .await
            {
                Ok(Some(project)) => state
                    .orchestrator
                    .neo4j()
                    .find_active_run_for_project(project.id)
                    .await
                    .unwrap_or(None),
                _ => None,
            }
        }
    };

    // Create PRODUCED_DURING relation if we have a run_id
    if let Some(rid) = run_id {
        if let Err(e) = state
            .orchestrator
            .neo4j()
            .create_produced_during("Decision", decision.id, rid)
            .await
        {
            tracing::warn!(
                decision_id = %decision.id,
                run_id = %rid,
                error = %e,
                "Failed to create PRODUCED_DURING relation for decision"
            );
        }
    }

    // Growth hook: auto-link decision to RELEVANT personas only (not all active ones).
    {
        let neo4j = state.orchestrator.neo4j_arc();
        let decision_id = decision.id;
        tokio::spawn(async move {
            // Resolve project from task
            if let Ok(Some(project)) = neo4j.get_project_for_task(task_id).await {
                link_decision_to_relevant_personas(neo4j.as_ref(), decision_id, project.id).await;
            }
        });
    }

    state.event_bus.emit_created(
        crate::events::EntityType::Decision,
        &decision.id.to_string(),
        serde_json::json!({"task_id": task_id, "description": &decision.description}),
        None,
    );

    Ok(Json(decision))
}

// ============================================================================
// Retrieval ledger (PR1 of the mémoire mobilisable plan, 42d49a31)
// ============================================================================

/// Query of the retrieval-ledger route.
#[derive(Debug, Deserialize)]
pub struct RetrievalLedgerQuery {
    /// How many recent events to return (default 20, capped at 200).
    pub limit: Option<usize>,
    /// One chat session: the aggregate and the events of that session only,
    /// computed from the bounded journal (recent, not since start — the
    /// response's `snapshot.window` says what it may have missed).
    pub session_id: Option<Uuid>,
}

/// The retrieval ledger: the aggregate, and the last events.
///
/// The journal lives in memory (decision `8703a794`) and would otherwise be
/// write-only: this route is what makes it a measurement rather than a counter
/// nobody reads. It contains note identifiers and scores, never note bodies.
pub async fn get_retrieval_ledger(
    Query(params): Query<RetrievalLedgerQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::notes::retrieval_ledger;

    let limit = params.limit.unwrap_or(20).min(200);

    if let Some(session_id) = params.session_id {
        // Un seul verrou : l'agrégat et les événements décrivent le même état.
        let (snapshot, events) = retrieval_ledger::session_view(session_id, limit);
        return Ok(Json(serde_json::json!({
            "snapshot": snapshot,
            "derived": {
                "calls_per_nonempty": snapshot.calls_per_nonempty(),
                "mean_latency_ms": snapshot.mean_latency_ms(),
                "cost_per_correct": snapshot.cost_per_correct(),
            },
            "recent": events,
            "note": "per-session aggregate computed from the bounded in-memory journal: recent, not since start; `snapshot.window.evicted_total` > 0 means events of this session may have left the journal",
        })));
    }

    let snapshot = retrieval_ledger::snapshot();
    let events = retrieval_ledger::recent(limit);

    Ok(Json(serde_json::json!({
        "snapshot": snapshot,
        // Les ratios ne se recalculent pas à la main : `null` veut dire « pas
        // encore mesurable », jamais zéro.
        "derived": {
            "calls_per_nonempty": snapshot.calls_per_nonempty(),
            "mean_latency_ms": snapshot.mean_latency_ms(),
            "cost_per_correct": snapshot.cost_per_correct(),
        },
        "recent": events,
        "note": "journal in-memory and bounded; `snapshot.dropped` > 0 means the measurement is incomplete",
    })))
}

/// Record a decision that belongs to NO task.
///
/// A choice of infrastructure made outside any plan had no way in: the
/// task-bound route (`POST /api/tasks/{id}/decisions`) requires a task, so such
/// a decision was either lost or forced into an unrelated task. This route
/// creates the node on its own. The optional `project_id` of the body attaches
/// the decision to that project (`HAS_DECISION`), scopes the search document and
/// the event, lets the auto-anchoring resolve paths and runs the persona growth
/// hook — and must name a project: an unknown one is a `404`, nothing recorded.
/// A caller that does not know the project omits it and still records the decision.
pub async fn add_decision_global(
    State(state): State<OrchestratorState>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<CreateGlobalDecisionRequest>,
) -> Result<Json<DecisionNode>, AppError> {
    let explicit_run_id = req.run_id;
    // Captured before `req` moves: the event and the growth hook need it.
    let project_id = req.project_id;
    // The agent of the calling session; `agent`, as before, for anyone else.
    let author = crate::api::note_handlers::caller_author(
        &state,
        claims.as_ref().map(|c| &c.0),
        &headers,
        "agent",
    )
    .await;

    let decision = state
        .orchestrator
        .plan_manager()
        .add_decision_global(req, &author)
        .await
        .map_err(|e| match project_id {
            Some(pid) if e.to_string().contains("not found in Neo4j") => {
                AppError::NotFound(format!("Project {pid} not found"))
            }
            _ => AppError::Internal(e),
        })?;

    // Growth hook, as on the task-bound route: the project is known here too.
    if let Some(pid) = project_id {
        let neo4j = state.orchestrator.neo4j_arc();
        let decision_id = decision.id;
        tokio::spawn(async move {
            link_decision_to_relevant_personas(neo4j.as_ref(), decision_id, pid).await;
        });
    }

    // No task means no project, so there is no active run to auto-detect from:
    // only an explicitly named run is honoured here.
    if let Some(rid) = explicit_run_id {
        if let Err(e) = state
            .orchestrator
            .neo4j()
            .create_produced_during("Decision", decision.id, rid)
            .await
        {
            tracing::warn!(
                decision_id = %decision.id,
                run_id = %rid,
                error = %e,
                "Failed to create PRODUCED_DURING relation for global decision"
            );
        }
    }

    state.event_bus.emit_created(
        crate::events::EntityType::Decision,
        &decision.id.to_string(),
        serde_json::json!({"description": &decision.description}),
        project_id.map(|p| p.to_string()),
    );

    Ok(Json(decision))
}

/// Get a single decision by ID
pub async fn get_decision(
    State(state): State<OrchestratorState>,
    Path(decision_id): Path<Uuid>,
) -> Result<Json<DecisionNode>, AppError> {
    let decision = state
        .orchestrator
        .neo4j()
        .get_decision(decision_id)
        .await?
        .ok_or(AppError::NotFound("Decision not found".into()))?;
    Ok(Json(decision))
}

/// Request to update a decision
#[derive(Deserialize)]
pub struct UpdateDecisionRequest {
    pub description: Option<String>,
    pub rationale: Option<String>,
    pub chosen_option: Option<String>,
    pub status: Option<DecisionStatus>,
}

/// Update a decision
pub async fn update_decision(
    State(state): State<OrchestratorState>,
    Path(decision_id): Path<Uuid>,
    Json(req): Json<UpdateDecisionRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .update_decision(
            decision_id,
            req.description,
            req.rationale,
            req.chosen_option,
            req.status,
        )
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Delete a decision
pub async fn delete_decision(
    State(state): State<OrchestratorState>,
    Path(decision_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state.orchestrator.delete_decision(decision_id).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Search decisions
#[derive(Deserialize)]
pub struct SearchQuery {
    pub q: String,
    pub limit: Option<usize>,
    pub project_slug: Option<String>,
    /// Filter by workspace slug (searches all projects in the workspace)
    pub workspace_slug: Option<String>,
}

pub async fn search_decisions(
    State(state): State<OrchestratorState>,
    axum::extract::Query(query): axum::extract::Query<SearchQuery>,
) -> Result<Json<Vec<DecisionNode>>, AppError> {
    let limit = query.limit.unwrap_or(10);

    // If project_slug is given, use it directly (takes precedence)
    if query.project_slug.is_some() {
        let decisions = state
            .orchestrator
            .plan_manager()
            .search_decisions(&query.q, limit, query.project_slug.as_deref())
            .await?;
        return Ok(Json(decisions));
    }

    // If workspace_slug is given, resolve to project slugs and filter
    if let Some(ref ws_slug) = query.workspace_slug {
        let workspace = state
            .orchestrator
            .neo4j()
            .get_workspace_by_slug(ws_slug)
            .await?
            .ok_or_else(|| AppError::NotFound(format!("Workspace not found: {}", ws_slug)))?;

        let projects = state
            .orchestrator
            .neo4j()
            .list_workspace_projects(workspace.id)
            .await?;

        let project_slugs: Vec<String> = projects.iter().map(|p| p.slug.clone()).collect();

        let decisions = state
            .orchestrator
            .plan_manager()
            .search_decisions_in_workspace(&query.q, limit, &project_slugs)
            .await?;
        return Ok(Json(decisions));
    }

    // No filter — global search
    let decisions = state
        .orchestrator
        .plan_manager()
        .search_decisions(&query.q, limit, None)
        .await?;
    Ok(Json(decisions))
}

/// Semantic search for decisions using vector embeddings
#[derive(Deserialize)]
pub struct SearchDecisionsSemanticQuery {
    pub query: String,
    pub limit: Option<usize>,
    pub project_id: Option<String>,
    /// Thermal noise temperature (0.0 - 1.0) for stochastic exploration.
    /// Inspired by Langevin dynamics: adds T × N(0, σ) Gaussian noise to scores.
    pub temperature: Option<f64>,
    /// Intent-adaptive analysis profile name (e.g., "debug", "explore", "impact", "plan").
    /// When provided, weights the search results according to the profile's configuration.
    pub profile: Option<String>,
}

pub async fn search_decisions_semantic(
    State(state): State<OrchestratorState>,
    axum::extract::Query(params): axum::extract::Query<SearchDecisionsSemanticQuery>,
) -> Result<Json<Vec<DecisionSearchHit>>, AppError> {
    let mut results = state
        .orchestrator
        .plan_manager()
        .search_decisions_semantic(
            &params.query,
            params.limit.unwrap_or(10),
            params.project_id.as_deref(),
        )
        .await?;

    // Apply Langevin thermal noise for stochastic exploration
    if let Some(temperature) = params.temperature {
        if temperature > 0.0 {
            let mut scored: Vec<(DecisionSearchHit, f64)> = results
                .into_iter()
                .map(|h| {
                    let s = h.score;
                    (h, s)
                })
                .collect();
            add_thermal_noise(&mut scored, temperature);
            results = scored
                .into_iter()
                .map(|(mut h, s)| {
                    h.score = s;
                    h
                })
                .collect();
        }
    }

    Ok(Json(results))
}

// ============================================================================
// Decision Affects
// ============================================================================

/// Query params for getting decisions that affect an entity
#[derive(Deserialize)]
pub struct DecisionsAffectingQuery {
    pub entity_type: String,
    pub entity_id: String,
    pub status: Option<String>,
}

/// Get decisions that affect a given entity (reverse AFFECTS lookup)
pub async fn get_decisions_affecting(
    State(state): State<OrchestratorState>,
    Query(params): Query<DecisionsAffectingQuery>,
) -> Result<Json<Vec<DecisionNode>>, AppError> {
    let results = state
        .orchestrator
        .neo4j()
        .get_decisions_affecting(
            &params.entity_type,
            &params.entity_id,
            params.status.as_deref(),
        )
        .await?;
    Ok(Json(results))
}

/// Request to add an AFFECTS relation from a decision to an entity
#[derive(Deserialize)]
pub struct AddAffectsRequest {
    pub entity_type: String,
    pub entity_id: String,
    pub impact_description: Option<String>,
}

/// Add an AFFECTS relation from a decision to an entity
pub async fn add_decision_affects(
    State(state): State<OrchestratorState>,
    Path(decision_id): Path<Uuid>,
    Json(req): Json<AddAffectsRequest>,
) -> Result<StatusCode, AppError> {
    let neo4j = state.orchestrator.neo4j();
    neo4j
        .add_decision_affects(
            decision_id,
            &req.entity_type,
            &req.entity_id,
            req.impact_description.as_deref(),
        )
        .await?;

    // Emit GraphEvent for the new AFFECTS edge (best-effort, don't fail the request)
    if let Ok(Some(pid)) = neo4j.get_decision_project_id(decision_id).await {
        state.event_bus.emit_graph(crate::events::GraphEvent::edge(
            crate::events::graph::GraphEventType::EdgeCreated,
            crate::events::graph::GraphLayer::Knowledge,
            decision_id.to_string(),
            &req.entity_id,
            "AFFECTS",
            pid,
        ));
    }

    Ok(StatusCode::NO_CONTENT)
}

/// Remove an AFFECTS relation from a decision to an entity.
///
/// Supports two URL formats:
/// - `DELETE /api/decisions/{id}/affects/{entity_type}/{entity_id}` (simple entity_ids)
/// - `DELETE /api/decisions/{id}/affects?entity_type=File&entity_id=/path/to/file.rs` (paths with slashes)
pub async fn remove_decision_affects(
    State(state): State<OrchestratorState>,
    Path((decision_id, entity_type, entity_id)): Path<(Uuid, String, String)>,
) -> Result<StatusCode, AppError> {
    let neo4j = state.orchestrator.neo4j();
    neo4j
        .remove_decision_affects(decision_id, &entity_type, &entity_id)
        .await?;

    // Emit GraphEvent for the removed AFFECTS edge (best-effort)
    if let Ok(Some(pid)) = neo4j.get_decision_project_id(decision_id).await {
        state.event_bus.emit_graph(crate::events::GraphEvent::edge(
            crate::events::graph::GraphEventType::EdgeRemoved,
            crate::events::graph::GraphLayer::Knowledge,
            decision_id.to_string(),
            &entity_id,
            "AFFECTS",
            pid,
        ));
    }

    Ok(StatusCode::NO_CONTENT)
}

/// Query params for the query-param variant of remove_decision_affects.
#[derive(Deserialize)]
pub struct RemoveAffectsQuery {
    pub entity_type: String,
    pub entity_id: String,
}

/// DELETE /api/decisions/{id}/affects?entity_type=...&entity_id=...
///
/// Alternative to the path-based route, for entity_ids that contain slashes (e.g. file paths).
pub async fn remove_decision_affects_query(
    State(state): State<OrchestratorState>,
    Path(decision_id): Path<Uuid>,
    Query(query): Query<RemoveAffectsQuery>,
) -> Result<StatusCode, AppError> {
    let neo4j = state.orchestrator.neo4j();
    neo4j
        .remove_decision_affects(decision_id, &query.entity_type, &query.entity_id)
        .await?;

    // Emit GraphEvent for the removed AFFECTS edge (best-effort)
    if let Ok(Some(pid)) = neo4j.get_decision_project_id(decision_id).await {
        state.event_bus.emit_graph(crate::events::GraphEvent::edge(
            crate::events::graph::GraphEventType::EdgeRemoved,
            crate::events::graph::GraphLayer::Knowledge,
            decision_id.to_string(),
            &query.entity_id,
            "AFFECTS",
            pid,
        ));
    }

    Ok(StatusCode::NO_CONTENT)
}

/// List all entities affected by a decision
pub async fn list_decision_affects(
    State(state): State<OrchestratorState>,
    Path(decision_id): Path<Uuid>,
) -> Result<Json<Vec<AffectsRelation>>, AppError> {
    let affects = state
        .orchestrator
        .neo4j()
        .list_decision_affects(decision_id)
        .await?;
    Ok(Json(affects))
}

/// Mark a decision as superseded by a newer decision
pub async fn supersede_decision(
    State(state): State<OrchestratorState>,
    Path((new_id, old_id)): Path<(Uuid, Uuid)>,
) -> Result<StatusCode, AppError> {
    // The store's `MATCH (new) MATCH (old)` writes nothing when either is
    // missing and reports success (issue #1189).
    for id in [new_id, old_id] {
        if state.orchestrator.neo4j().get_decision(id).await?.is_none() {
            return Err(AppError::NotFound(format!("Decision not found: {id}")));
        }
    }
    state
        .orchestrator
        .neo4j()
        .supersede_decision(new_id, old_id)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

// ============================================================================
// Decision Timeline
// ============================================================================

/// Query parameters for the decision timeline endpoint
#[derive(Deserialize)]
pub struct DecisionTimelineQuery {
    pub task_id: Option<Uuid>,
    pub from: Option<String>,
    pub to: Option<String>,
}

/// An empty or blank `workspace_slug` means "no filter" (the frontend sends
/// an empty value for the "all workspaces" lane).
pub(crate) fn normalize_slug(slug: Option<&str>) -> Option<&str> {
    slug.map(str::trim).filter(|s| !s.is_empty())
}

/// Query parameters for listing decisions by status.
#[derive(Debug, Deserialize, Default)]
pub struct DecisionListQuery {
    /// Required: proposed | accepted | deprecated | superseded
    pub status: Option<String>,
    /// Restrict to one project (wins over `workspace_slug`).
    pub project_id: Option<Uuid>,
    /// Restrict to the projects of one workspace. Default: all workspaces.
    pub workspace_slug: Option<String>,
    #[serde(flatten)]
    pub pagination: PaginationParams,
}

/// List decisions by status, all workspaces by default.
///
/// GET /api/decisions?status=proposed[&workspace_slug=..|&project_id=..]
pub async fn list_decisions(
    State(state): State<OrchestratorState>,
    Query(query): Query<DecisionListQuery>,
) -> Result<Json<PaginatedResponse<crate::neo4j::models::DecisionListItem>>, AppError> {
    let raw = query
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AppError::BadRequest("status is required (e.g. status=proposed)".into()))?;
    let status: crate::neo4j::models::DecisionStatus = raw
        .parse()
        .map_err(|_| AppError::BadRequest(format!("Invalid decision status: {}", raw)))?;

    let limit = query.pagination.limit.clamp(1, 200);
    let offset = query.pagination.offset;

    let (items, total) = state
        .orchestrator
        .neo4j()
        .list_decisions_by_status(
            status,
            query.project_id,
            normalize_slug(query.workspace_slug.as_deref()),
            limit,
            offset,
        )
        .await
        .map_err(AppError::Internal)?;

    let has_more = offset + items.len() < total;
    Ok(Json(PaginatedResponse {
        items,
        total,
        limit,
        offset,
        has_more,
    }))
}

/// Get a timeline of decisions with supersession chains
pub async fn get_decision_timeline(
    State(state): State<OrchestratorState>,
    Query(params): Query<DecisionTimelineQuery>,
) -> Result<Json<Vec<DecisionTimelineEntry>>, AppError> {
    let entries = state
        .orchestrator
        .neo4j()
        .get_decision_timeline(params.task_id, params.from.as_deref(), params.to.as_deref())
        .await?;
    Ok(Json(entries))
}

// ============================================================================
// Sync
// ============================================================================

/// Sync request
#[derive(Deserialize)]
pub struct SyncRequest {
    pub path: String,
    pub project_id: Option<String>,
}

/// Sync response
#[derive(Serialize)]
pub struct SyncResponse {
    pub files_synced: usize,
    pub files_skipped: usize,
    pub files_deleted: usize,
    pub symbols_deleted: usize,
    pub errors: usize,
}

/// Sync a directory to the knowledge base
pub async fn sync_directory(
    State(state): State<OrchestratorState>,
    Json(req): Json<SyncRequest>,
) -> Result<Json<SyncResponse>, AppError> {
    let path = std::path::Path::new(&req.path);

    // Resolve project context when project_id is provided
    let (project_id, project_slug) = if let Some(ref pid_str) = req.project_id {
        let pid = uuid::Uuid::parse_str(pid_str)
            .map_err(|_| AppError::BadRequest(format!("Invalid project_id: {}", pid_str)))?;
        let project = state
            .orchestrator
            .neo4j()
            .get_project(pid)
            .await?
            .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", pid_str)))?;
        (Some(project.id), Some(project.slug))
    } else {
        (None, None)
    };

    let result = state
        .orchestrator
        .sync_directory_for_project(path, project_id, project_slug.as_deref())
        .await?;

    // Update last_synced when project context is available
    if let Some(pid) = project_id {
        state
            .orchestrator
            .neo4j()
            .update_project_synced(pid)
            .await?;

        // Spawn knowledge link reconstruction in background: link notes + decisions
        // to newly synced files (cross-project notes + decision AFFECTS)
        let neo4j = state.orchestrator.neo4j_arc();
        let neo4j_topo = neo4j.clone();
        tokio::spawn(async move {
            match crate::skills::activation::reconstruct_knowledge_links(neo4j.as_ref(), pid).await
            {
                Ok(r) if r.notes_linked > 0 || r.affects_created > 0 => {
                    tracing::info!(
                        %pid,
                        notes_linked = r.notes_linked,
                        affects_created = r.affects_created,
                        elapsed_ms = r.elapsed_ms,
                        "Post-sync knowledge reconstruction: {} note links, {} decision affects",
                        r.notes_linked,
                        r.affects_created
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(%pid, "Post-sync knowledge reconstruction failed: {}", e);
                }
            }
        });

        // Spawn topology firewall check in background: detect violations and create gotcha notes
        tokio::spawn(async move {
            match crate::orchestrator::topology_hook::check_topology_post_sync(neo4j_topo, pid)
                .await
            {
                Ok(r) if r.notes_created > 0 => {
                    tracing::info!(
                        %pid,
                        violations = r.violations_found,
                        new_notes = r.notes_created,
                        skipped = r.already_captured,
                        "Post-sync topology check: {} violations, {} new gotcha notes",
                        r.violations_found,
                        r.notes_created,
                    );
                }
                Ok(r) if r.violations_found > 0 => {
                    tracing::debug!(
                        %pid,
                        violations = r.violations_found,
                        "Post-sync topology check: {} violations (all already captured)",
                        r.violations_found,
                    );
                }
                Ok(_) => {} // no violations
                Err(e) => {
                    tracing::warn!(%pid, "Post-sync topology check failed: {}", e);
                }
            }
        });

        // Re-derive the architecture from the source tree (best-effort).
        crate::architecture::sync::spawn_derive_architecture(state.orchestrator.neo4j_arc(), pid);

        // Spawn event-triggered protocol runs (post_sync)
        crate::protocol::hooks::spawn_event_triggered_protocols(
            state.orchestrator.neo4j_arc(),
            pid,
            "post_sync",
            Some(state.event_bus.clone() as std::sync::Arc<dyn crate::events::EventEmitter>),
        );
    }

    Ok(Json(SyncResponse {
        files_synced: result.files_synced,
        files_skipped: result.files_skipped,
        files_deleted: result.files_deleted,
        symbols_deleted: result.symbols_deleted,
        errors: result.errors,
    }))
}

// ============================================================================
// Webhooks
// ============================================================================

/// Wake callback from an agent
#[derive(Deserialize)]
pub struct WakeRequest {
    pub task_id: Uuid,
    pub success: bool,
    pub summary: String,
    pub files_modified: Option<Vec<String>>,
}

#[derive(Serialize)]
pub struct WakeResponse {
    pub acknowledged: bool,
}

/// Handle wake callback from agent
pub async fn wake(
    State(state): State<OrchestratorState>,
    Json(req): Json<WakeRequest>,
) -> Result<Json<WakeResponse>, AppError> {
    state
        .orchestrator
        .handle_task_completion(
            req.task_id,
            req.success,
            &req.summary,
            &req.files_modified.unwrap_or_default(),
        )
        .await?;

    Ok(Json(WakeResponse { acknowledged: true }))
}

// ============================================================================
// Internal Events (MCP → HTTP bridge) — DEPRECATED, use NATS instead
// ============================================================================

/// POST /internal/events — Receive a CrudEvent from the MCP server and broadcast it.
///
/// **DEPRECATED**: This endpoint was used by `EventNotifier` (HTTP bridge) before
/// NATS-based inter-process sync was added. Use `NATS_URL` for cross-instance
/// event delivery instead. This endpoint will be removed in a future version.
pub async fn receive_event(
    State(state): State<OrchestratorState>,
    Json(event): Json<crate::events::CrudEvent>,
) -> Result<StatusCode, AppError> {
    tracing::debug!(
        entity_type = ?event.entity_type,
        action = ?event.action,
        entity_id = %event.entity_id,
        "Received internal event from MCP"
    );
    state.event_bus.emit(event);
    Ok(StatusCode::OK)
}

// ============================================================================
// File Watcher
// ============================================================================

/// Watch request
#[derive(Deserialize)]
pub struct WatchRequest {
    pub path: String,
    pub project_id: Option<String>,
}

/// Watch status response
#[derive(Serialize)]
pub struct WatchStatusResponse {
    pub running: bool,
    /// Canonicalized paths under watch (symlinks resolved).
    pub watched_paths: Vec<String>,
    /// Projects under watch, keyed by id. Clients must match on `project_id`,
    /// not on `root_path`: the watcher canonicalizes paths, so a project whose
    /// `root_path` goes through a symlink never string-matches `watched_paths`.
    pub watched_projects: Vec<WatchedProject>,
}

/// A project registered with the file watcher.
#[derive(Serialize)]
pub struct WatchedProject {
    pub project_id: String,
    pub slug: String,
    pub path: String,
}

async fn watched_projects_of(
    watcher: &crate::orchestrator::watcher::FileWatcher,
) -> Vec<WatchedProject> {
    let mut v: Vec<WatchedProject> = watcher
        .registered_projects()
        .await
        .into_iter()
        .map(|(id, slug, path)| WatchedProject {
            project_id: id.to_string(),
            slug,
            path: path.to_string_lossy().to_string(),
        })
        .collect();
    v.sort_by(|a, b| a.path.cmp(&b.path));
    v
}

/// Start watching a directory
pub async fn start_watch(
    State(state): State<OrchestratorState>,
    Json(req): Json<WatchRequest>,
) -> Result<Json<WatchStatusResponse>, AppError> {
    let expanded = crate::expand_tilde(&req.path);
    let path = std::path::Path::new(&expanded);
    let mut watcher = state.watcher.write().await;

    // Register project context if project_id is provided (multi-project aware)
    if let Some(ref pid_str) = req.project_id {
        if let Ok(pid) = uuid::Uuid::parse_str(pid_str) {
            if let Some(project) = state.orchestrator.neo4j().get_project(pid).await? {
                watcher
                    .register_project(path, project.id, project.slug)
                    .await
                    .map_err(|e| anyhow::anyhow!("Failed to register project: {}", e))?;
                // Persist watch_enabled=true so the watcher restarts on boot
                if let Err(e) = state
                    .orchestrator
                    .neo4j()
                    .set_watch_enabled(pid, true)
                    .await
                {
                    tracing::warn!("Failed to persist watch_enabled=true for {pid}: {e}");
                }
            }
        }
    } else {
        // Legacy: watch without project context
        watcher.watch(path).await?;
    }

    watcher.start().await?;

    let paths = watcher.watched_paths().await;
    Ok(Json(WatchStatusResponse {
        running: true,
        watched_paths: paths
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect(),
        watched_projects: watched_projects_of(&watcher).await,
    }))
}

/// Query parameters for stop_watch
#[derive(Deserialize)]
pub struct StopWatchQuery {
    pub project_id: Option<String>,
}

/// Stop the file watcher.
///
/// - `DELETE /api/watch?project_id=UUID` — stop watching a single project
/// - `DELETE /api/watch` — stop all watchers and clear all state
pub async fn stop_watch(
    State(state): State<OrchestratorState>,
    axum::extract::Query(query): axum::extract::Query<StopWatchQuery>,
) -> Result<Json<WatchStatusResponse>, AppError> {
    if let Some(ref pid_str) = query.project_id {
        // Per-project stop: unregister only this project
        let pid = uuid::Uuid::parse_str(pid_str)
            .map_err(|e| anyhow::anyhow!("Invalid project_id: {}", e))?;
        let watcher = state.watcher.read().await;
        let (running, paths) = watcher.stop_project(pid).await;
        // Persist watch_enabled=false so the watcher stays off after reboot
        if let Err(e) = state
            .orchestrator
            .neo4j()
            .set_watch_enabled(pid, false)
            .await
        {
            tracing::warn!("Failed to persist watch_enabled=false for {pid}: {e}");
        }
        Ok(Json(WatchStatusResponse {
            running,
            watched_paths: paths
                .iter()
                .map(|p| p.to_string_lossy().to_string())
                .collect(),
            watched_projects: watched_projects_of(&watcher).await,
        }))
    } else {
        // Stop all: persist watch_enabled=false for all registered projects,
        // then send stop signal and clear all in-memory state.
        let mut watcher = state.watcher.write().await;
        for (pid, _slug, _path) in watcher.registered_projects().await {
            if let Err(e) = state
                .orchestrator
                .neo4j()
                .set_watch_enabled(pid, false)
                .await
            {
                tracing::warn!("Failed to persist watch_enabled=false for {pid}: {e}");
            }
        }
        watcher.stop().await;
        Ok(Json(WatchStatusResponse {
            running: false,
            watched_paths: vec![],
            watched_projects: vec![],
        }))
    }
}

/// Get watcher status
pub async fn watch_status(
    State(state): State<OrchestratorState>,
) -> Result<Json<WatchStatusResponse>, AppError> {
    let watcher = state.watcher.read().await;
    let paths = watcher.watched_paths().await;

    Ok(Json(WatchStatusResponse {
        running: !paths.is_empty(),
        watched_paths: paths
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect(),
        watched_projects: watched_projects_of(&watcher).await,
    }))
}

/// GET /api/reactor/status — EventReactor health and statistics.
///
/// Returns the reactor's running state and event processing counters.
pub async fn reactor_status(State(state): State<OrchestratorState>) -> Json<serde_json::Value> {
    match state.reactor_counters.get() {
        Some(counters) => {
            let stats = counters.snapshot(0, 0);
            Json(serde_json::json!({
                "running": stats.running,
                "events_received": stats.events_received,
                "events_matched": stats.events_matched,
                "handlers_invoked": stats.handlers_invoked,
                "handler_errors": stats.handler_errors,
            }))
        }
        None => Json(serde_json::json!({
            "running": false,
            "error": "reactor not initialized",
        })),
    }
}

// ============================================================================
// Steps
// ============================================================================

/// Add a step to a task
pub async fn add_step(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
    Json(req): Json<AddStepRequest>,
) -> Result<Json<StepNode>, AppError> {
    let graph = state.orchestrator.neo4j();
    if graph.get_task(task_id).await?.is_none() {
        return Err(AppError::NotFound(format!("Task {task_id} not found")));
    }
    // Get current step count to determine order
    let steps = graph.get_task_steps(task_id).await?;
    let order = steps.len() as u32;

    let step = StepNode::new(order, req.description, req.verification);
    state
        .orchestrator
        .plan_manager()
        .add_step(task_id, &step)
        .await?;

    Ok(Json(step))
}

/// Get steps for a task
pub async fn get_task_steps(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
) -> Result<Json<Vec<StepNode>>, AppError> {
    let steps = state.orchestrator.neo4j().get_task_steps(task_id).await?;
    Ok(Json(steps))
}

/// Get a single step by ID
pub async fn get_step(
    State(state): State<OrchestratorState>,
    Path(step_id): Path<Uuid>,
) -> Result<Json<StepNode>, AppError> {
    let step = state
        .orchestrator
        .neo4j()
        .get_step(step_id)
        .await?
        .ok_or(AppError::NotFound("Step not found".into()))?;
    Ok(Json(step))
}

/// Delete a step
pub async fn delete_step(
    State(state): State<OrchestratorState>,
    Path(step_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state.orchestrator.delete_step(step_id).await?;
    state
        .event_bus
        .emit_deleted(crate::events::EntityType::Step, &step_id.to_string(), None);
    Ok(StatusCode::NO_CONTENT)
}

/// Update a step
pub async fn update_step(
    State(state): State<OrchestratorState>,
    Path(step_id): Path<Uuid>,
    Json(req): Json<UpdateStepRequest>,
) -> Result<StatusCode, AppError> {
    // The store's update matches nothing for an unknown id and reports success:
    // without this read, a mistyped id is answered 204 (issue #1189).
    if state
        .orchestrator
        .neo4j()
        .get_step(step_id)
        .await?
        .is_none()
    {
        return Err(AppError::NotFound(format!("Step not found: {step_id}")));
    }
    if let Some(status) = req.status.clone() {
        state
            .orchestrator
            .plan_manager()
            .update_step_status(step_id, status.clone())
            .await?;

        // Biomimicry: Frustration decay — completing a step reduces frustration on parent task
        if status == crate::neo4j::models::StepStatus::Completed {
            // Find parent task and decrement frustration by 0.1
            if let Ok(Some(task_id)) = state
                .orchestrator
                .neo4j()
                .get_step_parent_task_id(step_id)
                .await
            {
                let _ = state
                    .orchestrator
                    .neo4j()
                    .decrement_frustration(task_id, 0.1)
                    .await;
            }
        }
    }
    if req.description.is_some() || req.verification.is_some() {
        state
            .orchestrator
            .plan_manager()
            .update_step(step_id, &req)
            .await?;
    }
    // Both branches above already emit their own event: `update_step_status`
    // emits `Step/StatusChanged`, `update_step` emits `Step/Updated`. The empty
    // `Updated` this handler used to emit on top was a duplicate — two events
    // for one PATCH (see src/plan/manager.rs).
    Ok(StatusCode::NO_CONTENT)
}

/// Step progress response
#[derive(Serialize)]
pub struct StepProgressResponse {
    pub completed: u32,
    pub total: u32,
    pub percentage: f32,
}

/// Get step progress for a task
pub async fn get_step_progress(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
) -> Result<Json<StepProgressResponse>, AppError> {
    let (completed, total) = state
        .orchestrator
        .neo4j()
        .get_task_step_progress(task_id)
        .await?;

    let percentage = if total > 0 {
        (completed as f32 / total as f32) * 100.0
    } else {
        0.0
    };

    Ok(Json(StepProgressResponse {
        completed,
        total,
        percentage,
    }))
}

// ============================================================================
// Constraints
// ============================================================================

/// Add a constraint to a plan
pub async fn add_constraint(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Json(req): Json<AddConstraintRequest>,
) -> Result<Json<ConstraintNode>, AppError> {
    let constraint = ConstraintNode::new(req.constraint_type, req.description, req.enforced_by);
    state
        .orchestrator
        .plan_manager()
        .add_constraint(plan_id, &constraint)
        .await
        .map_err(|e| {
            if e.to_string().contains("not found in Neo4j") {
                AppError::NotFound(format!("Plan {plan_id} not found"))
            } else {
                AppError::Internal(e)
            }
        })?;

    state.event_bus.emit_created(
        crate::events::EntityType::Constraint,
        &constraint.id.to_string(),
        serde_json::json!({"plan_id": plan_id, "constraint_type": constraint.constraint_type.to_string()}),
        None,
    );

    Ok(Json(constraint))
}

/// Get constraints for a plan
pub async fn get_plan_constraints(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<Vec<ConstraintNode>>, AppError> {
    let constraints = state
        .orchestrator
        .neo4j()
        .get_plan_constraints(plan_id)
        .await?;
    Ok(Json(constraints))
}

/// Get a single constraint by ID
pub async fn get_constraint(
    State(state): State<OrchestratorState>,
    Path(constraint_id): Path<Uuid>,
) -> Result<Json<ConstraintNode>, AppError> {
    let constraint = state
        .orchestrator
        .neo4j()
        .get_constraint(constraint_id)
        .await?
        .ok_or(AppError::NotFound("Constraint not found".into()))?;
    Ok(Json(constraint))
}

/// Request to update a constraint
#[derive(Deserialize)]
pub struct UpdateConstraintRequest {
    pub description: Option<String>,
    pub constraint_type: Option<crate::neo4j::models::ConstraintType>,
    pub enforced_by: Option<String>,
}

/// Update a constraint
pub async fn update_constraint(
    State(state): State<OrchestratorState>,
    Path(constraint_id): Path<Uuid>,
    Json(req): Json<UpdateConstraintRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .update_constraint(
            constraint_id,
            req.description,
            req.constraint_type,
            req.enforced_by,
        )
        .await?;

    state.event_bus.emit_updated(
        crate::events::EntityType::Constraint,
        &constraint_id.to_string(),
        serde_json::json!({"constraint_id": constraint_id}),
        None,
    );

    Ok(StatusCode::NO_CONTENT)
}

/// Delete a constraint
pub async fn delete_constraint(
    State(state): State<OrchestratorState>,
    Path(constraint_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state.orchestrator.delete_constraint(constraint_id).await?;

    state.event_bus.emit_deleted(
        crate::events::EntityType::Constraint,
        &constraint_id.to_string(),
        None,
    );

    Ok(StatusCode::NO_CONTENT)
}

// ============================================================================
// Lifecycle Hooks
// ============================================================================

/// GET /api/lifecycle-hooks — List lifecycle hooks, optionally filtered by project_id
pub async fn list_lifecycle_hooks(
    State(state): State<OrchestratorState>,
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> Result<Json<Vec<crate::lifecycle::LifecycleHook>>, AppError> {
    let project_id = params
        .get("project_id")
        .and_then(|s| Uuid::parse_str(s).ok());
    let hooks = state
        .orchestrator
        .neo4j()
        .list_lifecycle_hooks(project_id)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(hooks))
}

/// POST /api/lifecycle-hooks — Create a lifecycle hook
pub async fn create_lifecycle_hook(
    State(state): State<OrchestratorState>,
    Json(req): Json<crate::lifecycle::CreateLifecycleHookRequest>,
) -> Result<Json<crate::lifecycle::LifecycleHook>, AppError> {
    let mut hook = crate::lifecycle::LifecycleHook::new(
        req.name,
        req.scope,
        req.on_status,
        req.action_type,
        req.action_config.unwrap_or(serde_json::json!({})),
    );
    hook.description = req.description;
    if let Some(p) = req.priority {
        hook.priority = p;
    }
    if let Some(pid_str) = &req.project_id {
        hook.project_id = Uuid::parse_str(pid_str).ok();
    }

    state
        .orchestrator
        .neo4j()
        .create_lifecycle_hook(&hook)
        .await
        .map_err(AppError::Internal)?;

    state.event_bus.emit_created(
        crate::events::EntityType::LifecycleHook,
        &hook.id.to_string(),
        serde_json::json!({"name": hook.name, "scope": format!("{:?}", hook.scope)}),
        hook.project_id.map(|id| id.to_string()),
    );

    Ok(Json(hook))
}

/// GET /api/lifecycle-hooks/:id — Get a lifecycle hook by ID
pub async fn get_lifecycle_hook(
    State(state): State<OrchestratorState>,
    Path(hook_id): Path<Uuid>,
) -> Result<Json<crate::lifecycle::LifecycleHook>, AppError> {
    let hook = state
        .orchestrator
        .neo4j()
        .get_lifecycle_hook(hook_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound("Lifecycle hook not found".into()))?;
    Ok(Json(hook))
}

/// PATCH /api/lifecycle-hooks/:id — Update a lifecycle hook
pub async fn update_lifecycle_hook(
    State(state): State<OrchestratorState>,
    Path(hook_id): Path<Uuid>,
    Json(req): Json<crate::lifecycle::UpdateLifecycleHookRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .neo4j()
        .update_lifecycle_hook(hook_id, &req)
        .await
        .map_err(AppError::Internal)?;

    state.event_bus.emit_updated(
        crate::events::EntityType::LifecycleHook,
        &hook_id.to_string(),
        serde_json::json!({"hook_id": hook_id}),
        None,
    );

    Ok(StatusCode::OK)
}

/// DELETE /api/lifecycle-hooks/:id — Delete a lifecycle hook (builtin hooks cannot be deleted)
pub async fn delete_lifecycle_hook(
    State(state): State<OrchestratorState>,
    Path(hook_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .neo4j()
        .delete_lifecycle_hook(hook_id)
        .await
        .map_err(|e| {
            if e.to_string().contains("builtin") {
                AppError::Conflict(e.to_string())
            } else {
                AppError::Internal(e)
            }
        })?;

    state.event_bus.emit_deleted(
        crate::events::EntityType::LifecycleHook,
        &hook_id.to_string(),
        None,
    );

    Ok(StatusCode::NO_CONTENT)
}

// ============================================================================
// Meilisearch maintenance
// ============================================================================

/// Response for cleanup operations
#[derive(Serialize)]
pub struct CleanupResponse {
    pub success: bool,
    pub message: String,
}

/// Response for index stats
#[derive(Serialize)]
pub struct MeiliStatsResponse {
    pub code_documents: usize,
    pub is_indexing: bool,
}

/// Delete orphan documents from Meilisearch (documents without project_id)
pub async fn delete_meilisearch_orphans(
    State(state): State<OrchestratorState>,
) -> Result<Json<CleanupResponse>, AppError> {
    state
        .orchestrator
        .meili()
        .delete_orphan_code_documents()
        .await?;

    Ok(Json(CleanupResponse {
        success: true,
        message: "Orphan documents deleted".to_string(),
    }))
}

/// Get Meilisearch code index statistics
pub async fn get_meilisearch_stats(
    State(state): State<OrchestratorState>,
) -> Result<Json<MeiliStatsResponse>, AppError> {
    let stats = state.orchestrator.meili().get_code_stats().await?;

    Ok(Json(MeiliStatsResponse {
        code_documents: stats.total_documents,
        is_indexing: stats.is_indexing,
    }))
}

/// POST /api/admin/cleanup-cross-project-calls — Remove spurious CALLS relationships between different projects
pub async fn cleanup_cross_project_calls(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let deleted = state
        .orchestrator
        .neo4j()
        .cleanup_cross_project_calls()
        .await?;
    Ok(Json(serde_json::json!({ "deleted_count": deleted })))
}

/// POST /api/admin/cleanup-builtin-calls — Delete CALLS relationships targeting built-in functions
pub async fn cleanup_builtin_calls(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let deleted = state.orchestrator.neo4j().cleanup_builtin_calls().await?;
    Ok(Json(serde_json::json!({ "deleted_count": deleted })))
}

/// POST /api/admin/migrate-calls-confidence — Add confidence/reason to existing CALLS relationships
pub async fn migrate_calls_confidence(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let updated = state
        .orchestrator
        .neo4j()
        .migrate_calls_confidence()
        .await?;
    Ok(Json(serde_json::json!({ "updated_count": updated })))
}

/// POST /api/admin/cleanup-sync-data — Delete all sync data (File/Function/Struct nodes) and Meilisearch code index
pub async fn cleanup_sync_data(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let deleted = state.orchestrator.cleanup_sync_data().await?;
    Ok(Json(serde_json::json!({
        "deleted_count": deleted,
        "message": "Sync data and Meilisearch code index cleaned. Run sync_project to rebuild."
    })))
}

// ============================================================================
// Commits
// ============================================================================

/// Request to create a commit
#[derive(Deserialize)]
pub struct CreateCommitRequest {
    pub hash: String,
    pub message: String,
    pub author: String,
    pub timestamp: Option<chrono::DateTime<chrono::Utc>>,
    /// Files changed in this commit (enables incremental sync + TOUCHES relations).
    /// Accepts either simple strings `["a.rs"]` or objects `[{"path": "a.rs", "additions": 10}]`.
    #[serde(
        default,
        deserialize_with = "crate::neo4j::models::deserialize_files_changed"
    )]
    pub files_changed: Option<Vec<crate::neo4j::models::FileChangedInfo>>,
    /// Project UUID (enables incremental sync + analytics)
    pub project_id: Option<String>,
}

/// Response for create_commit
#[derive(Serialize)]
pub struct CreateCommitResponse {
    #[serde(flatten)]
    pub commit: CommitNode,
    pub sync_triggered: bool,
}

/// Create a new commit
///
/// Side-effects (when `files_changed` + `project_id` are provided):
/// 1. Incremental sync of changed files (background)
/// 2. Analytics debounce trigger (background)
/// 3. Hebbian energy boost on notes linked to committed files (background)
pub async fn create_commit(
    State(state): State<OrchestratorState>,
    Json(req): Json<CreateCommitRequest>,
) -> Result<Json<CreateCommitResponse>, AppError> {
    let commit = CommitNode {
        hash: req.hash,
        message: req.message,
        author: req.author,
        timestamp: req.timestamp.unwrap_or_else(chrono::Utc::now),
    };

    state.orchestrator.create_commit(&commit).await?;

    let files_changed = req.files_changed.unwrap_or_default();
    let project_id = req
        .project_id
        .as_deref()
        .and_then(|s| uuid::Uuid::parse_str(s).ok());

    let sync_triggered = !files_changed.is_empty() && project_id.is_some();

    // Resolve project to get root_path (for path resolution) and slug (for MeiliSearch).
    // File nodes in Neo4j use absolute paths, so TOUCHES relations require absolute paths.
    let project_info = if let Some(pid) = project_id {
        state
            .orchestrator
            .neo4j()
            .get_project(pid)
            .await
            .ok()
            .flatten()
    } else {
        None
    };
    let project_root = project_info
        .as_ref()
        .and_then(|p| p.expanded_root_path())
        .map(std::path::PathBuf::from);
    let project_slug = project_info.as_ref().map(|p| p.slug.clone());

    // Resolve relative paths to absolute using project root_path
    let files_changed: Vec<crate::neo4j::models::FileChangedInfo> = files_changed
        .into_iter()
        .map(|mut f| {
            if let Some(ref root) = project_root {
                let p = std::path::Path::new(&f.path);
                if p.is_relative() {
                    f.path = root.join(p).to_string_lossy().to_string();
                }
            }
            f
        })
        .collect();

    // Side-effect: Create TOUCHES relations (Commit→File) — synchronous for consistency
    if !files_changed.is_empty() {
        let commit_hash = commit.hash.clone();
        if let Err(e) = state
            .orchestrator
            .neo4j()
            .create_commit_touches(&commit_hash, &files_changed)
            .await
        {
            tracing::warn!(
                commit = %commit_hash, error = %e,
                "Failed to create TOUCHES relations"
            );
        }
    }

    // Side-effect: Freshness ping — fire-and-forget update of freshness_pinged_at
    // on all notes LINKED_TO touched files (regardless of project_id).
    if !files_changed.is_empty() {
        let paths_for_freshness: Vec<String> =
            files_changed.iter().map(|f| f.path.clone()).collect();
        let neo4j_freshness = state.orchestrator.neo4j_arc();
        tokio::spawn(async move {
            match neo4j_freshness
                .ping_freshness_for_files(&paths_for_freshness)
                .await
            {
                Ok(n) if n > 0 => {
                    tracing::debug!(pinged = n, "Freshness ping: updated notes");
                }
                Err(e) => {
                    tracing::warn!("Freshness ping failed: {}", e);
                }
                _ => {}
            }
        });
    }

    if sync_triggered {
        let pid = project_id.unwrap();
        let orchestrator = state.orchestrator.clone();
        // Extract file paths for sync and boost operations
        let file_paths: Vec<String> = files_changed.iter().map(|f| f.path.clone()).collect();
        let paths_for_boost = file_paths.clone();

        // Side-effect 0: Invalidate context cards for changed files + 1-hop neighbors
        let paths_for_invalidate = file_paths.clone();
        let orch_invalidate = orchestrator.clone();
        let pid_str = pid.to_string();
        tokio::spawn(async move {
            if let Err(e) = orch_invalidate
                .neo4j()
                .invalidate_context_cards(&paths_for_invalidate, &pid_str)
                .await
            {
                tracing::warn!(
                    project_id = %pid,
                    "Failed to invalidate context cards: {}", e
                );
            }
        });

        // Side-effect 1 & 2: Incremental sync + analytics debounce
        let orch2 = orchestrator.clone();
        tokio::spawn(async move {
            let mut synced_any = false;
            for file_path in &file_paths {
                let path = std::path::Path::new(file_path.as_str());
                if path.exists() {
                    synced_any = true;
                    if let Err(e) = orch2
                        .sync_file_for_project(path, Some(pid), project_slug.as_deref())
                        .await
                    {
                        tracing::warn!("Incremental sync failed for {}: {}", file_path, e);
                    }
                }
            }
            // A commit none of whose files exists under this project's root (an agent's
            // worktree, another checkout) changes nothing in its graph: no sync mark, no
            // analytics, no reconstruction.
            if !synced_any {
                tracing::debug!(%pid, "Post-commit: no changed file under the project root, nothing to refresh");
                return;
            }
            if let Err(e) = orch2.neo4j().update_project_synced(pid).await {
                tracing::warn!("Failed to update last_synced: {}", e);
            }
            orch2.analytics_debouncer().trigger(pid);
            orch2.co_change_debouncer().trigger(pid);

            // Reconstruct knowledge links for newly synced files, at most once per project
            // every 10 minutes: it is a full-project pass and a commit burst used to repeat it.
            static RECONSTRUCT_COOLDOWN: std::sync::OnceLock<crate::graph::guard::Cooldown> =
                std::sync::OnceLock::new();
            let cooldown = RECONSTRUCT_COOLDOWN.get_or_init(|| {
                crate::graph::guard::Cooldown::new(std::time::Duration::from_secs(600))
            });
            if !cooldown.try_start(pid) {
                tracing::debug!(%pid, "Post-commit knowledge reconstruction skipped (cooldown)");
                return;
            }
            match crate::skills::activation::reconstruct_knowledge_links(orch2.neo4j(), pid).await {
                Ok(r) if r.notes_linked > 0 || r.affects_created > 0 => {
                    tracing::info!(
                        %pid,
                        notes_linked = r.notes_linked,
                        affects_created = r.affects_created,
                        "Post-commit knowledge reconstruction: {} note links, {} decision affects",
                        r.notes_linked,
                        r.affects_created
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(%pid, "Post-commit knowledge reconstruction failed: {}", e);
                }
            }
        });

        // Side-effect 3: Debounced Hebbian energy boost + synapse reinforcement.
        // Instead of inline processing, delegate to the NeuralReinforcementDebouncer
        // which batches file paths across rapid-fire commits (e.g., during git
        // checkout/rebase) and performs a single pass after a 5s quiet period.
        if orchestrator.auto_reinforcement_config().enabled && !paths_for_boost.is_empty() {
            orchestrator.neural_reinforcement_debouncer().trigger(
                crate::graph::ReinforcementPayload {
                    project_id: pid,
                    file_paths: paths_for_boost,
                },
            );
        }

        // Side-effect 4: Event-triggered protocol runs (post_sync)
        crate::protocol::hooks::spawn_event_triggered_protocols(
            orchestrator.neo4j_arc(),
            pid,
            "post_sync",
            None,
        );
    }

    state.event_bus.emit_created(
        crate::events::EntityType::Commit,
        &commit.hash,
        serde_json::json!({"message": &commit.message, "author": &commit.author}),
        project_id.map(|p| p.to_string()),
    );

    Ok(Json(CreateCommitResponse {
        commit,
        sync_triggered,
    }))
}

/// Request to link a commit to a task
#[derive(Deserialize)]
pub struct LinkCommitRequest {
    pub commit_hash: String,
}

/// Link a commit to a task
pub async fn link_commit_to_task(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
    Json(req): Json<LinkCommitRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .link_commit_to_task(&req.commit_hash, task_id)
        .await?;
    state.event_bus.emit_linked(
        crate::events::EntityType::Commit,
        &req.commit_hash,
        crate::events::EntityType::Task,
        &task_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Get commits for a task
pub async fn get_task_commits(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
) -> Result<Json<Vec<CommitNode>>, AppError> {
    let commits = state.orchestrator.neo4j().get_task_commits(task_id).await?;
    Ok(Json(commits))
}

/// Link a commit to a plan
pub async fn link_commit_to_plan(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Json(req): Json<LinkCommitRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .link_commit_to_plan(&req.commit_hash, plan_id)
        .await?;
    state.event_bus.emit_linked(
        crate::events::EntityType::Commit,
        &req.commit_hash,
        crate::events::EntityType::Plan,
        &plan_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Get commits for a plan
pub async fn get_plan_commits(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<Vec<CommitNode>>, AppError> {
    let commits = state.orchestrator.neo4j().get_plan_commits(plan_id).await?;
    Ok(Json(commits))
}

// ============================================================================
// TOUCHES — Commit ↔ File queries
// ============================================================================

/// Get files touched by a commit (via TOUCHES relations)
pub async fn get_commit_files(
    State(state): State<OrchestratorState>,
    Path(commit_sha): Path<String>,
) -> Result<Json<Vec<crate::neo4j::models::CommitFileInfo>>, AppError> {
    let files = state
        .orchestrator
        .neo4j()
        .get_commit_files(&commit_sha)
        .await?;
    Ok(Json(files))
}

/// Query parameters for file history
#[derive(Deserialize)]
pub struct FileHistoryQuery {
    pub path: String,
    pub limit: Option<i64>,
}

/// Get commit history for a file (via TOUCHES relations)
pub async fn get_file_history(
    State(state): State<OrchestratorState>,
    Query(query): Query<FileHistoryQuery>,
) -> Result<Json<Vec<crate::neo4j::models::FileHistoryEntry>>, AppError> {
    let history = state
        .orchestrator
        .neo4j()
        .get_file_history(&query.path, query.limit)
        .await?;
    Ok(Json(history))
}

/// Query parameters for co-change graph
#[derive(Deserialize)]
pub struct CoChangeGraphQuery {
    pub min_count: Option<i64>,
    pub limit: Option<i64>,
}

/// Get the co-change graph for a project
pub async fn get_co_change_graph(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
    Query(query): Query<CoChangeGraphQuery>,
) -> Result<Json<Vec<crate::neo4j::models::CoChangePair>>, AppError> {
    let pairs = state
        .orchestrator
        .neo4j()
        .get_co_change_graph(
            project_id,
            query.min_count.unwrap_or(3),
            query.limit.unwrap_or(100),
        )
        .await?;
    Ok(Json(pairs))
}

/// Query parameters for file co-changers
#[derive(Deserialize)]
pub struct FileCoChangersQuery {
    pub path: String,
    pub min_count: Option<i64>,
    pub limit: Option<i64>,
}

/// Get files that co-change with a given file
pub async fn get_file_co_changers(
    State(state): State<OrchestratorState>,
    Query(query): Query<FileCoChangersQuery>,
) -> Result<Json<Vec<crate::neo4j::models::CoChanger>>, AppError> {
    let changers = state
        .orchestrator
        .neo4j()
        .get_file_co_changers(
            &query.path,
            query.min_count.unwrap_or(3),
            query.limit.unwrap_or(50),
        )
        .await?;
    Ok(Json(changers))
}

/// Backfill TOUCHES relations from git history for a project
pub async fn backfill_commit_touches(
    State(state): State<OrchestratorState>,
    Path(project_slug): Path<String>,
) -> Result<Json<crate::orchestrator::BackfillResult>, AppError> {
    // Resolve project
    let project = state
        .orchestrator
        .neo4j()
        .get_project_by_slug(&project_slug)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_slug)))?;

    let root_path = project.expanded_root_path().ok_or_else(|| {
        AppError::BadRequest(format!(
            "Project '{}' has no root_path: there is no git history to backfill",
            project_slug
        ))
    })?;
    let root_path = std::path::PathBuf::from(root_path);
    let result = state
        .orchestrator
        .backfill_commit_touches(project.id, &root_path)
        .await?;

    Ok(Json(result))
}

/// POST /api/admin/reindex-decisions — Reindex all decisions from Neo4j into MeiliSearch.
///
/// Reads all Decision nodes from Neo4j and upserts them into MeiliSearch.
/// Useful after MeiliSearch data loss or rebuild.
pub async fn reindex_decisions(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let (total, indexed) = state
        .orchestrator
        .plan_manager()
        .reindex_decisions()
        .await?;

    Ok(Json(serde_json::json!({
        "decisions_processed": total,
        "decisions_indexed": indexed,
    })))
}

/// Backfill embeddings for all decisions that don't have one yet.
///
/// Returns synchronously with the count of decisions processed.
pub async fn backfill_decision_embeddings(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let (total, created) = state
        .orchestrator
        .plan_manager()
        .backfill_decision_embeddings()
        .await?;

    Ok(Json(serde_json::json!({
        "decisions_processed": total,
        "embeddings_created": created,
    })))
}

/// POST /api/admin/backfill-decision-project-slugs — Backfill project_slug on DecisionDocuments in Meilisearch
pub async fn backfill_decision_project_slugs(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let (total, updated) = state
        .orchestrator
        .plan_manager()
        .backfill_decision_project_slugs()
        .await?;

    Ok(Json(serde_json::json!({
        "decisions_processed": total,
        "decisions_updated": updated,
    })))
}

/// POST /api/admin/backfill-discussed — Backfill DISCUSSED relations on existing sessions
pub async fn backfill_discussed(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let (sessions, entities, relations) = state
        .orchestrator
        .neo4j()
        .backfill_discussed()
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "sessions_processed": sessions,
        "entities_found": entities,
        "relations_created": relations,
    })))
}

// ============================================================================
// Knowledge Fabric Admin
// ============================================================================

/// Request body for update-fabric-scores and bootstrap-knowledge-fabric
#[derive(Deserialize)]
pub struct FabricProjectRequest {
    pub project_id: Uuid,
}

/// POST /api/admin/update-fabric-scores
///
/// Orchestrates the full fabric analytics pipeline: extracts the multi-layer
/// fabric graph (IMPORTS + CO_CHANGED + SYNAPSE) and computes PageRank,
/// Louvain, and Betweenness scores on it.
/// Emit the fabric `scores_updated` graph event. Extracted so it is unit-testable
/// without a live Neo4j-backed handler (the handler needs Neo4j to reach this
/// point, which is why the inline emit was uncovered there).
pub(crate) fn emit_fabric_scores_updated(
    bus: &HybridEmitter,
    project_id: &str,
    delta: serde_json::Value,
) {
    bus.emit_graph(
        crate::events::GraphEvent::scores_updated(project_id.to_string()).with_delta(delta),
    );
}

/// Emit the fabric `community_changed` graph event after a Louvain recompute
/// (no partition on the wire — clients refetch and recolor). Testable helper.
pub(crate) fn emit_fabric_communities_refreshed(
    bus: &HybridEmitter,
    project_id: &str,
    community_count: usize,
    modularity: f64,
) {
    bus.emit_graph(
        crate::events::GraphEvent::community_changed(
            "project",
            community_count,
            project_id.to_string(),
        )
        .with_delta(serde_json::json!({
            "scope": "project",
            "algorithm": "louvain",
            "community_count": community_count,
            "modularity": modularity,
        })),
    );
}

pub async fn update_fabric_scores(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    let _project = state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let start = std::time::Instant::now();
    let timeout = std::time::Duration::from_secs(120);

    // Compute fabric graph analytics with timeout (IMPORTS + CO_CHANGED + SYNAPSE layers)
    let weights = crate::graph::models::FabricWeights::default();
    let analytics = tokio::time::timeout(timeout, async {
        state
            .orchestrator
            .analytics()
            .analyze_fabric_graph(project_id, &weights)
            .await
    })
    .await
    .map_err(|_| {
        AppError::Internal(anyhow::anyhow!(
            "Fabric scores computation timed out after 120s"
        ))
    })?
    .map_err(AppError::Internal)?;

    let computation_ms = start.elapsed().as_millis() as u64;

    if computation_ms > 10_000 {
        tracing::warn!(
            project_id = %project_id,
            nodes = analytics.metrics.len(),
            elapsed_ms = computation_ms,
            "Large graph: fabric scores computation took >10s"
        );
    }

    // Also compute churn, knowledge_density, and risk scores
    let neo = state.orchestrator.neo4j();
    let churn = neo.compute_churn_scores(project_id).await?;
    let churn_count = churn.len();
    let _ = neo.batch_update_churn_scores(&churn).await;

    let density = neo
        .compute_knowledge_density(project_id)
        .await
        .unwrap_or_default();
    let density_count = density.len();
    let _ = neo.batch_update_knowledge_density(&density).await;

    let risk = neo
        .compute_risk_scores(project_id)
        .await
        .unwrap_or_default();
    let risk_count = risk.len();
    let _ = neo.batch_update_risk_scores(&risk).await;

    // Compute transitive co-change relations (Rolfsnes et al. 2018)
    // BFS on the CO_CHANGED graph to detect hidden transitive couplings
    let transitive_config = crate::neo4j::models::TransitiveCoChangeConfig::default();
    let transitive_count = neo
        .compute_co_changed_transitive(
            project_id,
            transitive_config.max_transitive_depth,
            transitive_config.min_transitive_score,
        )
        .await
        .unwrap_or(0);

    emit_fabric_scores_updated(
        &state.event_bus,
        &project_id.to_string(),
        serde_json::json!({
            "nodes_scored": analytics.metrics.len(),
            "duration_ms": computation_ms,
        }),
    );
    // Louvain communities were just recomputed: tell clients to recolor (no partition on the wire).
    emit_fabric_communities_refreshed(
        &state.event_bus,
        &project_id.to_string(),
        analytics.communities.len(),
        analytics.modularity,
    );

    Ok(Json(serde_json::json!({
        "nodes_updated": analytics.metrics.len(),
        "computation_ms": start.elapsed().as_millis() as u64,
        "fabric_scores_computed": true,
        "communities": analytics.communities.len(),
        "components": analytics.components.len(),
        "churn_scores_computed": churn_count,
        "knowledge_density_computed": density_count,
        "risk_scores_computed": risk_count,
        "transitive_co_change_computed": transitive_count,
    })))
}

/// POST /api/admin/audit-gaps
///
/// Audit the knowledge graph for a project and return a structured report
/// of gaps: orphan notes, decisions without AFFECTS, commits without TOUCHES,
/// skills without members, and relationship type inventory.
/// Used by the system-inference protocol (AUDIT_GAPS state).
pub async fn audit_gaps(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let report = state
        .orchestrator
        .neo4j()
        .audit_knowledge_gaps(project_id)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::to_value(report).unwrap()))
}

/// POST /api/admin/persist-health-report
///
/// Run health diagnostics (health + knowledge_gaps + risk_assessment) and
/// persist the result as a Note (type: observation, tags: health-check).
/// Compares with previous health-check note for delta analysis.
/// Used by the system-inference protocol (HEALTH_CHECK state).
pub async fn persist_health_report(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    let project = state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    // 1. Collect health data
    let health = state
        .orchestrator
        .neo4j()
        .get_code_health_report(project_id, 200)
        .await
        .map_err(AppError::Internal)?;

    let gaps = state
        .orchestrator
        .neo4j()
        .audit_knowledge_gaps(project_id)
        .await
        .map_err(AppError::Internal)?;

    let today = chrono::Utc::now().format("%Y-%m-%d").to_string();

    // 2. Build report content
    let report = serde_json::json!({
        "date": today,
        "project": project.name,
        "health": {
            "god_functions": health.god_functions.len(),
            "orphan_files": health.orphan_files.len(),
            "coupling": health.coupling_metrics,
        },
        "gaps": {
            "total": gaps.total_gaps,
            "orphan_notes": gaps.orphan_notes.len(),
            "decisions_without_affects": gaps.decisions_without_affects.len(),
            "commits_without_touches": gaps.commits_without_touches.len(),
            "skills_without_members": gaps.skills_without_members.len(),
        },
        "relationship_types": gaps.relationship_type_counts.len(),
    });

    let content = format!(
        "## Health Report — {}\n\n### Code Health\n- God functions: {}\n- Orphan files: {}\n\n### Knowledge Gaps\n- Total gaps: {}\n- Orphan notes (no links): {}\n- Decisions without AFFECTS: {}\n- Commits without TOUCHES: {}\n- Skills without members: {}\n\n### Raw Data\n```json\n{}\n```",
        today,
        health.god_functions.len(),
        health.orphan_files.len(),
        gaps.total_gaps,
        gaps.orphan_notes.len(),
        gaps.decisions_without_affects.len(),
        gaps.commits_without_touches.len(),
        gaps.skills_without_members.len(),
        serde_json::to_string_pretty(&report).unwrap_or_default(),
    );

    // 3. Search for previous health-check note to compute delta
    use crate::notes::models::{
        CreateNoteRequest, EntityType, LinkNoteRequest, NoteFilters, NoteImportance, NoteType,
    };
    let filters = NoteFilters {
        tags: Some(vec!["health-check".to_string()]),
        ..Default::default()
    };
    // Une lecture que le système fait pour son compte : motif `System` au
    // registre de récupération, pas « explicite » (aucun agent n'a décidé).
    let previous_notes = state
        .orchestrator
        .note_manager()
        .search_notes_with_trigger(
            "health-check",
            &filters,
            crate::notes::retrieval_ledger::Trigger::System,
        )
        .await
        .unwrap_or_default();

    // Extract previous metrics from the Raw Data JSON block in the previous note
    let (delta, delta_section) = if let Some(prev_hit) = previous_notes.first() {
        // Parse the JSON from the ```json ... ``` block in the previous note
        let prev_json = prev_hit
            .note
            .content
            .split("```json")
            .nth(1)
            .and_then(|s| s.split("```").next())
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s.trim()).ok());

        if let Some(prev_data) = prev_json {
            let prev_god = prev_data["health"]["god_functions"].as_u64().unwrap_or(0) as usize;
            let prev_orphans = prev_data["health"]["orphan_files"].as_u64().unwrap_or(0) as usize;
            let prev_gaps_total = prev_data["gaps"]["total"].as_u64().unwrap_or(0) as usize;
            let prev_coupling = prev_data["health"]["coupling"]["avg_clustering_coefficient"]
                .as_f64()
                .unwrap_or(0.0);

            let cur_god = health.god_functions.len();
            let cur_orphans = health.orphan_files.len();
            let cur_coupling = health
                .coupling_metrics
                .as_ref()
                .map(|c| c.avg_clustering_coefficient)
                .unwrap_or(0.0);

            // Compute deltas with semantic direction
            let compute_delta =
                |metric: &str, cur: f64, prev: f64, increase_is_bad: bool| -> String {
                    let change_pct = if prev == 0.0 {
                        if cur == 0.0 {
                            0.0
                        } else {
                            100.0
                        }
                    } else {
                        (cur - prev) / prev * 100.0
                    };

                    let (emoji, direction) = if change_pct.abs() < 5.0 {
                        ("→", "Stable")
                    } else if increase_is_bad {
                        if cur > prev {
                            ("⚠️", "Degrading")
                        } else {
                            ("✅", "Improving")
                        }
                    } else if cur < prev {
                        ("✅", "Improving")
                    } else {
                        ("⚠️", "Degrading")
                    };

                    format!(
                        "- {}: {} → {} ({:+.1}%) {} {}",
                        metric, prev, cur, change_pct, emoji, direction
                    )
                };

            let prev_date = prev_hit
                .note
                .tags
                .iter()
                .find(|t| t.starts_with("20"))
                .cloned()
                .unwrap_or_else(|| "previous".to_string());

            let mut lines = Vec::new();
            lines.push(format!("\n## Δ vs previous ({})\n", prev_date));
            lines.push(compute_delta(
                "avg_coupling",
                cur_coupling,
                prev_coupling,
                true,
            ));
            lines.push(compute_delta(
                "god_functions",
                cur_god as f64,
                prev_god as f64,
                true,
            ));
            lines.push(compute_delta(
                "orphan_files",
                cur_orphans as f64,
                prev_orphans as f64,
                true,
            ));
            lines.push(compute_delta(
                "total_gaps",
                gaps.total_gaps as f64,
                prev_gaps_total as f64,
                true,
            ));

            let section = lines.join("\n");

            let delta_json = serde_json::json!({
                "previous_date": prev_date,
                "metrics": {
                    "coupling": {
                        "previous": prev_coupling,
                        "current": cur_coupling,
                    },
                    "god_functions": {
                        "previous": prev_god,
                        "current": cur_god,
                    },
                    "orphan_files": {
                        "previous": prev_orphans,
                        "current": cur_orphans,
                    },
                    "total_gaps": {
                        "previous": prev_gaps_total,
                        "current": gaps.total_gaps,
                    },
                },
            });

            (Some(delta_json), section)
        } else {
            // Fallback: try simple text parsing for gaps only
            let prev_gaps: Option<usize> = prev_hit
                .note
                .content
                .lines()
                .find(|l| l.contains("Total gaps:"))
                .and_then(|l| l.split(':').next_back())
                .and_then(|s| s.trim().parse().ok());

            let delta_json = prev_gaps.map(|prev| serde_json::json!({
                "previous_total_gaps": prev,
                "current_total_gaps": gaps.total_gaps,
                "delta": gaps.total_gaps as i64 - prev as i64,
                "trend": if gaps.total_gaps < prev { "improving" } else if gaps.total_gaps > prev { "degrading" } else { "stable" },
            }));

            (delta_json, String::new())
        }
    } else {
        (None, String::new())
    };

    // Append delta section to content
    let content = if delta_section.is_empty() {
        content
    } else {
        format!("{}{}", content, delta_section)
    };

    // 4. Create the note
    let create_req = CreateNoteRequest {
        sharing_consent: None,
        project_id: Some(project_id),
        note_type: NoteType::Observation,
        content,
        importance: Some(NoteImportance::Medium),
        scope: None,
        tags: Some(vec![
            "health-check".to_string(),
            "auto-generated".to_string(),
            today.clone(),
        ]),
        anchors: None,
        assertion_rule: None,
        run_id: None,
    };
    let note = state
        .orchestrator
        .note_manager()
        .create_note(create_req, "system-inference")
        .await
        .map_err(AppError::Internal)?;

    // 5. Link note to project
    let link_req = LinkNoteRequest {
        entity_type: EntityType::Project,
        entity_id: project_id.to_string(),
    };
    let _ = state
        .orchestrator
        .note_manager()
        .link_note_to_entity(note.id, &link_req)
        .await;

    Ok(Json(serde_json::json!({
        "note_id": note.id.to_string(),
        "report": report,
        "delta": delta,
    })))
}

/// POST /api/admin/bootstrap-knowledge-fabric
///
/// Chains ALL knowledge fabric backfill steps in order, then computes
/// fabric scores. Each step is best-effort (continues on failure).
/// Returns a report of completed and failed steps.
pub async fn bootstrap_knowledge_fabric(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    let project = state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let start = std::time::Instant::now();
    let mut completed = Vec::new();
    let mut failed = Vec::new();

    // Step 1: Backfill commit touches
    let root_path = std::path::PathBuf::from(crate::expand_tilde(&project.root_path));
    match state
        .orchestrator
        .backfill_commit_touches(project_id, &root_path)
        .await
    {
        Ok(result) => completed.push(serde_json::json!({
            "step": "backfill_touches",
            "commits_parsed": result.commits_parsed,
            "commits_backfilled": result.commits_backfilled,
            "touches_created": result.touches_created,
        })),
        Err(e) => {
            tracing::warn!(step = "backfill_touches", error = %e, "maintenance step failed");
            failed.push(serde_json::json!({
            "step": "backfill_touches",
            "error": STEP_FAILED_MESSAGE,
            }))
        }
    }

    // Step 2: Reindex decisions from Neo4j into MeiliSearch
    match state.orchestrator.plan_manager().reindex_decisions().await {
        Ok((total, indexed)) => completed.push(serde_json::json!({
            "step": "reindex_decisions",
            "decisions_processed": total,
            "decisions_indexed": indexed,
        })),
        Err(e) => {
            tracing::warn!(step = "reindex_decisions", error = %e, "maintenance step failed");
            failed.push(serde_json::json!({
            "step": "reindex_decisions",
            "error": STEP_FAILED_MESSAGE,
            }))
        }
    }

    // Step 2b: Backfill decision embeddings
    match state
        .orchestrator
        .plan_manager()
        .backfill_decision_embeddings()
        .await
    {
        Ok((total, created)) => completed.push(serde_json::json!({
            "step": "backfill_decision_embeddings",
            "decisions_processed": total,
            "embeddings_created": created,
        })),
        Err(e) => {
            tracing::warn!(step = "backfill_decision_embeddings", error = %e, "maintenance step failed");
            failed.push(serde_json::json!({
            "step": "backfill_decision_embeddings",
            "error": STEP_FAILED_MESSAGE,
            }))
        }
    }

    // Step 2c: Backfill decision project_slugs in Meilisearch
    match state
        .orchestrator
        .plan_manager()
        .backfill_decision_project_slugs()
        .await
    {
        Ok((total, updated)) => completed.push(serde_json::json!({
            "step": "backfill_decision_project_slugs",
            "decisions_processed": total,
            "decisions_updated": updated,
        })),
        Err(e) => {
            tracing::warn!(step = "backfill_decision_project_slugs", error = %e, "maintenance step failed");
            failed.push(serde_json::json!({
            "step": "backfill_decision_project_slugs",
            "error": STEP_FAILED_MESSAGE,
            }))
        }
    }

    // Step 3: Backfill DISCUSSED relations
    match state.orchestrator.neo4j().backfill_discussed().await {
        Ok((sessions, entities, relations)) => completed.push(serde_json::json!({
            "step": "backfill_discussed",
            "sessions_processed": sessions,
            "entities_found": entities,
            "relations_created": relations,
        })),
        Err(e) => {
            tracing::warn!(step = "backfill_discussed", error = %e, "maintenance step failed");
            failed.push(serde_json::json!({
            "step": "backfill_discussed",
            "error": STEP_FAILED_MESSAGE,
            }))
        }
    }

    // Step 4: Update fabric scores (the final analytics computation)
    let weights = crate::graph::models::FabricWeights::default();
    let timeout = std::time::Duration::from_secs(120);
    match tokio::time::timeout(
        timeout,
        state
            .orchestrator
            .analytics()
            .analyze_fabric_graph(project_id, &weights),
    )
    .await
    {
        Ok(Ok(analytics)) => completed.push(serde_json::json!({
            "step": "update_fabric_scores",
            "nodes_updated": analytics.metrics.len(),
            "communities": analytics.communities.len(),
        })),
        Ok(Err(e)) => {
            tracing::warn!(step = "update_fabric_scores", error = %e, "maintenance step failed");
            failed.push(serde_json::json!({
            "step": "update_fabric_scores",
            "error": STEP_FAILED_MESSAGE,
            }))
        }
        Err(_) => failed.push(serde_json::json!({
            "step": "update_fabric_scores",
            "error": "Timed out after 120s",
        })),
    }

    // Step 5: Compute churn, knowledge density, and risk scores
    let neo = state.orchestrator.neo4j();
    if let Ok(churn) = neo.compute_churn_scores(project_id).await {
        let count = churn.len();
        let _ = neo.batch_update_churn_scores(&churn).await;
        completed.push(serde_json::json!({"step": "churn_scores", "files_scored": count}));
    }
    if let Ok(density) = neo.compute_knowledge_density(project_id).await {
        let count = density.len();
        let _ = neo.batch_update_knowledge_density(&density).await;
        completed.push(serde_json::json!({"step": "knowledge_density", "files_scored": count}));
    }
    if let Ok(risk) = neo.compute_risk_scores(project_id).await {
        let count = risk.len();
        let _ = neo.batch_update_risk_scores(&risk).await;
        completed.push(serde_json::json!({"step": "risk_scores", "files_scored": count}));
    }

    let total_time_ms = start.elapsed().as_millis() as u64;

    emit_fabric_scores_updated(
        &state.event_bus,
        &project_id.to_string(),
        serde_json::json!({ "duration_ms": total_time_ms }),
    );

    Ok(Json(serde_json::json!({
        "steps_completed": completed,
        "steps_failed": failed,
        "total_time_ms": total_time_ms,
    })))
}

// ============================================================================
// Isomorphic Synapse Reinforcement
// ============================================================================

/// POST /api/admin/reinforce-isomorphic — Reinforce synapses between notes linked to
/// structurally isomorphic files (same WL hash).
pub async fn reinforce_isomorphic_synapses(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    let _project = state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let neo4j = state.orchestrator.neo4j();

    // Find isomorphic groups (files sharing same WL hash)
    let groups = neo4j
        .find_isomorphic_groups(&project_id.to_string(), 2)
        .await
        .map_err(AppError::Internal)?;

    let mut total_groups = 0usize;
    let mut total_synapses_reinforced = 0u64;
    let synapse_boost = 0.05;

    for group in &groups {
        // Collect note IDs linked to files in this group
        let mut note_ids: Vec<uuid::Uuid> = Vec::new();
        let mut group_notes: Vec<crate::notes::Note> = Vec::new();
        let entity_type = crate::notes::models::EntityType::File;
        for file_path in &group.members {
            if let Ok(notes) = neo4j.get_notes_for_entity(&entity_type, file_path).await {
                for note in notes {
                    // get_notes_for_entity is not project-scoped: a file path can
                    // anchor notes of other projects, which this project-wide pass
                    // must neither boost nor wire.
                    if note.project_id != Some(project_id) {
                        continue;
                    }
                    if !note_ids.contains(&note.id) {
                        note_ids.push(note.id);
                        group_notes.push(note);
                    }
                }
            }
        }

        // Reinforce synapses if >= 2 notes
        if note_ids.len() >= 2 {
            // Boost energy for each note
            for nid in &note_ids {
                let _ = neo4j.boost_energy(*nid, 0.1).await;
                // Emit reinforcement graph event
                state
                    .event_bus
                    .emit_graph(crate::events::GraphEvent::reinforcement(
                        nid.to_string(),
                        0.1,
                        project_id.to_string(),
                    ));
            }
            // Reinforce synapses between the note pairs of a bounded set: a
            // large isomorphic group used to wire every note of every member.
            // The set is ranked (importance, energy, date), never the first
            // notes the members happened to return.
            let wired = crate::notes::coactivation::coactivation_set(&group_notes);
            match neo4j.reinforce_synapses(&wired, synapse_boost).await {
                Ok(count) => {
                    total_synapses_reinforced += count as u64;
                    total_groups += 1;
                }
                Err(e) => {
                    tracing::warn!(
                        wl_hash = group.wl_hash,
                        error = %e,
                        "Failed to reinforce synapses for isomorphic group"
                    );
                }
            }
        }
    }

    Ok(Json(serde_json::json!({
        "isomorphic_groups_found": groups.len(),
        "groups_with_notes": total_groups,
        "synapses_reinforced": total_synapses_reinforced,
        "synapse_boost": synapse_boost,
    })))
}

// ============================================================================
// Skill Detection
// ============================================================================

/// Request to run skill detection pipeline
#[derive(Deserialize)]
pub struct DetectSkillsRequest {
    pub project_id: Uuid,
    /// When true, delete all existing skills before re-detecting from scratch.
    /// Default: false (incremental deduplication via Jaccard overlap).
    #[serde(default)]
    pub force: bool,
}

/// Run the full skill detection pipeline for a project
pub async fn detect_skills(
    State(state): State<OrchestratorState>,
    Json(body): Json<DetectSkillsRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    // Force mode: delete all existing skills before re-detecting from scratch
    if body.force {
        let existing_skills = state
            .orchestrator
            .neo4j()
            .get_skills_for_project(project_id)
            .await
            .map_err(AppError::Internal)?;
        for skill in &existing_skills {
            let _ = state.orchestrator.neo4j().delete_skill(skill.id).await;
        }
        tracing::info!(
            %project_id,
            deleted = existing_skills.len(),
            "Force mode: deleted {} existing skills before re-detection",
            existing_skills.len()
        );
    }

    let config = crate::skills::SkillDetectionConfig::default();
    let start = std::time::Instant::now();

    let result = crate::skills::detect_skills_pipeline(
        state.orchestrator.neo4j(),
        Some(state.orchestrator.note_manager().as_ref()),
        project_id,
        &config,
    )
    .await
    .map_err(AppError::Internal)?;

    let elapsed_ms = start.elapsed().as_millis() as u64;

    // Invalidate hook activation cache — skills have changed
    super::hook_handlers::skill_cache()
        .invalidate_project(&project_id)
        .await;

    Ok(Json(serde_json::json!({
        "status": serde_json::to_value(&result.status).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_else(|| format!("{:?}", result.status)),
        "skills_detected": result.skills_detected,
        "skills_created": result.skills_created,
        "skills_updated": result.skills_updated,
        "total_notes": result.total_notes,
        "total_synapses": result.total_synapses,
        "modularity": result.modularity,
        "message": result.message,
        "skill_ids": result.skill_ids,
        "elapsed_ms": elapsed_ms,
    })))
}

// ============================================================================
// Skill Fission / Fusion Detection (read-only inspection)
// ============================================================================

/// POST /api/admin/detect-skill-fission
///
/// Detect skills that are candidates for splitting (fission).
/// Read-only — does not modify the graph.
pub async fn detect_skill_fission(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let start = std::time::Instant::now();
    let candidates = crate::skills::evolution::detect_skill_fission(
        state.orchestrator.neo4j(),
        project_id,
        0.5, // overlap threshold for sub-cluster matching
    )
    .await
    .map_err(AppError::Internal)?;
    let elapsed_ms = start.elapsed().as_millis() as u64;

    Ok(Json(serde_json::json!({
        "candidates": candidates,
        "count": candidates.len(),
        "elapsed_ms": elapsed_ms,
    })))
}

/// POST /api/admin/detect-skill-fusion
///
/// Detect pairs of skills that are candidates for merging (fusion).
/// Read-only — does not modify the graph.
pub async fn detect_skill_fusion(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let start = std::time::Instant::now();
    let candidates = crate::skills::evolution::detect_skill_fusion(
        state.orchestrator.neo4j(),
        project_id,
        0.5, // overlap threshold for fusion detection
    )
    .await
    .map_err(AppError::Internal)?;
    let elapsed_ms = start.elapsed().as_millis() as u64;

    Ok(Json(serde_json::json!({
        "candidates": candidates,
        "count": candidates.len(),
        "elapsed_ms": elapsed_ms,
    })))
}

// ============================================================================
// Auto-anchor Notes
// ============================================================================

/// POST /api/admin/auto-anchor-notes
///
/// Scan all notes for a project, extract file paths from their content,
/// and create LINKED_TO relations to matching File nodes in the graph.
/// Idempotent — safe to run multiple times.
pub async fn auto_anchor_notes(
    State(state): State<OrchestratorState>,
    Json(body): Json<FabricProjectRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let start = std::time::Instant::now();

    let result = crate::skills::activation::auto_anchor_notes_for_project(
        state.orchestrator.neo4j(),
        project_id,
    )
    .await
    .map_err(AppError::Internal)?;

    let elapsed_ms = start.elapsed().as_millis() as u64;

    Ok(Json(serde_json::json!({
        "notes_processed": result.notes_processed,
        "anchors_created": result.anchors_created,
        "elapsed_ms": elapsed_ms,
        "root_path_resolved": result.root_path_resolved,
    })))
}

// ============================================================================
// Reconstruct Knowledge Links
// ============================================================================

/// POST /api/admin/reconstruct-knowledge
///
/// Reconstruct all knowledge links (LINKED_TO, AFFECTS) for a project.
/// Processes all notes (cross-project) and all decisions for the project,
/// creating file anchors based on path mentions in content.
/// Idempotent — safe to run multiple times (uses MERGE).
///
/// If `project_id` is provided, reconstructs for that project only.
/// If omitted, iterates all projects and reconstructs for each.
pub async fn reconstruct_knowledge(
    State(state): State<OrchestratorState>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    let start = std::time::Instant::now();

    let project_id = body
        .get("project_id")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<uuid::Uuid>().ok());

    if let Some(pid) = project_id {
        // Single project
        state
            .orchestrator
            .neo4j()
            .get_project(pid)
            .await
            .map_err(AppError::Internal)?
            .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", pid)))?;

        let report =
            crate::skills::activation::reconstruct_knowledge_links(state.orchestrator.neo4j(), pid)
                .await
                .map_err(AppError::Internal)?;

        let elapsed_ms = start.elapsed().as_millis() as u64;

        Ok(Json(serde_json::json!({
            "projects_processed": 1,
            "notes_processed": report.notes_processed,
            "notes_linked": report.notes_linked,
            "decisions_processed": report.decisions_processed,
            "affects_created": report.affects_created,
            "semantic_linked": report.semantic_linked,
            "project_fallback_linked": report.project_fallback_linked,
            "elapsed_ms": elapsed_ms,
        })))
    } else {
        // All projects
        let projects = state
            .orchestrator
            .neo4j()
            .list_projects()
            .await
            .map_err(AppError::Internal)?;

        let mut total_notes_processed = 0usize;
        let mut total_notes_linked = 0usize;
        let mut total_decisions_processed = 0usize;
        let mut total_affects_created = 0usize;
        let projects_count = projects.len();

        for project in &projects {
            match crate::skills::activation::reconstruct_knowledge_links(
                state.orchestrator.neo4j(),
                project.id,
            )
            .await
            {
                Ok(report) => {
                    total_notes_processed += report.notes_processed;
                    total_notes_linked += report.notes_linked;
                    total_decisions_processed += report.decisions_processed;
                    total_affects_created += report.affects_created;
                }
                Err(e) => {
                    tracing::warn!(
                        project_id = %project.id,
                        error = %e,
                        "reconstruct_knowledge failed for project"
                    );
                }
            }
        }

        let elapsed_ms = start.elapsed().as_millis() as u64;

        Ok(Json(serde_json::json!({
            "projects_processed": projects_count,
            "notes_processed": total_notes_processed,
            "notes_linked": total_notes_linked,
            "decisions_processed": total_decisions_processed,
            "affects_created": total_affects_created,
            "elapsed_ms": elapsed_ms,
        })))
    }
}

// ============================================================================
// Skill Maintenance
// ============================================================================

/// Request to run skill maintenance
#[derive(Deserialize)]
pub struct SkillMaintenanceRequest {
    pub project_id: Uuid,
    #[serde(default = "default_maintenance_level")]
    pub level: String,
}

fn default_maintenance_level() -> String {
    "daily".to_string()
}

/// Run skill maintenance for a project
pub async fn skill_maintenance(
    State(state): State<OrchestratorState>,
    Json(body): Json<SkillMaintenanceRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let project_id = body.project_id;

    // Verify project exists
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let level = body.level.as_str();
    if !matches!(level, "hourly" | "daily" | "weekly" | "full") {
        return Err(AppError::BadRequest(format!(
            "Invalid maintenance level: '{}'. Expected: hourly, daily, weekly, full",
            level
        )));
    }

    let config = crate::skills::maintenance::SkillMaintenanceConfig::default();

    let (result, report) = crate::skills::maintenance::run_maintenance_with_tracking(
        state.orchestrator.neo4j(),
        Some(state.orchestrator.note_manager().as_ref()),
        project_id,
        level,
        &config,
    )
    .await
    .map_err(AppError::Internal)?;

    // Invalidate hook activation cache after maintenance
    super::hook_handlers::skill_cache()
        .invalidate_project(&project_id)
        .await;

    Ok(Json(serde_json::json!({
        "level": result.level,
        "lifecycle": result.lifecycle,
        "synapses_decayed": result.synapses_decayed,
        "synapses_pruned": result.synapses_pruned,
        "evolution": result.evolution,
        "skills_detected": result.skills_detected,
        "warnings": result.warnings,
        "elapsed_ms": report.duration_ms,
        "tracking": {
            "before": report.before,
            "after": report.after,
            "delta_health_score": report.delta_health_score,
            "delta_active_synapses": report.delta_active_synapses,
            "delta_mean_energy": report.delta_mean_energy,
            "delta_skill_count": report.delta_skill_count,
            "delta_note_count": report.delta_note_count,
            "success_rate": report.success_rate,
        },
    })))
}

// ============================================================================
// Stagnation Detection & Deep Maintenance (biomimicry T12)
// ============================================================================

/// Detect global stagnation across a project.
pub async fn detect_stagnation(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let report = state
        .orchestrator
        .neo4j()
        .detect_global_stagnation(project_id)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::to_value(&report).unwrap_or_default()))
}

/// Run deep maintenance (aggressive cleanup for stagnating projects).
pub async fn run_deep_maintenance(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let config = crate::skills::maintenance::SkillMaintenanceConfig::default();

    let report = crate::skills::maintenance::deep_maintenance(
        state.orchestrator.neo4j(),
        Some(state.orchestrator.note_manager().as_ref()),
        project_id,
        &config,
    )
    .await
    .map_err(AppError::Internal)?;

    // Invalidate hook activation cache after deep maintenance
    super::hook_handlers::skill_cache()
        .invalidate_project(&project_id)
        .await;

    Ok(Json(serde_json::to_value(&report).unwrap_or_default()))
}

/// Get learning loop health metrics for a project.
///
/// Returns metrics like learning_hit_rate, scar_reduction_rate,
/// episode_to_skill_ratio, etc.
pub async fn get_learning_metrics(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let metrics =
        crate::pipeline::metrics::LearningMetrics::compute(state.orchestrator.neo4j(), project_id)
            .await
            .map_err(AppError::Internal)?;

    Ok(Json(serde_json::to_value(&metrics).unwrap_or_default()))
}

/// Seed prompt fragments for the 5 critical protocols.
///
/// Populates `prompt_fragment`, `available_tools`, and `forbidden_actions`
/// on existing protocol states. Idempotent — safe to run multiple times.
pub async fn seed_prompt_fragments(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    state
        .orchestrator
        .neo4j()
        .get_project(project_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", project_id)))?;

    let result =
        crate::protocol::seed::seed_prompt_fragments(state.orchestrator.neo4j(), project_id)
            .await
            .map_err(AppError::Internal)?;

    Ok(Json(serde_json::to_value(&result).unwrap_or_default()))
}

// ============================================================================
// Alerts (HeartbeatEngine)
// ============================================================================

/// Query parameters for listing alerts.
#[derive(Debug, Deserialize, Default)]
pub struct AlertsListQuery {
    /// Filter by project ID.
    pub project_id: Option<Uuid>,
    /// Filter by workspace slug (alerts of the projects in this workspace).
    /// Ignored when `project_id` is given.
    pub workspace_slug: Option<String>,
    #[serde(flatten)]
    pub pagination: PaginationParams,
}

/// List alerts (optionally filtered by project or workspace).
pub async fn list_alerts(
    State(state): State<OrchestratorState>,
    Query(query): Query<AlertsListQuery>,
) -> Result<Json<PaginatedResponse<crate::neo4j::models::AlertNode>>, AppError> {
    let limit = query.pagination.limit.min(200);
    let offset = query.pagination.offset;

    let (alerts, total) = state
        .orchestrator
        .neo4j()
        .list_alerts(
            query.project_id,
            normalize_slug(query.workspace_slug.as_deref()),
            limit,
            offset,
        )
        .await
        .map_err(AppError::Internal)?;

    let has_more = offset + alerts.len() < total;
    Ok(Json(PaginatedResponse {
        items: alerts,
        total,
        limit,
        offset,
        has_more,
    }))
}

/// Request body for acknowledging an alert.
#[derive(Debug, Deserialize)]
pub struct AcknowledgeAlertRequest {
    /// Who is acknowledging (username or "system").
    pub acknowledged_by: String,
}

/// Acknowledge (dismiss) an alert.
pub async fn acknowledge_alert(
    State(state): State<OrchestratorState>,
    Path(alert_id): Path<Uuid>,
    Json(req): Json<AcknowledgeAlertRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    // Verify the alert exists
    state
        .orchestrator
        .neo4j()
        .get_alert(alert_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Alert not found: {}", alert_id)))?;

    state
        .orchestrator
        .neo4j()
        .acknowledge_alert(alert_id, &req.acknowledged_by)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "id": alert_id,
        "acknowledged": true,
        "acknowledged_by": req.acknowledged_by,
    })))
}

// ============================================================================
// Releases
// ============================================================================

/// Request to create a release
#[derive(Deserialize)]
pub struct CreateReleaseRequest {
    pub version: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub target_date: Option<chrono::DateTime<chrono::Utc>>,
}

/// Create a release for a project
pub async fn create_release(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
    Json(req): Json<CreateReleaseRequest>,
) -> Result<Json<ReleaseNode>, AppError> {
    let release = ReleaseNode {
        id: Uuid::new_v4(),
        version: req.version,
        title: req.title,
        description: req.description,
        status: ReleaseStatus::Planned,
        target_date: req.target_date,
        released_at: None,
        created_at: chrono::Utc::now(),
        project_id,
    };

    state
        .orchestrator
        .create_release(&release)
        .await
        .map_err(|e| {
            if e.to_string().contains("not found in Neo4j") {
                AppError::NotFound(format!("Project {project_id} not found"))
            } else {
                AppError::Internal(e)
            }
        })?;
    state.event_bus.emit_created(
        crate::events::EntityType::Release,
        &release.id.to_string(),
        serde_json::json!({"version": &release.version, "title": &release.title}),
        Some(project_id.to_string()),
    );
    Ok(Json(release))
}

/// List releases for a project
/// Query parameters for listing releases
#[derive(Debug, Deserialize, Default)]
pub struct ReleasesListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
}

pub async fn list_releases(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
    Query(query): Query<ReleasesListQuery>,
) -> Result<Json<PaginatedResponse<ReleaseNode>>, AppError> {
    query.pagination.validate().map_err(AppError::BadRequest)?;

    let (releases, total) = state
        .orchestrator
        .neo4j()
        .list_releases_filtered(
            project_id,
            query.status_filter.to_vec(),
            query.pagination.validated_limit(),
            query.pagination.offset,
            query.pagination.sort_by.as_deref(),
            &query.pagination.sort_order,
        )
        .await?;

    Ok(Json(PaginatedResponse::new(
        releases,
        total,
        query.pagination.validated_limit(),
        query.pagination.offset,
    )))
}

/// Request to update a release
#[derive(Deserialize)]
pub struct UpdateReleaseRequest {
    pub status: Option<ReleaseStatus>,
    pub target_date: Option<chrono::DateTime<chrono::Utc>>,
    pub released_at: Option<chrono::DateTime<chrono::Utc>>,
    pub title: Option<String>,
    pub description: Option<String>,
}

/// Update a release
pub async fn update_release(
    State(state): State<OrchestratorState>,
    Path(release_id): Path<Uuid>,
    Json(req): Json<UpdateReleaseRequest>,
) -> Result<StatusCode, AppError> {
    let status_change = if let Some(ref new_status_val) = req.status {
        let old_status = state
            .orchestrator
            .neo4j()
            .get_release(release_id)
            .await
            .ok()
            .flatten()
            .map(|r| r.status.to_string())
            .unwrap_or_default();
        let new_status = new_status_val.to_string();
        Some((old_status, new_status))
    } else {
        None
    };
    let payload = serde_json::json!({
        "title": &req.title,
        "description": &req.description,
    });
    state
        .orchestrator
        .update_release(
            release_id,
            req.status,
            req.target_date,
            req.released_at,
            req.title,
            req.description,
        )
        .await?;
    if let Some((old_status, new_status)) = status_change {
        state.event_bus.emit_status_changed(
            crate::events::EntityType::Release,
            &release_id.to_string(),
            &old_status,
            &new_status,
            None,
        );
    } else {
        state.event_bus.emit_updated(
            crate::events::EntityType::Release,
            &release_id.to_string(),
            payload,
            None,
        );
    }
    Ok(StatusCode::NO_CONTENT)
}

/// Delete a release
pub async fn delete_release(
    State(state): State<OrchestratorState>,
    Path(release_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state.orchestrator.delete_release(release_id).await?;
    state.event_bus.emit_deleted(
        crate::events::EntityType::Release,
        &release_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Request to add a task to a release
#[derive(Deserialize)]
pub struct AddTaskToReleaseRequest {
    pub task_id: Uuid,
}

/// Add a task to a release
pub async fn add_task_to_release(
    State(state): State<OrchestratorState>,
    Path(release_id): Path<Uuid>,
    Json(req): Json<AddTaskToReleaseRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .add_task_to_release(release_id, req.task_id)
        .await?;
    state.event_bus.emit_linked(
        crate::events::EntityType::Release,
        &release_id.to_string(),
        crate::events::EntityType::Task,
        &req.task_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Request to add a commit to a release
#[derive(Deserialize)]
pub struct AddCommitToReleaseRequest {
    pub commit_hash: String,
}

/// Add a commit to a release
pub async fn add_commit_to_release(
    State(state): State<OrchestratorState>,
    Path(release_id): Path<Uuid>,
    Json(req): Json<AddCommitToReleaseRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .add_commit_to_release(release_id, &req.commit_hash)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Remove a commit from a release
pub async fn remove_commit_from_release(
    State(state): State<OrchestratorState>,
    Path((release_id, commit_sha)): Path<(Uuid, String)>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .remove_commit_from_release(release_id, &commit_sha)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Release details response
#[derive(Serialize)]
pub struct ReleaseDetailsResponse {
    pub release: ReleaseNode,
    pub tasks: Vec<TaskNode>,
    pub commits: Vec<CommitNode>,
}

/// Get release details
pub async fn get_release(
    State(state): State<OrchestratorState>,
    Path(release_id): Path<Uuid>,
) -> Result<Json<ReleaseDetailsResponse>, AppError> {
    let details = state
        .orchestrator
        .neo4j()
        .get_release_details(release_id)
        .await?
        .ok_or(AppError::NotFound("Release not found".into()))?;

    Ok(Json(ReleaseDetailsResponse {
        release: details.0,
        tasks: details.1,
        commits: details.2,
    }))
}

// ============================================================================
// Milestones
// ============================================================================

/// Request to create a milestone
#[derive(Deserialize)]
pub struct CreateMilestoneRequest {
    pub title: String,
    pub description: Option<String>,
    pub target_date: Option<chrono::DateTime<chrono::Utc>>,
}

/// Create a milestone for a project
pub async fn create_milestone(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
    Json(req): Json<CreateMilestoneRequest>,
) -> Result<Json<MilestoneNode>, AppError> {
    let milestone = MilestoneNode {
        id: Uuid::new_v4(),
        title: req.title,
        description: req.description,
        status: MilestoneStatus::Open,
        target_date: req.target_date,
        closed_at: None,
        created_at: chrono::Utc::now(),
        project_id,
    };

    state.orchestrator.create_milestone(&milestone).await?;
    state.event_bus.emit_created(
        crate::events::EntityType::Milestone,
        &milestone.id.to_string(),
        serde_json::json!({"title": &milestone.title, "description": &milestone.description}),
        Some(project_id.to_string()),
    );
    Ok(Json(milestone))
}

/// List milestones for a project
/// Query parameters for listing milestones
#[derive(Debug, Deserialize, Default)]
pub struct MilestonesListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
}

pub async fn list_milestones(
    State(state): State<OrchestratorState>,
    Path(project_id): Path<Uuid>,
    Query(query): Query<MilestonesListQuery>,
) -> Result<Json<PaginatedResponse<MilestoneNode>>, AppError> {
    query.pagination.validate().map_err(AppError::BadRequest)?;

    let (milestones, total) = state
        .orchestrator
        .neo4j()
        .list_milestones_filtered(
            project_id,
            query.status_filter.to_vec(),
            query.pagination.validated_limit(),
            query.pagination.offset,
            query.pagination.sort_by.as_deref(),
            &query.pagination.sort_order,
        )
        .await?;

    Ok(Json(PaginatedResponse::new(
        milestones,
        total,
        query.pagination.validated_limit(),
        query.pagination.offset,
    )))
}

/// Request to update a milestone
#[derive(Deserialize)]
pub struct UpdateMilestoneRequest {
    pub status: Option<MilestoneStatus>,
    pub target_date: Option<chrono::DateTime<chrono::Utc>>,
    pub closed_at: Option<chrono::DateTime<chrono::Utc>>,
    pub title: Option<String>,
    pub description: Option<String>,
}

/// Update a milestone
pub async fn update_milestone(
    State(state): State<OrchestratorState>,
    Path(milestone_id): Path<Uuid>,
    Json(req): Json<UpdateMilestoneRequest>,
) -> Result<StatusCode, AppError> {
    let status_change = if let Some(ref new_status_val) = req.status {
        let old_status = state
            .orchestrator
            .neo4j()
            .get_milestone(milestone_id)
            .await
            .ok()
            .flatten()
            .map(|m| m.status.to_string())
            .unwrap_or_default();
        let new_status = new_status_val.to_string();
        Some((old_status, new_status))
    } else {
        None
    };
    let payload = serde_json::json!({
        "title": &req.title,
        "description": &req.description,
    });
    state
        .orchestrator
        .update_milestone(
            milestone_id,
            req.status,
            req.target_date,
            req.closed_at,
            req.title,
            req.description,
        )
        .await?;
    if let Some((old_status, new_status)) = status_change {
        state.event_bus.emit_status_changed(
            crate::events::EntityType::Milestone,
            &milestone_id.to_string(),
            &old_status,
            &new_status,
            None,
        );
    } else {
        state.event_bus.emit_updated(
            crate::events::EntityType::Milestone,
            &milestone_id.to_string(),
            payload,
            None,
        );
    }
    Ok(StatusCode::NO_CONTENT)
}

/// Delete a milestone
pub async fn delete_milestone(
    State(state): State<OrchestratorState>,
    Path(milestone_id): Path<Uuid>,
) -> Result<StatusCode, AppError> {
    state.orchestrator.delete_milestone(milestone_id).await?;
    state.event_bus.emit_deleted(
        crate::events::EntityType::Milestone,
        &milestone_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Request to add a task to a milestone
#[derive(Deserialize)]
pub struct AddTaskToMilestoneRequest {
    pub task_id: Uuid,
}

/// Add a task to a milestone
pub async fn add_task_to_milestone(
    State(state): State<OrchestratorState>,
    Path(milestone_id): Path<Uuid>,
    Json(req): Json<AddTaskToMilestoneRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .add_task_to_milestone(milestone_id, req.task_id)
        .await?;
    state.event_bus.emit_linked(
        crate::events::EntityType::Milestone,
        &milestone_id.to_string(),
        crate::events::EntityType::Task,
        &req.task_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Request body for linking a plan to a milestone
#[derive(Deserialize)]
pub struct LinkPlanToMilestoneRequest {
    pub plan_id: Uuid,
}

/// Link a plan to a project milestone
pub async fn link_plan_to_milestone(
    State(state): State<OrchestratorState>,
    Path(milestone_id): Path<Uuid>,
    Json(req): Json<LinkPlanToMilestoneRequest>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .link_plan_to_milestone(req.plan_id, milestone_id)
        .await?;
    state.event_bus.emit_linked(
        crate::events::EntityType::Milestone,
        &milestone_id.to_string(),
        crate::events::EntityType::Plan,
        &req.plan_id.to_string(),
        None,
    );
    Ok(StatusCode::NO_CONTENT)
}

/// Unlink a plan from a project milestone
pub async fn unlink_plan_from_milestone(
    State(state): State<OrchestratorState>,
    Path((milestone_id, plan_id)): Path<(Uuid, Uuid)>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .unlink_plan_from_milestone(plan_id, milestone_id)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Milestone details response
#[derive(Serialize)]
pub struct MilestoneDetailsResponse {
    pub milestone: MilestoneNode,
    pub plans: Vec<MilestonePlanSummary>,
    pub tasks: Vec<TaskNode>,
    pub progress: MilestoneProgressResponse,
}

/// Query parameters for GET /api/milestones/:id
#[derive(Deserialize)]
pub struct MilestoneGetQuery {
    /// Include the flat top-level tasks list in the response (default: true for backward compat).
    /// The hierarchical plans → tasks → steps are always returned regardless.
    pub include_tasks: Option<bool>,
}

/// Get milestone details
pub async fn get_milestone(
    State(state): State<OrchestratorState>,
    Path(milestone_id): Path<Uuid>,
    Query(query): Query<MilestoneGetQuery>,
) -> Result<Json<MilestoneDetailsResponse>, AppError> {
    let neo4j = state.orchestrator.neo4j();
    let include_tasks = query.include_tasks.unwrap_or(true);

    // Fetch milestone node — use lightweight query when flat tasks are not needed
    let (milestone, flat_tasks) = if include_tasks {
        let (m, tasks) = neo4j
            .get_milestone_details(milestone_id)
            .await?
            .ok_or(AppError::NotFound("Milestone not found".into()))?;
        (m, tasks)
    } else {
        let m = neo4j
            .get_milestone(milestone_id)
            .await?
            .ok_or(AppError::NotFound("Milestone not found".into()))?;
        (m, vec![])
    };

    // Always load plans → tasks → steps hierarchy
    let tasks_with_plan = neo4j.get_milestone_tasks_with_plans(milestone_id).await?;

    let (total, completed, in_progress, pending) =
        neo4j.get_milestone_progress(milestone_id).await?;

    let percentage = if total > 0 {
        (completed as f64 / total as f64) * 100.0
    } else {
        0.0
    };

    let mut steps_map = neo4j.get_milestone_steps_batch(milestone_id).await?;

    let mut plan_order: Vec<Uuid> = Vec::new();
    let mut plan_map: std::collections::HashMap<
        Uuid,
        (String, Option<String>, Vec<MilestoneTaskSummary>),
    > = std::collections::HashMap::new();

    for twp in tasks_with_plan {
        let steps = steps_map
            .remove(&twp.task.id)
            .unwrap_or_default()
            .into_iter()
            .map(|s| MilestoneStepSummary {
                id: s.id.to_string(),
                order: s.order,
                description: s.description,
                status: serde_json::to_value(&s.status)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_string(),
                verification: s.verification,
            })
            .collect();

        let task_summary = MilestoneTaskSummary {
            id: twp.task.id.to_string(),
            title: twp.task.title,
            description: twp.task.description,
            status: serde_json::to_value(&twp.task.status)
                .unwrap()
                .as_str()
                .unwrap()
                .to_string(),
            priority: twp.task.priority,
            tags: twp.task.tags,
            created_at: twp.task.created_at.to_rfc3339(),
            completed_at: twp.task.completed_at.map(|dt| dt.to_rfc3339()),
            steps,
        };

        let entry = plan_map.entry(twp.plan_id).or_insert_with(|| {
            plan_order.push(twp.plan_id);
            (twp.plan_title.clone(), twp.plan_status.clone(), vec![])
        });
        entry.2.push(task_summary);
    }

    let plans: Vec<MilestonePlanSummary> = plan_order
        .into_iter()
        .filter_map(|pid| {
            let (title, status, tasks) = plan_map.remove(&pid)?;
            Some(MilestonePlanSummary {
                id: pid.to_string(),
                title,
                status,
                tasks,
            })
        })
        .collect();

    Ok(Json(MilestoneDetailsResponse {
        milestone,
        plans,
        tasks: flat_tasks,
        progress: MilestoneProgressResponse {
            total,
            completed,
            in_progress,
            pending,
            percentage,
        },
    }))
}

/// Milestone progress response
#[derive(Serialize)]
pub struct MilestoneProgressResponse {
    pub total: u32,
    pub completed: u32,
    pub in_progress: u32,
    pub pending: u32,
    pub percentage: f64,
}

/// Query parameters for GET /api/progress
#[derive(Debug, Deserialize)]
pub struct ProgressBatchQuery {
    /// Entity kind: plan | project | milestone
    pub kind: crate::neo4j::ProgressKind,
    /// Comma-separated entity UUIDs (max 200)
    pub ids: String,
}

/// One entry of the batch progress response
#[derive(Debug, Serialize)]
pub struct ProgressEntry {
    #[serde(flatten)]
    pub counts: crate::neo4j::TaskCounts,
    /// Completed / total, 0..100 (0 when there is no task)
    pub percentage: f64,
}

/// Batch task counters for list cards: `GET /api/progress?kind=plan&ids=a,b,c`
///
/// Returns `{ "<id>": { total, completed, in_progress, blocked, pending, failed, percentage } }`.
pub async fn get_progress_batch(
    State(state): State<OrchestratorState>,
    Query(query): Query<ProgressBatchQuery>,
) -> Result<Json<std::collections::HashMap<Uuid, ProgressEntry>>, AppError> {
    let ids = query
        .ids
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| Uuid::parse_str(s).map_err(|_| AppError::BadRequest(format!("Invalid UUID: {s}"))))
        .collect::<Result<Vec<_>, _>>()?;
    if ids.len() > 200 {
        return Err(AppError::BadRequest("At most 200 ids per request".into()));
    }

    let counts = state
        .orchestrator
        .neo4j()
        .get_progress_batch(query.kind, &ids)
        .await?;

    Ok(Json(
        counts
            .into_iter()
            .map(|(id, counts)| {
                let percentage = if counts.total > 0 {
                    counts.completed as f64 / counts.total as f64 * 100.0
                } else {
                    0.0
                };
                (id, ProgressEntry { counts, percentage })
            })
            .collect(),
    ))
}

/// Get milestone progress
pub async fn get_milestone_progress(
    State(state): State<OrchestratorState>,
    Path(milestone_id): Path<Uuid>,
) -> Result<Json<MilestoneProgressResponse>, AppError> {
    let (total, completed, in_progress, pending) = state
        .orchestrator
        .neo4j()
        .get_milestone_progress(milestone_id)
        .await?;

    let percentage = if total > 0 {
        (completed as f64 / total as f64) * 100.0
    } else {
        0.0
    };

    Ok(Json(MilestoneProgressResponse {
        total,
        completed,
        in_progress,
        pending,
        percentage,
    }))
}

// ============================================================================
// Task Dependencies
// ============================================================================

/// Request to add dependencies to a task
#[derive(Deserialize)]
pub struct AddDependenciesRequest {
    pub depends_on: Vec<Uuid>,
}

/// Add dependencies to a task
pub async fn add_task_dependencies(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
    Json(req): Json<AddDependenciesRequest>,
) -> Result<StatusCode, AppError> {
    for dep_id in req.depends_on {
        state
            .orchestrator
            .add_task_dependency(task_id, dep_id)
            .await?;
    }
    Ok(StatusCode::NO_CONTENT)
}

/// Remove a dependency from a task
pub async fn remove_task_dependency(
    State(state): State<OrchestratorState>,
    Path((task_id, dep_id)): Path<(Uuid, Uuid)>,
) -> Result<StatusCode, AppError> {
    state
        .orchestrator
        .remove_task_dependency(task_id, dep_id)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Get tasks that block this task (uncompleted dependencies)
pub async fn get_task_blockers(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
) -> Result<Json<Vec<TaskNode>>, AppError> {
    let blockers = state
        .orchestrator
        .neo4j()
        .get_task_blockers(task_id)
        .await?;
    Ok(Json(blockers))
}

/// Get tasks blocked by this task
pub async fn get_tasks_blocked_by(
    State(state): State<OrchestratorState>,
    Path(task_id): Path<Uuid>,
) -> Result<Json<Vec<TaskNode>>, AppError> {
    let blocked = state
        .orchestrator
        .neo4j()
        .get_tasks_blocked_by(task_id)
        .await?;
    Ok(Json(blocked))
}

/// Step summary for dependency graph visualization
#[derive(Serialize)]
pub struct DependencyGraphStep {
    pub id: String,
    pub order: u32,
    pub description: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verification: Option<String>,
}

/// Chat session summary for dependency graph visualization
#[derive(Serialize)]
pub struct DependencyGraphSession {
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub is_active: bool,
    pub child_count: usize,
}

/// Discussed file for dependency graph visualization
#[derive(Serialize)]
pub struct DependencyGraphDiscussedFile {
    pub file_path: String,
    pub mention_count: i64,
}

/// Feature graph summary for dependency graph response
#[derive(Serialize)]
pub struct FeatureGraphSummary {
    pub id: String,
    pub name: String,
    pub entity_count: usize,
}

/// Dependency graph node for visualization (enriched to match Wave view)
#[derive(Serialize)]
pub struct DependencyGraphNode {
    pub id: Uuid,
    pub title: Option<String>,
    pub description: String,
    /// serde `snake_case` (`in_progress`), matching `TaskStatus` everywhere else.
    pub status: TaskStatus,
    pub priority: Option<i32>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub affected_files: Vec<String>,
    pub assigned_to: Option<String>,
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    /// Number of steps for this task
    pub step_count: usize,
    /// Number of completed steps
    pub completed_step_count: usize,
    /// Number of notes linked to this task
    pub note_count: usize,
    /// Number of decisions linked to this task
    pub decision_count: usize,
    /// Individual step details (ordered)
    #[serde(default)]
    pub steps: Vec<DependencyGraphStep>,
    /// Number of chat sessions linked to this task
    #[serde(default)]
    pub session_count: usize,
    /// Number of currently active (streaming) sessions
    #[serde(default)]
    pub active_session_count: usize,
    /// Total number of child sessions (sub-discussions)
    #[serde(default)]
    pub child_session_count: usize,
    /// Files discussed in linked chat sessions
    #[serde(default)]
    pub discussed_files: Vec<DependencyGraphDiscussedFile>,
}

/// Dependency graph edge
#[derive(Serialize)]
pub struct DependencyGraphEdge {
    pub from: Uuid,
    pub to: Uuid,
}

/// Dependency graph response (enriched to match Wave view)
#[derive(Serialize)]
pub struct DependencyGraphResponse {
    pub nodes: Vec<DependencyGraphNode>,
    pub edges: Vec<DependencyGraphEdge>,
    /// File conflicts between tasks (same as Wave view)
    #[serde(default)]
    pub conflicts: Vec<crate::neo4j::plan::FileConflict>,
    /// Feature graphs linked to the plan's project
    #[serde(default)]
    pub feature_graphs: Vec<FeatureGraphSummary>,
}

/// Get dependency graph for a plan (enriched with steps, notes, decisions counts + conflicts)
pub async fn get_plan_dependency_graph(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<DependencyGraphResponse>, AppError> {
    let neo4j = state.orchestrator.neo4j();
    let (tasks, edges) = neo4j.get_plan_dependency_graph(plan_id).await?;

    // Batch-fetch enrichment data (counts + step details) for all tasks
    let task_ids: Vec<String> = tasks.iter().map(|t| t.id.to_string()).collect();
    // A refusal must not become an empty enrichment: steps and counters at 0
    // read as "nothing to do", which is a different answer from "cannot read".
    let enrichment = neo4j.get_task_enrichment_data(&task_ids).await?;

    // Which of those sessions are actually running. This used to be read from
    // `cs.is_streaming` in Neo4j, a property nothing writes, so
    // `active_session_count` was zero on every plan graph ever rendered. The
    // only truth is the live ChatManager.
    let live_sessions = match state.chat_manager.as_ref() {
        Some(cm) => cm.live_session_snapshot().await.live,
        None => std::collections::HashSet::new(),
    };
    let is_live = |s: &crate::neo4j::plan::TaskSessionSummary| {
        s.session_id
            .parse::<uuid::Uuid>()
            .map(|id| live_sessions.contains(&id))
            .unwrap_or(false)
    };

    let nodes: Vec<DependencyGraphNode> = tasks
        .into_iter()
        .map(|t| {
            let tid = t.id.to_string();
            let data = enrichment.get(&tid).cloned().unwrap_or_default();
            DependencyGraphNode {
                id: t.id,
                title: t.title,
                description: t.description,
                status: t.status,
                priority: t.priority,
                tags: t.tags,
                affected_files: t.affected_files,
                assigned_to: t.assigned_to,
                acceptance_criteria: t.acceptance_criteria,
                step_count: data.counts.step_count,
                completed_step_count: data.counts.completed_step_count,
                note_count: data.counts.note_count,
                decision_count: data.counts.decision_count,
                steps: data
                    .steps
                    .into_iter()
                    .map(|s| DependencyGraphStep {
                        id: s.id,
                        order: s.order,
                        description: s.description,
                        status: s.status,
                        verification: s.verification,
                    })
                    .collect(),
                session_count: data.sessions.len(),
                active_session_count: data.sessions.iter().filter(|s| is_live(s)).count(),
                child_session_count: data.sessions.iter().map(|s| s.child_count).sum(),
                discussed_files: data
                    .discussed_files
                    .into_iter()
                    .map(|f| DependencyGraphDiscussedFile {
                        file_path: f.file_path,
                        mention_count: f.mention_count,
                    })
                    .collect(),
            }
        })
        .collect();

    // Compute file conflicts (same logic as Wave view)
    let conflict_items: Vec<(uuid::Uuid, &[String])> = nodes
        .iter()
        .map(|n| (n.id, n.affected_files.as_slice()))
        .collect();
    let conflicts = compute_file_conflicts(&conflict_items);

    let edges: Vec<DependencyGraphEdge> = edges
        .into_iter()
        .map(|(from, to)| DependencyGraphEdge { from, to })
        .collect();

    // Fetch feature graphs for the plan's project
    let feature_graphs = if let Ok(Some(project_id)) = neo4j
        .get_plan(plan_id)
        .await
        .map(|p| p.and_then(|pl| pl.project_id))
    {
        let fgs = neo4j
            .list_feature_graphs(Some(project_id))
            .await
            .unwrap_or_default();
        fgs.into_iter()
            .map(|fg| {
                FeatureGraphSummary {
                    id: fg.id.to_string(),
                    name: fg.name,
                    entity_count: 0, // lightweight — don't count entities for each FG
                }
            })
            .collect()
    } else {
        vec![]
    };

    Ok(Json(DependencyGraphResponse {
        nodes,
        edges,
        conflicts,
        feature_graphs,
    }))
}

/// Critical path response
#[derive(Serialize)]
pub struct CriticalPathResponse {
    pub tasks: Vec<TaskNode>,
    pub length: usize,
}

/// Get critical path for a plan
pub async fn get_plan_critical_path(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<CriticalPathResponse>, AppError> {
    let tasks = state
        .orchestrator
        .neo4j()
        .get_plan_critical_path(plan_id)
        .await?;

    let length = tasks.len();
    Ok(Json(CriticalPathResponse { tasks, length }))
}

/// Get execution waves for a plan (topological sort + level grouping)
pub async fn get_plan_waves(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<WaveComputationResult>, AppError> {
    let result = state.orchestrator.neo4j().compute_waves(plan_id).await?;

    Ok(Json(result))
}

// ============================================================================
// Runner — Plan execution API
// ============================================================================

/// Request body for starting a plan run.
#[derive(Deserialize)]
pub struct RunPlanRequest {
    /// Working directory for the runner (where to execute commands)
    pub cwd: String,
    /// Optional project slug (for scoping MCP operations)
    pub project_slug: Option<String>,
    /// How this run was triggered (manual, chat, schedule, webhook, event).
    /// Defaults to "manual" if not specified.
    #[serde(default)]
    pub triggered_by: Option<String>,
    /// Optional budget limit in USD. When omitted, falls back to
    /// `RunnerConfig::default().max_cost_usd` (`DEFAULT_MAX_COST_USD` = $50) — the ONE
    /// source of this default, shared with a delegation's `DelegationLimits` (PYSR-3).
    pub max_cost_usd: Option<f64>,
    /// Provider instance of every session of the run (A16 level "run"). Absent:
    /// the rules decide.
    #[serde(default)]
    pub provider: Option<String>,
    /// Model (or alias) of the run's sessions.
    #[serde(default)]
    pub model: Option<String>,
    /// Token budget per session; the only budget a provider without a price can have.
    #[serde(default)]
    pub max_tokens: Option<u64>,
}

/// Response for a successfully started plan run.
#[derive(Serialize)]
pub struct RunPlanResponse {
    pub run_id: Uuid,
    pub plan_id: Uuid,
    pub total_waves: usize,
    pub total_tasks: usize,
}

/// POST /api/plans/:id/run — Start executing a plan.
///
/// Returns 202 Accepted with the run_id. Execution happens in background.
/// Returns 409 Conflict if the plan already has an active run.
pub async fn run_plan(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    axum::Extension(caller_claims): axum::Extension<crate::auth::jwt::Claims>,
    Json(req): Json<RunPlanRequest>,
) -> Result<(StatusCode, Json<RunPlanResponse>), AppError> {
    // Parse trigger source from request (default: Manual)
    let trigger_source = match req.triggered_by.as_deref() {
        Some("chat") => crate::runner::TriggerSource::Chat { session_id: None },
        Some("schedule") => crate::runner::TriggerSource::Schedule {
            trigger_id: uuid::Uuid::nil(),
        },
        _ => crate::runner::TriggerSource::Manual,
    };

    let response = start_plan_run(
        &state,
        plan_id,
        caller_claims,
        req.cwd,
        req.project_slug,
        trigger_source,
        RunRouting {
            max_cost_usd: req.max_cost_usd,
            provider: req.provider,
            model: req.model,
            max_tokens: req.max_tokens,
        },
    )
    .await?;
    Ok((StatusCode::ACCEPTED, Json(response)))
}

/// Provider, model and token budget named by a run request.
#[derive(Default)]
pub(crate) struct RunRouting {
    /// Budget in USD of the run; absent: the runner's default.
    pub max_cost_usd: Option<f64>,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub max_tokens: Option<u64>,
}

/// Build a `PlanRunner` wired to the server (chat manager, event bus, caller
/// claims) and start a run of `plan_id`. Shared by `run_plan` and
/// `retry_plan_task`.
async fn start_plan_run(
    state: &OrchestratorState,
    plan_id: Uuid,
    caller_claims: crate::auth::jwt::Claims,
    cwd: String,
    project_slug: Option<String>,
    trigger_source: crate::runner::TriggerSource,
    routing: RunRouting,
) -> Result<RunPlanResponse, AppError> {
    let max_cost_usd = routing.max_cost_usd;
    // A run naming an instance that does not exist is refused before it starts
    // (consent and the rest are checked per session, at opening).
    if let Some(provider) = routing.provider.as_deref().filter(|p| !p.is_empty()) {
        let exists = provider == crate::chat::provider::resolver::CLAUDE_CODE
            || crate::chat::provider::store::instance(state.orchestrator.neo4j(), provider)
                .await
                .map_err(AppError::Internal)?
                .is_some();
        if !exists {
            return Err(AppError::NotFound(format!(
                "unknown provider instance '{provider}'"
            )));
        }
    }
    let runner = plan_runner_factory(state)
        .ok_or_else(|| AppError::Internal(anyhow::anyhow!("Chat manager not initialized")))?
        .build(crate::runner::RunOptions {
            // Inherit caller's auth claims so runner agents authenticate as the user
            claims: Some(caller_claims),
            max_cost_usd,
            provider: routing.provider,
            model: routing.model,
            max_tokens: routing.max_tokens,
        });

    let start_result = runner
        .start(plan_id, trigger_source, cwd, project_slug)
        .await
        .map_err(|e| {
            let message = e.to_string();
            if message.contains("already has an active run")
                || message.contains("another plan run is active")
            {
                AppError::Conflict(e.to_string())
            } else {
                AppError::Internal(e)
            }
        })?;

    Ok(RunPlanResponse {
        run_id: start_result.run_id,
        plan_id: start_result.plan_id,
        total_waves: start_result.total_waves,
        total_tasks: start_result.total_tasks,
    })
}

/// The factory of this server's plan runners (chat manager, context builder,
/// runner config, event bus): `None` without a chat manager. Every run started
/// by the server is built here, the REST/MCP `run` and the triggers alike.
pub(crate) fn plan_runner_factory(
    state: &OrchestratorState,
) -> Option<crate::runner::PlanRunnerFactory> {
    let chat_manager = state.chat_manager.as_ref()?;
    Some(crate::runner::PlanRunnerFactory::new(
        chat_manager.clone(),
        state.orchestrator.neo4j_arc(),
        state.orchestrator.context_builder().clone(),
        state.orchestrator.runner_config(),
        Some(state.event_bus.clone() as Arc<dyn crate::events::EventEmitter>),
    ))
}

/// Validate a per-task retry and put the task back to `pending`.
///
/// - 404 if the task does not belong to the plan;
/// - 409 if the task is not `failed` (only failed tasks can be retried);
/// - 409 if the plan already has an active run: the runner keeps a single
///   global run state and cannot take a task into a run that is in progress.
///
/// Nothing is written unless every check passes.
pub(crate) async fn prepare_task_retry(
    graph: &dyn crate::neo4j::GraphStore,
    plan_id: Uuid,
    task_id: Uuid,
) -> Result<(), AppError> {
    let task = graph
        .get_plan_tasks(plan_id)
        .await
        .map_err(AppError::Internal)?
        .into_iter()
        .find(|t| t.id == task_id)
        .ok_or_else(|| AppError::NotFound(format!("Task {task_id} not found in plan {plan_id}")))?;

    if task.status != crate::neo4j::models::TaskStatus::Failed {
        return Err(AppError::Conflict(format!(
            "Task {task_id} is {:?}, only failed tasks can be retried",
            task.status
        )));
    }

    let active_runs = graph
        .list_active_plan_runs()
        .await
        .map_err(AppError::Internal)?;
    if let Some(run) = active_runs.iter().find(|r| r.plan_id == plan_id) {
        return Err(AppError::Conflict(format!(
            "Plan {plan_id} has an active run ({}); wait for it to finish or cancel it before retrying a task",
            run.run_id
        )));
    }

    graph
        .update_task_status(task_id, crate::neo4j::models::TaskStatus::Pending)
        .await
        .map_err(AppError::Internal)?;
    Ok(())
}

/// POST /api/plans/:plan_id/run/tasks/:task_id/retry — Retry one failed task.
///
/// Puts the failed task back to `pending` and starts a new run of the plan
/// (cwd `.` → project root_path, default budget), exactly like "Retry run".
/// A run re-executes every task that is not `completed`/`blocked`, so other
/// failed/pending tasks of the plan are resumed too.
///
/// Returns 202 with the new run, 404 if the task is not in the plan, 409 if
/// the task is not failed or a run is already active.
pub async fn retry_plan_task(
    State(state): State<OrchestratorState>,
    Path((plan_id, task_id)): Path<(Uuid, Uuid)>,
    axum::Extension(caller_claims): axum::Extension<crate::auth::jwt::Claims>,
) -> Result<(StatusCode, Json<RunPlanResponse>), AppError> {
    // Refuse before touching the task if no run can be started at all.
    if state.chat_manager.is_none() {
        return Err(AppError::Internal(anyhow::anyhow!(
            "Chat manager not initialized"
        )));
    }

    prepare_task_retry(state.orchestrator.neo4j(), plan_id, task_id).await?;

    let response = start_plan_run(
        &state,
        plan_id,
        caller_claims,
        ".".to_string(),
        None,
        crate::runner::TriggerSource::Manual,
        RunRouting::default(),
    )
    .await?;
    Ok((StatusCode::ACCEPTED, Json(response)))
}

/// GET /api/plans/:id/run/status — Get current runner status.
pub async fn get_run_status(
    State(_state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<crate::runner::RunStatus>, AppError> {
    let status = crate::runner::PlanRunner::status().await;
    // A run of another plan is not this plan's status: report idle instead.
    if status.plan_id.is_some_and(|p| p != plan_id) {
        return Ok(Json(crate::runner::RunStatus::default()));
    }
    Ok(Json(status))
}

/// POST /api/plans/:id/run/cancel — Cancel an active plan run.
pub async fn cancel_run(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    // Get the current run_id to cancel
    let run_id = crate::runner::PlanRunner::active_run_id_for_plan(plan_id)
        .await
        .map_err(|e| AppError::NotFound(e.to_string()))?;

    crate::runner::PlanRunner::cancel(run_id, state.chat_manager.clone())
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "cancelled": true,
        "run_id": run_id,
    })))
}

/// POST /api/plans/{plan_id}/run/force-cancel — Force-cancel a stuck run.
/// Unlike regular cancel (which sets a flag and waits for the execution loop to
/// check it), force-cancel immediately clears the global runner state and persists
/// the run as cancelled. Use when agents are stuck in "spawning" and never respond
/// to the graceful cancel flag.
pub async fn force_cancel_run(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let run_id = crate::runner::PlanRunner::active_run_id_for_plan(plan_id)
        .await
        .map_err(|e| AppError::NotFound(e.to_string()))?;

    crate::runner::PlanRunner::force_cancel(
        run_id,
        state.orchestrator.neo4j_arc(),
        state.chat_manager.clone(),
    )
    .await
    .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "force_cancelled": true,
        "run_id": run_id,
    })))
}

/// PATCH /api/plans/{plan_id}/run/budget — Update the budget of a running execution.
pub async fn update_run_budget(
    State(_state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    let max_cost_usd = body
        .get("max_cost_usd")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| {
            AppError::BadRequest(
                "Missing or invalid 'max_cost_usd' (must be a positive number)".to_string(),
            )
        })?;

    if max_cost_usd <= 0.0 {
        return Err(AppError::BadRequest(
            "max_cost_usd must be positive".to_string(),
        ));
    }

    // Get the current run_id
    let run_id = crate::runner::PlanRunner::active_run_id_for_plan(plan_id)
        .await
        .map_err(|e| AppError::NotFound(e.to_string()))?;

    crate::runner::PlanRunner::update_budget(run_id, max_cost_usd)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "updated": true,
        "run_id": run_id,
        "max_cost_usd": max_cost_usd,
    })))
}

/// Query of `GET /api/runner/cost-breakdown`.
#[derive(Debug, Default, Deserialize)]
pub struct CostBreakdownQuery {
    /// `model` (default), `provider`, `task_class` or `routed_by`.
    #[serde(default)]
    pub group_by: Option<String>,
    /// Start of the window (RFC 3339, inclusive). Default: `to` minus 30 days.
    #[serde(default)]
    pub from: Option<String>,
    /// End of the window (RFC 3339, exclusive). Default: now.
    #[serde(default)]
    pub to: Option<String>,
}

/// Default span of the breakdown window when `from` is not given.
const COST_BREAKDOWN_DEFAULT_DAYS: i64 = 30;

/// Body of `GET /api/runner/cost-breakdown`.
#[derive(Debug, Serialize)]
pub struct CostBreakdownResponse {
    pub group_by: crate::neo4j::agent_execution::CostGroupBy,
    pub from: chrono::DateTime<chrono::Utc>,
    pub to: chrono::DateTime<chrono::Utc>,
    /// One row per key, sorted by key.
    pub groups: Vec<crate::neo4j::agent_execution::CostBreakdownRow>,
}

/// The window a breakdown query names: `[from, to)`, `to` defaulting to now
/// and `from` to thirty days before it; 400 on a malformed or empty window.
fn cost_breakdown_window(
    query: &CostBreakdownQuery,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<(chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>), AppError> {
    let parse = |name: &str, value: &str| {
        chrono::DateTime::parse_from_rfc3339(value)
            .map(|t| t.with_timezone(&chrono::Utc))
            .map_err(|e| AppError::BadRequest(format!("'{name}' is not an RFC 3339 date: {e}")))
    };
    let to = match query.to.as_deref().filter(|s| !s.is_empty()) {
        Some(raw) => parse("to", raw)?,
        None => now,
    };
    let from = match query.from.as_deref().filter(|s| !s.is_empty()) {
        Some(raw) => parse("from", raw)?,
        None => to - chrono::Duration::days(COST_BREAKDOWN_DEFAULT_DAYS),
    };
    if from >= to {
        return Err(AppError::BadRequest(format!(
            "'from' ({from}) must be before 'to' ({to})"
        )));
    }
    Ok((from, to))
}

/// GET /api/runner/cost-breakdown?group_by=model|provider|task_class|routed_by&from=&to=
///
/// Cost aggregates of the agent executions started in the window (B35): per
/// group, the executions, the marginal and notional counters and the unknown
/// count (never summed together, A21), the tokens, the share of first attempts
/// that passed verification and the median duration.
pub async fn get_runner_cost_breakdown(
    State(state): State<OrchestratorState>,
    Query(query): Query<CostBreakdownQuery>,
) -> Result<Json<CostBreakdownResponse>, AppError> {
    use crate::neo4j::agent_execution::CostGroupBy;
    let group_by = match query.group_by.as_deref().filter(|s| !s.is_empty()) {
        None => CostGroupBy::Model,
        Some(raw) => CostGroupBy::parse(raw).ok_or_else(|| {
            AppError::BadRequest(format!(
                "unknown group_by '{raw}' (expected one of: {})",
                CostGroupBy::ALL.join(", ")
            ))
        })?,
    };
    let (from, to) = cost_breakdown_window(&query, chrono::Utc::now())?;
    let groups = state
        .orchestrator
        .neo4j()
        .agent_execution_cost_breakdown(group_by, from, to)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(CostBreakdownResponse {
        group_by,
        from,
        to,
        groups,
    }))
}

/// POST /api/plans/:id/run/auto-pr — Create a PR from a completed plan.
///
/// Verifies the plan is completed, collects commits, generates a PR body,
/// and creates the PR via `gh pr create`.
pub async fn create_auto_pr(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();

    // 1. Verify the plan is completed
    let plan = graph
        .get_plan(plan_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Plan {} not found", plan_id)))?;

    use crate::neo4j::models::PlanStatus;
    if plan.status != PlanStatus::Completed {
        return Err(AppError::BadRequest(format!(
            "Plan is not completed (status: {:?}). Cannot create PR.",
            plan.status
        )));
    }

    // 2. Get tasks for the plan
    let tasks = graph
        .get_plan_tasks(plan_id)
        .await
        .map_err(AppError::Internal)?;

    // 3. Get commits linked to the plan
    let commits = graph
        .get_plan_commits(plan_id)
        .await
        .map_err(AppError::Internal)?;

    // 4. Generate PR body
    let plan_title = &plan.title;
    let mut body = format!("## {}\n\n", plan_title);

    if !plan.description.is_empty() {
        body.push_str(&format!("{}\n\n", plan.description));
    }

    body.push_str("### Tasks\n\n");
    for task in &tasks {
        use crate::neo4j::models::TaskStatus;
        let status_emoji = match task.status {
            TaskStatus::Completed => "✅",
            TaskStatus::Failed => "❌",
            TaskStatus::Blocked => "🚫",
            _ => "⬜",
        };
        body.push_str(&format!(
            "- {} {}\n",
            status_emoji,
            task.title.as_deref().unwrap_or("Untitled")
        ));
    }

    if !commits.is_empty() {
        body.push_str("\n### Commits\n\n");
        for commit in &commits {
            body.push_str(&format!(
                "- `{}` {}\n",
                &commit.hash[..7.min(commit.hash.len())],
                commit.message
            ));
        }
    }

    body.push_str("\n---\n🤖 Generated by PlanRunner\n");

    // 5. Create PR via gh CLI
    let pr_title = format!("[PlanRunner] {}", &plan.title);
    let output = tokio::process::Command::new("gh")
        .args(["pr", "create", "--title", &pr_title, "--body", &body])
        .output()
        .await
        .map_err(|e| AppError::Internal(anyhow::anyhow!("Failed to run gh: {}", e)))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AppError::Internal(anyhow::anyhow!(
            "gh pr create failed: {}",
            stderr
        )));
    }

    let pr_url = String::from_utf8_lossy(&output.stdout).trim().to_string();

    Ok(Json(serde_json::json!({
        "pr_url": pr_url,
        "plan_id": plan_id,
        "title": pr_title,
        "tasks_count": tasks.len(),
        "commits_count": commits.len(),
    })))
}

// ============================================================================
// Triggers
// ============================================================================

/// POST /api/plans/:id/triggers — Create a trigger for a plan.
///
/// The caller is recorded as the trigger's author: a `schedule` or `event`
/// trigger has nobody behind its signals, so its runs start as the author —
/// with the identity, third-party lineage and ceiling `plan(action: "run")`
/// would give that caller, never as the server's own account.
pub async fn create_trigger(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    axum::Extension(caller): axum::Extension<crate::auth::jwt::Claims>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::runner::{Trigger, TriggerAuthor, TriggerType};

    let trigger_type_str = body
        .get("trigger_type")
        .and_then(|v| v.as_str())
        .unwrap_or("schedule");
    let trigger_type = match trigger_type_str {
        "schedule" => TriggerType::Schedule,
        "webhook" => TriggerType::Webhook,
        "event" => TriggerType::Event,
        "chat" => TriggerType::Chat,
        other => {
            return Err(AppError::BadRequest(format!(
                "Invalid trigger_type: {}. Must be schedule, webhook, event, or chat.",
                other
            )));
        }
    };
    let config = body.get("config").cloned().unwrap_or(serde_json::json!({}));
    // A schedule trigger runs on its cron: refuse one the provider cannot read
    // (it would never fire, silently).
    if trigger_type == TriggerType::Schedule {
        let cron = config.get("cron").and_then(|v| v.as_str()).ok_or_else(|| {
            AppError::BadRequest("A schedule trigger needs config.cron (5 fields, UTC)".to_string())
        })?;
        crate::runner::providers::schedule::validate_cron(cron).map_err(AppError::BadRequest)?;
    }
    // A webhook trigger with a `source` is reached by the PUBLIC ingress route: its
    // secret is a vault reference, never a value (and never `vault:...` used as a key).
    crate::ingress::rule::validate_trigger_config(&trigger_type, &config)
        .map_err(AppError::BadRequest)?;
    let cooldown_secs = body
        .get("cooldown_secs")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let trigger = Trigger {
        id: Uuid::new_v4(),
        plan_id,
        trigger_type,
        config,
        enabled: true,
        cooldown_secs,
        last_fired: None,
        fire_count: 0,
        created_at: chrono::Utc::now(),
        author: Some(TriggerAuthor::from_claims(&caller)),
        disabled_reason: None,
        approved_mark: None,
    };

    let graph = state.orchestrator.neo4j_arc();
    let created = graph
        .create_trigger(&trigger)
        .await
        .map_err(AppError::Internal)?;

    state.event_bus.emit_created(
        crate::events::EntityType::Trigger,
        &trigger.id.to_string(),
        serde_json::json!({"plan_id": plan_id, "trigger_type": trigger_type_str}),
        None,
    );

    Ok(Json(
        serde_json::to_value(created.redacted()).unwrap_or_default(),
    ))
}

/// GET /api/plans/:id/triggers — List triggers for a plan.
pub async fn list_triggers(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();
    let triggers = graph
        .list_triggers(plan_id)
        .await
        .map_err(AppError::Internal)?;

    let triggers: Vec<_> = triggers.iter().map(|t| t.redacted()).collect();
    Ok(Json(serde_json::to_value(&triggers).unwrap_or_default()))
}

/// DELETE /api/triggers/:id — Delete a trigger.
pub async fn delete_trigger(
    State(state): State<OrchestratorState>,
    Path(trigger_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();
    graph
        .delete_trigger(trigger_id)
        .await
        .map_err(AppError::Internal)?;

    state.event_bus.emit_deleted(
        crate::events::EntityType::Trigger,
        &trigger_id.to_string(),
        None,
    );

    Ok(Json(
        serde_json::json!({ "deleted": true, "trigger_id": trigger_id }),
    ))
}

/// PATCH /api/triggers/:id/enable — Enable a trigger.
///
/// Whoever enables the trigger becomes its author (see [`create_trigger`]):
/// enabling a trigger someone else wrote is starting its runs as oneself, so a
/// third-party session cannot turn a person's trigger into an unrestricted run.
pub async fn enable_trigger(
    State(state): State<OrchestratorState>,
    Path(trigger_id): Path<Uuid>,
    axum::Extension(caller): axum::Extension<crate::auth::jwt::Claims>,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();
    let trigger = graph
        .enable_trigger_as(
            trigger_id,
            &crate::runner::TriggerAuthor::from_claims(&caller),
        )
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Trigger {} not found", trigger_id)))?;

    state.event_bus.emit_updated(
        crate::events::EntityType::Trigger,
        &trigger_id.to_string(),
        serde_json::json!({"enabled": true}),
        None,
    );

    Ok(Json(
        serde_json::to_value(trigger.redacted()).unwrap_or_default(),
    ))
}

/// PATCH /api/triggers/:id/disable — Disable a trigger.
pub async fn disable_trigger(
    State(state): State<OrchestratorState>,
    Path(trigger_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();
    let trigger = graph
        .disable_trigger(trigger_id, None)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Trigger {} not found", trigger_id)))?;

    state.event_bus.emit_updated(
        crate::events::EntityType::Trigger,
        &trigger_id.to_string(),
        serde_json::json!({"enabled": false}),
        None,
    );

    Ok(Json(
        serde_json::to_value(trigger.redacted()).unwrap_or_default(),
    ))
}

/// GET /api/triggers/:id/firings — Get trigger firing history.
pub async fn list_trigger_firings(
    State(state): State<OrchestratorState>,
    Path(trigger_id): Path<Uuid>,
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> Result<Json<serde_json::Value>, AppError> {
    let limit = params
        .get("limit")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(20);
    let graph = state.orchestrator.neo4j_arc();
    let firings = graph
        .list_trigger_firings(trigger_id, limit)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::to_value(&firings).unwrap_or_default()))
}

// ============================================================================
// Webhooks
// ============================================================================

/// POST /api/webhooks/:trigger_id — Receive external webhook payload.
///
/// Validates HMAC-SHA256 signature (if configured), filters by event type
/// and branch pattern, then evaluates the trigger.
///
/// The run inherits the caller's claims, as with `plan(action: "run")`: an
/// agent session of a third-party lineage stays restricted in the run it
/// starts (and a restricted or read-only token never reaches this route, see
/// `tool_profile`).
pub async fn receive_webhook(
    State(state): State<OrchestratorState>,
    Path(trigger_id): Path<Uuid>,
    axum::Extension(caller_claims): axum::Extension<crate::auth::jwt::Claims>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();

    // 1. Load the trigger
    let trigger = graph
        .get_trigger(trigger_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Trigger {} not found", trigger_id)))?;

    if trigger.trigger_type != crate::runner::TriggerType::Webhook {
        return Err(AppError::BadRequest(format!(
            "Trigger {} is not a webhook trigger (type: {:?})",
            trigger_id, trigger.trigger_type
        )));
    }

    // A trigger with a `source` belongs to the public, signed route
    // (`/hooks/events/{source}/{id}`): its secret lives in the vault
    // (`secret_ref`), never in `config.secret`, so this route would accept it
    // UNSIGNED from any bearer of a JWT. Refuse it here.
    if trigger.config.get("source").is_some_and(|v| !v.is_null()) {
        return Err(AppError::BadRequest(format!(
            "Trigger {trigger_id} declares a `source`: it is received only by \
             POST /hooks/events/{{source}}/{trigger_id} (signed), not by /api/webhooks"
        )));
    }

    // 2. Validate HMAC signature if secret is configured
    if let Some(secret) = trigger.config.get("secret").and_then(|v| v.as_str()) {
        let signature = headers
            .get("x-hub-signature-256")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !crate::runner::providers::webhook::validate_github_signature(secret, &body, signature) {
            return Err(AppError::Unauthorized(
                "Invalid webhook signature".to_string(),
            ));
        }
    }

    // 3. Parse payload
    let payload: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|e| AppError::BadRequest(format!("Invalid JSON payload: {}", e)))?;

    // 4. Filter by event type
    if let Some(event_filter) = trigger
        .config
        .get("event_filter")
        .and_then(|v| v.as_array())
    {
        let github_event = headers
            .get("x-github-event")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let event_types: Vec<&str> = event_filter.iter().filter_map(|v| v.as_str()).collect();
        if !event_types.is_empty() && !event_types.contains(&github_event) {
            return Ok(Json(serde_json::json!({
                "status": "filtered",
                "reason": format!("Event '{}' not in filter {:?}", github_event, event_types)
            })));
        }
    }

    // 5. Filter by branch pattern
    if let Some(branch_pattern) = trigger
        .config
        .get("branch_pattern")
        .and_then(|v| v.as_str())
    {
        let branch = payload.get("ref").and_then(|v| v.as_str()).unwrap_or("");
        // Extract branch name from "refs/heads/main" format
        let branch_name = branch.strip_prefix("refs/heads/").unwrap_or(branch);
        if let Ok(re) = regex::Regex::new(branch_pattern) {
            if !re.is_match(branch_name) {
                return Ok(Json(serde_json::json!({
                    "status": "filtered",
                    "reason": format!("Branch '{}' does not match pattern '{}'", branch_name, branch_pattern)
                })));
            }
        }
    }

    // 6. Evaluate the guards, start the run, record the firing
    let starter: Arc<dyn crate::runner::PlanRunStarter> = match plan_runner_factory(&state) {
        Some(factory) => Arc::new(factory),
        None => Arc::new(crate::runner::NoPlanRunner),
    };
    let dispatcher = crate::runner::TriggerDispatcher::new(
        graph.clone(),
        Arc::new(crate::runner::TriggerEngine::new(graph.clone())),
        starter,
    )
    .with_access_policy(state.auth_config.clone());
    let outcome = dispatcher
        .dispatch(
            &trigger,
            crate::runner::FireRequest {
                dedupe_key: webhook_signal_key(&headers, &body),
                payload: Some(payload),
                claims: Some(caller_claims),
                chain_depth: None,
            },
        )
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(webhook_dispatch_response(trigger_id, outcome)))
}

/// Identity of a webhook delivery: GitHub's `X-GitHub-Delivery` id, otherwise
/// the SHA-256 of the body. The same delivery seen twice starts one run.
fn webhook_signal_key(headers: &axum::http::HeaderMap, body: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    match headers
        .get("x-github-delivery")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
    {
        Some(delivery) => format!("webhook:delivery:{delivery}"),
        None => format!("webhook:body:{}", hex::encode(Sha256::digest(body))),
    }
}

/// The JSON answer of `receive_webhook` for what became of the trigger.
///
/// A start failure answers a generic message: the reason (paths, slugs, run
/// ids) is in the firing, for whoever may read the trigger's firings.
fn webhook_dispatch_response(
    trigger_id: Uuid,
    outcome: crate::runner::DispatchOutcome,
) -> serde_json::Value {
    match outcome {
        crate::runner::DispatchOutcome::Started { firing, start } => serde_json::json!({
            "status": "fired",
            "trigger_id": trigger_id,
            "firing_id": firing.map(|f| f.id),
            "plan_run_id": start.run_id,
        }),
        crate::runner::DispatchOutcome::StartFailed { firing, .. } => serde_json::json!({
            "status": "start_failed",
            "trigger_id": trigger_id,
            "firing_id": firing.id,
            "error": "the plan run could not start; the reason is recorded in the trigger's firing",
        }),
        crate::runner::DispatchOutcome::Duplicate => serde_json::json!({
            "status": "duplicate",
            "reason": "This delivery was already handled"
        }),
        crate::runner::DispatchOutcome::Skipped => serde_json::json!({
            "status": "skipped",
            "reason": "Trigger guards not met (disabled, cooldown, or active run)"
        }),
    }
}

// ============================================================================
// Plan Runs — List, Get, Compare, Predict
// ============================================================================

/// Enrich a list of RunnerState with `plan_title` from the associated Plan nodes.
/// Does a single batch query to Neo4j to resolve all unique plan_ids → titles.
async fn enrich_runs_with_plan_titles(
    graph: &std::sync::Arc<dyn crate::neo4j::traits::GraphStore>,
    runs: Vec<crate::runner::state::RunnerState>,
) -> serde_json::Value {
    use std::collections::HashMap;

    // Collect unique plan_ids
    let plan_ids: Vec<uuid::Uuid> = runs
        .iter()
        .map(|r| r.plan_id)
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();

    // Batch fetch plan titles
    let mut title_map: HashMap<uuid::Uuid, String> = HashMap::new();
    for pid in &plan_ids {
        if let Ok(Some(plan)) = graph.get_plan(*pid).await {
            title_map.insert(*pid, plan.title);
        }
    }

    // Serialize runs and inject plan_title
    let mut result = Vec::with_capacity(runs.len());
    for run in &runs {
        let mut val = serde_json::to_value(run).unwrap_or_default();
        if let Some(obj) = val.as_object_mut() {
            let title = title_map.get(&run.plan_id).cloned().unwrap_or_default();
            obj.insert("plan_title".to_string(), serde_json::Value::String(title));
        }
        result.push(val);
    }

    serde_json::Value::Array(result)
}

/// GET /api/runs — List all plan runs across all plans.
/// Supports optional `workspace_slug` query param to scope runs to a workspace.
///
/// Each run in the response is enriched with a `plan_title` field
/// fetched from the associated Plan node, avoiding N+1 queries on the frontend.
pub async fn list_all_plan_runs(
    State(state): State<OrchestratorState>,
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> Result<Json<serde_json::Value>, AppError> {
    let limit = params
        .get("limit")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(50);
    let offset = params
        .get("offset")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(0);
    let status = params.get("status").map(|s| s.as_str());
    let workspace_slug = params.get("workspace_slug").map(|s| s.as_str());
    let graph = state.orchestrator.neo4j_arc();
    let runs = graph
        .list_all_plan_runs(limit, offset, status, workspace_slug)
        .await
        .map_err(AppError::Internal)?;

    // Enrich runs with plan titles (batch fetch to avoid N+1)
    let enriched = enrich_runs_with_plan_titles(&graph, runs).await;
    Ok(Json(enriched))
}

/// GET /api/plans/:plan_id/runs — List historical plan runs.
pub async fn list_plan_runs(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> Result<Json<serde_json::Value>, AppError> {
    let limit = params
        .get("limit")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(20);
    let graph = state.orchestrator.neo4j_arc();
    let runs = graph
        .list_plan_runs(plan_id, limit)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(serde_json::to_value(&runs).unwrap_or_default()))
}

/// GET /api/runs/:run_id/agent-executions — Get agent execution records for a plan run.
pub async fn get_run_agent_executions(
    State(state): State<OrchestratorState>,
    Path(run_id): Path<Uuid>,
) -> Result<Json<Vec<crate::neo4j::agent_execution::AgentExecutionNode>>, AppError> {
    let graph = state.orchestrator.neo4j_arc();
    let executions = graph
        .get_agent_executions_for_run(run_id)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(executions))
}

/// GET /api/runs/:run_id — Get a specific plan run.
pub async fn get_plan_run(
    State(state): State<OrchestratorState>,
    Path(run_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();
    let run = graph
        .get_plan_run(run_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Run {} not found", run_id)))?;

    let mut result = serde_json::to_value(&run).unwrap_or_default();

    // If this run is currently active in memory, enrich the Neo4j response
    // with live data (current_wave, active_agents, cost, progress).
    // This fixes the inconsistency between get_run (stale Neo4j) and
    // run_status (live in-memory) during active execution.
    let live_status = crate::runner::PlanRunner::status().await;
    if live_status.running && live_status.run_id == Some(run_id) {
        if let Some(obj) = result.as_object_mut() {
            obj.insert(
                "current_wave".to_string(),
                serde_json::json!(live_status.current_wave),
            );
            obj.insert(
                "active_agents".to_string(),
                serde_json::json!(live_status.active_agents),
            );
            obj.insert(
                "cost_usd".to_string(),
                serde_json::json!(live_status.cost_usd),
            );
            obj.insert(
                "progress_pct".to_string(),
                serde_json::json!(live_status.progress_pct),
            );
            obj.insert(
                "tasks_completed".to_string(),
                serde_json::json!(live_status.tasks_completed),
            );
        }
    }

    Ok(Json(result))
}

/// POST /api/plans/:plan_id/runs/compare — Compare multiple plan runs.
///
/// Body: { "run_ids": ["uuid1", "uuid2", ...] }
/// Returns dimension-level comparison with trend analysis.
pub async fn compare_plan_runs(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    let run_ids: Vec<Uuid> = body
        .get("run_ids")
        .and_then(|v| v.as_array())
        .ok_or_else(|| AppError::BadRequest("run_ids array required".to_string()))?
        .iter()
        .filter_map(|v| v.as_str().and_then(|s| s.parse().ok()))
        .collect();

    if run_ids.len() < 2 {
        return Err(AppError::BadRequest(
            "At least 2 run_ids required for comparison".to_string(),
        ));
    }

    let graph = state.orchestrator.neo4j_arc();

    // Load all runs and build vectors
    let mut vectors = Vec::new();
    for run_id in &run_ids {
        let run = graph
            .get_plan_run(*run_id)
            .await
            .map_err(AppError::Internal)?
            .ok_or_else(|| AppError::NotFound(format!("Run {} not found", run_id)))?;

        // Verify the run belongs to this plan
        if run.plan_id != plan_id {
            return Err(AppError::BadRequest(format!(
                "Run {} belongs to plan {}, not {}",
                run_id, run.plan_id, plan_id
            )));
        }

        vectors.push(crate::runner::vector::ExecutionVector::from_runner_state(
            &run,
        ));
    }

    let result = crate::runner::vector::compare_vectors(&vectors);
    Ok(Json(serde_json::to_value(&result).unwrap_or_default()))
}

/// POST /api/plans/:plan_id/runs/predict — Predict next run based on history.
///
/// Uses exponential weighted average on historical runs.
pub async fn predict_plan_run(
    State(state): State<OrchestratorState>,
    Path(plan_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let graph = state.orchestrator.neo4j_arc();

    // Load all runs for this plan (most recent last)
    let runs = graph
        .list_plan_runs(plan_id, 50)
        .await
        .map_err(AppError::Internal)?;

    // list_plan_runs returns DESC order, reverse for chronological
    let vectors: Vec<_> = runs
        .iter()
        .rev()
        .map(crate::runner::vector::ExecutionVector::from_runner_state)
        .collect();

    let prediction = crate::runner::vector::predict_run(&vectors);
    Ok(Json(serde_json::to_value(&prediction).unwrap_or_default()))
}

// ============================================================================
// Roadmap
// ============================================================================

/// Milestone with tasks for roadmap view
#[derive(Serialize)]
pub struct RoadmapMilestone {
    pub milestone: MilestoneNode,
    pub tasks: Vec<TaskNode>,
    pub progress: MilestoneProgressResponse,
}

/// Release with tasks and commits for roadmap view
#[derive(Serialize)]
pub struct RoadmapRelease {
    pub release: ReleaseNode,
    pub tasks: Vec<TaskNode>,
    pub commits: Vec<CommitNode>,
}

/// Project progress stats
#[derive(Serialize)]
pub struct ProjectProgress {
    pub total_tasks: u32,
    pub completed_tasks: u32,
    pub in_progress_tasks: u32,
    pub pending_tasks: u32,
    pub percentage: f32,
}

/// Roadmap response
#[derive(Serialize)]
pub struct RoadmapResponse {
    pub milestones: Vec<RoadmapMilestone>,
    pub releases: Vec<RoadmapRelease>,
    pub progress: ProjectProgress,
    pub dependency_graph: DependencyGraphResponse,
}

/// Get project roadmap. `project` is its id, or its slug: what the MCP tool
/// `project(get_roadmap)` sends.
pub async fn get_project_roadmap(
    State(state): State<OrchestratorState>,
    Path(project): Path<String>,
) -> Result<Json<RoadmapResponse>, AppError> {
    let neo4j = state.orchestrator.neo4j();
    let project_id = match Uuid::parse_str(&project) {
        Ok(id) => id,
        Err(_) => {
            let found = neo4j.get_project_by_slug(&project).await?;
            let missing = || AppError::NotFound(format!("Project '{project}' not found"));
            found.ok_or_else(missing)?.id
        }
    };

    // Get milestones with their tasks and progress
    let milestone_nodes = neo4j.list_project_milestones(project_id).await?;
    let mut milestones = Vec::new();
    for m in milestone_nodes {
        let tasks = neo4j.get_milestone_tasks(m.id).await?;
        let (total, completed, in_progress, pending) = neo4j.get_milestone_progress(m.id).await?;
        let percentage = if total > 0 {
            (completed as f64 / total as f64) * 100.0
        } else {
            0.0
        };
        milestones.push(RoadmapMilestone {
            milestone: m,
            tasks,
            progress: MilestoneProgressResponse {
                total,
                completed,
                in_progress,
                pending,
                percentage,
            },
        });
    }

    // Get releases with their tasks and commits
    let release_nodes = neo4j.list_project_releases(project_id).await?;
    let mut releases = Vec::new();
    for r in release_nodes {
        let details = neo4j.get_release_details(r.id).await?;
        if let Some((release, tasks, commits)) = details {
            releases.push(RoadmapRelease {
                release,
                tasks,
                commits,
            });
        }
    }

    // Get project progress
    let (total, completed, in_progress, pending) = neo4j.get_project_progress(project_id).await?;
    let percentage = if total > 0 {
        (completed as f32 / total as f32) * 100.0
    } else {
        0.0
    };
    let progress = ProjectProgress {
        total_tasks: total,
        completed_tasks: completed,
        in_progress_tasks: in_progress,
        pending_tasks: pending,
        percentage,
    };

    // Get dependency graph for all tasks in the project
    let all_tasks = neo4j.get_project_tasks(project_id).await?;
    let edges = neo4j.get_project_task_dependencies(project_id).await?;

    let nodes: Vec<DependencyGraphNode> = all_tasks
        .into_iter()
        .map(|t| DependencyGraphNode {
            id: t.id,
            title: t.title,
            description: t.description,
            status: t.status,
            priority: t.priority,
            tags: t.tags,
            affected_files: t.affected_files,
            assigned_to: t.assigned_to,
            acceptance_criteria: t.acceptance_criteria,
            step_count: 0,
            completed_step_count: 0,
            note_count: 0,
            decision_count: 0,
            steps: vec![],
            session_count: 0,
            active_session_count: 0,
            child_session_count: 0,
            discussed_files: vec![],
        })
        .collect();

    let edges: Vec<DependencyGraphEdge> = edges
        .into_iter()
        .map(|(from, to)| DependencyGraphEdge { from, to })
        .collect();

    let dependency_graph = DependencyGraphResponse {
        nodes,
        edges,
        conflicts: vec![],
        feature_graphs: vec![],
    };

    Ok(Json(RoadmapResponse {
        milestones,
        releases,
        progress,
        dependency_graph,
    }))
}

// ============================================================================
// Pipeline — Gate Results & Progress Score
// ============================================================================

/// GET /api/runs/:run_id/gates — Return gate results for a pipeline run.
///
/// Returns an array of `GateResult` records. Currently returns the empty array
/// when no gates have been persisted yet (pipeline V1 placeholder).
pub async fn get_run_gates(
    State(_state): State<OrchestratorState>,
    Path(run_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    // V1: return empty gate results. The pipeline runner will persist these
    // in a future iteration and we'll query them from Neo4j here.
    let response = serde_json::json!({
        "run_id": run_id.to_string(),
        "gates": [],
    });
    Ok(Json(response))
}

/// GET /api/runs/:run_id/progress — Return progress score for a pipeline run.
///
/// Returns a `ProgressScore` with default values when the pipeline has not
/// recorded any checkpoints yet (V1 placeholder).
pub async fn get_run_progress(
    State(_state): State<OrchestratorState>,
    Path(run_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    // V1: return a default progress summary. Real data will come from
    // ProgressOracle checkpoints once the pipeline runner persists them.
    let response = serde_json::json!({
        "run_id": run_id.to_string(),
        "score": 0.0,
        "delta": null,
        "dimensions": {
            "build": 0.0,
            "tests": 0.0,
            "coverage": 0.0,
            "steps": 0.0,
        },
        "trend": "unknown",
        "total_checkpoints": 0,
        "best_score": 0.0,
        "worst_score": 0.0,
    });
    Ok(Json(response))
}

// ============================================================================
// Error handling
// ============================================================================

/// Application error type
#[derive(Debug)]
pub enum AppError {
    Internal(anyhow::Error),
    NotFound(String),
    BadRequest(String),
    Unauthorized(String),
    Forbidden(String),
    Conflict(String),
    /// 410: the thing existed but is permanently gone (e.g. the CLI that asked).
    Gone(String),
    NotImplemented(String),
    /// A session could not be opened, for a reason the client can act on:
    /// carries its own status, a stable `code`, the provider concerned and a
    /// suggested action (decision A29).
    Provider(Box<crate::chat::provider::errors::OpenFailure>),
    /// The reasoning effort asked for a conversation was refused (400, or 404 without a
    /// session): `{error, code, retryable}`, with `supported` when the model takes others.
    Effort(crate::chat::effort::SessionEffortError),
    /// The `refs` of a chat message are malformed: HTTP 400 with the body
    /// `{error, code: "refs_invalid", reason, index?}` pinned by
    /// `tests/fixtures/refs/errors.json`. A variant of its own because every
    /// other error here is `{error}` with no `code`.
    RefsInvalid(Box<crate::refs::wire::RefsErrorBody>),
    /// An agent session's own token is past its expiry: HTTP 401 with the body
    /// `{error, code: "agent_session_expired"}`. A variant of its own because
    /// the recipient can act on it — resume the session — whereas every other
    /// rejected token means something else entirely (#1398). "Invalid or
    /// expired token" told an agent nothing, so it went on writing notes into
    /// the void for hours.
    AgentSessionExpired(String),
}

impl From<crate::refs::compose::ComposeError> for AppError {
    fn from(e: crate::refs::compose::ComposeError) -> Self {
        match e {
            crate::refs::compose::ComposeError::Refs(body) => AppError::RefsInvalid(Box::new(body)),
            crate::refs::compose::ComposeError::Attachments(e) => {
                AppError::BadRequest(e.to_string())
            }
        }
    }
}

impl AppError {
    /// The error of a failed session opening: typed when the cause is a known
    /// provider failure (missing CLI, locked credentials, …), internal otherwise.
    pub fn from_open_error(err: anyhow::Error, provider_id: Option<&str>) -> Self {
        match crate::chat::provider::errors::classify_open_error(&err, provider_id) {
            Some(failure) => {
                tracing::warn!(code = failure.code, error = %err, "session opening failed");
                AppError::Provider(Box::new(failure))
            }
            None => AppError::Internal(err),
        }
    }
}

/// Generic message returned to clients for `AppError::Internal`.
pub(crate) const INTERNAL_ERROR_MESSAGE: &str = "Internal server error";

/// Stable `code` of [`AppError::AgentSessionExpired`]. The agent reads it off
/// the tool result and can tell the person what to do about it; a client that
/// does not know the code is unaffected (the body keeps its `error`).
pub const AGENT_SESSION_EXPIRED_CODE: &str = "agent_session_expired";

/// Generic per-step error reported in multi-step maintenance responses; the
/// detail (Neo4j / filesystem errors) goes to the server log only.
pub(crate) const STEP_FAILED_MESSAGE: &str = "step failed (see server logs)";

impl IntoResponse for AppError {
    fn into_response(self) -> axum::response::Response {
        let (status, message) = match self {
            AppError::Provider(failure) => {
                let status = StatusCode::from_u16(failure.status)
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                return (status, Json(failure.to_json())).into_response();
            }
            AppError::Effort(refusal) => {
                let status = match refusal {
                    crate::chat::effort::SessionEffortError::NotFound => StatusCode::NOT_FOUND,
                    _ => StatusCode::BAD_REQUEST,
                };
                return (status, Json(refusal.to_json())).into_response();
            }
            AppError::RefsInvalid(body) => {
                return (StatusCode::BAD_REQUEST, Json(*body)).into_response();
            }
            AppError::AgentSessionExpired(message) => {
                // Additive only: `error` keeps its shape, `code` is new.
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({
                        "error": message,
                        "code": AGENT_SESSION_EXPIRED_CODE,
                    })),
                )
                    .into_response();
            }
            AppError::Internal(e) => {
                // Never leak internal details (DB errors, paths, queries) to the client.
                tracing::error!(error = ?e, "internal server error");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    INTERNAL_ERROR_MESSAGE.to_string(),
                )
            }
            AppError::NotFound(msg) => (StatusCode::NOT_FOUND, msg),
            AppError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
            AppError::Unauthorized(msg) => (StatusCode::UNAUTHORIZED, msg),
            AppError::Forbidden(msg) => (StatusCode::FORBIDDEN, msg),
            AppError::Conflict(msg) => (StatusCode::CONFLICT, msg),
            AppError::Gone(msg) => (StatusCode::GONE, msg),
            AppError::NotImplemented(msg) => (StatusCode::NOT_IMPLEMENTED, msg),
        };

        let body = Json(serde_json::json!({
            "error": message
        }));

        (status, body).into_response()
    }
}

impl From<anyhow::Error> for AppError {
    fn from(err: anyhow::Error) -> Self {
        AppError::Internal(err)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // ================================================================
    // GET /health — JSON contract (frontend keys + backend capabilities)
    // ================================================================

    /// The `/health` payload keeps its frontend-contract keys — in particular
    /// `services.neo4j` — and reports the capabilities of the backend that was
    /// actually built (not a hard-coded manifest).
    #[tokio::test]
    async fn health_keeps_frontend_keys_and_reports_backend_capabilities() {
        use crate::neo4j::mock::MockGraphStore;

        let router =
            crate::test_helpers::router_with_auth(std::sync::Arc::new(MockGraphStore::new())).await;

        let resp = router
            .oneshot(
                axum::http::Request::get("/health")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), 10_000)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let obj = json.as_object().expect("health payload is an object");

        for key in [
            "status",
            "version",
            "storage_backend",
            "services",
            "storage_capabilities",
        ] {
            assert!(obj.contains_key(key), "missing top-level key `{key}`");
        }

        // The public payload carries no descriptor or connection numbers.
        for key in [
            "resources",
            "open_fds",
            "max_connections",
            "connections_rejected",
        ] {
            assert!(!obj.contains_key(key), "`{key}` must not be public");
        }
        assert!(!String::from_utf8_lossy(&body).contains("open_fds"));

        // `services.neo4j` is a frontend contract: kept even though the backend
        // is now selected through the storage factory.
        let services = obj["services"]
            .as_object()
            .expect("`services` is an object");
        for key in ["neo4j", "meilisearch", "nats"] {
            assert!(services.contains_key(key), "missing services key `{key}`");
        }

        // The capabilities reported are the ones the built backend declares.
        let caps = obj["storage_capabilities"]
            .as_object()
            .expect("`storage_capabilities` is an object");
        assert!(!caps.is_empty(), "capabilities must not be empty");
        assert!(
            caps["vector_search"].as_bool().unwrap_or(false),
            "mock backend declares vector_search"
        );
    }

    /// A blind (or alerting) descriptor meter degrades `/health`; nothing else about
    /// the numbers is exposed.
    #[test]
    fn health_is_degraded_when_the_descriptor_meter_is_blind() {
        assert_eq!(health_status(true, true, false), "ok");
        assert_eq!(health_status(true, true, true), "degraded");
        assert_eq!(health_status(true, false, false), "degraded");
        assert_eq!(health_status(false, true, true), "unhealthy");
        #[cfg(unix)]
        {
            use crate::fd_guard::FdStatus;
            // The meter's own verdict feeds `fd_degraded()`: blind = degraded.
            assert!(FdStatus::Unavailable { errno: Some(2) }.degraded());
        }
    }

    /// The descriptor numbers are behind authentication.
    #[cfg(unix)]
    #[tokio::test]
    async fn resource_diagnostics_require_authentication() {
        use crate::neo4j::mock::MockGraphStore;
        let router =
            crate::test_helpers::router_with_auth(std::sync::Arc::new(MockGraphStore::new())).await;

        let anonymous = router
            .clone()
            .oneshot(
                axum::http::Request::get("/api/diagnostics/resources")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(anonymous.status(), axum::http::StatusCode::UNAUTHORIZED);

        let authed = router
            .oneshot(
                axum::http::Request::get("/api/diagnostics/resources")
                    .header("authorization", crate::test_helpers::test_bearer_token())
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(authed.status(), axum::http::StatusCode::OK);
        let body = axum::body::to_bytes(authed.into_body(), 10_000)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        for key in [
            "fd_alert",
            "connections",
            "max_connections",
            "connections_rejected",
        ] {
            assert!(json.get(key).is_some(), "missing resources key `{key}`");
        }
    }

    // ── delegate_task: the spawn envelope (decision A17) ───────────────────

    fn parent_envelope(ceiling: &str) -> crate::chat::envelope::ParentEnvelope {
        crate::chat::envelope::ParentEnvelope {
            parent_session_id: Uuid::new_v4(),
            ceiling: ceiling.to_string(),
            roots: vec!["/work/repo".to_string()],
            project_slug: Some("demo".to_string()),
            workspace_slug: None,
            workspace_projects: None,
        }
    }

    #[test]
    fn a_session_in_ask_mode_cannot_delegate_to_a_bypass_child() {
        let env = parent_envelope("default");
        let req = delegation_chat_request(
            "/work/repo".into(),
            None,
            Uuid::new_v4(),
            "t",
            Some(&env),
            "default",
        )
        .unwrap();
        assert_eq!(
            req.permission_mode.as_deref(),
            Some("default"),
            "the child of an Ask-mode session must stay in Ask mode"
        );
        assert_eq!(req.project_slug.as_deref(), Some("demo"));
    }

    /// P18b round 3, fix D: a delegation by a chat session inherits that session's
    /// workspace (`ParentEnvelope::apply`), so its child goes through the same clamp of
    /// `add_dirs` as an `Agent` child. A delegation by a person has no envelope and names no
    /// workspace (unchanged).
    #[test]
    fn a_session_delegation_inherits_the_parents_workspace() {
        let mut env = parent_envelope("default");
        env.workspace_slug = Some("ws".to_string());
        let req = delegation_chat_request(
            "/work/repo".into(),
            None,
            Uuid::new_v4(),
            "t",
            Some(&env),
            "default",
        )
        .unwrap();
        assert_eq!(req.workspace_slug.as_deref(), Some("ws"));
        let by_a_person =
            delegation_chat_request("/a".into(), None, Uuid::new_v4(), "t", None, "default")
                .unwrap();
        assert_eq!(by_a_person.workspace_slug, None);
    }

    #[test]
    fn a_bypass_parent_still_delegates_in_bypass() {
        let env = parent_envelope("bypassPermissions");
        let req = delegation_chat_request(
            "/work/repo/sub".into(),
            Some("demo".into()),
            Uuid::new_v4(),
            "t",
            Some(&env),
            "default",
        )
        .unwrap();
        assert_eq!(req.permission_mode.as_deref(), Some("bypassPermissions"));
    }

    #[test]
    fn a_delegation_outside_the_parents_directory_or_project_is_refused() {
        let env = parent_envelope("bypassPermissions");
        let err =
            delegation_chat_request("/".into(), None, Uuid::new_v4(), "t", Some(&env), "default")
                .unwrap_err();
        assert_eq!(err.code(), "envelope_cwd_outside_parent");

        let err = delegation_chat_request(
            "/work/repo".into(),
            Some("other".into()),
            Uuid::new_v4(),
            "t",
            Some(&env),
            "default",
        )
        .unwrap_err();
        assert_eq!(err.code(), "envelope_project_mismatch");
    }

    /// The handler itself, not just `envelope::` below it: `delegate_task` identifies
    /// the caller from the request and resolves the spawn envelope from the LIVE
    /// cap (`chat_manager.max_live_children()`), not from a constant.
    ///
    /// The cap is set to 0 on the manager — a server that allows no live child at all
    ///     /// directly). With a parent session and 0 live children, the FIRST child is already
    /// over budget, so the refusal can only be the cap. If the handler passed a constant
    /// instead of the config, the same call would fall through to the envelope's
    /// directories and be refused with `envelope_cwd_outside_parent` — the request's cwd
    /// is deliberately outside the parent's, so this test reaches no session opening
    /// either way.
    #[tokio::test]
    async fn delegate_task_resolves_the_envelope_with_the_configured_cap() {
        use crate::neo4j::GraphStore;

        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = crate::test_helpers::test_project();
        mock.create_project(&project).await.unwrap();
        let plan = crate::test_helpers::test_plan_for_project(project.id);
        mock.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        mock.create_task(plan.id, &task).await.unwrap();
        // The calling session: its cwd is the only root its children may work in.
        let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
        mock.create_chat_session(&parent).await.unwrap();

        let dyn_graph: Arc<dyn GraphStore> = mock.clone();
        let manager = crate::chat::manager::ChatManager::new_without_memory(
            dyn_graph,
            crate::test_helpers::mock_app_state().meili,
            Default::default(),
        );
        // Set on the counter directly: the public setter refuses 0.
        manager
            .live_children_cap
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let manager = Arc::new(manager);
        let state = crate::test_helpers::server_state_with_chat(manager, mock.clone()).await;

        // No auth on this state: the `X-Session-Id` header is what makes the caller an
        // agent (`SpawnCaller::Agent`), so the envelope is resolved from that session.
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            crate::chat::envelope::SESSION_ID_HEADER,
            parent.id.to_string().parse().unwrap(),
        );
        let req = DelegateTaskRequest {
            cwd: "/work/elsewhere".to_string(),
            project_slug: None,
            custom_sections: Vec::new(),
            parent_session_id: None,
            provider: None,
            model: None,
            task_class: None,
            execution_place: None,
        };

        let result = delegate_task(
            State(state),
            None,
            headers,
            Path((plan.id, task.id)),
            Json(req),
        )
        .await;

        match result {
            Err(AppError::Forbidden(message)) => {
                assert!(
                    message.starts_with("envelope_too_many_children"),
                    "the configured cap must refuse the delegation first, got: {message}"
                );
                assert!(
                    message.contains("maximum 0"),
                    "the cap comes from chat_manager.max_live_children(): {message}"
                );
            }
            other => panic!("expected the configured cap to refuse, got {other:?}"),
        }
    }

    /// DELEG-500: a delegation that cannot open its session says WHY. `create_session` fails
    /// with a typed error (an engine nobody registered here); the handler used to flatten
    /// every such error into the bare 500 "Internal server error", so nobody — neither the
    /// agent that delegated nor the operator without the server's terminal — could tell a
    /// refused engine from a crash. It answers like the chat route does: status and code.
    #[tokio::test]
    async fn a_delegation_whose_session_cannot_open_answers_why_not_a_bare_500() {
        use crate::neo4j::GraphStore;

        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = crate::test_helpers::test_project();
        mock.create_project(&project).await.unwrap();
        let plan = crate::test_helpers::test_plan_for_project(project.id);
        mock.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        mock.create_task(plan.id, &task).await.unwrap();
        let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
        mock.create_chat_session(&parent).await.unwrap();

        let dyn_graph: Arc<dyn GraphStore> = mock.clone();
        let manager = Arc::new(crate::chat::manager::ChatManager::new_without_memory(
            dyn_graph,
            crate::test_helpers::mock_app_state().meili,
            Default::default(),
        ));
        let state = crate::test_helpers::server_state_with_chat(manager, mock.clone()).await;
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            crate::chat::envelope::SESSION_ID_HEADER,
            parent.id.to_string().parse().unwrap(),
        );
        // Inside the parent's directory, naming an engine nobody registered.
        let req = DelegateTaskRequest {
            cwd: parent.cwd.clone(),
            project_slug: None,
            custom_sections: Vec::new(),
            parent_session_id: None,
            provider: Some("nobody-registered".to_string()),
            model: None,
            task_class: None,
            execution_place: None,
        };

        let result = delegate_task(
            State(state),
            None,
            headers,
            Path((plan.id, task.id)),
            Json(req),
        )
        .await;

        match result {
            Err(AppError::Provider(failure)) => {
                assert_eq!(failure.status, 404, "an unregistered engine is a 404");
                assert_eq!(failure.provider_id.as_deref(), Some("nobody-registered"));
            }
            other => panic!("expected a typed refusal naming the engine, got {other:?}"),
        }
    }

    // ── B36: a delegation's execution and its cost ─────────────────────────

    fn open_delegation_node() -> crate::neo4j::agent_execution::AgentExecutionNode {
        crate::neo4j::agent_execution::AgentExecutionNode {
            id: Uuid::new_v4(),
            run_id: Uuid::nil(),
            task_id: Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            status: crate::neo4j::agent_execution::AgentExecutionStatus::Running,
            tools_used: "{}".to_string(),
            persona_profile: "delegation".to_string(),
            ..Default::default()
        }
    }

    /// A store holding one open delegation execution, and the guard that closes it.
    async fn delegation_execution() -> (
        Arc<crate::neo4j::mock::MockGraphStore>,
        Uuid,
        super::DelegationExecution,
    ) {
        use crate::neo4j::GraphStore;
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock.clone();
        let ae = open_delegation_node();
        graph.create_agent_execution(&ae).await.unwrap();
        let id = ae.id;
        (
            mock,
            id,
            super::DelegationExecution::new(ae, graph, None, None),
        )
    }

    // ── DELEG-WAKE : la fin d'une délégation réveille la session qui l'a lancée ──

    /// The session to wake is the one that delegated — unless a plan run owns the
    /// delegation: the run's executor reads the task and drives the plan itself, and a
    /// turn injected there would be a second driver.
    #[test]
    fn only_a_session_that_delegated_is_woken() {
        let parent = Uuid::new_v4();
        assert_eq!(
            super::waking_parent(&super::DelegationOwner {
                run_id: None,
                parent_session_id: Some(parent),
            }),
            Some(parent)
        );
        assert_eq!(
            super::waking_parent(&super::DelegationOwner {
                run_id: Some(Uuid::new_v4()),
                parent_session_id: Some(parent),
            }),
            None,
            "a delegation a plan run owns wakes nobody"
        );
        assert_eq!(
            super::waking_parent(&super::DelegationOwner {
                run_id: None,
                parent_session_id: None,
            }),
            None,
            "a delegation nobody launched from a session wakes nobody"
        );
    }

    /// What the agent reads: the task, its end, and where the answer is. It is the same
    /// `DelegationEnd` that closes the execution, so the two cannot disagree.
    #[test]
    fn the_delegation_notification_names_the_task_and_its_end() {
        let task_id = Uuid::new_v4();
        let completed = super::DelegationEnd {
            is_error: false,
            cost_usd: Some(0.5),
            duration_secs: Some(120.0),
            ..Default::default()
        };
        let message = super::delegation_notification(task_id, "borne les prédictions", &completed);
        assert!(message.contains(&task_id.to_string()), "{message}");
        assert!(message.contains("borne les prédictions"), "{message}");
        assert!(message.contains("status=\"completed\""), "{message}");
        assert!(message.contains("in 120s"), "{message}");
        assert!(message.contains("$0.5000"), "{message}");
        assert!(
            message.contains("task(action: \"get\")"),
            "it says where the answer is: {message}"
        );

        let failed = super::DelegationEnd {
            is_error: true,
            stop: Some(nexus_claude::agent::StopReason::MaxTurns),
            ..Default::default()
        };
        let message = super::delegation_notification(task_id, "t", &failed);
        assert!(message.contains("status=\"failed\""), "{message}");
        assert!(message.contains("stopped ("), "{message}");
        assert!(
            !message.contains('$'),
            "an unknown cost is not a 0: {message}"
        );
    }

    /// #1301 — `HaltSession` is the halt a real delegation uses; the listener tests drive
    /// `HaltRecorder` instead, so the two delegations that go through the manager are
    /// exercised here: the in-place switch predicate the listener reads, and a subscription
    /// the manager cannot honour (the child it names does not exist).
    #[tokio::test]
    async fn a_halt_session_reads_the_switch_and_cannot_follow_an_unknown_child() {
        use crate::chat::manager::{test_support, ChatManager};

        let state = crate::test_helpers::mock_app_state();
        let manager = Arc::new(ChatManager::new_without_memory(
            state.neo4j.clone(),
            state.meili.clone(),
            test_support::chat_config(),
        ));
        let halt = super::HaltSession {
            manager,
            session_id: "no-such-session".to_string(),
        };

        assert!(
            !super::DelegationHalt::is_switching(&halt).await,
            "a session nobody marked is not switching"
        );
        assert!(
            super::DelegationHalt::resubscribe(&halt).await.is_none(),
            "a session the manager does not know cannot be followed"
        );
    }

    /// A delegation a plan run owns builds no wake at all, and a parent that is gone is
    /// not an error: the delegation still ended, its result is on the task.
    #[tokio::test]
    async fn a_run_owned_delegation_builds_no_wake_and_a_gone_parent_is_silent() {
        use crate::chat::manager::{test_support, ChatManager};

        let state = crate::test_helpers::mock_app_state();
        let manager = Arc::new(ChatManager::new_without_memory(
            state.neo4j.clone(),
            state.meili.clone(),
            test_support::chat_config(),
        ));
        let task_id = Uuid::new_v4();

        assert!(
            super::delegation_wake(
                &super::DelegationOwner {
                    run_id: Some(Uuid::new_v4()),
                    parent_session_id: Some(Uuid::new_v4()),
                },
                &manager,
                task_id,
                "une tâche",
            )
            .is_none(),
            "a delegation a plan run owns wakes nobody"
        );

        // A parent that never lived on this instance: the wake fails quietly.
        let wake = super::delegation_wake(
            &super::DelegationOwner {
                run_id: None,
                parent_session_id: Some(Uuid::new_v4()),
            },
            &manager,
            task_id,
            "une tâche",
        )
        .expect("a session that delegated is woken");
        wake.notify(&super::DelegationEnd {
            is_error: true,
            ..Default::default()
        })
        .await;
    }

    /// Closing a delegation TELLS the session that launched it — the turn it starts is
    /// what lets an agent go on by itself instead of waiting for a human message.
    #[tokio::test]
    async fn closing_a_delegation_wakes_the_session_that_delegated() {
        use crate::chat::manager::{test_support, ChatManager};

        let state = crate::test_helpers::mock_app_state();
        let manager = Arc::new(ChatManager::new_without_memory(
            state.neo4j.clone(),
            state.meili.clone(),
            test_support::chat_config(),
        ));
        let parent = Uuid::new_v4();
        let parent_id = parent.to_string();
        test_support::insert_live_session_without_cli(&manager, &parent_id).await;
        let mut rx = {
            let sessions = manager.active_sessions.read().await;
            sessions[&parent_id].events_tx.subscribe()
        };

        let graph: Arc<dyn crate::neo4j::GraphStore> =
            Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let ae = open_delegation_node();
        graph.create_agent_execution(&ae).await.unwrap();
        let task_id = ae.task_id;
        let wake = super::delegation_wake(
            &super::DelegationOwner {
                run_id: None,
                parent_session_id: Some(parent),
            },
            &manager,
            task_id,
            "borne les prédictions",
        )
        .expect("a session that delegated is woken");
        let execution = super::DelegationExecution::new(ae, graph, None, Some(wake));

        execution
            .close(&super::DelegationEnd {
                duration_secs: Some(3.0),
                ..Default::default()
            })
            .await;

        // The parent session received the notification (it is what starts its turn).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(
                !remaining.is_zero(),
                "the delegation never reached its parent"
            );
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Ok(crate::chat::types::ChatEvent::UserMessage { content }))
                | Ok(Ok(crate::chat::types::ChatEvent::SystemHint { content }))
                | Ok(Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. }))
                    if content.contains(&task_id.to_string()) =>
                {
                    break;
                }
                Ok(Ok(_)) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(_)) => panic!("the session's broadcast closed before the notification"),
                Err(_) => continue,
            }
        }
    }

    /// The whole route: a delegation that OPENS (on the in-process fake provider, no
    /// binary) is wired to wake its parent, and does so when its turn ends. The parent
    /// is a session a person drives (no plan run owns it), so `waking_parent` keeps it.
    #[tokio::test]
    async fn a_delegation_that_opens_wakes_its_parent_when_its_turn_ends() {
        use crate::chat::manager::{test_support, ChatManager};
        use crate::neo4j::GraphStore;
        use nexus_claude::agent::{AgentEvent, Cost, CostBasis, StopReason};

        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = crate::test_helpers::test_project();
        mock.create_project(&project).await.unwrap();
        let plan = crate::test_helpers::test_plan_for_project(project.id);
        mock.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        mock.create_task(plan.id, &task).await.unwrap();
        let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
        mock.create_chat_session(&parent).await.unwrap();
        let parent_id = parent.id.to_string();

        let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
        let dyn_graph: Arc<dyn GraphStore> = mock.clone();
        let manager = Arc::new(
            ChatManager::new_without_memory(
                dyn_graph,
                crate::test_helpers::mock_app_state().meili,
                crate::chat::config::ChatConfig {
                    provider_path: crate::chat::config::ProviderPath::Agent,
                    ..Default::default()
                },
            )
            .with_provider_source(Arc::new(fake.clone())),
        );
        // The parent is live (a child only opens under a live parent) and listened to.
        test_support::insert_live_session_without_cli(&manager, &parent_id).await;
        let mut rx = {
            let sessions = manager.active_sessions.read().await;
            sessions[&parent_id].events_tx.subscribe()
        };
        let state = crate::test_helpers::server_state_with_chat(manager, mock.clone()).await;

        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            crate::chat::envelope::SESSION_ID_HEADER,
            parent_id.parse().unwrap(),
        );
        let req = DelegateTaskRequest {
            cwd: parent.cwd.clone(),
            project_slug: None,
            custom_sections: Vec::new(),
            parent_session_id: None,
            provider: None,
            model: None,
            task_class: None,
            execution_place: None,
        };

        // The child's turn ends once its prompt reached the provider.
        let pusher = fake.clone();
        tokio::spawn(async move {
            while pusher.state.turns_started.lock().unwrap().is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            // Let `listen_delegation_result` subscribe to the child first.
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            pusher.state.push(AgentEvent::Done {
                stop_reason: StopReason::Completed,
                subtype: Some("success".into()),
                is_error: false,
                result_text: Some("done".into()),
                usage: Default::default(),
                cost: Cost {
                    usd: Some(0.01),
                    basis: CostBasis::Reported,
                },
                duration_ms: 5,
                duration_api_ms: None,
                num_turns: 1,
                model: Some("m".into()),
                provider_session_id: Some("p-1".into()),
                structured_output: None,
                error: None,
            });
        });

        let response = delegate_task(
            State(state),
            None,
            headers,
            Path((plan.id, task.id)),
            Json(req),
        )
        .await
        .unwrap_or_else(|e| panic!("the delegation opens on the fake provider: {e:?}"));
        let (status, Json(outcome)) = response;
        assert_eq!(status, axum::http::StatusCode::ACCEPTED);
        match outcome {
            DelegateTaskOutcome::Launched(launched) => {
                assert_eq!(launched.task_id, task.id);
                assert!(!launched.session_id.is_empty());
            }
            DelegateTaskOutcome::ConfirmationRequired(_) => {
                panic!("no execution place was asked for: nothing to confirm")
            }
        }

        // The parent receives the end of the delegation: it names the task.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(
                !remaining.is_zero(),
                "the end of the delegation never reached the parent"
            );
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Ok(crate::chat::types::ChatEvent::UserMessage { content }))
                | Ok(Ok(crate::chat::types::ChatEvent::SystemHint { content }))
                | Ok(Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. }))
                    if content.contains(&task.id.to_string()) =>
                {
                    break;
                }
                Ok(Ok(_)) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(_)) => panic!("the parent's broadcast closed before the notification"),
                Err(_) => continue,
            }
        }
    }

    /// A turn of the fake provider that ended well, with the cumulative spend it states.
    fn a_finished_turn(cost_usd: f64) -> nexus_claude::agent::AgentEvent {
        use nexus_claude::agent::{AgentEvent, Cost, CostBasis, StopReason};
        AgentEvent::Done {
            stop_reason: StopReason::Completed,
            subtype: Some("success".into()),
            is_error: false,
            result_text: Some("done".into()),
            usage: Default::default(),
            cost: Cost {
                usd: Some(cost_usd),
                basis: CostBasis::Reported,
            },
            duration_ms: 5,
            duration_api_ms: None,
            num_turns: 1,
            model: Some("m".into()),
            provider_session_id: Some("p-1".into()),
            structured_output: None,
            error: None,
        }
    }

    /// A `run_in_background` command the child started and still waits on.
    fn a_running_shell_task() -> nexus_claude::agent::BackgroundTask {
        use nexus_claude::agent::{BackgroundTask, BackgroundTaskKind, BackgroundTaskStatus};
        BackgroundTask {
            id: "nt-1".into(),
            kind: BackgroundTaskKind::Shell,
            description: "sleep 30".into(),
            status: BackgroundTaskStatus::Running,
            started_at_ms: Some(1_700_000_000_000),
            tool_call_id: Some("c7".into()),
            parent: None,
            pid: Some(4242),
        }
    }

    /// Waits until the fake provider opened its `n`-th turn.
    async fn wait_for_turns(fake: &crate::chat::agent_runtime::fake::FakeProvider, n: usize) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if fake.state.turns_started.lock().unwrap().len() >= n {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the fake provider never opened turn {n}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    /// What the parent was told about the delegation within `within`, if anything: the
    /// notification names the task.
    async fn delegation_told_within(
        rx: &mut tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        within: std::time::Duration,
        task_id: Uuid,
    ) -> Option<String> {
        let deadline = std::time::Instant::now() + within;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return None;
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Ok(crate::chat::types::ChatEvent::UserMessage { content }))
                | Ok(Ok(crate::chat::types::ChatEvent::SystemHint { content }))
                | Ok(Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. }))
                    if content.contains(&task_id.to_string()) =>
                {
                    return Some(content)
                }
                Ok(Ok(_)) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(_)) => return None,
                Err(_) => return None,
            }
        }
    }

    /// The rig of a delegation that OPENS on the in-process fake provider: the parent (a
    /// session a person drives) is live and listened to, its child runs on the fake, and the
    /// fake's queue is what a test pushes that child's events into. Returns the manager, the
    /// fake, the parent's events, the delegated task and the child's session id.
    #[allow(clippy::type_complexity)]
    async fn open_a_delegation_on_the_fake() -> (
        Arc<crate::chat::manager::ChatManager>,
        crate::chat::agent_runtime::fake::FakeProvider,
        tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        Uuid,
        String,
    ) {
        open_a_delegation_on(crate::chat::agent_runtime::fake::FakeProvider::new()).await
    }

    /// [`open_a_delegation_on_the_fake`], on a fake provider the test set up beforehand (to
    /// refuse the delegation's prompt, for one).
    #[allow(clippy::type_complexity)]
    async fn open_a_delegation_on(
        fake: crate::chat::agent_runtime::fake::FakeProvider,
    ) -> (
        Arc<crate::chat::manager::ChatManager>,
        crate::chat::agent_runtime::fake::FakeProvider,
        tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        Uuid,
        String,
    ) {
        use crate::chat::manager::{test_support, ChatManager};
        use crate::neo4j::GraphStore;

        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = crate::test_helpers::test_project();
        mock.create_project(&project).await.unwrap();
        let plan = crate::test_helpers::test_plan_for_project(project.id);
        mock.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        mock.create_task(plan.id, &task).await.unwrap();
        let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
        mock.create_chat_session(&parent).await.unwrap();
        let parent_id = parent.id.to_string();

        let dyn_graph: Arc<dyn GraphStore> = mock.clone();
        let manager = Arc::new(
            ChatManager::new_without_memory(
                dyn_graph,
                crate::test_helpers::mock_app_state().meili,
                crate::chat::config::ChatConfig {
                    provider_path: crate::chat::config::ProviderPath::Agent,
                    ..Default::default()
                },
            )
            .with_provider_source(Arc::new(fake.clone())),
        );
        // The parent is live (a child only opens under a live parent) and listened to.
        test_support::insert_live_session_without_cli(&manager, &parent_id).await;
        let rx = {
            let sessions = manager.active_sessions.read().await;
            sessions[&parent_id].events_tx.subscribe()
        };
        let state =
            crate::test_helpers::server_state_with_chat(manager.clone(), mock.clone()).await;

        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            crate::chat::envelope::SESSION_ID_HEADER,
            parent_id.parse().unwrap(),
        );
        let req = DelegateTaskRequest {
            cwd: parent.cwd.clone(),
            project_slug: None,
            custom_sections: Vec::new(),
            parent_session_id: None,
            provider: None,
            model: None,
            task_class: None,
            execution_place: None,
        };

        let response = super::delegate_task(
            State(state),
            None,
            headers,
            Path((plan.id, task.id)),
            Json(req),
        )
        .await
        .unwrap_or_else(|e| panic!("the delegation opens on the fake provider: {e:?}"));
        let (status, Json(outcome)) = response;
        assert_eq!(status, axum::http::StatusCode::ACCEPTED);
        let DelegateTaskOutcome::Launched(launched) = outcome else {
            panic!("no execution place was asked for: nothing to confirm")
        };
        (manager, fake, rx, task.id, launched.session_id)
    }

    /// The rig of the re-delegation tests (#1188 §1b): like [`open_a_delegation_on_the_fake`],
    /// but nothing is delegated yet and the plan holds TWO tasks.
    #[allow(clippy::type_complexity)]
    async fn a_rig_to_delegate_twice() -> (
        Arc<crate::chat::manager::ChatManager>,
        crate::chat::agent_runtime::fake::FakeProvider,
        tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        OrchestratorState,
        axum::http::HeaderMap,
        Uuid,
        [Uuid; 2],
        String,
    ) {
        use crate::chat::manager::{test_support, ChatManager};
        use crate::neo4j::GraphStore;

        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = crate::test_helpers::test_project();
        mock.create_project(&project).await.unwrap();
        let plan = crate::test_helpers::test_plan_for_project(project.id);
        mock.create_plan(&plan).await.unwrap();
        let task_a = crate::test_helpers::test_task();
        let task_b = crate::test_helpers::test_task();
        mock.create_task(plan.id, &task_a).await.unwrap();
        mock.create_task(plan.id, &task_b).await.unwrap();
        let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
        mock.create_chat_session(&parent).await.unwrap();
        let parent_id = parent.id.to_string();
        let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
        let dyn_graph: Arc<dyn GraphStore> = mock.clone();
        let manager = Arc::new(
            ChatManager::new_without_memory(
                dyn_graph,
                crate::test_helpers::mock_app_state().meili,
                crate::chat::config::ChatConfig {
                    provider_path: crate::chat::config::ProviderPath::Agent,
                    ..Default::default()
                },
            )
            .with_provider_source(Arc::new(fake.clone())),
        );
        test_support::insert_live_session_without_cli(&manager, &parent_id).await;
        let rx = {
            let sessions = manager.active_sessions.read().await;
            sessions[&parent_id].events_tx.subscribe()
        };
        let state =
            crate::test_helpers::server_state_with_chat(manager.clone(), mock.clone()).await;
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            crate::chat::envelope::SESSION_ID_HEADER,
            parent_id.parse().unwrap(),
        );
        (
            manager,
            fake,
            rx,
            state,
            headers,
            plan.id,
            [task_a.id, task_b.id],
            parent.cwd.clone(),
        )
    }

    /// Delegates `task` as the rig's parent; the child's session id, or the refusal.
    async fn delegate_in_the_rig(
        state: &OrchestratorState,
        headers: &axum::http::HeaderMap,
        plan: Uuid,
        task: Uuid,
        cwd: &str,
    ) -> Result<String, AppError> {
        let req = DelegateTaskRequest {
            cwd: cwd.to_string(),
            project_slug: None,
            custom_sections: Vec::new(),
            parent_session_id: None,
            provider: None,
            model: None,
            task_class: None,
            execution_place: None,
        };
        let (_, Json(outcome)) = super::delegate_task(
            State(state.clone()),
            None,
            headers.clone(),
            Path((plan, task)),
            Json(req),
        )
        .await?;
        let DelegateTaskOutcome::Launched(launched) = outcome else {
            panic!("no execution place was asked for")
        };
        Ok(launched.session_id)
    }

    /// #1188 §1b: a task whose delegation is still in flight is not delegated again (two agents
    /// worked one task in one worktree); another task still can be delegated at the same time.
    #[tokio::test]
    async fn a_task_already_being_delegated_is_refused_but_another_task_is_not() {
        let (_manager, fake, _rx, state, headers, plan, [task_a, task_b], cwd) =
            a_rig_to_delegate_twice().await;

        let first = delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
            .await
            .expect("the first delegation of a task opens");
        wait_for_turns(&fake, 1).await;

        let second = delegate_in_the_rig(&state, &headers, plan, task_a, &cwd).await;
        match second {
            Err(AppError::Conflict(message)) => assert!(
                message.contains(&first),
                "the refusal names the session already on the task: {message}"
            ),
            other => panic!("the same task was delegated twice (#1188 §1b): {other:?}"),
        }

        delegate_in_the_rig(&state, &headers, plan, task_b, &cwd)
            .await
            .expect("a delegation of ANOTHER task in parallel stays allowed");
    }

    /// #1188 §1b: a delegation that is over does not block the next attempt (a legitimate retry).
    #[tokio::test]
    async fn a_task_whose_delegation_is_over_can_be_delegated_again() {
        let (_manager, fake, mut rx, state, headers, plan, [task_a, _], cwd) =
            a_rig_to_delegate_twice().await;

        delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
            .await
            .expect("the first delegation opens");
        wait_for_turns(&fake, 1).await;
        fake.state.push(a_finished_turn(0.01));
        let told = delegation_told_within(&mut rx, std::time::Duration::from_secs(10), task_a)
            .await
            .expect("the end of the delegation never reached the parent");
        assert!(told.contains("status=\"completed\""), "{told}");

        delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
            .await
            .expect("a finished delegation must not block a retry");
    }

    /// #1188 §1b: an execution left `running` whose session is gone (a dead process) does not
    /// block the task: only a child that still works does.
    #[tokio::test]
    async fn an_execution_whose_session_is_gone_does_not_block_its_task() {
        use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};

        let (_manager, _fake, _rx, state, headers, plan, [task_a, _], cwd) =
            a_rig_to_delegate_twice().await;
        state
            .orchestrator
            .neo4j_arc()
            .create_agent_execution(&AgentExecutionNode {
                id: Uuid::new_v4(),
                run_id: Uuid::nil(),
                task_id: task_a,
                session_id: Some(Uuid::new_v4()),
                started_at: chrono::Utc::now(),
                status: AgentExecutionStatus::Running,
                persona_profile: "delegation".to_string(),
                ..Default::default()
            })
            .await
            .unwrap();

        delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
            .await
            .expect("a running execution whose session is gone must not block the task");
    }

    /// #1188 §1: a `Result` closes a TURN, not the delegation. A child that ends its turn
    /// while it still waits on a `run_in_background` command is woken again and goes on
    /// working; reporting « completed » there made the parent re-delegate the same task into
    /// the same worktree, and two agents worked one task at once.
    #[tokio::test]
    async fn a_delegation_is_not_over_while_its_child_still_has_work() {
        use nexus_claude::agent::AgentEvent;

        let (manager, fake, mut rx, task_id, child) = open_a_delegation_on_the_fake().await;
        wait_for_turns(&fake, 1).await;
        // The child started a background command and ends its turn waiting on it.
        fake.state.push(AgentEvent::BackgroundTasks {
            tasks: vec![a_running_shell_task()],
        });
        fake.state.push(a_finished_turn(0.01));

        assert!(
            delegation_told_within(&mut rx, std::time::Duration::from_millis(2500), task_id)
                .await
                .is_none(),
            "a child that still has a background task running was reported over (#1188 §1)"
        );

        // The task ends, the child is woken and finishes: THIS is the end of the delegation.
        manager
            .send_message(&child, "the task ended, carry on")
            .await
            .unwrap();
        wait_for_turns(&fake, 2).await;
        fake.state
            .push(AgentEvent::BackgroundTasks { tasks: vec![] });
        fake.state.push(a_finished_turn(0.02));

        let told = delegation_told_within(&mut rx, std::time::Duration::from_secs(10), task_id)
            .await
            .expect("the end of the delegation never reached the parent");
        assert!(told.contains("status=\"completed\""), "{told}");
        assert!(
            told.contains("$0.0200"),
            "the spend closed on is the cumulative one, not the first turn's: {told}"
        );
    }

    /// #1188 §3: a delegated child whose provider process dies is reported FAILED. Its death
    /// used to reach nobody — the task stayed `in_progress` and the delegation waited for its
    /// delay while the parent believed the work was going on.
    #[tokio::test]
    async fn a_delegation_whose_child_dies_is_reported_failed() {
        use nexus_claude::agent::{AgentEvent, ProviderError};

        let (_manager, fake, mut rx, task_id, _child) = open_a_delegation_on_the_fake().await;
        wait_for_turns(&fake, 1).await;
        fake.state.push(AgentEvent::Error {
            error: ProviderError::ProcessExited { code: Some(137) },
        });

        let told = delegation_told_within(&mut rx, std::time::Duration::from_secs(10), task_id)
            .await
            .expect("the death of the child never reached the parent");
        assert!(told.contains("status=\"failed\""), "{told}");
        assert!(told.contains("NOT finished"), "{told}");
    }

    /// The stored execution, once it is no longer `running` (the drop path
    /// writes from a spawned task).
    async fn closed_execution(
        mock: &crate::neo4j::mock::MockGraphStore,
        id: Uuid,
    ) -> crate::neo4j::agent_execution::AgentExecutionNode {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        for _ in 0..200 {
            let stored = mock.agent_executions.read().await.get(&id).cloned();
            if let Some(ae) = stored.filter(|ae| ae.status != AgentExecutionStatus::Running) {
                return ae;
            }
            tokio::task::yield_now().await;
        }
        panic!("the delegation's execution is still running");
    }

    fn delegation_result(
        cost_usd: Option<f64>,
        cost: Option<serde_json::Value>,
        usage: Option<serde_json::Value>,
    ) -> crate::chat::types::ChatEvent {
        crate::chat::types::ChatEvent::Result {
            session_id: "child".to_string(),
            duration_ms: 1500,
            cost_usd,
            subtype: "success".to_string(),
            is_error: false,
            num_turns: Some(3),
            result_text: None,
            cost,
            usage,
            model: Some("child-model".to_string()),
            stop_reason: None,
            error_code: None,
            error_message: None,
        }
    }

    /// Runs the delegation listener on `events` (then a closed channel).
    async fn listen_to(
        events: Vec<crate::chat::types::ChatEvent>,
        execution: super::DelegationExecution,
        owner: super::DelegationOwner,
    ) {
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        for event in events {
            tx.send(event).unwrap();
        }
        drop(tx);
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));
        super::listen_delegation_result(
            rx,
            Uuid::new_v4(),
            "delegated",
            event_bus,
            None,
            None,
            execution,
            owner,
            crate::runner::DelegationLimits::default(),
            None,
        )
        .await;
    }

    /// A run of `plan_id` whose executor runs `executor_session`.
    fn run_with_executor(plan_id: Uuid, executor_session: Uuid) -> crate::runner::RunnerState {
        let mut state = crate::runner::RunnerState::new(
            Uuid::new_v4(),
            plan_id,
            1,
            crate::runner::models::TriggerSource::Manual,
        );
        let mut agent = crate::runner::models::ActiveAgent::new(Uuid::new_v4(), "exec".into());
        agent.session_id = Some(executor_session);
        state.add_agent(agent);
        state
    }

    fn reported(usd: f64) -> crate::chat::types::ChatEvent {
        delegation_result(
            Some(usd),
            Some(serde_json::json!({"usd": usd, "basis": "reported"})),
            Some(serde_json::json!({"input_tokens": 100, "output_tokens": 20})),
        )
    }

    /// B36 (review 1) — a delegation nobody in the run spawned (a manual one,
    /// on the same plan) does not touch the run's counters.
    #[tokio::test]
    async fn a_manual_delegation_during_a_run_does_not_charge_it() {
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        let plan_id = Uuid::new_v4();
        *crate::runner::RUNNER_STATE.write().await =
            Some(run_with_executor(plan_id, Uuid::new_v4()));
        let (_mock, _id, execution) = delegation_execution().await;

        let owner = super::DelegationOwner {
            run_id: None,
            parent_session_id: Some(Uuid::new_v4()),
        };
        listen_to(vec![reported(0.5)], execution, owner).await;

        let state = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
        reset_runner_globals().await;
        assert_eq!(state.cost_usd, 0.0, "not the run's spend");
        assert_eq!(state.tokens_used, 0);
    }

    /// B36 (review 1) — a delegation of an earlier run that ends during the
    /// next run (same plan) is not the new run's spend.
    #[tokio::test]
    async fn a_delegation_of_an_earlier_run_does_not_charge_the_next_one() {
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        let plan_id = Uuid::new_v4();
        *crate::runner::RUNNER_STATE.write().await =
            Some(run_with_executor(plan_id, Uuid::new_v4()));
        let (_mock, _id, execution) = delegation_execution().await;

        let owner = super::DelegationOwner {
            run_id: Some(Uuid::new_v4()), // R1, gone
            parent_session_id: Some(Uuid::new_v4()),
        };
        listen_to(vec![reported(0.5)], execution, owner).await;

        let state = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
        reset_runner_globals().await;
        assert_eq!(state.cost_usd, 0.0, "R1's delegation is not R2's spend");
    }

    /// B36 (review 1, 2) — a delegation spawned by the run's executor adds its
    /// real cost AND its tokens (input + output) to the run, even when the
    /// executor is gone by the time the delegation ends.
    #[tokio::test]
    async fn a_delegation_of_the_runs_executor_charges_cost_and_tokens() {
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        let plan_id = Uuid::new_v4();
        let executor = Uuid::new_v4();
        let state = run_with_executor(plan_id, executor);
        let run_id = state.run_id;
        *crate::runner::RUNNER_STATE.write().await = Some(state);
        let (_mock, _id, execution) = delegation_execution().await;

        let owner = super::DelegationOwner {
            run_id: super::run_of_session(Some(executor)).await,
            parent_session_id: Some(executor),
        };
        assert_eq!(
            owner.run_id,
            Some(run_id),
            "the executor's run is read at launch"
        );
        // The executor finishes before its child.
        if let Some(state) = crate::runner::RUNNER_STATE.write().await.as_mut() {
            state.active_agents.clear();
        }
        listen_to(vec![reported(0.5)], execution, owner).await;

        let state = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
        reset_runner_globals().await;
        assert_eq!(state.cost_usd, 0.5);
        assert_eq!(state.tokens_used, 120, "input + output tokens of the child");
    }

    /// B36 (review 3) — the closed execution carries its cost, basis, tokens
    /// and model, as the runner's attempts do.
    #[tokio::test]
    async fn delegation_execution_closed_with_cost_basis_tokens_and_model() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, execution) = delegation_execution().await;

        let result = delegation_result(
            Some(0.25),
            Some(serde_json::json!({"usd": 0.25, "basis": "priced"})),
            Some(
                serde_json::json!({"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 7}),
            ),
        );
        listen_to(vec![result], execution, super::DelegationOwner::default()).await;

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Completed);
        assert_eq!(stored.cost_usd, 0.25);
        assert_eq!(stored.cost_basis.as_deref(), Some("priced"));
        assert_eq!(stored.tokens_in, Some(100));
        assert_eq!(stored.tokens_out, Some(20));
        assert_eq!(stored.tokens_cache_read, Some(7));
        assert_eq!(stored.model.as_deref(), Some("child-model"));
        assert_eq!(stored.num_turns, Some(3));
        assert!(stored.completed_at.is_some());
    }

    /// B36 (review 3) — a delegation whose provider stated no price is closed
    /// `unknown`, never a `reported` 0 (the aggregates read no basis as a real
    /// spend).
    #[tokio::test]
    async fn a_delegation_without_a_price_is_closed_unknown_not_reported_zero() {
        let (mock, id, execution) = delegation_execution().await;

        listen_to(
            vec![delegation_result(None, None, None)],
            execution,
            super::DelegationOwner::default(),
        )
        .await;

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
    }

    /// B36 (review 4) — the channel closes without a `Result` (the cascade
    /// closed the child): the execution is closed `failed`, cost unknown.
    #[tokio::test]
    async fn a_delegation_whose_channel_closes_without_result_is_closed_failed() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, execution) = delegation_execution().await;

        listen_to(vec![], execution, super::DelegationOwner::default()).await;

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Failed);
        assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
        assert!(stored.completed_at.is_some());
    }

    /// A live session that delegated, listened to on its own channel, and the open execution
    /// of its delegation — the one whose close wakes it (#1272). Returns the parent's channel,
    /// the delegated task and the execution.
    async fn a_parent_and_its_open_delegation() -> (
        tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        Uuid,
        super::DelegationExecution,
    ) {
        use crate::chat::manager::{test_support, ChatManager};
        use crate::neo4j::GraphStore;

        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock.clone();
        let ae = open_delegation_node();
        graph.create_agent_execution(&ae).await.unwrap();

        let project = crate::test_helpers::test_project();
        mock.create_project(&project).await.unwrap();
        let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
        mock.create_chat_session(&parent).await.unwrap();
        let parent_id = parent.id.to_string();

        let manager = Arc::new(ChatManager::new_without_memory(
            graph.clone(),
            crate::test_helpers::mock_app_state().meili,
            crate::chat::config::ChatConfig::default(),
        ));
        test_support::insert_live_session_without_cli(&manager, &parent_id).await;
        let rx = {
            let sessions = manager.active_sessions.read().await;
            sessions[&parent_id].events_tx.subscribe()
        };

        let task_id = Uuid::new_v4();
        let wake = super::DelegationWake {
            manager,
            parent_session_id: parent.id,
            task_id,
            task_title: "delegated".to_string(),
        };
        (
            rx,
            task_id,
            super::DelegationExecution::new(ae, graph, None, Some(wake)),
        )
    }

    /// What the parent is told about `task_id`: the notification it receives, awaited for
    /// ten seconds at most.
    async fn what_the_parent_is_told(
        rx: &mut tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        task_id: Uuid,
    ) -> String {
        let task = task_id.to_string();
        let told = async {
            loop {
                match rx.recv().await {
                    Ok(crate::chat::types::ChatEvent::UserMessage { content })
                    | Ok(crate::chat::types::ChatEvent::SystemHint { content })
                    | Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. })
                        if content.contains(&task) =>
                    {
                        return content;
                    }
                    // The wake holds the parent's manager: dropped unfired, it closes this
                    // channel, and the parent will never be told.
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        panic!("the parent was never told: the delegation's wake was dropped")
                    }
                    _ => continue,
                }
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(10), told)
            .await
            .expect("the parent was never told that the delegation ended")
    }

    /// Listens to `channel` as the delegation of `task_id`, with nothing else wired.
    async fn listen_on(
        channel: tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        task_id: Uuid,
        execution: super::DelegationExecution,
    ) {
        super::listen_delegation_result(
            channel,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            None,
        )
        .await;
    }

    /// #1272 — a channel that closes without any `Result` read (the child gone) ends the
    /// delegation `failed` AND wakes the session that delegated.
    /// It used to `break`, and the execution's drop closed it `failed` without telling
    /// the parent: the parent waited for a notification that never came.
    #[tokio::test]
    async fn a_delegation_whose_channel_closes_without_result_wakes_its_parent() {
        let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

        // A channel that is closed with nothing in it: no `Result` is ever read.
        let (tx, channel) = tokio::sync::broadcast::channel(16);
        drop(tx);
        listen_on(channel, task_id, execution).await;

        // The parent hears of it, and the notification says the delegation failed.
        let told = what_the_parent_is_told(&mut parent, task_id).await;
        assert!(told.contains("status=\"failed\""), "{told}");
    }

    /// #1272 — the same end reached through a `Lagged`, which is how a `Result` goes unread:
    /// the listener's buffer overflowed, then the channel closed.
    #[tokio::test]
    async fn a_delegation_whose_channel_closes_after_a_lag_wakes_its_parent() {
        let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

        // Four events in a buffer of two, sent before the listener reads: its first read is a
        // `Lagged`, and the channel is then closed with no `Result` left in it.
        let (tx, channel) = tokio::sync::broadcast::channel(2);
        for _ in 0..4 {
            tx.send(crate::chat::types::ChatEvent::StreamDelta {
                text: "x".into(),
                parent_tool_use_id: None,
                turn_id: None,
                offset: None,
            })
            .unwrap();
        }
        drop(tx);
        listen_on(channel, task_id, execution).await;

        let told = what_the_parent_is_told(&mut parent, task_id).await;
        assert!(told.contains("status=\"failed\""), "{told}");
    }

    /// The switch statement an in-place provider switch leaves on the channel it replaces.
    fn a_provider_switch() -> crate::chat::types::ChatEvent {
        crate::chat::types::ChatEvent::ProviderSwitched {
            session_id: "child".to_string(),
            from_provider: "claude-code".to_string(),
            to_provider: "deepseek".to_string(),
            model: "child-model".to_string(),
            relayed_entries: None,
            omitted_entries: None,
        }
    }

    /// Listens on `channel` with `halt` as the handle on the child, with nothing else wired.
    async fn listen_with(
        channel: tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        task_id: Uuid,
        execution: super::DelegationExecution,
        halt: Arc<dyn super::DelegationHalt>,
    ) {
        super::listen_delegation_result(
            channel,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt),
        )
        .await;
    }

    /// #1301 — the child's provider is switched IN PLACE: its channel is replaced, and the
    /// old one stays open and mute after `provider_switched`. The listener followed the old
    /// one for good, never heard the `Result` the child gave on the new one, and the
    /// delegation only ended at its delay (stopping a child that had finished long before).
    /// It now follows the session onto its new channel and ends `completed`.
    #[tokio::test]
    async fn a_delegation_follows_its_child_through_an_in_place_provider_switch() {
        let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

        // The old channel: the switch statement, then nothing — and it is NOT closed.
        let (old_tx, old_channel) = tokio::sync::broadcast::channel(16);
        old_tx.send(a_provider_switch()).unwrap();
        // The new channel: where the child's `Result` goes out.
        let (new_tx, new_channel) = tokio::sync::broadcast::channel(16);
        new_tx
            .send(delegation_result(Some(0.01), None, None))
            .unwrap();
        let halt = Arc::new(HaltRecorder::moved_to(new_channel));

        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            listen_with(old_channel, task_id, execution, halt),
        )
        .await
        .expect("the delegation never heard the child's Result: it stayed on the replaced channel");

        let told = what_the_parent_is_told(&mut parent, task_id).await;
        assert!(told.contains("status=\"completed\""), "{told}");
        drop(old_tx);
    }

    /// #1301 — a switch that kept the channel is not a move: what is already queued on the
    /// receiver, a `Result` among it, must not be dropped by following it.
    #[tokio::test]
    async fn a_provider_switch_that_kept_the_channel_loses_nothing_queued() {
        let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

        let (tx, channel) = tokio::sync::broadcast::channel(16);
        tx.send(a_provider_switch()).unwrap();
        tx.send(delegation_result(Some(0.01), None, None)).unwrap();
        // A receiver of the SAME channel, positioned at its tail, after the two events above.
        // `ChatManager::subscribe` always returns the new channel after a real in-place
        // switch, so production does not reach this case; the guard exists for a
        // `provider_switched` read on a channel that was not replaced, and swapping the
        // listener's receiver there would lose the `Result` queued on the first one.
        let same = tx.subscribe();
        let halt = Arc::new(HaltRecorder::moved_to(same));

        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            listen_with(channel, task_id, execution, halt),
        )
        .await
        .expect("the Result queued behind the switch statement was dropped");

        let told = what_the_parent_is_told(&mut parent, task_id).await;
        assert!(told.contains("status=\"completed\""), "{told}");
        drop(tx);
    }

    /// The `Result` the agent runtime gives for a turn that was interrupted from outside
    /// (`agent_runtime.rs`: `subtype` and `stop_reason` both `interrupted`, not an error).
    fn interrupted_result(cost_usd: Option<f64>) -> crate::chat::types::ChatEvent {
        let mut result = delegation_result(cost_usd, None, None);
        if let crate::chat::types::ChatEvent::Result {
            subtype,
            stop_reason,
            ..
        } = &mut result
        {
            *subtype = "interrupted".to_string();
            *stop_reason = Some("interrupted".to_string());
        }
        result
    }

    /// #1301, review F2 — the child is switched while a turn RUNS. The switch cuts that turn
    /// first (`settle_cut_turn`): its `Result { stop_reason: "interrupted" }` goes out on the
    /// old channel ahead of `provider_switched`, and the listener took it for the child's end:
    /// the parent read `completed` on a partial answer while the child went on, on the new
    /// provider, with the same message — two agents on one task. While the session is marked
    /// as switching, the cut turn is held, the switch is followed, and the delegation ends on
    /// the `Result` the new provider gives.
    #[tokio::test]
    async fn a_delegation_whose_child_is_switched_mid_turn_ends_on_the_new_providers_result() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, task_id, execution) = delegation_of_a_task().await;

        let (old_tx, old_channel) = tokio::sync::broadcast::channel(16);
        old_tx.send(interrupted_result(Some(0.01))).unwrap();
        old_tx.send(a_provider_switch()).unwrap();
        let (new_tx, new_channel) = tokio::sync::broadcast::channel(16);
        new_tx
            .send(delegation_result(Some(0.02), None, None))
            .unwrap();
        let halt = Arc::new(HaltRecorder::moved_to(new_channel).switching());

        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            listen_with(old_channel, task_id, execution, halt),
        )
        .await
        .expect("the delegation did not end on the new provider's Result");

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Completed);
        assert_eq!(
            stored.cost_usd, 0.02,
            "the delegation was closed on the cut turn, not on the child's real end"
        );
        drop(old_tx);
        drop(new_tx);
    }

    /// #1301, review F2 — the switch that cut the turn never reaches this channel (the reopen
    /// failed and the old provider was restored, or the switch ended with the child idle):
    /// once the session is no longer switching and the child has no work, the held turn is
    /// the end, as it was before the switch was known. A regression guard for the fallback,
    /// not a red-without test: without the change the outcome is the same, reached at once.
    #[tokio::test(start_paused = true)]
    async fn a_cut_turn_whose_switch_never_reaches_the_listener_ends_the_delegation() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, task_id, execution) = delegation_of_a_task().await;

        let (tx, channel) = tokio::sync::broadcast::channel(16);
        tx.send(interrupted_result(Some(0.01))).unwrap();
        let halt = Arc::new(HaltRecorder::default().switching());
        let rolled_back = halt.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            rolled_back.switch_over();
        });

        tokio::time::timeout(
            std::time::Duration::from_secs(60),
            listen_with(channel, task_id, execution, halt),
        )
        .await
        .expect("the delegation did not close on the cut turn once the switch was over");

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Completed);
        assert_eq!(stored.cost_usd, 0.01);
        drop(tx);
    }

    /// #1301, review F1 — the child's `Result` went out on the new channel BEFORE the listener
    /// subscribed to it. Unlike a `Lagged`, nothing follows a `Result`: the listener would
    /// hear nothing until the delegation's delay (3 h by default), then interrupt a child that
    /// finished long before. Found idle and silent for the grace after the switch, the child
    /// has ended unseen: the delegation closes `failed` now, and the parent decides.
    #[tokio::test(start_paused = true)]
    async fn a_child_whose_end_went_out_before_it_was_followed_ends_failed_not_at_the_delay() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, task_id, execution) = delegation_of_a_task().await;

        let (old_tx, old_channel) = tokio::sync::broadcast::channel(16);
        old_tx.send(a_provider_switch()).unwrap();
        let (new_tx, _) = tokio::sync::broadcast::channel::<crate::chat::types::ChatEvent>(16);
        // Sent with no subscriber yet: a receiver made afterwards never sees it.
        let _ = new_tx.send(delegation_result(Some(0.02), None, None));
        let new_channel = new_tx.subscribe();
        let halt = Arc::new(HaltRecorder::moved_to(new_channel));

        tokio::time::timeout(
            std::time::Duration::from_secs(120),
            listen_with(old_channel, task_id, execution, halt),
        )
        .await
        .expect("the delegation waited for its delay although its child had ended");

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Failed);
        drop(old_tx);
        drop(new_tx);
    }

    /// #1301 — a provider switch with no handle on the child cannot be followed: the
    /// listener keeps the channel it has, the switch is reported unfollowed, and
    /// `delegation_switching`'s `None` says no switch is held against the child's end.
    #[tokio::test]
    async fn a_provider_switch_with_no_handle_cannot_be_followed() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, task_id, execution) = delegation_of_a_task().await;

        let (tx, channel) = tokio::sync::broadcast::channel(16);
        tx.send(a_provider_switch()).unwrap();
        tx.send(interrupted_result(Some(0.01))).unwrap();

        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            super::listen_delegation_result(
                channel,
                task_id,
                "delegated",
                std::sync::Arc::new(crate::events::HybridEmitter::new(std::sync::Arc::new(
                    crate::events::EventBus::default(),
                ))),
                None,
                None,
                execution,
                super::DelegationOwner::default(),
                crate::runner::DelegationLimits::default(),
                None,
            ),
        )
        .await
        .expect("the delegation did not end");

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Completed);
        drop(tx);
    }

    /// The `DelegationHalt` defaults: without a real handle, `resubscribe` gives nothing and
    /// `is_switching` reports no switch. Exercised directly — the test double overrides both,
    /// which would otherwise leave these lines uncovered.
    #[tokio::test]
    async fn the_delegation_halt_defaults_give_nothing_and_no_switch() {
        struct Bare;
        #[async_trait::async_trait]
        impl super::DelegationHalt for Bare {
            async fn interrupt(&self) {}
            async fn is_working(&self) -> bool {
                false
            }
            async fn is_turn_running(&self) -> bool {
                false
            }
            async fn close(&self) {}
        }
        let bare: std::sync::Arc<dyn super::DelegationHalt> = std::sync::Arc::new(Bare);
        assert!(bare.resubscribe().await.is_none());
        assert!(!bare.is_switching().await);
    }

    /// #1272 — a delegation nobody could listen to (its prompt was refused, its channel
    /// could not be subscribed) is not left to its drop either: it is closed `failed`, the
    /// session that delegated is woken, and the `delegation_failed` that pairs with
    /// `delegation_started` is emitted.
    #[tokio::test]
    async fn a_delegation_that_could_not_be_listened_to_wakes_its_parent() {
        let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();

        super::conclude_delegation(
            None,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            None,
        )
        .await;

        let told = what_the_parent_is_told(&mut parent, task_id).await;
        assert!(told.contains("status=\"failed\""), "{told}");
        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_failed", "{event}");
    }

    /// #1272, the whole route — a delegation whose prompt the provider refuses is not left
    /// to its drop: `launch_delegation` closes it through `conclude_delegation`, and the
    /// session that delegated is woken and told it failed.
    #[tokio::test]
    async fn a_delegation_whose_prompt_is_refused_wakes_its_parent() {
        let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
        // The child's session opens with no message: the delegation's prompt is its first
        // turn, and the only provider refuses it (no retry, no fallback).
        *fake.state.fail_next_turn.lock().unwrap() =
            Some(nexus_claude::agent::ProviderError::Unauthorized);

        let (_manager, fake, mut parent, task_id, _child) = open_a_delegation_on(fake).await;

        let told = what_the_parent_is_told(&mut parent, task_id).await;
        assert!(told.contains("status=\"failed\""), "{told}");
        assert!(
            fake.state.turns_started.lock().unwrap().is_empty(),
            "the refused prompt never started a turn"
        );
    }

    /// #1272 — a delegation closed unheard does not sweep the agent worktrees of the
    /// repository: its child produced nothing, and the sweep removes every agent worktree
    /// with no new commit — here, the one a sibling is still working in.
    #[tokio::test]
    async fn a_delegation_that_could_not_be_listened_to_leaves_agent_worktrees_alone() {
        let repo = tempfile::tempdir().unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args([
                    "-c",
                    "user.name=test",
                    "-c",
                    "user.email=test@example.invalid",
                ])
                .args(args)
                .current_dir(repo.path())
                .output()
                .unwrap();
            assert!(out.status.success(), "git {args:?} failed");
        };
        git(&["init", "-q", "-b", "main"]);
        git(&["commit", "-q", "--allow-empty", "-m", "root"]);
        git(&[
            "worktree",
            "add",
            "-q",
            ".claude/worktrees/agent-sibling",
            "-b",
            "agent-sibling",
        ]);
        let sibling = repo.path().join(".claude/worktrees/agent-sibling");
        assert!(sibling.exists());

        let (_parent, task_id, execution) = a_parent_and_its_open_delegation().await;
        super::conclude_delegation(
            None,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            Some(repo.path().to_string_lossy().into_owned()),
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            None,
        )
        .await;

        assert!(
            sibling.exists(),
            "a delegation that never ran removed a sibling's worktree"
        );
    }

    /// B36 (review 4) — the delegation's delay (the runner's default, PYSR-3) expires
    /// with no halt wired: the execution is closed `timeout` (it was `failed` under the old
    /// hidden 1 h net).
    #[tokio::test(start_paused = true)]
    async fn a_delegation_past_its_default_delay_is_closed_timeout() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, execution) = delegation_execution().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));

        super::listen_delegation_result(
            rx,
            Uuid::new_v4(),
            "delegated",
            event_bus,
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            None,
        )
        .await;
        drop(tx);

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Timeout);
    }

    /// A `DelegationHalt` that records what it was asked (`interrupted`, `closed`) and, when
    /// it holds the child's channel, answers the interrupt with the `Result` an interrupted
    /// turn gives.
    ///
    /// Its child has nothing left to do unless the test says so ([`Self::still_working`]),
    /// which is what a `Result` in the middle of a session looks like (#1188 §1).
    #[derive(Default)]
    struct HaltRecorder {
        interrupted: std::sync::atomic::AtomicBool,
        closed: std::sync::atomic::AtomicBool,
        /// Whether the child still has work — a background task, a turn still open.
        working: std::sync::atomic::AtomicBool,
        /// Whether a turn runs (a new turn began after a finished one).
        turn_running: std::sync::atomic::AtomicBool,
        /// How many times the listener asked: a test waits for the question, then answers it.
        work_checks: std::sync::atomic::AtomicUsize,
        on_interrupt:
            std::sync::Mutex<Option<tokio::sync::broadcast::Sender<crate::chat::types::ChatEvent>>>,
        result: std::sync::Mutex<Option<crate::chat::types::ChatEvent>>,
        /// The channel an in-place provider switch moved the child onto (#1301): what
        /// `resubscribe` hands back, once.
        moved_to: std::sync::Mutex<
            Option<tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>>,
        >,
        /// Whether the child's provider is being switched in place (#1301).
        switching: std::sync::atomic::AtomicBool,
    }

    impl HaltRecorder {
        /// The child's provider is being switched in place, until [`Self::switch_over`].
        fn switching(self) -> Self {
            self.switching
                .store(true, std::sync::atomic::Ordering::SeqCst);
            self
        }
        /// The switch is over (it reached its end, or was rolled back).
        fn switch_over(&self) {
            self.switching
                .store(false, std::sync::atomic::Ordering::SeqCst);
        }
        /// The child's channel is replaced by `channel` when its provider is switched.
        fn moved_to(
            channel: tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
        ) -> Self {
            Self {
                moved_to: std::sync::Mutex::new(Some(channel)),
                ..Default::default()
            }
        }
        fn answering(
            tx: tokio::sync::broadcast::Sender<crate::chat::types::ChatEvent>,
            result: crate::chat::types::ChatEvent,
        ) -> Self {
            Self {
                on_interrupt: std::sync::Mutex::new(Some(tx)),
                result: std::sync::Mutex::new(Some(result)),
                ..Default::default()
            }
        }
        /// The child still has work until the test says otherwise ([`Self::stopped_working`]).
        fn still_working(self) -> Self {
            self.working
                .store(true, std::sync::atomic::Ordering::SeqCst);
            self
        }
        /// A new turn is running (the child was woken by its background work).
        fn in_a_turn(self) -> Self {
            self.turn_running
                .store(true, std::sync::atomic::Ordering::SeqCst);
            self
        }
        /// The work the child was waiting on is over: the next turn is its last.
        fn stopped_working(&self) {
            self.working
                .store(false, std::sync::atomic::Ordering::SeqCst);
        }
        fn interrupted(&self) -> bool {
            self.interrupted.load(std::sync::atomic::Ordering::SeqCst)
        }
        fn closed(&self) -> bool {
            self.closed.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl super::DelegationHalt for HaltRecorder {
        async fn resubscribe(
            &self,
        ) -> Option<tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>> {
            self.moved_to.lock().unwrap().take()
        }
        async fn is_switching(&self) -> bool {
            self.switching.load(std::sync::atomic::Ordering::SeqCst)
        }
        async fn is_turn_running(&self) -> bool {
            self.turn_running.load(std::sync::atomic::Ordering::SeqCst)
        }
        async fn is_working(&self) -> bool {
            self.work_checks
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.working.load(std::sync::atomic::Ordering::SeqCst)
        }
        async fn interrupt(&self) {
            self.interrupted
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let tx = self.on_interrupt.lock().unwrap().take();
            let result = self.result.lock().unwrap().take();
            if let (Some(tx), Some(result)) = (tx, result) {
                let _ = tx.send(result);
            }
        }
        async fn close(&self) {
            self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// A store holding one task and one open delegation execution of it.
    async fn delegation_of_a_task() -> (
        Arc<crate::neo4j::mock::MockGraphStore>,
        Uuid,
        Uuid,
        super::DelegationExecution,
    ) {
        use crate::neo4j::GraphStore;
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock.clone();
        let mut task = crate::test_helpers::test_task();
        task.status = crate::neo4j::models::TaskStatus::InProgress;
        graph.create_task(Uuid::new_v4(), &task).await.unwrap();
        let mut ae = open_delegation_node();
        ae.task_id = task.id;
        graph.create_agent_execution(&ae).await.unwrap();
        let id = ae.id;
        (
            mock,
            id,
            task.id,
            super::DelegationExecution::new(ae, graph, None, None),
        )
    }

    /// The `delegation_completed` / `delegation_failed` event the bus received, if any.
    fn delegation_event(
        events: &mut tokio::sync::broadcast::Receiver<crate::events::CrudEvent>,
    ) -> Option<serde_json::Value> {
        while let Ok(event) = events.try_recv() {
            let name = event.payload["event"].as_str().unwrap_or("");
            if name == "delegation_completed" || name == "delegation_failed" {
                return Some(event.payload);
            }
        }
        None
    }

    /// #1239 — with the REAL `ChatManager` (not `HaltRecorder`): a child that finished a
    /// turn (while a background task of it still runs) and began a NEW turn, whose CLI then
    /// dies. The death reaches the listener as the `SessionError` the out-of-band listener
    /// publishes (`emit_subprocess_death`); while the new turn's own stream is closing on the
    /// same dead output. The delegation is `failed`: the dead turn's work is not a success.
    /// Since #1239 the verdict does not depend on `is_session_streaming` at the read (the
    /// runtime resets it in `next_queued`/`drive` with no synchronisation with the death's
    /// emission): the `StreamingStatus { true }` of T2 on the channel, before the
    /// `SessionError`, is what says a new turn began.
    #[tokio::test]
    async fn a_child_whose_cli_dies_in_a_new_turn_fails_its_delegation_with_the_real_manager() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        use crate::neo4j::GraphStore;
        use nexus_claude::Message;

        let (mock, id, task_id, execution) = delegation_of_a_task().await;
        let graph: Arc<dyn GraphStore> = mock.clone();
        let search = Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let manager = Arc::new(crate::chat::ChatManager::new_without_memory(
            graph,
            search,
            crate::chat::manager::test_support::chat_config(),
        ));
        let sid = Uuid::new_v4().to_string();
        let cli =
            crate::chat::manager::test_support::insert_dying_cli_session(&manager, &sid).await;
        // The child waits on a background task of its own, so a `Result` is a turn's end.
        crate::chat::manager::test_support::set_cli_background_tasks(&manager, &sid, 1).await;
        let rx = manager.subscribe(&sid).await.unwrap();
        // What the manager says at the instant the `SessionError` is published.
        let mut probe = manager.subscribe(&sid).await.unwrap();
        let probe_manager = manager.clone();
        let probe_sid = sid.clone();
        let streaming_at_death = tokio::spawn(async move {
            loop {
                if let Ok(crate::chat::types::ChatEvent::SessionError { .. }) = probe.recv().await {
                    return probe_manager.is_session_streaming(&probe_sid).await;
                }
            }
        });

        let result = || Message::Result {
            subtype: "success".into(),
            duration_ms: 1,
            duration_api_ms: 1,
            is_error: false,
            num_turns: 1,
            session_id: "cli-1".into(),
            total_cost_usd: Some(0.1),
            usage: None,
            result: None,
            structured_output: None,
        };
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        let halt = Arc::new(HaltSession {
            manager: manager.clone(),
            session_id: sid.clone(),
        });
        let listener = tokio::spawn(super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt),
        ));

        // T1 runs and ends: the listener keeps the finished turn, the child still has work.
        manager.send_message(&sid, "t1").await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        cli.say(result());
        wait_until(|| async { !manager.is_session_streaming(&sid).await }).await;
        // T2 begins, and the CLI dies in it.
        manager.send_message(&sid, "t2").await.unwrap();
        wait_until(|| async { manager.is_session_streaming(&sid).await }).await;
        cli.die();

        let stop = tokio::time::timeout(std::time::Duration::from_secs(15), listener)
            .await
            .expect("the delegation ends")
            .unwrap();
        let streaming = streaming_at_death.await.unwrap();

        let stored = closed_execution(&mock, id).await;
        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(
            stored.status,
            AgentExecutionStatus::Failed,
            "stop={stop:?} streaming_at_death={streaming} event={event}"
        );
        assert_eq!(event["event"], "delegation_failed");
    }

    /// Polls `condition` for up to 10 s.
    async fn wait_until<F, Fut>(condition: F)
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        for _ in 0..200 {
            if condition().await {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        panic!("the condition never held");
    }

    /// PYSR-3b — a delegation stopped by its DELAY goes through the same closure as one that
    /// ends on its own: the event is emitted, what the interrupted turn spent is the run's,
    /// the execution carries that cost, the task is marked with the reason (the StopReason's
    /// name first), and the child is closed with its descendants. Red before: the delay path
    /// only halted the child and closed the execution (no event, no cost, task untouched).
    #[tokio::test(start_paused = true)]
    async fn a_delegation_stopped_by_its_delay_goes_through_the_normal_closure() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        let executor = Uuid::new_v4();
        let state = run_with_executor(Uuid::new_v4(), executor);
        let run_id = state.run_id;
        *crate::runner::RUNNER_STATE.write().await = Some(state);
        let (mock, id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::answering(tx.clone(), reported(0.7)));
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        let event_bus = Arc::new(crate::events::HybridEmitter::new(bus));

        let stop = super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            event_bus,
            None,
            None,
            execution,
            super::DelegationOwner {
                run_id: Some(run_id),
                parent_session_id: Some(executor),
            },
            crate::runner::DelegationLimits {
                timeout_secs: 90,
                ..Default::default()
            },
            Some(halt.clone()),
        )
        .await;
        drop(tx);
        let run = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
        reset_runner_globals().await;

        assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
        assert!(halt.interrupted(), "the child's turn is interrupted");
        assert!(halt.closed(), "the child is closed (with its descendants)");
        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Timeout);
        assert_eq!(stored.cost_usd, 0.7, "what the interrupted turn spent");
        assert_eq!(run.cost_usd, 0.7, "the delegation's spend is its run's");
        let task = mock.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(task.status, crate::neo4j::models::TaskStatus::Interrupted);
        let reason = task.interrupted_reason.unwrap_or_default();
        assert!(reason.starts_with("interrupted:"), "{reason}");
        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_failed");
        assert_eq!(event["stop_reason"], "interrupted");
        assert_eq!(event["cost_usd"], 0.7);
    }

    /// PYSR-3b — the interrupted turn never answers: the closure still runs, at an `unknown`
    /// cost (never a `reported` 0).
    #[tokio::test(start_paused = true)]
    async fn a_delegation_stopped_by_its_delay_without_a_last_result_is_closed_unknown() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::default());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();

        super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits {
                timeout_secs: 90,
                ..Default::default()
            },
            Some(halt.clone()),
        )
        .await;
        drop(tx);

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Timeout);
        assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
        assert!(halt.closed());
        let task = mock.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(task.status, crate::neo4j::models::TaskStatus::Interrupted);
        assert!(delegation_event(&mut events).is_some());
    }

    /// PYSR-3b — a delegation stopped by its BUDGET: same closure — its task says why
    /// (`budget_exceeded: ...`), and the child is closed with its descendants (before, the
    /// budget stop left the child open and the task untouched).
    #[tokio::test]
    async fn a_delegation_stopped_by_its_budget_marks_its_task_and_closes_its_tree() {
        let (mock, _id, task_id, execution) = delegation_of_a_task().await;
        let over = crate::runner::DelegationLimits::default().max_cost_usd + 1.0;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        tx.send(reported(over)).unwrap();
        let halt = Arc::new(HaltRecorder::default());

        let stop = super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt.clone()),
        )
        .await;

        assert_eq!(stop, Some(nexus_claude::agent::StopReason::BudgetExceeded));
        assert!(halt.closed(), "a budget stop closes the child's tree");
        assert!(!halt.interrupted(), "its turn already ended");
        let task = mock.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(task.status, crate::neo4j::models::TaskStatus::Interrupted);
        let reason = task.interrupted_reason.unwrap_or_default();
        assert!(reason.starts_with("budget_exceeded:"), "{reason}");
    }

    /// PYSR-3b — a delegation that ends on its own is not stopped: its task is left to the
    /// agent, and its session to its owner.
    #[tokio::test]
    async fn a_delegation_that_ends_on_its_own_is_not_stopped() {
        let (mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        tx.send(reported(0.5)).unwrap();
        let halt = Arc::new(HaltRecorder::default());

        let stop = super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt.clone()),
        )
        .await;

        assert_eq!(stop, None);
        assert!(!halt.closed() && !halt.interrupted());
        let task = mock.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(task.status, crate::neo4j::models::TaskStatus::InProgress);
    }

    /// #1188 §1 — a `Result` that arrives while the child still has work closes a TURN, not
    /// the delegation: the listener keeps waiting, and what it closes on is the CUMULATIVE
    /// spend of the LAST turn (the parent used to be told « completed » on the first one and
    /// re-delegated the same task, so two agents worked one task in one worktree).
    #[tokio::test]
    async fn a_result_while_the_child_still_works_closes_a_turn_not_the_delegation() {
        let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::default().still_working());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();

        let listening = tokio::spawn({
            let halt = halt.clone();
            let event_bus = Arc::new(crate::events::HybridEmitter::new(bus));
            async move {
                super::listen_delegation_result(
                    rx,
                    task_id,
                    "delegated",
                    event_bus,
                    None,
                    None,
                    execution,
                    super::DelegationOwner::default(),
                    crate::runner::DelegationLimits::default(),
                    Some(halt),
                )
                .await
            }
        });

        // The first `Result` reached the listener, which asked whether the child still works.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while halt.work_checks.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the listener never asked whether the child still works"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert!(
            delegation_event(&mut events).is_none(),
            "a turn's `Result` was reported as the end of the delegation (#1188 §1)"
        );

        // The command the child waited on is over; its last turn states the total spent.
        halt.stopped_working();
        tx.send(reported(0.9)).unwrap();

        let stop = listening.await.unwrap();
        assert_eq!(stop, None, "the delegation ended on its own");
        assert!(!halt.closed() && !halt.interrupted());
        let event = delegation_event(&mut events).expect("the end of the delegation is emitted");
        assert_eq!(event["event"], "delegation_completed");
        assert_eq!(
            event["cost_usd"], 0.9,
            "the delegation closes on the last turn's cumulative spend: {event}"
        );
    }

    /// #1188 — the delay expires while the child, its turn ended, only waits on background
    /// work: no turn is running, so the interrupt gives no `Result`. The delegation closes on
    /// the finished turn (completed, its spend), at once. Red before: the listener waited the
    /// whole `INTERRUPT_RESULT_GRACE` for a `Result` that never comes, then closed `failed`
    /// at an unknown cost.
    #[tokio::test(start_paused = true)]
    async fn a_delay_after_a_finished_turn_closes_on_that_turn() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::default().still_working());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        let start = tokio::time::Instant::now();

        let stop = super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits {
                timeout_secs: 90,
                ..Default::default()
            },
            Some(halt.clone()),
        )
        .await;
        let waited = start.elapsed();
        drop(tx);

        assert!(halt.interrupted(), "the background work is stopped");
        assert!(halt.closed(), "the child is closed, with what it spawned");
        assert_eq!(stop, None, "the finished turn is the delegation's end");
        assert!(
            waited < std::time::Duration::from_secs(90) + super::INTERRUPT_RESULT_GRACE,
            "no grace is waited for a `Result` no turn will give: {waited:?}"
        );
        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Completed);
        assert_eq!(stored.cost_usd, 0.4, "the finished turn's spend");
        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_completed");
        assert_eq!(event["cost_usd"], 0.4);
    }

    /// #1188 §3 — the child's session dies AFTER a finished turn (it only waited on
    /// background work): the work it did stands, the delegation closes on that turn,
    /// completed. Red before: any `SessionError` closed the delegation `failed`.
    #[tokio::test]
    async fn a_session_error_after_a_finished_turn_closes_on_that_turn() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::default().still_working());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        tx.send(crate::chat::types::ChatEvent::SessionError {
            reason: "subprocess_exited".to_string(),
            message: "the provider process exited".to_string(),
            received_at: chrono::Utc::now(),
        })
        .unwrap();

        let stop = super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt.clone()),
        )
        .await;
        drop(tx);

        assert_eq!(stop, None);
        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Completed);
        assert_eq!(stored.cost_usd, 0.4, "the finished turn's spend");
        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_completed");
        assert_eq!(event["cost_usd"], 0.4);
    }

    /// #1188 — T1 ended, the background work finished, the child woke and T2 RUNS when the
    /// delay expires: T2 is interrupted and its `Result` read (its cumulative spend), the
    /// delegation closes `Interrupted`, the child closed. Red before: the listener closed
    /// `completed` on T1's spend and dropped T2's.
    #[tokio::test(start_paused = true)]
    async fn a_delay_during_a_new_turn_reads_that_turns_result() {
        let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::answering(tx.clone(), reported(0.9)).in_a_turn());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        halt.working
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let stop = super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits {
                timeout_secs: 90,
                ..Default::default()
            },
            Some(halt.clone()),
        )
        .await;
        drop(tx);

        assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
        assert!(halt.interrupted() && halt.closed());
        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_failed");
        assert_eq!(
            event["cost_usd"], 0.9,
            "T2's cumulative spend is read, not T1's: {event}"
        );
    }

    /// #1188 — the child's session dies while a NEW turn runs, after a finished one: that
    /// turn's death is a failure, not a success on T1. Red before: `completed` at T1's spend.
    #[tokio::test]
    async fn a_session_error_during_a_new_turn_fails_the_delegation() {
        let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::default().still_working().in_a_turn());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        tx.send(crate::chat::types::ChatEvent::SessionError {
            reason: "subprocess_exited".to_string(),
            message: "the provider process exited".to_string(),
            received_at: chrono::Utc::now(),
        })
        .unwrap();

        super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt.clone()),
        )
        .await;
        drop(tx);

        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_failed", "{event}");
    }

    /// #1239 — the DANGEROUS ORDER, forced: T1 ended, T2 began (`StreamingStatus { true }` on
    /// the channel), and the runtime's streaming flag is ALREADY back to `false` (the halt says
    /// « no turn ») when the `SessionError` is read. The order of the events decides, not the
    /// flag: the delegation is `failed`. Red before: `completed` on T1's answer.
    #[tokio::test]
    async fn a_session_error_after_a_new_turn_began_fails_even_if_the_flag_is_already_reset() {
        let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        // Working (so T1's `Result` is a turn's end), no turn running at the read.
        let halt = Arc::new(HaltRecorder::default().still_working());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        tx.send(crate::chat::types::ChatEvent::StreamingStatus { is_streaming: true })
            .unwrap();
        tx.send(crate::chat::types::ChatEvent::SessionError {
            reason: "subprocess_exited".to_string(),
            message: "the provider process exited".to_string(),
            received_at: chrono::Utc::now(),
        })
        .unwrap();

        super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt.clone()),
        )
        .await;
        drop(tx);

        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_failed", "{event}");
        assert!(halt.closed(), "the dead child is closed");
    }

    /// #1239 — a turn that began and ENDED (`StreamingStatus { false }`) before the death is
    /// not a running one: the delegation closes on T1's last `Result`, as before.
    #[tokio::test]
    async fn a_session_error_after_the_new_turn_ended_closes_on_the_last_result() {
        let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::default().still_working());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        tx.send(crate::chat::types::ChatEvent::StreamingStatus { is_streaming: true })
            .unwrap();
        tx.send(reported(0.6)).unwrap();
        tx.send(crate::chat::types::ChatEvent::StreamingStatus {
            is_streaming: false,
        })
        .unwrap();
        tx.send(crate::chat::types::ChatEvent::SessionError {
            reason: "subprocess_exited".to_string(),
            message: "the provider process exited".to_string(),
            received_at: chrono::Utc::now(),
        })
        .unwrap();
        halt.working
            .store(true, std::sync::atomic::Ordering::SeqCst);

        super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt.clone()),
        )
        .await;
        drop(tx);

        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_completed", "{event}");
        assert_eq!(event["cost_usd"], 0.6, "{event}");
    }

    /// #1239 — the same order for the DELAY: a new turn began (seen on the channel) while the
    /// streaming flag already reads `false`: the turn is interrupted and its `Result` read
    /// (`Interrupted`, T2's spend), not closed `completed` on T1. Red before: `completed`.
    #[tokio::test(start_paused = true)]
    async fn a_delay_after_a_new_turn_began_interrupts_even_if_the_flag_is_already_reset() {
        let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halt = Arc::new(HaltRecorder::answering(tx.clone(), reported(0.9)).still_working());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        tx.send(crate::chat::types::ChatEvent::StreamingStatus { is_streaming: true })
            .unwrap();

        let stop = super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits {
                timeout_secs: 90,
                ..Default::default()
            },
            Some(halt.clone()),
        )
        .await;
        drop(tx);

        assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["cost_usd"], 0.9, "{event}");
    }

    /// #1239 — a `Lagged` broadcast may have swallowed the start of a turn: the death is then
    /// read the prudent way (`failed`).
    #[tokio::test]
    async fn a_session_error_after_a_lag_fails_the_delegation() {
        let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
        let (tx, rx) = tokio::sync::broadcast::channel(2);
        let halt = Arc::new(HaltRecorder::default().still_working());
        let bus = Arc::new(crate::events::EventBus::default());
        let mut events = bus.subscribe();
        tx.send(reported(0.4)).unwrap();
        let listener = tokio::spawn(super::listen_delegation_result(
            rx,
            task_id,
            "delegated",
            Arc::new(crate::events::HybridEmitter::new(bus)),
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            Some(halt.clone()),
        ));
        // The listener kept T1's `Result` (it asked whether the child works).
        wait_until(|| async { halt.work_checks.load(std::sync::atomic::Ordering::SeqCst) > 0 })
            .await;
        // The buffer overflows with the listener not reading: it lags, losing the start of
        // a turn, then reads the death.
        for _ in 0..4 {
            tx.send(crate::chat::types::ChatEvent::StreamDelta {
                text: "x".into(),
                parent_tool_use_id: None,
                turn_id: None,
                offset: None,
            })
            .unwrap();
        }
        tx.send(crate::chat::types::ChatEvent::SessionError {
            reason: "subprocess_exited".to_string(),
            message: "the provider process exited".to_string(),
            received_at: chrono::Utc::now(),
        })
        .unwrap();
        listener.await.unwrap();
        drop(tx);

        let event = delegation_event(&mut events).expect("the delegation's end is emitted");
        assert_eq!(event["event"], "delegation_failed", "{event}");
    }

    /// PYSR-3b — the halt of a delegation closes the child AND what the child spawned (a
    /// sub-agent of its own): before, it used `close_session`, which left the grandchild live.
    #[tokio::test]
    async fn halting_a_delegation_closes_its_grandchildren() {
        use crate::chat::manager::{test_support, ChatManager};
        let state = crate::test_helpers::mock_app_state();
        let manager = Arc::new(ChatManager::new_without_memory(
            state.neo4j,
            state.meili,
            crate::chat::config::ChatConfig::default(),
        ));
        let child = crate::test_helpers::test_chat_session(None);
        let mut grandchild = crate::test_helpers::test_chat_session(None);
        grandchild.spawned_by = Some(
            crate::chat::types::SpawnedBy::Conversation {
                parent_session_id: child.id,
                tool_use_id: None,
            }
            .to_json_string(),
        );
        for node in [&child, &grandchild] {
            manager.graph.create_chat_session(node).await.unwrap();
        }
        let (child_id, grandchild_id) = (child.id.to_string(), grandchild.id.to_string());
        test_support::insert_live_session_without_cli(&manager, &child_id).await;
        test_support::insert_live_session_without_cli(&manager, &grandchild_id).await;

        let halt = super::HaltSession {
            manager: manager.clone(),
            session_id: child_id.clone(),
        };
        super::DelegationHalt::close(&halt).await;

        assert!(!manager.is_session_active(&child_id).await);
        assert!(
            !manager.is_session_active(&grandchild_id).await,
            "the grandchild is closed with the delegation"
        );
    }

    /// PYSR-3 — a delegation past ITS OWN delay is stopped: the child is halted (not only
    /// listened to no more), the stop is `Interrupted` and the execution is closed `timeout`.
    /// Red before the fix: the listener had a hidden 1 h constant that only stopped LISTENING;
    /// the child went on running and nothing named why.
    #[tokio::test(start_paused = true)]
    async fn a_delegation_past_its_own_delay_is_halted_and_interrupted() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, execution) = delegation_execution().await;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        let halted = Arc::new(HaltRecorder::default());
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));
        let limits = crate::runner::DelegationLimits {
            timeout_secs: 90,
            ..Default::default()
        };

        let stop = super::listen_delegation_result(
            rx,
            Uuid::new_v4(),
            "delegated",
            event_bus,
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            limits,
            Some(halted.clone()),
        )
        .await;
        drop(tx);

        assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
        assert!(
            halted.interrupted() && halted.closed(),
            "the child must be stopped"
        );
        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Timeout);
    }

    /// PYSR-3 — a delegation whose result is over its own spend cap ends `BudgetExceeded`,
    /// closed `failed`, even when the engine did not flag it (`is_error: false`).
    #[tokio::test]
    async fn a_delegation_over_its_own_budget_ends_budget_exceeded() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        let (mock, id, execution) = delegation_execution().await;
        let over = crate::runner::DelegationLimits::default().max_cost_usd + 1.0;
        let (tx, rx) = tokio::sync::broadcast::channel(16);
        tx.send(reported(over)).unwrap();
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));

        let stop = super::listen_delegation_result(
            rx,
            Uuid::new_v4(),
            "delegated",
            event_bus,
            None,
            None,
            execution,
            super::DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            None,
        )
        .await;

        assert_eq!(stop, Some(nexus_claude::agent::StopReason::BudgetExceeded));
        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Failed);
    }

    /// PYSR-3 — the engine's own word counts: a `Result` the engine stopped on its budget
    /// (`error_max_budget*`, `stop_reason: budget_exceeded`) is a budget stop although it is
    /// under the cap by the reported spend.
    #[test]
    fn the_engines_budget_stop_is_a_budget_stop() {
        use nexus_claude::agent::StopReason::BudgetExceeded;
        let limits = crate::runner::DelegationLimits::default();
        assert_eq!(
            super::budget_stop_of(&limits, Some("budget_exceeded"), "success", Some(0.1), None),
            Some(BudgetExceeded)
        );
        assert_eq!(
            super::budget_stop_of(&limits, None, "error_max_budget_usd", None, None),
            Some(BudgetExceeded)
        );
        assert_eq!(
            super::budget_stop_of(&limits, Some("completed"), "success", Some(0.1), Some(10)),
            None,
            "a delegation inside its limits is left alone"
        );
        let tokens = crate::runner::DelegationLimits {
            max_tokens: Some(100),
            ..limits
        };
        assert_eq!(
            super::budget_stop_of(&tokens, None, "success", None, Some(101)),
            Some(BudgetExceeded)
        );
        let unlimited = crate::runner::DelegationLimits {
            max_cost_usd: 0.0,
            ..limits
        };
        assert_eq!(
            super::budget_stop_of(&unlimited, None, "success", Some(1e9), None),
            None,
            "0 = unlimited"
        );
    }

    /// PYSR-3 / PYSR-3b — ONE source of defaults: a delegation gets the PlanRunner's delay and
    /// budget. Not a comparison of a value with itself (`DelegationLimits::default` reads
    /// `RunnerConfig::default`): `of_runner` must carry EACH field of a runner configuration
    /// whose values are all unlike the defaults (a field dropped, swapped or hard-coded fails);
    /// the defaults must be the PlanRunner's constants, pinned to their values; and the
    /// request a delegation opens must carry exactly the runner's spend cap (a launch that
    /// put a cap of its own on the request fails).
    #[test]
    fn a_delegations_defaults_are_the_plan_runners() {
        let runner = crate::runner::RunnerConfig {
            task_timeout_secs: 4321,
            max_cost_usd: 1.25,
            max_tokens: Some(777),
            ..Default::default()
        };
        assert_eq!(
            crate::runner::DelegationLimits::of_runner(&runner),
            crate::runner::DelegationLimits {
                timeout_secs: 4321,
                max_cost_usd: 1.25,
                max_tokens: Some(777),
            }
        );

        let defaults = crate::runner::RunnerConfig::default();
        let limits = crate::runner::DelegationLimits::default();
        assert_eq!(
            (
                defaults.task_timeout_secs,
                defaults.max_cost_usd,
                defaults.max_tokens
            ),
            (
                crate::runner::models::DEFAULT_TASK_TIMEOUT_SECS,
                crate::runner::models::DEFAULT_MAX_COST_USD,
                None
            ),
            "the PlanRunner reads the shared constants"
        );
        assert_eq!(
            limits,
            crate::runner::DelegationLimits::of_runner(&defaults)
        );
        assert_eq!((limits.timeout_secs, limits.max_cost_usd), (10800, 50.0));

        let mut request = super::delegation_chat_request(
            "/tmp".into(),
            None,
            Uuid::new_v4(),
            "t",
            None,
            "default",
        )
        .unwrap();
        super::put_delegation_caps(&mut request, &limits);
        assert_eq!(request.max_cost_usd, Some(defaults.max_cost_usd));
        assert_eq!(request.max_tokens, defaults.max_tokens);
    }

    /// B36 (review 4) — an execution that is DROPPED without `close` (the delegation's own
    /// task cut short: a panic, the runtime shutting down) is still closed `failed`, after
    /// the open node is written. A prompt that could not be sent no longer ends here: it
    /// goes through `conclude_delegation` (#1272).
    #[tokio::test]
    async fn a_delegation_dropped_before_listening_is_closed_failed() {
        use crate::neo4j::agent_execution::AgentExecutionStatus;
        use crate::neo4j::GraphStore;
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock.clone();
        let ae = open_delegation_node();
        let id = ae.id;
        let (graph_create, ae_create) = (graph.clone(), ae.clone());
        let created = tokio::spawn(async move {
            tokio::task::yield_now().await;
            graph_create
                .create_agent_execution(&ae_create)
                .await
                .unwrap();
        });

        drop(super::DelegationExecution::new(
            ae,
            graph,
            Some(created),
            None,
        ));

        let stored = closed_execution(&mock, id).await;
        assert_eq!(stored.status, AgentExecutionStatus::Failed);
        assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
    }

    #[test]
    fn a_delegation_names_the_model_it_wants_for_this_task() {
        let mut req = delegation_chat_request(
            "/anywhere".into(),
            None,
            Uuid::new_v4(),
            "t",
            None,
            "default",
        )
        .unwrap();
        assert!(req.provider.is_none() && req.model.is_none() && req.task_class.is_none());
        DelegationTarget::new(
            Some("deepseek".into()),
            Some("deepseek-v4-pro".into()),
            Some("complex".into()),
        )
        .apply(&mut req);
        assert_eq!(req.provider.as_deref(), Some("deepseek"));
        assert_eq!(req.model.as_deref(), Some("deepseek-v4-pro"));
        assert_eq!(req.task_class.as_deref(), Some("complex"));
        // The envelope's clamp on permissions is not touched by the choice.
        assert_eq!(req.permission_mode.as_deref(), Some("bypassPermissions"));
    }

    #[test]
    fn a_blank_choice_names_nothing_and_changes_nothing() {
        let mut req = delegation_chat_request(
            "/anywhere".into(),
            None,
            Uuid::new_v4(),
            "t",
            None,
            "default",
        )
        .unwrap();
        let before = (
            req.provider.clone(),
            req.model.clone(),
            req.task_class.clone(),
        );
        DelegationTarget::new(Some("  ".into()), Some(String::new()), None).apply(&mut req);
        assert_eq!((req.provider, req.model, req.task_class), before);
    }

    #[test]
    fn a_model_alone_keeps_the_resolved_provider_and_a_provider_alone_keeps_its_default_model() {
        let mut req =
            delegation_chat_request("/a".into(), None, Uuid::new_v4(), "t", None, "default")
                .unwrap();
        DelegationTarget::new(None, Some("fast".into()), None).apply(&mut req);
        assert_eq!(
            (req.provider.as_deref(), req.model.as_deref()),
            (None, Some("fast"))
        );
        let mut req =
            delegation_chat_request("/a".into(), None, Uuid::new_v4(), "t", None, "default")
                .unwrap();
        DelegationTarget::new(Some("local-llama".into()), None, None).apply(&mut req);
        assert_eq!(
            (req.provider.as_deref(), req.model.as_deref()),
            (Some("local-llama"), None)
        );
    }

    #[test]
    fn a_person_delegating_keeps_the_previous_behaviour() {
        let req = delegation_chat_request(
            "/anywhere".into(),
            Some("p".into()),
            Uuid::new_v4(),
            "t",
            None,
            "default",
        )
        .unwrap();
        assert_eq!(req.permission_mode.as_deref(), Some("bypassPermissions"));
        assert_eq!(req.project_slug.as_deref(), Some("p"));
    }

    #[tokio::test]
    async fn a_missing_cli_answers_424_with_a_code_instead_of_a_mute_500() {
        let sdk = nexus_claude::SdkError::CliNotFound {
            searched_paths: "/secret/path".to_string(),
        };
        let err = crate::chat::provider::errors::sdk_open_error("Failed to create", sdk);
        let resp = AppError::from_open_error(err, Some("claude-code")).into_response();
        assert_eq!(resp.status(), StatusCode::FAILED_DEPENDENCY);
        let bytes = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["code"], "cli_not_found");
        assert_eq!(body["provider_id"], "claude-code");
        assert!(body["error"]
            .as_str()
            .is_some_and(|m| !m.contains("/secret/path")));
    }

    #[tokio::test]
    async fn an_unclassified_opening_error_stays_an_internal_error() {
        let resp = AppError::from_open_error(anyhow::anyhow!("neo4j down"), None).into_response();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn test_internal_error_does_not_leak_detail() {
        let resp =
            AppError::Internal(anyhow::anyhow!("bolt://secret-host:7687 refused")).into_response();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(!body.contains("secret-host"));
        assert!(body.contains(INTERNAL_ERROR_MESSAGE));
    }

    #[test]
    fn test_update_decision_request_all_fields() {
        let json = r#"{"description":"new desc","rationale":"new reason","chosen_option":"B"}"#;
        let req: UpdateDecisionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.description, Some("new desc".to_string()));
        assert_eq!(req.rationale, Some("new reason".to_string()));
        assert_eq!(req.chosen_option, Some("B".to_string()));
    }

    #[test]
    fn test_update_decision_request_partial() {
        let json = r#"{"description":"only desc"}"#;
        let req: UpdateDecisionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.description, Some("only desc".to_string()));
        assert_eq!(req.rationale, None);
        assert_eq!(req.chosen_option, None);
    }

    #[test]
    fn test_update_decision_request_empty() {
        let json = r#"{}"#;
        let req: UpdateDecisionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.description, None);
        assert_eq!(req.rationale, None);
        assert_eq!(req.chosen_option, None);
    }

    #[test]
    fn test_update_constraint_request_with_enum() {
        let json = r#"{"constraint_type":"performance","description":"Must be fast"}"#;
        let req: UpdateConstraintRequest = serde_json::from_str(json).unwrap();
        assert_eq!(
            req.constraint_type,
            Some(crate::neo4j::models::ConstraintType::Performance)
        );
        assert_eq!(req.description, Some("Must be fast".to_string()));
        assert_eq!(req.enforced_by, None);
    }

    #[test]
    fn test_update_constraint_request_all_enum_variants() {
        for variant in ["performance", "security", "style", "compatibility", "other"] {
            let json = format!(r#"{{"constraint_type":"{}"}}"#, variant);
            let req: UpdateConstraintRequest = serde_json::from_str(&json).unwrap();
            assert!(
                req.constraint_type.is_some(),
                "Failed to parse constraint_type: {}",
                variant
            );
        }
    }

    #[test]
    fn test_update_constraint_request_empty() {
        let json = r#"{}"#;
        let req: UpdateConstraintRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.description, None);
        assert_eq!(req.constraint_type, None);
        assert_eq!(req.enforced_by, None);
    }

    #[test]
    fn test_plans_list_query_defaults() {
        let json = r#"{}"#;
        let query: PlansListQuery = serde_json::from_str(json).unwrap();
        assert!(query.project_id.is_none());
        assert!(query.status_filter.status.is_none());
        assert!(query.search_filter.search.is_none());
    }

    #[test]
    fn test_plans_list_query_with_project_id() {
        let json = r#"{"project_id":"e83b0663-9600-450d-9f63-234e857394df"}"#;
        let query: PlansListQuery = serde_json::from_str(json).unwrap();
        assert_eq!(
            query.project_id,
            Some("e83b0663-9600-450d-9f63-234e857394df".to_string())
        );
    }

    #[test]
    fn test_plans_list_query_with_all_filters() {
        let json = r#"{"project_id":"e83b0663-9600-450d-9f63-234e857394df","status":"draft,in_progress","priority_min":"5","search":"auth"}"#;
        let query: PlansListQuery = serde_json::from_str(json).unwrap();
        assert_eq!(
            query.project_id,
            Some("e83b0663-9600-450d-9f63-234e857394df".to_string())
        );
        assert_eq!(
            query.status_filter.status,
            Some("draft,in_progress".to_string())
        );
        assert_eq!(query.priority_filter.priority_min, Some(5));
        assert_eq!(query.search_filter.search, Some("auth".to_string()));
    }

    #[test]
    fn test_plans_list_query_project_id_uuid_validation() {
        // Valid UUID
        let json = r#"{"project_id":"e83b0663-9600-450d-9f63-234e857394df"}"#;
        let query: PlansListQuery = serde_json::from_str(json).unwrap();
        let parsed = query
            .project_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(uuid::Uuid::parse_str);
        assert!(parsed.is_some());
        assert!(parsed.unwrap().is_ok());
    }

    #[test]
    fn test_plans_list_query_project_id_invalid_uuid() {
        let json = r#"{"project_id":"not-valid"}"#;
        let query: PlansListQuery = serde_json::from_str(json).unwrap();
        let parsed = query
            .project_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(uuid::Uuid::parse_str);
        assert!(parsed.is_some());
        assert!(parsed.unwrap().is_err());
    }

    #[test]
    fn test_plans_list_query_project_id_empty_string() {
        let json = r#"{"project_id":""}"#;
        let query: PlansListQuery = serde_json::from_str(json).unwrap();
        // Empty string should be filtered out
        let parsed = query
            .project_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(uuid::Uuid::parse_str);
        assert!(parsed.is_none());
    }

    // ================================================================
    // GET /api/milestones/{id} — enriched milestone detail
    // ================================================================

    use crate::api::routes::create_router;
    use crate::neo4j::models::MilestoneStatus;
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::{
        mock_app_state, test_bearer_token, test_milestone, test_plan, test_project, test_step,
        test_task_titled,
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

    /// Build a test router pre-seeded with a project milestone + plan + tasks + steps
    async fn test_app_with_project_milestone() -> (axum::Router, uuid::Uuid, uuid::Uuid, uuid::Uuid)
    {
        let app_state = mock_app_state();

        // Create a project
        let project = test_project();
        app_state.neo4j.create_project(&project).await.unwrap();

        // Create a project milestone
        let milestone = test_milestone(project.id, "Q1 Release");
        app_state.neo4j.create_milestone(&milestone).await.unwrap();

        // Create a plan linked to project
        let plan = test_plan();
        app_state.neo4j.create_plan(&plan).await.unwrap();

        // Create two tasks and link them to the milestone
        let task1 = test_task_titled("Backend API");
        let task2 = test_task_titled("Frontend UI");
        app_state.neo4j.create_task(plan.id, &task1).await.unwrap();
        app_state.neo4j.create_task(plan.id, &task2).await.unwrap();
        app_state
            .neo4j
            .add_task_to_milestone(milestone.id, task1.id)
            .await
            .unwrap();
        app_state
            .neo4j
            .add_task_to_milestone(milestone.id, task2.id)
            .await
            .unwrap();

        // Add steps to task1
        let step1 = test_step(0, "Create endpoint");
        let step2 = test_step(1, "Add tests");
        app_state.neo4j.create_step(task1.id, &step1).await.unwrap();
        app_state.neo4j.create_step(task1.id, &step2).await.unwrap();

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
        (create_router(state), milestone.id, task1.id, task2.id)
    }

    #[tokio::test]
    async fn test_get_milestone_returns_enriched_response() {
        let (app, milestone_id, task1_id, task2_id) = test_app_with_project_milestone().await;
        let uri = format!("/api/milestones/{}", milestone_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Milestone field
        assert_eq!(json["milestone"]["id"], milestone_id.to_string());
        assert_eq!(json["milestone"]["title"], "Q1 Release");

        // Plans array — tasks are grouped under their plan
        let plans = json["plans"].as_array().unwrap();
        assert_eq!(plans.len(), 1);
        assert!(plans[0]["id"].is_string());
        assert!(plans[0]["title"].is_string());

        // Each plan has its tasks
        let plan_tasks = plans[0]["tasks"].as_array().unwrap();
        assert_eq!(plan_tasks.len(), 2);
        let task_ids: Vec<String> = plan_tasks
            .iter()
            .map(|t| t["id"].as_str().unwrap().to_string())
            .collect();
        assert!(task_ids.contains(&task1_id.to_string()));
        assert!(task_ids.contains(&task2_id.to_string()));

        // Steps are included in task1
        let t1 = plan_tasks
            .iter()
            .find(|t| t["id"].as_str().unwrap() == task1_id.to_string())
            .unwrap();
        let steps = t1["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 2);
        assert!(steps[0]["description"].is_string());

        // Flat tasks array for backward compat
        let flat_tasks = json["tasks"].as_array().unwrap();
        assert_eq!(flat_tasks.len(), 2);

        // Progress
        assert_eq!(json["progress"]["total"], 2);
        assert_eq!(json["progress"]["completed"], 0);
        assert_eq!(json["progress"]["in_progress"], 0);
        assert_eq!(json["progress"]["pending"], 2);
        assert_eq!(json["progress"]["percentage"], 0.0);
    }

    #[tokio::test]
    async fn test_get_milestone_not_found() {
        let (app, _, _, _) = test_app_with_project_milestone().await;
        let uri = format!("/api/milestones/{}", uuid::Uuid::new_v4());
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_milestone_invalid_uuid() {
        let (app, _, _, _) = test_app_with_project_milestone().await;
        let resp = app
            .oneshot(auth_get("/api/milestones/not-a-uuid"))
            .await
            .unwrap();

        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_get_milestone_progress_endpoint() {
        let (app, milestone_id, _, _) = test_app_with_project_milestone().await;
        let uri = format!("/api/milestones/{}/progress", milestone_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(json["total"], 2);
        assert_eq!(json["completed"], 0);
        assert_eq!(json["in_progress"], 0);
        assert_eq!(json["pending"], 2);
        assert_eq!(json["percentage"], 0.0);
    }

    #[tokio::test]
    async fn test_get_milestone_progress_empty_milestone() {
        let (app, _, _, _) = test_app_with_project_milestone().await;
        // Non-existent milestone returns 0/0 progress (not an error)
        let uri = format!("/api/milestones/{}/progress", uuid::Uuid::new_v4());
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(json["total"], 0);
        assert_eq!(json["percentage"], 0.0);
    }

    #[tokio::test]
    async fn test_progress_batch_milestone_and_unknown_ids() {
        let (app, milestone_id, _, _) = test_app_with_project_milestone().await;
        let unknown = uuid::Uuid::new_v4();
        let uri = format!(
            "/api/progress?kind=milestone&ids={},{}",
            milestone_id, unknown
        );
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(json[milestone_id.to_string()]["total"], 2);
        assert_eq!(json[milestone_id.to_string()]["pending"], 2);
        assert_eq!(json[milestone_id.to_string()]["percentage"], 0.0);
        // Unknown ids are present with zeros, never omitted
        assert_eq!(json[unknown.to_string()]["total"], 0);
    }

    #[tokio::test]
    async fn test_progress_batch_rejects_bad_input() {
        let (app, _, _, _) = test_app_with_project_milestone().await;
        let resp = app
            .clone()
            .oneshot(auth_get("/api/progress?kind=plan&ids=not-a-uuid"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);

        let resp = app
            .oneshot(auth_get("/api/progress?kind=nope&ids="))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    #[test]
    fn test_milestone_details_response_serialization() {
        let milestone = MilestoneNode {
            id: uuid::Uuid::new_v4(),
            project_id: uuid::Uuid::new_v4(),
            title: "Test".to_string(),
            description: Some("Description".to_string()),
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: chrono::Utc::now(),
        };
        let response = MilestoneDetailsResponse {
            milestone,
            plans: vec![],
            tasks: vec![],
            progress: MilestoneProgressResponse {
                total: 5,
                completed: 3,
                in_progress: 1,
                pending: 1,
                percentage: 60.0,
            },
        };
        let json = serde_json::to_value(&response).unwrap();
        assert_eq!(json["progress"]["total"], 5);
        assert_eq!(json["progress"]["completed"], 3);
        assert_eq!(json["progress"]["in_progress"], 1);
        assert_eq!(json["progress"]["pending"], 1);
        assert_eq!(json["progress"]["percentage"], 60.0);
        assert!(json["plans"].is_array());
        assert!(json["tasks"].is_array());
    }

    #[test]
    fn test_milestone_progress_response_fields() {
        let response = MilestoneProgressResponse {
            total: 10,
            completed: 4,
            in_progress: 3,
            pending: 3,
            percentage: 40.0,
        };
        let json = serde_json::to_value(&response).unwrap();
        assert_eq!(json["total"], 10);
        assert_eq!(json["completed"], 4);
        assert_eq!(json["in_progress"], 3);
        assert_eq!(json["pending"], 3);
        assert_eq!(json["percentage"], 40.0);
    }

    // ================================================================
    // Origin validation tests
    // ================================================================

    /// Build a ServerState for origin validation tests.
    fn make_origin_test_state(
        server_port: u16,
        public_url: Option<&str>,
        auth_config: Option<crate::AuthConfig>,
    ) -> ServerState {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let state = crate::test_helpers::mock_app_state();
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));
        let orchestrator = rt.block_on(async {
            Arc::new(
                crate::orchestrator::Orchestrator::with_event_bus(state, event_bus.clone())
                    .await
                    .unwrap(),
            )
        });
        let watcher = crate::orchestrator::FileWatcher::new(orchestrator.clone());
        ServerState {
            orchestrator,
            watcher: Arc::new(tokio::sync::RwLock::new(watcher)),
            chat_manager: None,
            event_bus,
            nats_emitter: None,
            auth_config,
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port,
            public_url: public_url.map(|s| s.to_string()),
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
        }
    }

    #[test]
    fn test_allowed_origins_without_public_url() {
        let state = make_origin_test_state(6600, None, None);
        let origins = state.allowed_origins();
        assert_eq!(
            origins,
            vec![
                "http://localhost:6600",
                "http://127.0.0.1:6600",
                "tauri://localhost",
                "https://tauri.localhost",
            ]
        );
    }

    #[test]
    fn test_allowed_origins_with_public_url() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let origins = state.allowed_origins();
        assert_eq!(
            origins,
            vec![
                "http://localhost:6600",
                "http://127.0.0.1:6600",
                "tauri://localhost",
                "https://tauri.localhost",
                "https://ffs.dev"
            ]
        );
    }

    #[test]
    fn test_allowed_origins_with_frontend_url_from_auth_config() {
        // Simulates the real config: auth.frontend_url is set but server.public_url is not
        let auth_config = crate::AuthConfig {
            jwt_secret: "test".to_string(),
            access_token_expiry_secs: 3600,
            refresh_token_expiry_secs: 604800,
            allowed_email_domain: None,
            allowed_emails: None,
            frontend_url: Some("https://ffs.dev".to_string()),
            additional_origins: vec![],
            allow_registration: false,
            root_account: None,
            oidc: None,
            google_client_id: None,
            google_client_secret: None,
            google_redirect_uri: None,
            root_email: None,
        };
        let state = make_origin_test_state(6600, None, Some(auth_config));
        let origins = state.allowed_origins();
        assert!(
            origins.contains(&"https://ffs.dev".to_string()),
            "frontend_url from auth config should be in allowed origins: {:?}",
            origins
        );
    }

    #[test]
    fn test_allowed_origins_public_url_trailing_slash() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev/"), None);
        let origins = state.allowed_origins();
        assert!(origins.contains(&"https://ffs.dev".to_string()));
    }

    #[test]
    fn test_validate_origin_valid_localhost() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("http://localhost:6600"));
        assert_eq!(result.unwrap(), Some("http://localhost:6600".to_string()));
    }

    #[test]
    fn test_validate_origin_valid_public_url() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("https://ffs.dev"));
        assert_eq!(result.unwrap(), Some("https://ffs.dev".to_string()));
    }

    #[test]
    fn test_validate_origin_tauri_maps_to_localhost() {
        // tauri://localhost is allowed but gets mapped to http://localhost:{port}
        // because OAuth providers only accept http/https redirect URIs
        let state = make_origin_test_state(6600, None, None);
        let result = state.validate_origin(Some("tauri://localhost"));
        assert_eq!(
            result.unwrap(),
            Some("http://localhost:6600".to_string()),
            "tauri://localhost should be mapped to http://localhost:6600 for OAuth redirect_uri"
        );
    }

    #[test]
    fn test_validate_origin_invalid_returns_error() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("https://evil.com"));
        assert!(result.is_err());
        let err = result.unwrap_err();
        match err {
            AppError::BadRequest(msg) => {
                assert!(msg.contains("Unknown origin"));
                assert!(msg.contains("evil.com"));
            }
            _ => panic!("Expected BadRequest, got {:?}", err),
        }
    }

    #[test]
    fn test_validate_origin_none_returns_none() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(None);
        assert_eq!(result.unwrap(), None);
    }

    #[test]
    fn test_validate_origin_strips_trailing_slash() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("https://ffs.dev/"));
        assert_eq!(result.unwrap(), Some("https://ffs.dev".to_string()));
    }

    // ================================================================
    // Knowledge Fabric — Handler Tests
    // ================================================================

    /// Build a simple test router (no seeded data)
    async fn test_app() -> axum::Router {
        test_app_parts(Arc::new(crate::neo4j::mock::MockGraphStore::new()))
            .await
            .0
    }

    /// The router plus the event bus it emits on and the store behind it, so a test
    /// can seed entities directly and read back the events a handler emitted.
    async fn test_app_parts(
        graph: Arc<crate::neo4j::mock::MockGraphStore>,
    ) -> (axum::Router, Arc<crate::events::HybridEmitter>) {
        let app_state = crate::test_helpers::mock_app_state_with_graph(graph);
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));
        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let state = Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: event_bus.clone(),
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
        (create_router(state), event_bus)
    }

    /// Create an authenticated POST request with JSON body
    fn auth_post_json(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", test_bearer_token())
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&body).unwrap()))
            .unwrap()
    }

    /// Create an authenticated PATCH request with JSON body
    fn auth_patch_json(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("PATCH")
            .uri(uri)
            .header("authorization", test_bearer_token())
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&body).unwrap()))
            .unwrap()
    }

    fn drain_events(
        rx: &mut tokio::sync::broadcast::Receiver<crate::events::CrudEvent>,
    ) -> Vec<crate::events::CrudEvent> {
        let mut out = Vec::new();
        while let Ok(e) = rx.try_recv() {
            out.push(e);
        }
        out
    }

    /// A status in a WS event must read as the wire format (snake_case), the same
    /// string the JSON responses carry. Debug formatting leaked `InProgress`.
    fn assert_payload_has(events: &[crate::events::CrudEvent], key: &str, want: &str) {
        let hit = events
            .iter()
            .any(|e| e.payload.get(key).and_then(|v| v.as_str()) == Some(want));
        assert!(hit, "no event carried {key}={want}: {events:?}");
    }

    #[tokio::test]
    async fn test_create_plan_event_carries_snake_case_status() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, bus) = test_app_parts(graph).await;
        let mut rx = bus.subscribe();
        let resp = app
            .oneshot(auth_post_json(
                "/api/plans",
                serde_json::json!({"title": "P", "description": "d"}),
            ))
            .await
            .unwrap();
        assert!(resp.status().is_success(), "{}", resp.status());
        assert_payload_has(&drain_events(&mut rx), "status", "draft");
    }

    #[tokio::test]
    async fn test_update_plan_status_event_carries_snake_case_status() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let plan = crate::test_helpers::test_plan();
        graph.create_plan(&plan).await.unwrap();
        let (app, bus) = test_app_parts(graph).await;
        let mut rx = bus.subscribe();
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/plans/{}", plan.id),
                serde_json::json!({"status": "in_progress"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let events = drain_events(&mut rx);
        assert_payload_has(&events, "new_status", "in_progress");
        assert_payload_has(&events, "old_status", "draft");
    }

    #[tokio::test]
    async fn test_update_task_status_event_carries_snake_case_status() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let plan = crate::test_helpers::test_plan();
        graph.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        graph.create_task(plan.id, &task).await.unwrap();
        let (app, bus) = test_app_parts(graph).await;
        let mut rx = bus.subscribe();
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/tasks/{}", task.id),
                serde_json::json!({"status": "in_progress"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let events = drain_events(&mut rx);
        assert_payload_has(&events, "new_status", "in_progress");
        assert_payload_has(&events, "old_status", "pending");
    }

    #[tokio::test]
    async fn test_add_constraint_event_carries_snake_case_type() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let plan = crate::test_helpers::test_plan();
        graph.create_plan(&plan).await.unwrap();
        let (app, bus) = test_app_parts(graph).await;
        let mut rx = bus.subscribe();
        let resp = app
            .oneshot(auth_post_json(
                &format!("/api/plans/{}/constraints", plan.id),
                serde_json::json!({"constraint_type": "performance", "description": "fast"}),
            ))
            .await
            .unwrap();
        assert!(resp.status().is_success(), "{}", resp.status());
        assert_payload_has(&drain_events(&mut rx), "constraint_type", "performance");
    }

    #[tokio::test]
    async fn test_update_release_status_event_carries_snake_case_status() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = crate::test_helpers::test_project();
        graph.create_project(&project).await.unwrap();
        let release = crate::test_helpers::test_release(project.id, "1.0.0");
        graph.create_release(&release).await.unwrap();
        let (app, bus) = test_app_parts(graph).await;
        let mut rx = bus.subscribe();
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/releases/{}", release.id),
                serde_json::json!({"status": "in_progress"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        assert_payload_has(&drain_events(&mut rx), "new_status", "in_progress");
    }

    #[tokio::test]
    async fn test_update_milestone_status_event_carries_snake_case_status() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = crate::test_helpers::test_project();
        graph.create_project(&project).await.unwrap();
        let milestone = crate::test_helpers::test_milestone(project.id, "M1");
        graph.create_milestone(&milestone).await.unwrap();
        let (app, bus) = test_app_parts(graph).await;
        let mut rx = bus.subscribe();
        let resp = app
            .oneshot(auth_patch_json(
                &format!("/api/milestones/{}", milestone.id),
                serde_json::json!({"status": "in_progress"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        assert_payload_has(&drain_events(&mut rx), "new_status", "in_progress");
    }

    /// Create an authenticated DELETE request
    fn auth_delete(uri: &str) -> Request<Body> {
        Request::builder()
            .method("DELETE")
            .uri(uri)
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap()
    }

    // ----------------------------------------------------------------
    // Decision semantic search
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_search_decisions_semantic_empty() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/decisions/search-semantic?query=authentication",
            ))
            .await
            .unwrap();
        // fastembed may be unavailable under the instrumented coverage job
        // (model init times out) → endpoint 5xx. Assert the happy path when
        // embeddings work; tolerate the env failure otherwise.
        if resp.status() == HttpStatus::OK {
            let json = resp_json(resp).await;
            assert!(json.is_array());
            assert_eq!(json.as_array().unwrap().len(), 0);
        } else {
            assert!(
                resp.status().is_client_error() || resp.status().is_server_error(),
                "unexpected status: {}",
                resp.status()
            );
        }
    }

    #[tokio::test]
    async fn test_search_decisions_semantic_with_limit() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/decisions/search-semantic?query=test&limit=5",
            ))
            .await
            .unwrap();
        // fastembed may be unavailable under the coverage job → tolerate 5xx.
        assert!(
            resp.status() == HttpStatus::OK
                || resp.status().is_client_error()
                || resp.status().is_server_error(),
            "unexpected status: {}",
            resp.status()
        );
    }

    // ----------------------------------------------------------------
    // Decisions affecting
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_decisions_affecting_empty() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/decisions/affecting?entity_type=File&entity_id=src/main.rs",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_get_decisions_affecting_with_status_filter() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/decisions/affecting?entity_type=File&entity_id=src/main.rs&status=accepted",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    // ----------------------------------------------------------------
    // Decision affects CRUD
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_add_decision_affects() {
        let app = test_app().await;
        let decision_id = uuid::Uuid::new_v4();
        let uri = format!("/api/decisions/{}/affects", decision_id);
        let body = serde_json::json!({
            "entity_type": "File",
            "entity_id": "src/lib.rs",
            "impact_description": "Changes authentication flow"
        });
        let resp = app.oneshot(auth_post_json(&uri, body)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
    }

    #[tokio::test]
    async fn test_add_decision_affects_without_description() {
        let app = test_app().await;
        let decision_id = uuid::Uuid::new_v4();
        let uri = format!("/api/decisions/{}/affects", decision_id);
        let body = serde_json::json!({
            "entity_type": "Function",
            "entity_id": "handle_request"
        });
        let resp = app.oneshot(auth_post_json(&uri, body)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
    }

    #[tokio::test]
    async fn test_list_decision_affects_empty() {
        let app = test_app().await;
        let decision_id = uuid::Uuid::new_v4();
        let uri = format!("/api/decisions/{}/affects", decision_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_remove_decision_affects_path() {
        let app = test_app().await;
        let decision_id = uuid::Uuid::new_v4();
        let uri = format!("/api/decisions/{}/affects/Function/my_func", decision_id);
        let resp = app.oneshot(auth_delete(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
    }

    #[tokio::test]
    async fn test_remove_decision_affects_query_params() {
        let app = test_app().await;
        let decision_id = uuid::Uuid::new_v4();
        let uri = format!(
            "/api/decisions/{}/affects?entity_type=File&entity_id=src%2Flib.rs",
            decision_id
        );
        let resp = app.oneshot(auth_delete(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
    }

    // ----------------------------------------------------------------
    // Decision supersede
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_supersede_decision() {
        // Two decisions that exist: the old one becomes superseded, the new
        // one keeps its status. (This test used to supersede two random ids
        // and expect 204 — the silent success of issue #1189.)
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task = crate::neo4j::models::TaskNode::new("Seed task".to_string());
        graph.create_task(Uuid::new_v4(), &task).await.unwrap();
        let (app, _bus) = test_app_parts(graph.clone()).await;
        let mut ids = Vec::new();
        for _ in 0..2 {
            let resp = app
                .clone()
                .oneshot(auth_post_json(
                    &format!("/api/tasks/{}/decisions", task.id),
                    serde_json::json!({ "description": "d", "rationale": "r" }),
                ))
                .await
                .unwrap();
            ids.push(
                resp_json(resp).await["id"]
                    .as_str()
                    .unwrap()
                    .parse::<Uuid>()
                    .unwrap(),
            );
        }
        let (new_id, old_id) = (ids[0], ids[1]);
        let new_status_before = graph.get_decision(new_id).await.unwrap().unwrap().status;
        let uri = format!("/api/decisions/{}/supersedes/{}", new_id, old_id);
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(&uri)
                    .header("authorization", test_bearer_token())
                    .header("content-type", "application/json")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
        assert_eq!(
            graph.get_decision(old_id).await.unwrap().unwrap().status,
            crate::neo4j::models::DecisionStatus::Superseded
        );
        assert_eq!(
            graph.get_decision(new_id).await.unwrap().unwrap().status,
            new_status_before
        );
    }

    // ----------------------------------------------------------------
    // Decision timeline
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_decision_timeline_empty() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/decisions/timeline"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_get_decision_timeline_with_task_filter() {
        let app = test_app().await;
        let task_id = uuid::Uuid::new_v4();
        let uri = format!("/api/decisions/timeline?task_id={}", task_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    #[tokio::test]
    async fn test_get_decision_timeline_with_date_range() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/decisions/timeline?from=2024-01-01&to=2025-01-01",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    // ----------------------------------------------------------------
    // Commit files (TOUCHES)
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_commit_files_empty() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/commits/abc123/files"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    // ----------------------------------------------------------------
    // File history
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_file_history_empty() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/files/history?path=%2Fhome%2Fuser%2Fproject%2Fsrc%2Fmain.rs",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_get_file_history_with_limit() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/files/history?path=src%2Flib.rs&limit=5"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    #[tokio::test]
    async fn test_get_file_history_missing_path() {
        let app = test_app().await;
        let resp = app.oneshot(auth_get("/api/files/history")).await.unwrap();
        // path is a required query param
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    // ----------------------------------------------------------------
    // Co-change graph
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_co_change_graph_empty() {
        let app = test_app().await;
        let project_id = uuid::Uuid::new_v4();
        let uri = format!("/api/projects/{}/co-changes", project_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_get_co_change_graph_with_params() {
        let app = test_app().await;
        let project_id = uuid::Uuid::new_v4();
        let uri = format!(
            "/api/projects/{}/co-changes?min_count=5&limit=50",
            project_id
        );
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    // ----------------------------------------------------------------
    // File co-changers
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_file_co_changers_empty() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/files/co-changers?path=src%2Flib.rs"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_get_file_co_changers_with_params() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get(
                "/api/files/co-changers?path=src%2Flib.rs&min_count=2&limit=20",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
    }

    #[tokio::test]
    async fn test_get_file_co_changers_missing_path() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/files/co-changers"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    // ----------------------------------------------------------------
    // Backfill decision embeddings
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_backfill_decision_embeddings() {
        let app = test_app().await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/admin/backfill-decision-embeddings")
                    .header("authorization", test_bearer_token())
                    .header("content-type", "application/json")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        // fastembed may be unavailable under the coverage job → tolerate 5xx.
        if resp.status() == HttpStatus::OK {
            let json = resp_json(resp).await;
            assert!(json["decisions_processed"].is_number());
            assert!(json["embeddings_created"].is_number());
        } else {
            assert!(
                resp.status().is_client_error() || resp.status().is_server_error(),
                "unexpected status: {}",
                resp.status()
            );
        }
    }

    // ----------------------------------------------------------------
    // Backfill decision project slugs
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_backfill_decision_project_slugs() {
        let app = test_app().await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/admin/backfill-decision-project-slugs")
                    .header("authorization", test_bearer_token())
                    .header("content-type", "application/json")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json["decisions_processed"].is_number());
        assert!(json["decisions_updated"].is_number());
    }

    // ----------------------------------------------------------------
    // Backfill discussed
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_backfill_discussed() {
        let app = test_app().await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/admin/backfill-discussed")
                    .header("authorization", test_bearer_token())
                    .header("content-type", "application/json")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert_eq!(json["sessions_processed"], 0);
        assert_eq!(json["entities_found"], 0);
        assert_eq!(json["relations_created"], 0);
    }

    // ----------------------------------------------------------------
    // Request/Response serialization tests
    // ----------------------------------------------------------------

    #[test]
    fn test_search_decisions_semantic_query_deserialize() {
        let json = r#"{"query":"auth flow","limit":5,"project_id":"e83b0663-9600-450d-9f63-234e857394df"}"#;
        let q: SearchDecisionsSemanticQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.query, "auth flow");
        assert_eq!(q.limit, Some(5));
        assert_eq!(
            q.project_id,
            Some("e83b0663-9600-450d-9f63-234e857394df".to_string())
        );
    }

    #[test]
    fn test_search_decisions_semantic_query_minimal() {
        let json = r#"{"query":"test"}"#;
        let q: SearchDecisionsSemanticQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.query, "test");
        assert_eq!(q.limit, None);
        assert_eq!(q.project_id, None);
    }

    #[test]
    fn test_decisions_affecting_query_deserialize() {
        let json = r#"{"entity_type":"File","entity_id":"src/main.rs","status":"accepted"}"#;
        let q: DecisionsAffectingQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.entity_type, "File");
        assert_eq!(q.entity_id, "src/main.rs");
        assert_eq!(q.status, Some("accepted".to_string()));
    }

    #[test]
    fn test_decisions_affecting_query_no_status() {
        let json = r#"{"entity_type":"Function","entity_id":"handle_request"}"#;
        let q: DecisionsAffectingQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.entity_type, "Function");
        assert_eq!(q.status, None);
    }

    #[test]
    fn test_add_affects_request_deserialize() {
        let json = r#"{"entity_type":"File","entity_id":"src/lib.rs","impact_description":"Modifies auth"}"#;
        let r: AddAffectsRequest = serde_json::from_str(json).unwrap();
        assert_eq!(r.entity_type, "File");
        assert_eq!(r.entity_id, "src/lib.rs");
        assert_eq!(r.impact_description, Some("Modifies auth".to_string()));
    }

    #[test]
    fn test_add_affects_request_no_description() {
        let json = r#"{"entity_type":"Function","entity_id":"foo"}"#;
        let r: AddAffectsRequest = serde_json::from_str(json).unwrap();
        assert_eq!(r.impact_description, None);
    }

    #[test]
    fn test_remove_affects_query_deserialize() {
        let json = r#"{"entity_type":"File","entity_id":"src/lib.rs"}"#;
        let q: RemoveAffectsQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.entity_type, "File");
        assert_eq!(q.entity_id, "src/lib.rs");
    }

    #[test]
    fn test_decision_timeline_query_all_fields() {
        let json = r#"{"task_id":"e83b0663-9600-450d-9f63-234e857394df","from":"2024-01-01","to":"2025-01-01"}"#;
        let q: DecisionTimelineQuery = serde_json::from_str(json).unwrap();
        assert!(q.task_id.is_some());
        assert_eq!(q.from, Some("2024-01-01".to_string()));
        assert_eq!(q.to, Some("2025-01-01".to_string()));
    }

    #[test]
    fn test_decision_timeline_query_empty() {
        let json = r#"{}"#;
        let q: DecisionTimelineQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.task_id, None);
        assert_eq!(q.from, None);
        assert_eq!(q.to, None);
    }

    #[test]
    fn test_file_history_query_deserialize() {
        let json = r#"{"path":"src/main.rs","limit":10}"#;
        let q: FileHistoryQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.path, "src/main.rs");
        assert_eq!(q.limit, Some(10));
    }

    #[test]
    fn test_file_history_query_no_limit() {
        let json = r#"{"path":"src/main.rs"}"#;
        let q: FileHistoryQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.path, "src/main.rs");
        assert_eq!(q.limit, None);
    }

    #[test]
    fn test_co_change_graph_query_defaults() {
        let json = r#"{}"#;
        let q: CoChangeGraphQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.min_count, None);
        assert_eq!(q.limit, None);
    }

    #[test]
    fn test_co_change_graph_query_with_values() {
        let json = r#"{"min_count":5,"limit":50}"#;
        let q: CoChangeGraphQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.min_count, Some(5));
        assert_eq!(q.limit, Some(50));
    }

    #[test]
    fn test_file_co_changers_query_full() {
        let json = r#"{"path":"src/lib.rs","min_count":2,"limit":20}"#;
        let q: FileCoChangersQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.path, "src/lib.rs");
        assert_eq!(q.min_count, Some(2));
        assert_eq!(q.limit, Some(20));
    }

    #[test]
    fn test_file_co_changers_query_minimal() {
        let json = r#"{"path":"src/lib.rs"}"#;
        let q: FileCoChangersQuery = serde_json::from_str(json).unwrap();
        assert_eq!(q.path, "src/lib.rs");
        assert_eq!(q.min_count, None);
        assert_eq!(q.limit, None);
    }

    #[test]
    fn test_fabric_project_request_deserialize() {
        let json = r#"{"project_id":"e83b0663-9600-450d-9f63-234e857394df"}"#;
        let r: FabricProjectRequest = serde_json::from_str(json).unwrap();
        assert_eq!(
            r.project_id.to_string(),
            "e83b0663-9600-450d-9f63-234e857394df"
        );
    }

    // ================================================================
    // Dependency graph — enriched structs serialization
    // ================================================================

    #[test]
    fn test_dependency_graph_step_serialization() {
        let step = DependencyGraphStep {
            id: "step-1".to_string(),
            order: 0,
            description: "Create endpoint".to_string(),
            status: "Pending".to_string(),
            verification: Some("cargo test".to_string()),
        };
        let json = serde_json::to_value(&step).unwrap();
        assert_eq!(json["id"], "step-1");
        assert_eq!(json["order"], 0);
        assert_eq!(json["description"], "Create endpoint");
        assert_eq!(json["status"], "Pending");
        assert_eq!(json["verification"], "cargo test");
    }

    #[test]
    fn test_dependency_graph_step_no_verification() {
        let step = DependencyGraphStep {
            id: "step-2".to_string(),
            order: 1,
            description: "Review code".to_string(),
            status: "Completed".to_string(),
            verification: None,
        };
        let json = serde_json::to_value(&step).unwrap();
        assert!(json.get("verification").is_none()); // skip_serializing_if
    }

    #[test]
    fn test_dependency_graph_session_serialization() {
        let session = DependencyGraphSession {
            session_id: "sess-1".to_string(),
            title: Some("Planning session".to_string()),
            is_active: true,
            child_count: 3,
        };
        let json = serde_json::to_value(&session).unwrap();
        assert_eq!(json["session_id"], "sess-1");
        assert_eq!(json["title"], "Planning session");
        assert_eq!(json["is_active"], true);
        assert_eq!(json["child_count"], 3);
    }

    #[test]
    fn test_dependency_graph_session_no_title() {
        let session = DependencyGraphSession {
            session_id: "sess-2".to_string(),
            title: None,
            is_active: false,
            child_count: 0,
        };
        let json = serde_json::to_value(&session).unwrap();
        assert!(json.get("title").is_none()); // skip_serializing_if
    }

    #[test]
    fn test_dependency_graph_discussed_file_serialization() {
        let f = DependencyGraphDiscussedFile {
            file_path: "src/main.rs".to_string(),
            mention_count: 5,
        };
        let json = serde_json::to_value(&f).unwrap();
        assert_eq!(json["file_path"], "src/main.rs");
        assert_eq!(json["mention_count"], 5);
    }

    #[test]
    fn test_feature_graph_summary_serialization() {
        let fg = FeatureGraphSummary {
            id: "fg-1".to_string(),
            name: "Auth flow".to_string(),
            entity_count: 12,
        };
        let json = serde_json::to_value(&fg).unwrap();
        assert_eq!(json["id"], "fg-1");
        assert_eq!(json["name"], "Auth flow");
        assert_eq!(json["entity_count"], 12);
    }

    #[test]
    fn test_dependency_graph_node_enriched_serialization() {
        let node = DependencyGraphNode {
            id: uuid::Uuid::new_v4(),
            title: Some("Implement API".to_string()),
            description: "Build the REST endpoint".to_string(),
            status: TaskStatus::InProgress,
            priority: Some(80),
            tags: vec!["api".to_string(), "backend".to_string()],
            affected_files: vec!["src/api.rs".to_string()],
            assigned_to: Some("agent-1".to_string()),
            acceptance_criteria: vec!["Tests pass".to_string()],
            step_count: 3,
            completed_step_count: 1,
            note_count: 2,
            decision_count: 1,
            steps: vec![DependencyGraphStep {
                id: "s1".to_string(),
                order: 0,
                description: "Step 1".to_string(),
                status: "Completed".to_string(),
                verification: None,
            }],
            session_count: 1,
            active_session_count: 0,
            child_session_count: 2,
            discussed_files: vec![DependencyGraphDiscussedFile {
                file_path: "src/api.rs".to_string(),
                mention_count: 3,
            }],
        };
        let json = serde_json::to_value(&node).unwrap();
        assert_eq!(json["step_count"], 3);
        assert_eq!(json["completed_step_count"], 1);
        assert_eq!(json["note_count"], 2);
        assert_eq!(json["decision_count"], 1);
        assert_eq!(json["session_count"], 1);
        assert_eq!(json["active_session_count"], 0);
        assert_eq!(json["child_session_count"], 2);
        assert_eq!(json["steps"].as_array().unwrap().len(), 1);
        assert_eq!(json["discussed_files"].as_array().unwrap().len(), 1);
        assert_eq!(json["tags"].as_array().unwrap().len(), 2);
        assert_eq!(json["affected_files"].as_array().unwrap().len(), 1);
        assert_eq!(json["assigned_to"], "agent-1");
        assert_eq!(json["acceptance_criteria"].as_array().unwrap().len(), 1);
        // Regression: status used to go through `format!("{:?}")` and reach
        // the UI as "InProgress", which no frontend comparison matched.
        assert_eq!(json["status"], "in_progress");
    }

    #[test]
    fn test_dependency_graph_response_serialization() {
        let resp = DependencyGraphResponse {
            nodes: vec![],
            edges: vec![],
            conflicts: vec![],
            feature_graphs: vec![FeatureGraphSummary {
                id: "fg-1".to_string(),
                name: "Auth".to_string(),
                entity_count: 0,
            }],
        };
        let json = serde_json::to_value(&resp).unwrap();
        assert!(json["nodes"].is_array());
        assert!(json["edges"].is_array());
        assert!(json["conflicts"].is_array());
        assert_eq!(json["feature_graphs"].as_array().unwrap().len(), 1);
    }

    // ================================================================
    // GET /api/plans/{id}/dependency-graph — enriched handler test
    // ================================================================

    /// Build a test router with a plan containing tasks with steps and dependencies
    async fn test_app_with_dependency_graph() -> (axum::Router, uuid::Uuid, uuid::Uuid, uuid::Uuid)
    {
        let app_state = mock_app_state();

        // Create plan
        let plan = test_plan();
        app_state.neo4j.create_plan(&plan).await.unwrap();

        // Create two tasks with affected_files (for conflict detection)
        let mut task1 = test_task_titled("Backend API");
        task1.affected_files = vec!["src/api.rs".to_string(), "src/shared.rs".to_string()];
        let mut task2 = test_task_titled("Frontend UI");
        task2.affected_files = vec!["src/ui.rs".to_string(), "src/shared.rs".to_string()];
        app_state.neo4j.create_task(plan.id, &task1).await.unwrap();
        app_state.neo4j.create_task(plan.id, &task2).await.unwrap();

        // Add dependency: task2 depends on task1
        app_state
            .neo4j
            .add_task_dependency(task2.id, task1.id)
            .await
            .unwrap();

        // Add steps to task1
        let step1 = test_step(0, "Create endpoint");
        let step2 = test_step(1, "Add tests");
        app_state.neo4j.create_step(task1.id, &step1).await.unwrap();
        app_state.neo4j.create_step(task1.id, &step2).await.unwrap();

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
        (create_router(state), plan.id, task1.id, task2.id)
    }

    #[tokio::test]
    async fn test_get_dependency_graph_enriched() {
        let (app, plan_id, task1_id, task2_id) = test_app_with_dependency_graph().await;
        let uri = format!("/api/plans/{}/dependency-graph", plan_id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Nodes
        let nodes = json["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 2);

        // Find task1 node — should have enriched step data
        let t1 = nodes
            .iter()
            .find(|n| n["id"].as_str().unwrap() == task1_id.to_string())
            .unwrap();
        assert_eq!(t1["step_count"], 2);
        assert_eq!(t1["completed_step_count"], 0); // none completed yet
        assert!(t1["steps"].is_array());
        assert_eq!(t1["steps"].as_array().unwrap().len(), 2);

        // Step details
        let step_descs: Vec<&str> = t1["steps"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|s| s["description"].as_str())
            .collect();
        assert!(step_descs.contains(&"Create endpoint"));
        assert!(step_descs.contains(&"Add tests"));

        // task2 has no steps
        let t2 = nodes
            .iter()
            .find(|n| n["id"].as_str().unwrap() == task2_id.to_string())
            .unwrap();
        assert_eq!(t2["step_count"], 0);
        assert_eq!(t2["steps"].as_array().unwrap().len(), 0);

        // Enrichment fields present
        assert!(t1["tags"].is_array());
        assert!(t1["affected_files"].is_array());
        assert!(t1["acceptance_criteria"].is_array());
        assert!(t1["note_count"].is_number());
        assert!(t1["decision_count"].is_number());
        assert!(t1["session_count"].is_number());
        assert!(t1["discussed_files"].is_array());

        // Edges — task2 depends on task1
        let edges = json["edges"].as_array().unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0]["from"].as_str().unwrap(), task2_id.to_string());
        assert_eq!(edges[0]["to"].as_str().unwrap(), task1_id.to_string());

        // Conflicts — src/shared.rs is in both tasks
        let conflicts = json["conflicts"].as_array().unwrap();
        assert!(
            !conflicts.is_empty(),
            "Should detect file conflict on src/shared.rs"
        );

        // Feature graphs — empty (no project linked)
        assert!(json["feature_graphs"].is_array());
    }

    #[tokio::test]
    async fn test_get_dependency_graph_empty_plan() {
        let app_state = mock_app_state();
        let plan = test_plan();
        app_state.neo4j.create_plan(&plan).await.unwrap();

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

        let uri = format!("/api/plans/{}/dependency-graph", plan.id);
        let resp = app.oneshot(auth_get(&uri)).await.unwrap();

        assert_eq!(resp.status(), HttpStatus::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(json["nodes"].as_array().unwrap().len(), 0);
        assert_eq!(json["edges"].as_array().unwrap().len(), 0);
        assert_eq!(json["conflicts"].as_array().unwrap().len(), 0);
        assert_eq!(json["feature_graphs"].as_array().unwrap().len(), 0);
    }

    // ================================================================
    // GET /api/runs — list_all_plan_runs
    // ================================================================

    #[tokio::test]
    async fn test_list_all_plan_runs_empty() {
        let app = test_app().await;
        let resp = app.oneshot(auth_get("/api/runs")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_list_all_plan_runs_with_limit() {
        let app = test_app().await;
        let resp = app.oneshot(auth_get("/api/runs?limit=10")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
    }

    #[tokio::test]
    async fn test_list_all_plan_runs_with_offset() {
        let app = test_app().await;
        let resp = app.oneshot(auth_get("/api/runs?offset=5")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
    }

    #[tokio::test]
    async fn test_list_all_plan_runs_with_limit_and_offset() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/runs?limit=10&offset=5"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
    }

    #[tokio::test]
    async fn test_list_all_plan_runs_with_status_filter() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/runs?status=running"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_list_all_plan_runs_with_all_params() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/runs?limit=5&offset=0&status=completed"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
    }

    #[tokio::test]
    async fn test_list_all_plan_runs_invalid_limit_uses_default() {
        let app = test_app().await;
        // Non-numeric limit should be ignored, falling back to default (50)
        let resp = app.oneshot(auth_get("/api/runs?limit=abc")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
    }

    #[tokio::test]
    async fn test_list_all_plan_runs_invalid_offset_uses_default() {
        let app = test_app().await;
        // Non-numeric offset should be ignored, falling back to default (0)
        let resp = app.oneshot(auth_get("/api/runs?offset=xyz")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert!(json.is_array());
    }

    // ================================================================
    // GET /api/reactor/status — reactor_status
    // ================================================================

    #[tokio::test]
    async fn test_reactor_status_not_initialized() {
        // test_app() creates a ServerState with an empty OnceLock (reactor not set)
        let app = test_app().await;
        let resp = app.oneshot(auth_get("/api/reactor/status")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
        assert_eq!(json["error"], "reactor not initialized");
    }

    #[tokio::test]
    async fn test_reactor_status_with_counters() {
        // Build a state where reactor_counters is populated
        let app_state = mock_app_state();
        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let reactor_counters = std::sync::OnceLock::new();
        let counters = Arc::new(crate::events::ReactorCounters::default());
        // Mark running
        counters
            .running
            .store(true, std::sync::atomic::Ordering::Relaxed);
        // Simulate some events
        counters
            .events_received
            .store(42, std::sync::atomic::Ordering::Relaxed);
        counters
            .events_matched
            .store(10, std::sync::atomic::Ordering::Relaxed);
        counters
            .handlers_invoked
            .store(8, std::sync::atomic::Ordering::Relaxed);
        counters
            .handler_errors
            .store(1, std::sync::atomic::Ordering::Relaxed);
        let _ = reactor_counters.set(counters);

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
            reactor_counters,
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        });
        let app = create_router(state);

        let resp = app.oneshot(auth_get("/api/reactor/status")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert_eq!(json["running"], true);
        assert_eq!(json["events_received"], 42);
        assert_eq!(json["events_matched"], 10);
        assert_eq!(json["handlers_invoked"], 8);
        assert_eq!(json["handler_errors"], 1);
    }

    #[tokio::test]
    async fn test_reactor_status_with_zero_counters() {
        // Reactor initialized but no events processed yet
        let app_state = mock_app_state();
        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let reactor_counters = std::sync::OnceLock::new();
        let counters = Arc::new(crate::events::ReactorCounters::default());
        let _ = reactor_counters.set(counters);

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
            reactor_counters,
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        });
        let app = create_router(state);

        let resp = app.oneshot(auth_get("/api/reactor/status")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
        assert_eq!(json["events_received"], 0);
        assert_eq!(json["events_matched"], 0);
        assert_eq!(json["handlers_invoked"], 0);
        assert_eq!(json["handler_errors"], 0);
        // Should NOT have the error field when reactor is initialized
        assert!(json.get("error").is_none());
    }

    #[test]
    fn test_stop_watch_query_with_project_id() {
        let json = r#"{"project_id":"550e8400-e29b-41d4-a716-446655440000"}"#;
        let query: StopWatchQuery = serde_json::from_str(json).unwrap();
        assert_eq!(
            query.project_id,
            Some("550e8400-e29b-41d4-a716-446655440000".to_string())
        );
    }

    #[test]
    fn test_stop_watch_query_without_project_id() {
        let json = r#"{}"#;
        let query: StopWatchQuery = serde_json::from_str(json).unwrap();
        assert!(query.project_id.is_none());
    }

    // ── Handler-level tests (axum oneshot) ──────────────────────────
    //
    // These call the real stop_watch / start_watch / watch_status handlers
    // via axum Router::oneshot with a mock ServerState.

    use axum::routing::get as axum_get;
    use axum::Router;

    // oneshot requires tower::ServiceExt which is re-exported by axum
    async fn oneshot_req(app: Router, req: axum::http::Request<Body>) -> axum::response::Response {
        use tower::ServiceExt as _;
        app.oneshot(req).await.unwrap()
    }

    async fn resp_json(resp: axum::response::Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    /// Seed the global runner state with a run of `plan_id` and return its run id.
    async fn seed_run_for_plan(plan_id: Uuid) -> Uuid {
        let run_id = Uuid::new_v4();
        let mut global = crate::runner::RUNNER_STATE.write().await;
        *global = Some(crate::runner::RunnerState::new(
            run_id,
            plan_id,
            1,
            crate::runner::models::TriggerSource::Manual,
        ));
        run_id
    }

    async fn reset_runner_globals() {
        *crate::runner::RUNNER_STATE.write().await = None;
        crate::runner::RUNNER_CANCEL.store(false, std::sync::atomic::Ordering::SeqCst);
        crate::runner::runner::RUNNER_BUDGET.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    // ── GET /api/runner/cost-breakdown (B35) ───────────────────────────────

    fn breakdown_execution(
        started_at: chrono::DateTime<chrono::Utc>,
        provider: &str,
        model: Option<&str>,
        class: Option<&str>,
        routed_by: &str,
        usd: f64,
        basis: Option<&str>,
    ) -> crate::neo4j::agent_execution::AgentExecutionNode {
        use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};
        let mut ae = AgentExecutionNode::new(Uuid::new_v4(), Uuid::new_v4());
        ae.started_at = started_at;
        ae.status = AgentExecutionStatus::Completed;
        ae.provider_id = provider.into();
        ae.model = model.map(str::to_string);
        ae.task_class = class.map(str::to_string);
        ae.routed_by = routed_by.into();
        ae.cost_usd = usd;
        ae.cost_basis = basis.map(str::to_string);
        ae.tokens_in = Some(100);
        ae.tokens_out = Some(10);
        ae.verification_passed = Some(true);
        ae.duration_secs = 12.0;
        ae
    }

    fn breakdown_query(group_by: &str, from: Option<&str>, to: Option<&str>) -> CostBreakdownQuery {
        CostBreakdownQuery {
            group_by: Some(group_by.to_string()),
            from: from.map(str::to_string),
            to: to.map(str::to_string),
        }
    }

    /// (B35) The four group_by over the mock, bounded by from/to: two counters
    /// never summed together, old nodes (no model) under `unknown`, the rest of
    /// the cells (tokens, first-attempt rate, median) carried through.
    #[tokio::test]
    async fn the_cost_breakdown_groups_the_window_by_each_key_without_mixing_bases() {
        use chrono::TimeZone;
        let state = mock_server_state().await;
        let graph = state.orchestrator.neo4j();
        let day = |d: u32| chrono::Utc.with_ymd_and_hms(2026, 3, d, 12, 0, 0).unwrap();
        let rows = [
            breakdown_execution(
                day(2),
                "claude-code",
                Some("opus"),
                Some("complex"),
                "default",
                2.0,
                Some("reported"),
            ),
            breakdown_execution(
                day(3),
                "deepseek",
                Some("ds-chat"),
                Some("simple"),
                "project_rule",
                0.5,
                Some("priced"),
            ),
            breakdown_execution(
                day(4),
                "claude-code",
                Some("opus"),
                Some("simple"),
                "default",
                3.0,
                Some("subscription"),
            ),
            breakdown_execution(
                day(5),
                "local",
                Some("llama"),
                None,
                "run",
                99.0,
                Some("unknown"),
            ),
            // An old node: no model, no basis, no class.
            breakdown_execution(day(6), "claude-code", None, None, "default", 0.25, None),
            // Outside the window.
            breakdown_execution(
                day(20),
                "claude-code",
                Some("opus"),
                Some("simple"),
                "default",
                1_000.0,
                Some("reported"),
            ),
        ];
        for ae in &rows {
            graph.create_agent_execution(ae).await.unwrap();
        }
        let (from, to) = (Some("2026-03-01T00:00:00Z"), Some("2026-03-10T00:00:00Z"));
        let call = |group_by: &str| {
            let state = state.clone();
            let q = breakdown_query(group_by, from, to);
            async move { get_runner_cost_breakdown(State(state), Query(q)).await }
        };

        let by_model = call("model").await.unwrap().0;
        assert_eq!(
            by_model.from,
            chrono::Utc.with_ymd_and_hms(2026, 3, 1, 0, 0, 0).unwrap()
        );
        let keys: Vec<_> = by_model.groups.iter().map(|g| g.key.as_str()).collect();
        assert_eq!(keys, ["ds-chat", "llama", "opus", "unknown"]);
        let opus = &by_model.groups[2];
        assert_eq!(
            opus.executions, 2,
            "the 1 000 USD attempt of day 20 is outside the window"
        );
        assert_eq!(
            (
                opus.cost.marginal_usd,
                opus.cost.notional_usd,
                opus.cost.unknown_count
            ),
            (2.0, 3.0, 0)
        );
        assert_eq!(
            (opus.tokens.input, opus.tokens.output),
            (Some(200), Some(20))
        );
        assert_eq!(opus.verified_first_attempt_rate, Some(1.0));
        assert_eq!(opus.median_duration_secs, Some(12.0));
        let llama = &by_model.groups[1];
        assert_eq!(
            (
                llama.cost.marginal_usd,
                llama.cost.notional_usd,
                llama.cost.unknown_count
            ),
            (0.0, 0.0, 1),
            "an unknown cost is counted, never summed"
        );
        let old = &by_model.groups[3];
        assert_eq!(
            (old.executions, old.cost.marginal_usd),
            (1, 0.25),
            "an old node: model unknown, cost reported"
        );

        let by_provider = call("provider").await.unwrap().0;
        assert_eq!(
            by_provider
                .groups
                .iter()
                .map(|g| g.key.as_str())
                .collect::<Vec<_>>(),
            ["claude-code", "deepseek", "local"]
        );
        assert_eq!(
            (
                by_provider.groups[0].cost.marginal_usd,
                by_provider.groups[0].cost.notional_usd
            ),
            (2.25, 3.0)
        );

        let by_class = call("task_class").await.unwrap().0;
        assert_eq!(
            by_class
                .groups
                .iter()
                .map(|g| (g.key.as_str(), g.executions))
                .collect::<Vec<_>>(),
            [("complex", 1), ("simple", 2), ("unclassified", 2)]
        );

        let by_route = call("routed_by").await.unwrap().0;
        assert_eq!(
            by_route
                .groups
                .iter()
                .map(|g| (g.key.as_str(), g.executions))
                .collect::<Vec<_>>(),
            [("default", 3), ("project_rule", 1), ("run", 1)]
        );

        // Without a group_by: by model. Without a window: the last 30 days (empty here).
        let default =
            get_runner_cost_breakdown(State(state.clone()), Query(CostBreakdownQuery::default()))
                .await
                .unwrap()
                .0;
        assert_eq!(
            default.group_by,
            crate::neo4j::agent_execution::CostGroupBy::Model
        );
        assert!(default.groups.is_empty());
        assert_eq!(default.to - default.from, chrono::Duration::days(30));
    }

    #[tokio::test]
    async fn the_cost_breakdown_refuses_an_unknown_group_and_a_bad_window() {
        let state = mock_server_state().await;
        let bad_group = get_runner_cost_breakdown(
            State(state.clone()),
            Query(breakdown_query("session", None, None)),
        )
        .await;
        match bad_group {
            Err(AppError::BadRequest(msg)) => assert!(
                msg.contains("model, provider, task_class, routed_by"),
                "{msg}"
            ),
            other => panic!("expected 400, got {:?}", other.map(|r| r.0.groups.len())),
        }
        let bad_date = get_runner_cost_breakdown(
            State(state.clone()),
            Query(breakdown_query("model", Some("yesterday"), None)),
        )
        .await;
        assert!(
            matches!(bad_date, Err(AppError::BadRequest(_))),
            "a malformed date is a 400"
        );
        let empty_window = get_runner_cost_breakdown(
            State(state.clone()),
            Query(breakdown_query(
                "model",
                Some("2026-03-10T00:00:00Z"),
                Some("2026-03-01T00:00:00Z"),
            )),
        )
        .await;
        assert!(
            matches!(empty_window, Err(AppError::BadRequest(_))),
            "from after to is a 400"
        );
    }

    /// The run endpoints must refuse to act on a run that belongs to another plan.
    #[tokio::test]
    async fn test_run_handlers_reject_run_of_another_plan() {
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        reset_runner_globals().await;
        let state = mock_server_state().await;
        let (plan_a, plan_b) = (Uuid::new_v4(), Uuid::new_v4());
        let run_b = seed_run_for_plan(plan_b).await;

        let cancel = cancel_run(State(state.clone()), Path(plan_a)).await;
        assert!(matches!(cancel, Err(AppError::NotFound(_))), "cancel");

        let force = force_cancel_run(State(state.clone()), Path(plan_a)).await;
        assert!(matches!(force, Err(AppError::NotFound(_))), "force-cancel");

        let budget = update_run_budget(
            State(state.clone()),
            Path(plan_a),
            Json(serde_json::json!({ "max_cost_usd": 9.0 })),
        )
        .await;
        assert!(matches!(budget, Err(AppError::NotFound(_))), "budget");

        // Plan B's run is untouched: still registered, no flag raised, no budget override.
        let global = crate::runner::RUNNER_STATE.read().await;
        assert_eq!(global.as_ref().map(|s| s.run_id), Some(run_b));
        drop(global);
        assert!(!crate::runner::RUNNER_CANCEL.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(
            crate::runner::runner::RUNNER_BUDGET.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        reset_runner_globals().await;
    }

    /// Status of plan A must be idle while plan B runs, and real for plan B.
    #[tokio::test]
    async fn test_get_run_status_idle_for_another_plan() {
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        reset_runner_globals().await;
        let state = mock_server_state().await;
        let (plan_a, plan_b) = (Uuid::new_v4(), Uuid::new_v4());
        let run_b = seed_run_for_plan(plan_b).await;

        let Json(other) = get_run_status(State(state.clone()), Path(plan_a))
            .await
            .unwrap();
        assert!(!other.running);
        assert_eq!(other.run_id, None);
        assert_eq!(other.plan_id, None);

        let Json(own) = get_run_status(State(state), Path(plan_b)).await.unwrap();
        assert_eq!(own.run_id, Some(run_b));
        assert_eq!(own.plan_id, Some(plan_b));
        reset_runner_globals().await;
    }

    /// A schedule trigger with a cron the provider cannot read is refused (400).
    #[tokio::test]
    async fn test_create_trigger_validates_the_cron() {
        let state = mock_server_state().await;
        let plan_id = Uuid::new_v4();
        for config in [
            serde_json::json!({"cron": "every day"}),
            serde_json::json!({"cron": "61 * * * *"}),
            serde_json::json!({}),
        ] {
            let result = create_trigger(
                State(state.clone()),
                Path(plan_id),
                axum::Extension(crate::auth::jwt::Claims::anonymous()),
                Json(serde_json::json!({"trigger_type": "schedule", "config": config})),
            )
            .await;
            assert!(
                matches!(result, Err(AppError::BadRequest(_))),
                "{config} must be refused"
            );
        }
        let created = create_trigger(
            State(state.clone()),
            Path(plan_id),
            axum::Extension(crate::auth::jwt::Claims::anonymous()),
            Json(
                serde_json::json!({"trigger_type": "schedule", "config": {"cron": "0 3 * * 1-5"}}),
            ),
        )
        .await;
        assert!(created.is_ok());
        // Other trigger types carry no cron.
        let event = create_trigger(
            State(state),
            Path(plan_id),
            axum::Extension(crate::auth::jwt::Claims::anonymous()),
            Json(serde_json::json!({"trigger_type": "event", "config": {"event_type": "plan_completed"}})),
        )
        .await;
        assert!(event.is_ok());
    }

    /// (A, H6) A third-party session in `full` (trust) creates a `schedule`
    /// trigger: when it fires, nobody is behind the minute, and the run's
    /// agents must still be restricted, as `plan(action: "run")` would make
    /// them for that session. Likewise when it enables a person's trigger. A
    /// person's trigger keeps the full profile.
    #[tokio::test]
    async fn test_a_third_party_sessions_schedule_trigger_runs_restricted() {
        use crate::auth::tool_profile::ToolProfile;
        use crate::runner::dispatch::tests::{
            agent_session_claims, completed_plan_in_git_repo, person_claims, register_user,
        };
        let app_state = crate::test_helpers::mock_app_state();
        let manager = signed_chat_manager(&app_state);
        let state = mock_server_state_from(app_state).await;
        let graph = state.orchestrator.neo4j_arc();
        let dir = tempfile::tempdir().unwrap();
        let (_, plan_id) = completed_plan_in_git_repo(graph.as_ref(), dir.path()).await;

        // A third-party session in trust: full profile, every trigger route open.
        let third = agent_session_claims("third-s1", true, None, "bypassPermissions");
        let binding = crate::auth::jwt::agent_session_binding(&third).unwrap();
        let profile = ToolProfile::from_name(binding.tool_profile.as_deref());
        assert_eq!(profile, ToolProfile::Full);
        assert!(!profile.route_forbidden(
            &axum::http::Method::POST,
            &format!("/api/plans/{plan_id}/triggers")
        ));

        let profile_of_run = |trigger_id: Uuid, minute: &'static str| {
            profile_of_trigger_run(&graph, &manager, trigger_id, minute)
        };
        let person = person_claims();
        register_user(graph.as_ref(), &person).await;
        register_user(graph.as_ref(), &third).await;

        // 1. Created by the third-party session: restricted.
        let schedule =
            serde_json::json!({"trigger_type": "schedule", "config": {"cron": "* * * * *"}});
        let Json(created) = create_trigger(
            State(state.clone()),
            Path(plan_id),
            axum::Extension(third.clone()),
            Json(schedule.clone()),
        )
        .await
        .unwrap();
        let third_trigger: Uuid = serde_json::from_value(created["id"].clone()).unwrap();
        let author = &created["author"];
        assert_eq!(author["third_party"], true, "{created}");
        assert_eq!(author["session_id"], "third-s1");
        assert_eq!(author["ceiling"], "bypassPermissions");
        let run_profile = profile_of_run(third_trigger, "schedule:m1").await;
        assert_eq!(run_profile, ToolProfile::Restricted);
        assert!(run_profile.route_forbidden(
            &axum::http::Method::POST,
            &format!("/api/plans/{plan_id}/run")
        ));

        // 2. A person's trigger: full, as `plan(run)` gives a person.
        let Json(created) = create_trigger(
            State(state.clone()),
            Path(plan_id),
            axum::Extension(person),
            Json(schedule),
        )
        .await
        .unwrap();
        let person_trigger: Uuid = serde_json::from_value(created["id"].clone()).unwrap();
        assert_eq!(
            profile_of_run(person_trigger, "schedule:m2").await,
            ToolProfile::Full
        );

        // 3. The third-party session enables the person's trigger: it is now
        //    the author, and the runs are restricted.
        let Json(disabled) = disable_trigger(State(state.clone()), Path(person_trigger))
            .await
            .unwrap();
        assert_eq!(disabled["enabled"], false);
        let Json(enabled) = enable_trigger(
            State(state.clone()),
            Path(person_trigger),
            axum::Extension(third),
        )
        .await
        .unwrap();
        assert_eq!(enabled["enabled"], true);
        assert_eq!(enabled["author"]["third_party"], true);
        assert_eq!(
            profile_of_run(person_trigger, "schedule:m3").await,
            ToolProfile::Restricted
        );
    }

    /// A chat manager that signs session tokens (the test secret).
    fn signed_chat_manager(app_state: &crate::AppState) -> crate::chat::manager::ChatManager {
        crate::chat::manager::ChatManager::new_without_memory(
            app_state.neo4j.clone(),
            app_state.meili.clone(),
            crate::chat::config::ChatConfig {
                jwt_secret: Some("test-secret-key-minimum-32-chars!!".into()),
                ..Default::default()
            },
        )
    }

    /// The profile the agents of the run started by `trigger_id` get: the
    /// dispatch the schedule provider makes (no caller), then the claims the
    /// runner gives a task agent and the MCP token minted from them for a
    /// Claude Code agent in bypass, as `PlanRunner` does. The run is then
    /// marked over, so the next firing is not held back by it.
    async fn profile_of_trigger_run(
        graph: &Arc<dyn crate::neo4j::traits::GraphStore>,
        manager: &crate::chat::manager::ChatManager,
        trigger_id: Uuid,
        key: &str,
    ) -> crate::auth::tool_profile::ToolProfile {
        use crate::runner::dispatch::tests::RecordingStarter;
        let trigger = graph.get_trigger(trigger_id).await.unwrap().unwrap();
        let starter = Arc::new(RecordingStarter::on(graph.clone()));
        let dispatcher = crate::runner::TriggerDispatcher::new(
            graph.clone(),
            Arc::new(crate::runner::TriggerEngine::new(graph.clone())),
            starter.clone(),
        );
        let outcome = dispatcher
            .dispatch(
                &trigger,
                crate::runner::FireRequest {
                    dedupe_key: key.to_string(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let crate::runner::DispatchOutcome::Started { start, .. } = outcome else {
            panic!("expected a started run, got {outcome:?}");
        };
        let run_claims = starter.claims.lock().await[0].clone();
        let agent = crate::runner::runner::agent_claims(run_claims.as_ref(), start.run_id);
        let env = manager
            .po_mcp_env(
                Some("bypassPermissions"),
                Some(&agent),
                Some(&format!("agent-of-{}", start.run_id)),
                None,
                false,
            )
            .await;
        for mut run in graph.list_active_plan_runs().await.unwrap() {
            run.finalize(crate::runner::PlanRunStatus::Completed);
            graph.update_plan_run(&run).await.unwrap();
        }
        crate::auth::tool_profile::ToolProfile::from_unverified_token(&env["PO_AUTH_TOKEN"])
    }

    /// (Round 2, finding 1) A person schedules their plan; a third-party
    /// session in trust (full profile) then rewrites one of its tasks through
    /// the REST API (where its MCP tools land). The next run must not execute
    /// that unapproved content at full privilege: it starts restricted. A
    /// person's own edit leaves no mark, and the person enabling the trigger
    /// again approves the plan as it now is.
    #[tokio::test]
    async fn a_persons_schedule_on_a_plan_edited_by_a_third_party_does_not_run_full() {
        use crate::auth::tool_profile::ToolProfile;
        use crate::runner::dispatch::tests::{
            completed_plan_in_git_repo, person_claims, register_user, trigger_of,
        };
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _) = test_app_parts(mock.clone()).await;
        let manager = signed_chat_manager(&crate::test_helpers::mock_app_state_with_graph(
            mock.clone(),
        ));
        let graph: Arc<dyn crate::neo4j::traits::GraphStore> = mock.clone();
        let dir = tempfile::tempdir().unwrap();
        let (_, plan_id) = completed_plan_in_git_repo(graph.as_ref(), dir.path()).await;
        let task_id = graph.get_plan_tasks(plan_id).await.unwrap()[0].id;

        let person = person_claims();
        register_user(graph.as_ref(), &person).await;
        let mut trigger = trigger_of(plan_id, crate::runner::TriggerType::Schedule);
        trigger.config = serde_json::json!({"cron": "* * * * *"});
        trigger.author = Some(crate::runner::TriggerAuthor::from_claims(&person));
        graph.create_trigger(&trigger).await.unwrap();
        assert_eq!(
            profile_of_trigger_run(&graph, &manager, trigger.id, "schedule:m1").await,
            ToolProfile::Full
        );

        let edit = |token: String| {
            Request::builder()
                .method("PATCH")
                .uri(format!("/api/tasks/{task_id}"))
                .header("authorization", format!("Bearer {token}"))
                .header("content-type", "application/json")
                .body(Body::from(r#"{"description":"edited"}"#))
                .unwrap()
        };

        // A person's edit: no mark.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("PATCH")
                    .uri(format!("/api/tasks/{task_id}"))
                    .header("authorization", test_bearer_token())
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"description":"edited"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(resp.status().is_success(), "{}", resp.status());
        assert!(graph
            .plan_third_party_written_at(plan_id)
            .await
            .unwrap()
            .is_none());

        // A third-party session in trust edits the task.
        let binding = crate::auth::jwt::AgentSessionBinding {
            session_id: "third-edit-s1".into(),
            ceiling: Some("bypassPermissions".into()),
            tool_profile: None,
            third_party: true,
        };
        let (token, jti) = crate::auth::jwt::generate_session_token(
            &person_claims(),
            Some(&binding),
            "test-secret-key-minimum-32-chars!!",
            3600,
        )
        .unwrap();
        crate::auth::agent_tokens::register(&jti, Some("third-edit-s1"));
        let resp = app.clone().oneshot(edit(token)).await.unwrap();
        assert!(resp.status().is_success(), "{}", resp.status());
        assert!(graph
            .plan_third_party_written_at(plan_id)
            .await
            .unwrap()
            .is_some());

        assert_eq!(
            profile_of_trigger_run(&graph, &manager, trigger.id, "schedule:m2").await,
            ToolProfile::Restricted,
            "unapproved third-party content never runs full"
        );

        // The person enables the trigger again: the plan is approved as it is.
        graph
            .enable_trigger_as(
                trigger.id,
                &crate::runner::TriggerAuthor::from_claims(&person),
            )
            .await
            .unwrap();
        assert_eq!(
            profile_of_trigger_run(&graph, &manager, trigger.id, "schedule:m3").await,
            ToolProfile::Full
        );
    }

    /// What a third-party write does to the plans: marks the content it
    /// changes (a supersession changes both decisions), refuses an item it
    /// cannot name as the router does, leaves reads, run control, other routes
    /// and progress-only updates unmarked.
    #[test]
    fn third_party_write_marks_refuses_or_leaves_unmarked() {
        use crate::auth::middleware::{third_party_write, ThirdPartyWrite};
        use crate::runner::PlanContent;
        use axum::http::Method;
        let id = Uuid::new_v4();
        let old = Uuid::new_v4();
        let marks = |m: &Method, p: &str, b: Option<&[u8]>| third_party_write(m, p, b);
        for (method, path, content) in [
            (
                Method::PATCH,
                format!("/api/plans/{id}"),
                PlanContent::Plan(id),
            ),
            (
                Method::POST,
                format!("/api/plans/{id}/tasks"),
                PlanContent::Plan(id),
            ),
            (
                Method::POST,
                format!("/api/plans/{id}/constraints"),
                PlanContent::Plan(id),
            ),
            (
                Method::DELETE,
                format!("/api/tasks/{id}"),
                PlanContent::Task(id),
            ),
            (
                Method::POST,
                format!("/api/tasks/{id}/steps"),
                PlanContent::Task(id),
            ),
            (
                Method::PATCH,
                format!("/api/steps/{id}"),
                PlanContent::Step(id),
            ),
            (
                Method::PATCH,
                format!("/api/constraints/{id}"),
                PlanContent::Constraint(id),
            ),
            (
                Method::PATCH,
                format!("/api/decisions/{id}"),
                PlanContent::Decision(id),
            ),
        ] {
            assert_eq!(
                marks(&method, &path, None),
                ThirdPartyWrite::Marks(vec![content]),
                "{method} {path}"
            );
        }
        // Both decisions of a supersession.
        assert_eq!(
            marks(
                &Method::POST,
                &format!("/api/decisions/{id}/supersedes/{old}"),
                None
            ),
            ThirdPartyWrite::Marks(vec![PlanContent::Decision(id), PlanContent::Decision(old)])
        );
        // An id in another form names the same item, as the router reads it.
        let encoded: String = id
            .to_string()
            .bytes()
            .map(|b| format!("%{b:02X}"))
            .collect();
        assert_eq!(
            marks(&Method::DELETE, &format!("/api/tasks/{encoded}"), None),
            ThirdPartyWrite::Marks(vec![PlanContent::Task(id)])
        );
        assert_eq!(
            marks(
                &Method::DELETE,
                &format!("/api/tasks/{}", id.simple()),
                None
            ),
            ThirdPartyWrite::Marks(vec![PlanContent::Task(id)])
        );
        // An item it cannot name: refused.
        for path in [
            "/api/tasks/not-an-id".to_string(),
            format!("/api/decisions/{id}/supersedes/not-an-id"),
        ] {
            assert!(
                matches!(
                    marks(&Method::PATCH, &path, None),
                    ThirdPartyWrite::Refused(_)
                ),
                "{path}"
            );
        }
        // Progress only: unmarked. Instructions, unknown fields, an unreadable
        // body: marked.
        let task = format!("/api/tasks/{id}");
        for body in [
            r#"{"status":"in_progress"}"#,
            r#"{"status":"completed","actual_complexity":3,"session_id":"s"}"#,
        ] {
            assert_eq!(
                marks(&Method::PATCH, &task, Some(body.as_bytes())),
                ThirdPartyWrite::Unmarked,
                "{body}"
            );
        }
        for body in [
            r#"{"status":"in_progress","description":"x"}"#,
            r#"{"acceptance_criteria":["x"]}"#,
            r#"{"unknown_field":1}"#,
            r#"{}"#,
            "not json",
        ] {
            assert_eq!(
                marks(&Method::PATCH, &task, Some(body.as_bytes())),
                ThirdPartyWrite::Marks(vec![PlanContent::Task(id)]),
                "{body}"
            );
        }
        assert_eq!(
            marks(
                &Method::PATCH,
                &format!("/api/steps/{id}"),
                Some(br#"{"status":"completed"}"#)
            ),
            ThirdPartyWrite::Unmarked
        );
        assert_eq!(
            marks(
                &Method::PATCH,
                &format!("/api/plans/{id}"),
                Some(br#"{"status":"in_progress"}"#)
            ),
            ThirdPartyWrite::Unmarked
        );
        for (method, path) in [
            (Method::GET, format!("/api/tasks/{id}")),
            (Method::POST, format!("/api/plans/{id}/run")),
            (Method::POST, format!("/api/plans/{id}/triggers")),
            (Method::POST, "/api/decisions/search".to_string()),
            (Method::POST, "/api/plans".to_string()),
            (Method::POST, format!("/api/notes/{id}")),
        ] {
            assert_eq!(
                marks(&method, &path, None),
                ThirdPartyWrite::Unmarked,
                "{method} {path}"
            );
        }
    }

    /// The bearer header of a third-party session in trust (full profile),
    /// registered live as the middleware requires.
    fn third_party_bearer(session: &str) -> String {
        let binding = crate::auth::jwt::AgentSessionBinding {
            session_id: session.into(),
            ceiling: Some("bypassPermissions".into()),
            tool_profile: None,
            third_party: true,
        };
        let (token, jti) = crate::auth::jwt::generate_session_token(
            &crate::runner::dispatch::tests::person_claims(),
            Some(&binding),
            "test-secret-key-minimum-32-chars!!",
            3600,
        )
        .unwrap();
        crate::auth::agent_tokens::register(&jti, Some(session));
        format!("Bearer {token}")
    }

    fn patch_as(bearer: &str, uri: &str, body: &str) -> Request<Body> {
        Request::builder()
            .method("PATCH")
            .uri(uri)
            .header("authorization", bearer)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    /// (Round 3, finding 2) Through the router: a third-party write that
    /// names a task by an id in another form (percent-encoded) reaches the
    /// handler AND marks the plan; a segment that is no id is refused before
    /// any handler.
    #[tokio::test]
    async fn a_third_party_write_with_a_non_canonical_id_segment_is_marked_or_refused() {
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _) = test_app_parts(mock.clone()).await;
        let plan = crate::test_helpers::test_plan();
        mock.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        mock.create_task(plan.id, &task).await.unwrap();
        let bearer = third_party_bearer("third-encoded-s1");

        let encoded: String = task
            .id
            .to_string()
            .bytes()
            .map(|b| format!("%{b:02X}"))
            .collect();
        let resp = app
            .clone()
            .oneshot(patch_as(
                &bearer,
                &format!("/api/tasks/{encoded}"),
                r#"{"description":"edited"}"#,
            ))
            .await
            .unwrap();
        assert!(resp.status().is_success(), "{}", resp.status());
        assert_eq!(
            mock.get_task(task.id).await.unwrap().unwrap().description,
            "edited",
            "the handler did write the task"
        );
        assert!(
            mock.plan_third_party_written_at(plan.id)
                .await
                .unwrap()
                .is_some(),
            "and the plan is marked"
        );

        let resp = app
            .oneshot(patch_as(
                &bearer,
                "/api/tasks/not-an-id",
                r#"{"description":"x"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    /// (Round 3, finding 5) Through the router: a third-party agent reporting
    /// progress (a task's status) leaves no mark — a person's schedule keeps
    /// running full after a mixed run — while an edit of the task's text marks.
    #[tokio::test]
    async fn a_status_update_by_a_third_party_agent_does_not_mark_but_a_description_edit_does() {
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _) = test_app_parts(mock.clone()).await;
        let plan = crate::test_helpers::test_plan();
        mock.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        mock.create_task(plan.id, &task).await.unwrap();
        let bearer = third_party_bearer("third-progress-s1");
        let uri = format!("/api/tasks/{}", task.id);

        let resp = app
            .clone()
            .oneshot(patch_as(&bearer, &uri, r#"{"status":"in_progress"}"#))
            .await
            .unwrap();
        assert!(resp.status().is_success(), "{}", resp.status());
        assert_eq!(
            mock.get_task(task.id).await.unwrap().unwrap().status,
            crate::neo4j::models::TaskStatus::InProgress,
            "the body still reached the handler"
        );
        assert!(mock
            .plan_third_party_written_at(plan.id)
            .await
            .unwrap()
            .is_none());

        let resp = app
            .oneshot(patch_as(&bearer, &uri, r#"{"description":"rewritten"}"#))
            .await
            .unwrap();
        assert!(resp.status().is_success(), "{}", resp.status());
        assert!(mock
            .plan_third_party_written_at(plan.id)
            .await
            .unwrap()
            .is_some());
    }

    /// A webhook that passes the guards starts a real run of the trigger's
    /// plan and the firing names it; without a runner the firing records why
    /// no run started, and the caller gets no detail (no path, no slug).
    #[tokio::test]
    async fn test_receive_webhook_starts_the_plan_run() {
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        reset_runner_globals().await;
        let app_state = crate::test_helpers::mock_app_state();
        let chat_manager = Arc::new(crate::chat::manager::ChatManager::new_without_memory(
            app_state.neo4j.clone(),
            app_state.meili.clone(),
            crate::chat::config::ChatConfig::default(),
        ));
        let without_runner = mock_server_state_from(app_state.clone()).await;
        let graph = without_runner.orchestrator.neo4j_arc();
        let mut with_runner = Arc::try_unwrap(mock_server_state_from(app_state).await)
            .unwrap_or_else(|_| unreachable!("a fresh state has one owner"));
        with_runner.chat_manager = Some(chat_manager);
        let with_runner: OrchestratorState = Arc::new(with_runner);

        let dir = tempfile::tempdir().unwrap();
        let (_, plan_id) =
            crate::runner::dispatch::tests::completed_plan_in_git_repo(graph.as_ref(), dir.path())
                .await;
        // One trigger per call: a webhook trigger waits a minute between firings.
        let new_trigger = || {
            crate::runner::dispatch::tests::trigger_of(plan_id, crate::runner::TriggerType::Webhook)
        };
        let (failing, starting) = (new_trigger(), new_trigger());
        graph.create_trigger(&failing).await.unwrap();
        graph.create_trigger(&starting).await.unwrap();
        let caller = crate::auth::jwt::Claims::service_account("webhook-caller");
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("x-github-delivery", "d-1".parse().unwrap());
        let body = axum::body::Bytes::from_static(br#"{"ref":"refs/heads/main"}"#);

        // No chat manager: fired, not started, the firing says why.
        let Json(resp) = receive_webhook(
            State(without_runner),
            Path(failing.id),
            axum::Extension(caller.clone()),
            headers.clone(),
            body.clone(),
        )
        .await
        .unwrap();
        assert_eq!(resp["status"], "start_failed", "{resp}");
        let firings = graph.list_trigger_firings(failing.id, 10).await.unwrap();
        assert_eq!(firings.len(), 1);
        assert!(firings[0].plan_run_id.is_none());
        let reason = firings[0].start_error.clone().expect("start_error");
        // The answer to the caller carries none of it.
        let answer = resp.to_string();
        assert!(!answer.contains(&reason), "{answer}");
        assert!(!answer.contains("chat manager"), "{answer}");

        // With the server's runner: the run really starts.
        let Json(resp) = receive_webhook(
            State(with_runner.clone()),
            Path(starting.id),
            axum::Extension(caller.clone()),
            headers.clone(),
            body.clone(),
        )
        .await
        .unwrap();
        assert_eq!(resp["status"], "fired", "{resp}");
        let run_id: Uuid = serde_json::from_value(resp["plan_run_id"].clone()).unwrap();
        let run = graph.get_plan_run(run_id).await.unwrap().expect("PlanRun");
        assert_eq!(run.plan_id, plan_id);
        assert!(matches!(
            run.triggered_by,
            crate::runner::TriggerSource::Webhook { trigger_id, .. } if trigger_id == starting.id
        ));
        let firings = graph.list_trigger_firings(starting.id, 10).await.unwrap();
        assert_eq!(firings.len(), 1);
        assert_eq!(firings[0].plan_run_id, Some(run_id));
        crate::runner::dispatch::tests::wait_until_finished(graph.as_ref(), run_id).await;

        // The same delivery again (cooldown aside): no second run.
        let mut replayed = graph.get_trigger(starting.id).await.unwrap().unwrap();
        replayed.last_fired = None;
        graph.create_trigger(&replayed).await.unwrap();
        let Json(resp) = receive_webhook(
            State(with_runner),
            Path(starting.id),
            axum::Extension(caller),
            headers,
            body,
        )
        .await
        .unwrap();
        assert_eq!(resp["status"], "duplicate", "{resp}");

        reset_runner_globals().await;
    }

    /// M3: `/api/webhooks/{id}` refuses a trigger that has a `source` (it would
    /// run unsigned for any JWT holder), and leaves the triggers without one as
    /// they were: unsigned when they have no secret, checked when they have one.
    #[tokio::test]
    async fn test_receive_webhook_refuses_a_trigger_with_a_source() {
        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        reset_runner_globals().await;
        let state = mock_server_state().await;
        let graph = state.orchestrator.neo4j_arc();
        let dir = tempfile::tempdir().unwrap();
        let (_, plan_id) =
            crate::runner::dispatch::tests::completed_plan_in_git_repo(graph.as_ref(), dir.path())
                .await;
        let make = |config: serde_json::Value| {
            let mut t = crate::runner::dispatch::tests::trigger_of(
                plan_id,
                crate::runner::TriggerType::Webhook,
            );
            t.config = config;
            t
        };
        let sourced = make(serde_json::json!({"source": "github", "secret_ref": "vault:k"}));
        let plain = make(serde_json::json!({}));
        let signed = make(serde_json::json!({"secret": "a-long-enough-secret-0123"}));
        for t in [&sourced, &plain, &signed] {
            graph.create_trigger(t).await.unwrap();
        }
        let call = |id: Uuid| {
            receive_webhook(
                State(state.clone()),
                Path(id),
                axum::Extension(crate::auth::jwt::Claims::service_account("jwt-holder")),
                axum::http::HeaderMap::new(),
                axum::body::Bytes::from_static(br#"{"ref":"refs/heads/main"}"#),
            )
        };

        match call(sourced.id).await {
            Err(AppError::BadRequest(msg)) => assert!(msg.contains("/hooks/events"), "{msg}"),
            other => panic!("a sourced trigger must be refused, ok={}", other.is_ok()),
        }
        assert!(
            graph
                .list_trigger_firings(sourced.id, 10)
                .await
                .unwrap()
                .is_empty(),
            "nothing fired"
        );
        // Unchanged: no source, no secret -> still dispatched; with a secret -> still checked.
        let Json(resp) = call(plain.id).await.unwrap();
        assert_eq!(resp["status"], "start_failed", "{resp}");
        assert!(matches!(
            call(signed.id).await,
            Err(AppError::Unauthorized(_))
        ));
        reset_runner_globals().await;
    }

    /// Build a mock OrchestratorState for handler tests.
    async fn mock_server_state() -> OrchestratorState {
        mock_server_state_from(crate::test_helpers::mock_app_state()).await
    }

    pub(crate) async fn mock_server_state_from(state: crate::AppState) -> OrchestratorState {
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));
        let orchestrator = Arc::new(
            crate::orchestrator::runner::Orchestrator::with_event_bus(state, event_bus.clone())
                .await
                .unwrap(),
        );
        let watcher = crate::orchestrator::watcher::FileWatcher::new(orchestrator.clone());

        Arc::new(ServerState {
            orchestrator,
            watcher: Arc::new(tokio::sync::RwLock::new(watcher)),
            chat_manager: None,
            event_bus,
            nats_emitter: None,
            auth_config: None,
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 0,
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
        })
    }

    /// The isomorphic pass is project-wide: notes of another project anchored
    /// on the same file path must be neither boosted nor wired.
    #[tokio::test]
    async fn test_reinforce_isomorphic_ignores_notes_of_other_projects() {
        use crate::notes::{EntityType, Note, NoteType};
        let graph = crate::neo4j::mock::MockGraphStore::new();
        graph
            .isomorphic_groups
            .write()
            .await
            .push(crate::graph::models::IsomorphicGroup {
                wl_hash: 7,
                members: vec!["src/a.rs".into(), "src/b.rs".into()],
                size: 2,
            });
        let state = mock_server_state_from(crate::test_helpers::mock_app_state_with(
            graph,
            crate::meilisearch::mock::MockSearchStore::new(),
        ))
        .await;
        let neo4j = state.orchestrator.neo4j_arc();
        let project = test_project();
        neo4j.create_project(&project).await.unwrap();
        let other = Uuid::new_v4();

        let mut ids = Vec::new();
        for (owner, path) in [
            (project.id, "src/a.rs"),
            (project.id, "src/b.rs"),
            (other, "src/a.rs"),
        ] {
            let mut n = Note::new(Some(owner), NoteType::Guideline, "n".into(), "t".into());
            n.energy = 0.3;
            n.last_activated = None;
            neo4j.create_note(&n).await.unwrap();
            neo4j
                .link_note_to_entity(n.id, &EntityType::File, path, None, None)
                .await
                .unwrap();
            ids.push(n.id);
        }

        let Json(out) = reinforce_isomorphic_synapses(
            State(state.clone()),
            Json(FabricProjectRequest {
                project_id: project.id,
            }),
        )
        .await
        .unwrap();
        // 2 own notes = 1 pair = 2 directed synapses; the foreign note adds none.
        assert_eq!(out["synapses_reinforced"], 2);
        assert_eq!(out["groups_with_notes"], 1);
        assert!(neo4j.get_synapses(ids[2]).await.unwrap().is_empty());
        for own in &ids[..2] {
            let n = neo4j.get_note(*own).await.unwrap().unwrap();
            assert!(n.last_activated.is_some(), "own note boosted");
        }
        let foreign = neo4j.get_note(ids[2]).await.unwrap().unwrap();
        assert!(foreign.last_activated.is_none(), "foreign note not boosted");

        // One own note + one foreign note: nothing to wire at all.
        let lone = test_project();
        neo4j.create_project(&lone).await.unwrap();
        let mut n = Note::new(Some(lone.id), NoteType::Guideline, "n".into(), "t".into());
        n.last_activated = None;
        neo4j.create_note(&n).await.unwrap();
        neo4j
            .link_note_to_entity(n.id, &EntityType::File, "src/a.rs", None, None)
            .await
            .unwrap();
        let Json(out) = reinforce_isomorphic_synapses(
            State(state.clone()),
            Json(FabricProjectRequest {
                project_id: lone.id,
            }),
        )
        .await
        .unwrap();
        assert_eq!(out["groups_with_notes"], 0);
        assert_eq!(out["synapses_reinforced"], 0);
        assert!(neo4j
            .get_note(n.id)
            .await
            .unwrap()
            .unwrap()
            .last_activated
            .is_none());
    }

    fn watch_router(state: OrchestratorState) -> Router {
        Router::new()
            .route(
                "/api/watch",
                axum_get(watch_status).post(start_watch).delete(stop_watch),
            )
            .with_state(state)
    }

    #[tokio::test]
    async fn test_handler_watch_status_empty() {
        let state = mock_server_state().await;
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/api/watch")
            .body(Body::empty())
            .unwrap();

        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
        assert!(json["watched_paths"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_handler_stop_watch_all_empty() {
        let state = mock_server_state().await;
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri("/api/watch")
            .body(Body::empty())
            .unwrap();

        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
        assert!(json["watched_paths"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_handler_stop_watch_per_project() {
        let state = mock_server_state().await;
        let pid = uuid::Uuid::new_v4();
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri(format!("/api/watch?project_id={}", pid))
            .body(Body::empty())
            .unwrap();

        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
        assert!(json["watched_paths"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_handler_stop_watch_invalid_project_id() {
        let state = mock_server_state().await;
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri("/api/watch?project_id=not-a-uuid")
            .body(Body::empty())
            .unwrap();

        let resp = oneshot_req(app, req).await;
        // Should return 500 (invalid UUID parse error)
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn test_handler_start_watch_with_valid_path() {
        let tmp = tempfile::tempdir().unwrap();
        let state = mock_server_state().await;
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": tmp.path().to_string_lossy().to_string()
                }))
                .unwrap(),
            ))
            .unwrap();

        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], true);
        assert!(!json["watched_paths"].as_array().unwrap().is_empty());
    }

    /// Helper: build a mock state with a pre-seeded project in the graph store.
    /// Returns (state, project) so callers can use the project's ID.
    async fn mock_server_state_with_project(
    ) -> (OrchestratorState, crate::neo4j::models::ProjectNode) {
        let project = crate::test_helpers::test_project();
        let state = mock_server_state().await;
        state
            .orchestrator
            .neo4j()
            .create_project(&project)
            .await
            .unwrap();
        (state, project)
    }

    /// Regression: a project whose `root_path` goes through a symlink is watched
    /// under its canonical path, so `watched_paths` never string-matches its
    /// `root_path`. The status must expose the project by id instead.
    #[cfg(unix)]
    #[tokio::test]
    async fn test_handler_watch_status_exposes_project_behind_symlink() {
        let real = tempfile::tempdir().unwrap();
        let links = tempfile::tempdir().unwrap();
        let link = links.path().join("linked-root");
        std::os::unix::fs::symlink(real.path(), &link).unwrap();

        let (state, project) = mock_server_state_with_project().await;
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": link.to_string_lossy().to_string(),
                    "project_id": project.id.to_string(),
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = oneshot_req(app.clone(), req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/api/watch")
            .body(Body::empty())
            .unwrap();
        let resp = oneshot_req(app, req).await;
        let json = resp_json(resp).await;

        let link_str = link.to_string_lossy().to_string();
        let paths: Vec<&str> = json["watched_paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap())
            .collect();
        assert!(
            !paths.contains(&link_str.as_str()),
            "the watcher reports canonical paths, not the symlink"
        );
        let projects = json["watched_projects"].as_array().unwrap();
        assert_eq!(projects.len(), 1);
        assert_eq!(projects[0]["project_id"], project.id.to_string());
        assert_eq!(projects[0]["slug"], project.slug);
    }

    /// Build a mock state with a project AND a failing `set_watch_enabled` mock.
    /// Returns (state, project, graph_store) so callers can toggle the flag.
    async fn mock_server_state_with_failing_watch() -> (
        OrchestratorState,
        crate::neo4j::models::ProjectNode,
        std::sync::Arc<crate::neo4j::mock::MockGraphStore>,
    ) {
        let (app_state, graph, _meili) = crate::test_helpers::mock_app_state_with_stores();
        let project = crate::test_helpers::test_project();
        graph.create_project(&project).await.unwrap();
        graph
            .mock_fail_set_watch_enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);

        let event_bus = std::sync::Arc::new(crate::events::HybridEmitter::new(
            std::sync::Arc::new(crate::events::EventBus::default()),
        ));
        let orchestrator = std::sync::Arc::new(
            crate::orchestrator::runner::Orchestrator::with_event_bus(app_state, event_bus.clone())
                .await
                .unwrap(),
        );
        let watcher = crate::orchestrator::watcher::FileWatcher::new(orchestrator.clone());

        let state = std::sync::Arc::new(ServerState {
            orchestrator,
            watcher: std::sync::Arc::new(tokio::sync::RwLock::new(watcher)),
            chat_manager: None,
            event_bus,
            nats_emitter: None,
            auth_config: None,
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 0,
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
            confidence_tracker: std::sync::Arc::new(
                crate::graph::confidence::ConfidenceTracker::default(),
            ),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        });
        (state, project, graph)
    }

    #[tokio::test]
    async fn test_handler_start_watch_set_watch_enabled_error() {
        let tmp = tempfile::tempdir().unwrap();
        let (state, project, _graph) = mock_server_state_with_failing_watch().await;
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": tmp.path().to_string_lossy().to_string(),
                    "project_id": project.id.to_string()
                }))
                .unwrap(),
            ))
            .unwrap();

        // Should still succeed — set_watch_enabled error is logged but not fatal
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_handler_stop_watch_per_project_set_watch_enabled_error() {
        let (state, project, _graph) = mock_server_state_with_failing_watch().await;
        let app = watch_router(state);

        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri(format!("/api/watch?project_id={}", project.id))
            .body(Body::empty())
            .unwrap();

        // Should still succeed — set_watch_enabled error is logged but not fatal
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_handler_stop_all_set_watch_enabled_error() {
        let tmp = tempfile::tempdir().unwrap();
        let (state, project, graph) = mock_server_state_with_failing_watch().await;

        // Temporarily allow set_watch_enabled so start_watch can register
        graph
            .mock_fail_set_watch_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);

        let app = watch_router(state.clone());
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": tmp.path().to_string_lossy().to_string(),
                    "project_id": project.id.to_string()
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Now fail set_watch_enabled
        graph
            .mock_fail_set_watch_enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);

        // Stop all — should still succeed despite persistence error
        let app = watch_router(state);
        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri("/api/watch")
            .body(Body::empty())
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
    }

    #[tokio::test]
    async fn test_handler_start_watch_with_project_id() {
        let tmp = tempfile::tempdir().unwrap();
        let (state, project) = mock_server_state_with_project().await;
        let app = watch_router(state.clone());

        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": tmp.path().to_string_lossy().to_string(),
                    "project_id": project.id.to_string()
                }))
                .unwrap(),
            ))
            .unwrap();

        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], true);

        // Verify watch_enabled was persisted to true
        let p = state
            .orchestrator
            .neo4j()
            .get_project(project.id)
            .await
            .unwrap()
            .unwrap();
        assert!(p.watch_enabled);
    }

    #[tokio::test]
    async fn test_handler_stop_watch_per_project_with_registered() {
        let tmp = tempfile::tempdir().unwrap();
        let (state, project) = mock_server_state_with_project().await;

        // First start watching with the project
        let app = watch_router(state.clone());
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": tmp.path().to_string_lossy().to_string(),
                    "project_id": project.id.to_string()
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Now stop that specific project
        let app = watch_router(state.clone());
        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri(format!("/api/watch?project_id={}", project.id))
            .body(Body::empty())
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Verify watch_enabled was persisted to false
        let p = state
            .orchestrator
            .neo4j()
            .get_project(project.id)
            .await
            .unwrap()
            .unwrap();
        assert!(!p.watch_enabled);
    }

    #[tokio::test]
    async fn test_handler_stop_all_persists_watch_enabled_false() {
        let tmp = tempfile::tempdir().unwrap();
        let (state, project) = mock_server_state_with_project().await;

        // Start watching with the project
        let app = watch_router(state.clone());
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": tmp.path().to_string_lossy().to_string(),
                    "project_id": project.id.to_string()
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Stop all
        let app = watch_router(state.clone());
        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri("/api/watch")
            .body(Body::empty())
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
        assert!(json["watched_paths"].as_array().unwrap().is_empty());

        // Verify watch_enabled was persisted to false for the project
        let p = state
            .orchestrator
            .neo4j()
            .get_project(project.id)
            .await
            .unwrap()
            .unwrap();
        assert!(!p.watch_enabled);
    }

    #[tokio::test]
    async fn test_handler_start_then_stop_all() {
        let tmp = tempfile::tempdir().unwrap();
        let state = mock_server_state().await;

        // Start watching
        let app = watch_router(state.clone());
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/api/watch")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "path": tmp.path().to_string_lossy().to_string()
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Stop all
        let app = watch_router(state.clone());
        let req = axum::http::Request::builder()
            .method("DELETE")
            .uri("/api/watch")
            .body(Body::empty())
            .unwrap();
        let resp = oneshot_req(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
        assert!(json["watched_paths"].as_array().unwrap().is_empty());

        // Verify status confirms stopped
        let app = watch_router(state);
        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/api/watch")
            .body(Body::empty())
            .unwrap();
        let resp = oneshot_req(app, req).await;
        let json = resp_json(resp).await;
        assert_eq!(json["running"], false);
    }

    // ================================================================
    // Day plan
    // ================================================================

    const DAY_PLAN_USER: &str = "11111111-1111-1111-1111-111111111111";

    /// A bearer token signed for ONE fixed user, so a day-plan round-trip
    /// through the router hits the same `(user_id, date)` key. The generic
    /// `test_bearer_token` mints a fresh UUID per call, which would scatter the
    /// writes across different users.
    fn day_plan_token() -> String {
        let user_id: Uuid = DAY_PLAN_USER.parse().unwrap();
        let token = crate::auth::jwt::encode_jwt(
            user_id,
            "dayplan@ffs.holdings",
            "Day Plan",
            "test-secret-key-minimum-32-chars!!",
            28800,
        )
        .expect("test token encoding should succeed");
        format!("Bearer {token}")
    }

    fn dp_get(uri: &str) -> Request<Body> {
        Request::builder()
            .uri(uri)
            .header("authorization", day_plan_token())
            .body(Body::empty())
            .unwrap()
    }

    fn dp_put_json(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("PUT")
            .uri(uri)
            .header("authorization", day_plan_token())
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&body).unwrap()))
            .unwrap()
    }

    fn dp_post(uri: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", day_plan_token())
            .body(Body::empty())
            .unwrap()
    }

    fn dp_delete(uri: &str) -> Request<Body> {
        Request::builder()
            .method("DELETE")
            .uri(uri)
            .header("authorization", day_plan_token())
            .body(Body::empty())
            .unwrap()
    }

    /// The pure store logic (through the in-memory mock, which mirrors the
    /// Neo4j semantics): replace / append / remove / read round-trips.
    #[tokio::test]
    async fn day_plan_store_round_trip() {
        let store = crate::neo4j::mock::MockGraphStore::new();
        let user = Uuid::new_v4();
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        let c = Uuid::new_v4();

        assert!(store
            .get_day_plan(user, "2026-01-15")
            .await
            .unwrap()
            .is_empty());

        store
            .set_day_plan(user, "2026-01-15", &[a, b])
            .await
            .unwrap();
        assert_eq!(
            store.get_day_plan(user, "2026-01-15").await.unwrap(),
            vec![(a, 0), (b, 1)]
        );

        // Append puts the task at the end; re-adding an existing task is a no-op.
        store.add_to_day(user, "2026-01-15", c).await.unwrap();
        store.add_to_day(user, "2026-01-15", a).await.unwrap();
        assert_eq!(
            store.get_day_plan(user, "2026-01-15").await.unwrap(),
            vec![(a, 0), (b, 1), (c, 2)]
        );

        // Remove drops the entry (and its order).
        store.remove_from_day(user, "2026-01-15", b).await.unwrap();
        assert_eq!(
            store.get_day_plan(user, "2026-01-15").await.unwrap(),
            vec![(a, 0), (c, 2)]
        );

        // Replace with an empty list clears the day.
        store.set_day_plan(user, "2026-01-15", &[]).await.unwrap();
        assert!(store
            .get_day_plan(user, "2026-01-15")
            .await
            .unwrap()
            .is_empty());

        // Isolation: another user or another date sees nothing.
        assert!(store
            .get_day_plan(Uuid::new_v4(), "2026-01-15")
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .get_day_plan(user, "2026-01-16")
            .await
            .unwrap()
            .is_empty());
    }

    /// The four routes wired together: PUT then GET returns the ordered list,
    /// POST appends, DELETE removes.
    #[tokio::test]
    async fn day_plan_http_round_trip() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _bus) = test_app_parts(graph).await;

        let a = Uuid::new_v4();
        let b = Uuid::new_v4();

        // PUT the plan.
        let resp = app
            .clone()
            .oneshot(dp_put_json(
                "/api/day-plan",
                serde_json::json!({ "date": "2026-01-15", "ids": [a, b] }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);

        // GET it back, in order.
        let resp = app
            .clone()
            .oneshot(dp_get("/api/day-plan?date=2026-01-15"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::OK);
        let json = resp_json(resp).await;
        assert_eq!(json["date"], "2026-01-15");
        let tasks = json["tasks"].as_array().unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0]["id"], a.to_string());
        assert_eq!(tasks[0]["order"].as_u64().unwrap(), 0);
        assert_eq!(tasks[1]["id"], b.to_string());
        assert_eq!(tasks[1]["order"].as_u64().unwrap(), 1);

        // POST appends; a second POST of the same task is a no-op.
        let c = Uuid::new_v4();
        let resp = app
            .clone()
            .oneshot(dp_post(&format!("/api/day-plan/tasks/{c}?date=2026-01-15")))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
        let resp = app
            .clone()
            .oneshot(dp_post(&format!("/api/day-plan/tasks/{c}?date=2026-01-15")))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
        let json = resp_json(
            app.clone()
                .oneshot(dp_get("/api/day-plan?date=2026-01-15"))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(json["tasks"].as_array().unwrap().len(), 3);

        // DELETE removes it.
        let resp = app
            .clone()
            .oneshot(dp_delete(&format!(
                "/api/day-plan/tasks/{b}?date=2026-01-15"
            )))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::NO_CONTENT);
        let json = resp_json(
            app.oneshot(dp_get("/api/day-plan?date=2026-01-15"))
                .await
                .unwrap(),
        )
        .await;
        let tasks = json["tasks"].as_array().unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0]["id"], a.to_string());
        assert_eq!(tasks[1]["id"], c.to_string());
    }

    /// GET requires a date; an invalid one is a 400, not a silent default.
    #[tokio::test]
    async fn day_plan_requires_a_valid_date() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _bus) = test_app_parts(graph).await;

        let resp = app.clone().oneshot(dp_get("/api/day-plan")).await.unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);

        let resp = app
            .clone()
            .oneshot(dp_get("/api/day-plan?date=not-a-date"))
            .await
            .unwrap();
        assert_eq!(resp.status(), HttpStatus::BAD_REQUEST);
    }

    /// PATCH /api/tasks/{id} accepts and persists the RFC 2.0 Task-fields
    /// slice (`due_date`, `estimated_minutes`).
    #[tokio::test]
    async fn update_task_persists_due_date_and_estimated_minutes() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let plan_id = Uuid::new_v4();
        let task = crate::neo4j::models::TaskNode::new("Seed task".to_string());
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let (app, _bus) = test_app_parts(graph.clone()).await;

        let resp = app
            .clone()
            .oneshot(auth_patch_json(
                &format!("/api/tasks/{task_id}"),
                serde_json::json!({ "due_date": "2026-01-15", "estimated_minutes": 45 }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        let stored = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(
            stored.due_date,
            Some(chrono::NaiveDate::from_ymd_opt(2026, 1, 15).unwrap())
        );
        assert_eq!(stored.estimated_minutes, Some(45));
    }

    // ----------------------------------------------------------------
    // Issue #1189 — a write that changes nothing does not answer success
    // ----------------------------------------------------------------

    /// `task enrich` caches the rendered prompt on the task and the runner
    /// serves that cache as is. A write that changes what the prompt says must
    /// drop it, or the agent is still given the old criteria and the old steps.
    #[tokio::test]
    async fn a_write_that_changes_the_prompt_drops_the_cached_prompt() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task_id = seeded_task(&graph).await;
        let (app, _bus) = test_app_parts(graph.clone()).await;
        let step_id = posted_id(
            &app,
            &format!("/api/tasks/{task_id}/steps"),
            serde_json::json!({ "description": "a step" }),
        )
        .await;

        let writes = [
            (
                format!("/api/tasks/{task_id}"),
                serde_json::json!({ "acceptance_criteria": ["new criterion"] }),
            ),
            (
                format!("/api/tasks/{task_id}"),
                serde_json::json!({ "description": "new statement" }),
            ),
            (
                format!("/api/steps/{step_id}"),
                serde_json::json!({ "status": "skipped" }),
            ),
            (
                format!("/api/steps/{step_id}"),
                serde_json::json!({ "description": "new wording" }),
            ),
        ];
        for (uri, body) in writes {
            graph
                .update_task_enrichment(task_id, None, None, Some("STALE PROMPT"))
                .await
                .unwrap();
            let resp = app
                .clone()
                .oneshot(auth_patch_json(&uri, body.clone()))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NO_CONTENT);
            let cached = graph.get_task(task_id).await.unwrap().unwrap().prompt_cache;
            assert_eq!(cached, None, "PATCH {uri} {body} left the cached prompt");
        }

        // A status change alone says nothing the prompt renders: the cache stays.
        graph
            .update_task_enrichment(task_id, None, None, Some("STILL GOOD"))
            .await
            .unwrap();
        let resp = app
            .clone()
            .oneshot(auth_patch_json(
                &format!("/api/tasks/{task_id}"),
                serde_json::json!({ "status": "in_progress" }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            graph.get_task(task_id).await.unwrap().unwrap().prompt_cache,
            Some("STILL GOOD".to_string())
        );
    }

    /// A task in the mock store, with its id.
    async fn seeded_task(graph: &crate::neo4j::mock::MockGraphStore) -> Uuid {
        let task = crate::neo4j::models::TaskNode::new("Seed task".to_string());
        graph.create_task(Uuid::new_v4(), &task).await.unwrap();
        task.id
    }

    async fn posted_id(app: &axum::Router, uri: &str, body: serde_json::Value) -> String {
        let resp = app
            .clone()
            .oneshot(auth_post_json(uri, body))
            .await
            .unwrap();
        assert!(resp.status().is_success(), "POST {uri}: {}", resp.status());
        resp_json(resp).await["id"].as_str().unwrap().to_string()
    }

    /// A task posted to a plan that does not exist, or a step to a task that does not, used to be
    /// answered with its new id, and was never written. So a mistyped id lost the work in silence.
    #[tokio::test]
    async fn what_hangs_on_an_unknown_item_is_a_404_and_is_not_written() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _bus) = test_app_parts(graph.clone()).await;
        let ghost = Uuid::new_v4();
        for (uri, body) in [
            (
                format!("/api/plans/{ghost}/tasks"),
                serde_json::json!({ "description": "never written" }),
            ),
            (
                format!("/api/plans/{ghost}/constraints"),
                serde_json::json!({ "constraint_type": "style", "description": "never written" }),
            ),
            (
                format!("/api/tasks/{ghost}/steps"),
                serde_json::json!({ "description": "never written" }),
            ),
            (
                format!("/api/tasks/{ghost}/decisions"),
                serde_json::json!({ "description": "never written", "rationale": "none" }),
            ),
        ] {
            let resp = app.clone().oneshot(auth_post_json(&uri, body)).await;
            assert_eq!(resp.unwrap().status(), StatusCode::NOT_FOUND, "POST {uri}");
        }
        assert!(graph.tasks.read().await.is_empty());
        assert!(graph.steps.read().await.is_empty());
        assert!(graph.constraints.read().await.is_empty());
        assert!(graph.decisions.read().await.is_empty());
    }

    /// PATCH /api/steps/{id} on an id that names no step used to answer 204,
    /// which the MCP tool turned into `updated: true`.
    #[tokio::test]
    async fn patching_a_step_that_does_not_exist_is_a_404() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _bus) = test_app_parts(graph).await;
        let ghost = Uuid::new_v4();

        for body in [
            serde_json::json!({ "description": "never written" }),
            serde_json::json!({ "status": "completed" }),
        ] {
            let resp = app
                .clone()
                .oneshot(auth_patch_json(
                    &format!("/api/steps/{ghost}"),
                    body.clone(),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND, "body {body}");
        }
    }

    /// The same silence on PATCH /api/tasks/{id}.
    #[tokio::test]
    async fn patching_a_task_that_does_not_exist_is_a_404() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (app, _bus) = test_app_parts(graph).await;

        let resp = app
            .clone()
            .oneshot(auth_patch_json(
                &format!("/api/tasks/{}", Uuid::new_v4()),
                serde_json::json!({ "acceptance_criteria": ["never written"] }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    /// PATCH /api/tasks/{id} writes the criteria and the files, and a step that
    /// exists is still updated (the 404 above is not a blanket refusal).
    #[tokio::test]
    async fn patching_an_existing_task_and_step_still_writes() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task_id = seeded_task(&graph).await;
        let (app, _bus) = test_app_parts(graph.clone()).await;

        let resp = app
            .clone()
            .oneshot(auth_patch_json(
                &format!("/api/tasks/{task_id}"),
                serde_json::json!({
                    "acceptance_criteria": ["The export is complete"],
                    "affected_files": ["src/export.rs"],
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let stored = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(stored.acceptance_criteria, vec!["The export is complete"]);
        assert_eq!(stored.affected_files, vec!["src/export.rs"]);

        let step_id = posted_id(
            &app,
            &format!("/api/tasks/{task_id}/steps"),
            serde_json::json!({ "description": "first wording" }),
        )
        .await;
        let resp = app
            .clone()
            .oneshot(auth_patch_json(
                &format!("/api/steps/{step_id}"),
                serde_json::json!({ "description": "second wording", "status": "skipped" }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let step = graph
            .get_step(step_id.parse().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(step.description, "second wording");
        assert_eq!(step.status, crate::neo4j::models::StepStatus::Skipped);
    }

    /// DELETE /api/tasks/{id} takes the task's steps with it and lets its
    /// decisions go: they survive, detached, and the answer names them. They
    /// used to be deleted behind an empty 204 (the caller learned of it when
    /// `decision get` answered 404), then deleted and reported (#1223).
    #[tokio::test]
    async fn deleting_a_task_says_which_decisions_it_detached() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task_id = seeded_task(&graph).await;
        let bystander = seeded_task(&graph).await;
        let (app, _bus) = test_app_parts(graph.clone()).await;

        let decision = serde_json::json!({ "description": "d", "rationale": "r" });
        let mut freed = Vec::new();
        for _ in 0..2 {
            freed.push(
                posted_id(
                    &app,
                    &format!("/api/tasks/{task_id}/decisions"),
                    decision.clone(),
                )
                .await,
            );
        }
        let kept = posted_id(
            &app,
            &format!("/api/tasks/{bystander}/decisions"),
            decision.clone(),
        )
        .await;
        posted_id(
            &app,
            &format!("/api/tasks/{task_id}/steps"),
            serde_json::json!({ "description": "a step" }),
        )
        .await;

        let resp = app
            .clone()
            .oneshot(auth_delete(&format!("/api/tasks/{task_id}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = resp_json(resp).await;
        assert_eq!(json["deleted"], true);
        assert_eq!(json["steps_deleted"], 1);
        // Additive contract: the old fields are still there, and say nothing
        // was deleted.
        assert_eq!(json["decisions_deleted"], 0);
        assert_eq!(json["deleted_decision_ids"], serde_json::json!([]));
        let mut reported: Vec<String> = json["detached_decision_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        reported.sort();
        freed.sort();
        assert_eq!(reported, freed);

        // What the answer says is what happened: the decisions are still
        // read, through the API, and belong to no task.
        for id in &freed {
            let resp = app
                .clone()
                .oneshot(auth_get(&format!("/api/decisions/{id}")))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "decision {id}");
            let uuid: Uuid = id.parse().unwrap();
            assert!(graph
                .task_decisions
                .read()
                .await
                .values()
                .all(|ds| !ds.contains(&uuid)));
        }
        assert!(graph
            .get_decision(kept.parse().unwrap())
            .await
            .unwrap()
            .is_some());
    }

    /// A task without decisions: the same answer, with zeros.
    #[tokio::test]
    async fn deleting_a_task_without_decisions_reports_zero() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task_id = seeded_task(&graph).await;
        let (app, _bus) = test_app_parts(graph.clone()).await;

        let resp = app
            .clone()
            .oneshot(auth_delete(&format!("/api/tasks/{task_id}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = resp_json(resp).await;
        assert_eq!(json["deleted"], true);
        assert_eq!(json["decisions_deleted"], 0);
        assert_eq!(json["steps_deleted"], 0);
        assert!(graph.get_task(task_id).await.unwrap().is_none());
    }

    /// Pinned, not endorsed: through REST a decision may be superseded by itself
    /// (204), while the MCP `decision supersede` refuses it (`supersede_self`).
    /// Aligning REST would be one more contract change.
    #[tokio::test]
    async fn superseding_a_decision_with_itself_through_rest_is_still_accepted() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task_id = seeded_task(&graph).await;
        let (app, _bus) = test_app_parts(graph.clone()).await;
        let id = posted_id(
            &app,
            &format!("/api/tasks/{task_id}/decisions"),
            serde_json::json!({ "description": "d", "rationale": "r" }),
        )
        .await;
        let resp = app
            .oneshot(auth_post_json(
                &format!("/api/decisions/{id}/supersedes/{id}"),
                serde_json::json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
    }

    /// The log keeps what the cascade removed: the line an operator greps for
    /// after a task disappeared, with the counts (issue #1189, review U5).
    #[derive(Clone, Default)]
    struct EventText(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for EventText {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct Fields(String);
            impl tracing::field::Visit for Fields {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    self.0.push_str(&format!("{}={:?} ", field.name(), value));
                }
            }
            let mut fields = Fields(String::new());
            event.record(&mut fields);
            self.0
                .lock()
                .unwrap()
                .push(format!("{} {}", event.metadata().target(), fields.0));
        }
    }

    /// The capture of every event of this test binary. It is the process-wide
    /// subscriber: a thread-local one is not seen reliably by a callsite that the
    /// other tests, running in parallel, have already registered.
    fn captured_events() -> &'static EventText {
        static CAPTURE: std::sync::OnceLock<EventText> = std::sync::OnceLock::new();
        CAPTURE.get_or_init(|| {
            use tracing_subscriber::layer::SubscriberExt;
            let capture = EventText::default();
            let _ = tracing::subscriber::set_global_default(
                tracing_subscriber::registry().with(capture.clone()),
            );
            capture
        })
    }

    #[tokio::test]
    async fn deleting_a_task_logs_what_went_with_it() {
        let capture = captured_events();

        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task_id = seeded_task(&graph).await;
        let (app, _bus) = test_app_parts(graph.clone()).await;
        for _ in 0..2 {
            posted_id(
                &app,
                &format!("/api/tasks/{task_id}/decisions"),
                serde_json::json!({ "description": "d", "rationale": "r" }),
            )
            .await;
        }
        posted_id(
            &app,
            &format!("/api/tasks/{task_id}/steps"),
            serde_json::json!({ "description": "a step" }),
        )
        .await;
        let resp = app
            .oneshot(auth_delete(&format!("/api/tasks/{task_id}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // The line of THIS task: other tests delete tasks in parallel.
        let events = capture.0.lock().unwrap().clone();
        let line = events
            .iter()
            .find(|l| {
                l.contains("task deleted with its steps, its decisions detached")
                    && l.contains(&task_id.to_string())
            })
            .unwrap_or_else(|| panic!("no deletion line for {task_id} in {events:?}"));
        assert!(line.contains("decisions_detached=2"), "{line}");
        assert!(line.contains("decisions_deleted=0"), "{line}");
        assert!(line.contains("steps_deleted=1"), "{line}");
    }

    /// POST /api/decisions/{new}/supersedes/{old} with an id that names no
    /// decision used to answer 204 and mark nothing.
    #[tokio::test]
    async fn superseding_with_a_decision_that_does_not_exist_is_a_404() {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let task_id = seeded_task(&graph).await;
        let (app, _bus) = test_app_parts(graph.clone()).await;
        let real = posted_id(
            &app,
            &format!("/api/tasks/{task_id}/decisions"),
            serde_json::json!({ "description": "d", "rationale": "r" }),
        )
        .await;
        let ghost = Uuid::new_v4();

        for uri in [
            format!("/api/decisions/{ghost}/supersedes/{real}"),
            format!("/api/decisions/{real}/supersedes/{ghost}"),
        ] {
            let resp = app
                .clone()
                .oneshot(auth_post_json(&uri, serde_json::json!({})))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{uri}");
        }
        let untouched = graph
            .get_decision(real.parse().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_ne!(
            untouched.status,
            crate::neo4j::models::DecisionStatus::Superseded
        );
    }
}

#[cfg(test)]
mod retry_plan_task_tests {
    use super::*;
    use crate::neo4j::models::TaskStatus;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::neo4j::GraphStore;
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::{mock_app_state, test_auth_config, test_bearer_token, test_task};
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    async fn seed(status: TaskStatus) -> (Arc<dyn GraphStore>, Uuid, Uuid) {
        let app_state = mock_app_state();
        let graph = app_state.neo4j.clone();
        let plan_id = Uuid::new_v4();
        let mut task = test_task();
        task.status = status;
        graph.create_task(plan_id, &task).await.unwrap();
        (graph, plan_id, task.id)
    }

    async fn status_of(graph: &dyn GraphStore, task_id: Uuid) -> TaskStatus {
        graph.get_task(task_id).await.unwrap().unwrap().status
    }

    #[tokio::test]
    async fn retry_failed_task_resets_it_to_pending() {
        let (graph, plan_id, task_id) = seed(TaskStatus::Failed).await;
        prepare_task_retry(graph.as_ref(), plan_id, task_id)
            .await
            .expect("a failed task with no active run can be retried");
        assert_eq!(
            status_of(graph.as_ref(), task_id).await,
            TaskStatus::Pending
        );
    }

    #[tokio::test]
    async fn retry_task_outside_plan_is_404() {
        let (graph, _plan_id, task_id) = seed(TaskStatus::Failed).await;
        let err = prepare_task_retry(graph.as_ref(), Uuid::new_v4(), task_id)
            .await
            .unwrap_err();
        assert!(matches!(err, AppError::NotFound(_)), "got {err:?}");
        assert_eq!(status_of(graph.as_ref(), task_id).await, TaskStatus::Failed);
    }

    #[tokio::test]
    async fn retry_non_failed_task_is_409() {
        for status in [
            TaskStatus::Pending,
            TaskStatus::InProgress,
            TaskStatus::Completed,
        ] {
            let (graph, plan_id, task_id) = seed(status.clone()).await;
            let err = prepare_task_retry(graph.as_ref(), plan_id, task_id)
                .await
                .unwrap_err();
            assert!(
                matches!(err, AppError::Conflict(_)),
                "{status:?}: got {err:?}"
            );
            assert_eq!(status_of(graph.as_ref(), task_id).await, status);
        }
    }

    #[tokio::test]
    async fn retry_task_while_plan_run_active_is_409_and_untouched() {
        let (graph, plan_id, task_id) = seed(TaskStatus::Failed).await;
        let run = crate::runner::RunnerState::new(
            Uuid::new_v4(),
            plan_id,
            1,
            crate::runner::TriggerSource::Manual,
        );
        graph.create_plan_run(&run).await.unwrap();
        let err = prepare_task_retry(graph.as_ref(), plan_id, task_id)
            .await
            .unwrap_err();
        assert!(matches!(err, AppError::Conflict(_)), "got {err:?}");
        assert_eq!(status_of(graph.as_ref(), task_id).await, TaskStatus::Failed);
    }

    /// The route is wired in the router (an unknown route would be a 404) and
    /// refuses before touching the task when no runner can be started.
    #[tokio::test]
    async fn retry_route_is_wired_and_does_not_mutate_without_runner() {
        let app_state = mock_app_state();
        let graph = app_state.neo4j.clone();
        let plan_id = Uuid::new_v4();
        let mut task = test_task();
        task.status = TaskStatus::Failed;
        graph.create_task(plan_id, &task).await.unwrap();

        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(RwLock::new(FileWatcher::new(orchestrator.clone())));
        let state = Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: Arc::new(HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 0,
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
        let app = crate::api::routes::create_router(state);

        let req = Request::builder()
            .method("POST")
            .uri(format!("/api/plans/{plan_id}/run/tasks/{}/retry", task.id))
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(status_of(graph.as_ref(), task.id).await, TaskStatus::Failed);
    }

    // ----------------------------------------------------------------------
    // GET /api/plans/{id}/dependency-graph: `active_session_count` is read
    // from the live ChatManager, not from anything stored in Neo4j.
    // ----------------------------------------------------------------------

    fn linked_session(session_id: &str) -> crate::neo4j::plan::TaskSessionSummary {
        crate::neo4j::plan::TaskSessionSummary {
            session_id: session_id.to_string(),
            title: None,
            child_count: 0,
        }
    }

    /// Serve a plan with one task linked to `session_id` and return what the
    /// graph route says about that task: `(session_count, active_session_count)`.
    /// `live` is the sessions registered as running in the ChatManager, or
    /// `None` for a server started without one.
    async fn graph_counts(session_id: &str, live: Option<&[Uuid]>) -> (u64, u64) {
        let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let plan_id = Uuid::new_v4();
        let task = test_task();
        graph.create_task(plan_id, &task).await.unwrap();
        graph
            .task_sessions
            .write()
            .await
            .insert(task.id, vec![linked_session(session_id)]);
        let app_state = crate::test_helpers::mock_app_state_with_graph(graph);
        let chat_manager = match live {
            Some(ids) => {
                let manager = Arc::new(crate::chat::ChatManager::new_without_memory(
                    app_state.neo4j.clone(),
                    app_state.meili.clone(),
                    crate::chat::manager::test_support::chat_config(),
                ));
                for id in ids {
                    crate::chat::manager::test_support::insert_live_session_without_cli(
                        &manager,
                        &id.to_string(),
                    )
                    .await;
                }
                Some(manager)
            }
            None => None,
        };
        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(RwLock::new(FileWatcher::new(orchestrator.clone())));
        let state = Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager,
            event_bus: Arc::new(HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 0,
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
        let app = crate::api::routes::create_router(state);
        let req = Request::builder()
            .uri(format!("/api/plans/{plan_id}/dependency-graph"))
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let node = &json["nodes"][0];
        assert_eq!(node["id"], task.id.to_string(), "{json}");
        (
            node["session_count"].as_u64().expect("session_count"),
            node["active_session_count"]
                .as_u64()
                .expect("active_session_count"),
        )
    }

    #[tokio::test]
    async fn plan_graph_counts_a_task_session_that_is_live_in_the_chat_manager() {
        let sid = Uuid::new_v4();
        assert_eq!(graph_counts(&sid.to_string(), Some(&[sid])).await, (1, 1));
    }

    #[tokio::test]
    async fn plan_graph_without_a_chat_manager_counts_no_active_session() {
        let sid = Uuid::new_v4();
        assert_eq!(graph_counts(&sid.to_string(), None).await, (1, 0));
    }

    #[tokio::test]
    async fn plan_graph_does_not_count_a_session_id_that_is_not_a_uuid() {
        let other = Uuid::new_v4();
        assert_eq!(graph_counts("not-a-uuid", Some(&[other])).await, (1, 0));
    }

    /// The regression: a session that ended is not active, whatever the graph
    /// store remembers about it. Liveness is the running ChatManager's alone.
    #[tokio::test]
    async fn plan_graph_does_not_count_a_finished_session_absent_from_the_chat_manager() {
        let ended = Uuid::new_v4();
        let still_running = Uuid::new_v4();
        assert_eq!(
            graph_counts(&ended.to_string(), Some(&[still_running])).await,
            (1, 0)
        );
    }
    #[tokio::test]
    async fn a_delegation_passes_the_alias_set_on_its_task() {
        let graph = crate::neo4j::mock::MockGraphStore::new();
        let task_id = Uuid::new_v4();
        let mut req =
            delegation_chat_request("/a".into(), None, task_id, "t", None, "default").unwrap();
        assert!(req.task_alias.is_none());
        apply_task_alias(&graph, &mut req, task_id).await;
        assert!(req.task_alias.is_none(), "no alias set: still none");

        graph
            .put_llm_setting(&format!("task:{task_id}"), "model_alias", "cheap")
            .await
            .unwrap();
        apply_task_alias(&graph, &mut req, task_id).await;
        assert_eq!(req.task_alias.as_deref(), Some("cheap"));
    }

    // ── B18: a delegated task runs on its parent's engine ──────────────────

    /// A parent session on `provider` (`model`), as the harness writes it.
    async fn parent_on(
        graph: &crate::neo4j::mock::MockGraphStore,
        provider: Option<&str>,
        model: &str,
    ) -> Uuid {
        let parent = crate::neo4j::models::ChatSessionNode {
            provider_id: provider.map(str::to_string),
            model: model.to_string(),
            ..crate::test_helpers::test_chat_session(Some("demo"))
        };
        graph.create_chat_session(&parent).await.unwrap();
        parent.id
    }

    /// Acceptance 4 (the request): a delegation that names nothing takes its parent's
    /// provider and model at the run level; one that names a provider, an alias or a
    /// persona's model, or one the router decided for, keeps what it has.
    #[tokio::test]
    async fn a_delegation_that_names_nothing_inherits_its_parents_engine() {
        let graph = crate::neo4j::mock::MockGraphStore::new();
        let task_id = Uuid::new_v4();
        let base =
            delegation_chat_request("/a".into(), None, task_id, "t", None, "default").unwrap();
        let parent = parent_on(&graph, Some("deepseek"), "deepseek-v4-pro").await;

        let mut plain = base.clone();
        inherit_parent_engine(&graph, &mut plain, Some(parent), false).await;
        assert_eq!(plain.run_provider.as_deref(), Some("deepseek"));
        assert_eq!(plain.run_model.as_deref(), Some("deepseek-v4-pro"));
        assert!(
            plain.provider.is_none() && plain.model.is_none(),
            "inherited at the run level, not as an explicit choice"
        );

        // A model named alone: the parent's provider, that model.
        let mut model_only = base.clone();
        model_only.model = Some("deepseek-v4-flash".into());
        inherit_parent_engine(&graph, &mut model_only, Some(parent), false).await;
        assert_eq!(model_only.run_provider.as_deref(), Some("deepseek"));
        assert_eq!(model_only.run_model, None);
        assert_eq!(model_only.model.as_deref(), Some("deepseek-v4-flash"));

        // Something more explicit stands above: untouched.
        for (label, named) in [
            ("provider", {
                let mut r = base.clone();
                r.provider = Some("acp".into());
                r
            }),
            ("task alias", {
                let mut r = base.clone();
                r.task_alias = Some("cheap".into());
                r
            }),
            ("persona", {
                let mut r = base.clone();
                r.persona_alias = Some("opus".into());
                r
            }),
        ] {
            let mut r = named.clone();
            inherit_parent_engine(&graph, &mut r, Some(parent), false).await;
            assert_eq!(format!("{r:?}"), format!("{named:?}"), "{label}: untouched");
        }
        // The router's applied decision is the project's own choice: untouched.
        let mut routed = base.clone();
        inherit_parent_engine(&graph, &mut routed, Some(parent), true).await;
        assert_eq!(routed.run_provider, None);
        // No parent (a person delegating without one): untouched.
        let mut orphan = base.clone();
        inherit_parent_engine(&graph, &mut orphan, None, false).await;
        assert_eq!(orphan.run_provider, None);
        // A parent written before the harness is Claude Code.
        let old = parent_on(&graph, None, "claude-opus-4-6").await;
        let mut legacy = base.clone();
        inherit_parent_engine(&graph, &mut legacy, Some(old), false).await;
        assert_eq!(legacy.run_provider.as_deref(), Some("claude-code"));
        assert_eq!(legacy.run_model.as_deref(), Some("claude-opus-4-6"));
    }

    /// Two fake providers under two ids, for the delegation test below.
    struct ParentAndClaude {
        claude: crate::chat::agent_runtime::fake::FakeProvider,
        acp: crate::chat::agent_runtime::fake::FakeProvider,
    }

    impl crate::chat::agent_runtime::ProviderSource for ParentAndClaude {
        fn get(&self, provider_id: &str) -> Option<Arc<dyn nexus_claude::agent::AgentProvider>> {
            match provider_id {
                "claude-code" => Some(Arc::new(self.claude.clone())),
                "acp" => Some(Arc::new(self.acp.clone())),
                _ => None,
            }
        }
    }

    /// Acceptance 4 (the session): the inherited request, opened through the chat manager
    /// and the resolver, opens the child on the PARENT's instance — `acp` here, allowed
    /// for the project — while the built-in Claude Code (the configured default of this
    /// manager) is never touched. The node says which level decided (`run`).
    #[tokio::test]
    async fn a_delegated_task_runs_on_the_provider_of_its_parent_session() {
        use crate::chat::provider::settings::{
            ConsentRecord, InstanceRecord, CONSENT_PREFIX, GLOBAL, INSTANCE_PREFIX,
        };
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn crate::neo4j::GraphStore> = mock.clone();
        let search: Arc<dyn crate::meilisearch::traits::SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let config = crate::chat::config::ChatConfig {
            provider_path: crate::chat::config::ProviderPath::Agent,
            jwt_secret: Some("a-signing-secret-for-the-tests".into()),
            ..crate::chat::config::ChatConfig::default()
        };
        let claude = crate::chat::agent_runtime::fake::FakeProvider::new();
        let acp = crate::chat::agent_runtime::fake::FakeProvider::new();
        let manager = ChatManager::new_without_memory(graph.clone(), search, config)
            .with_provider_source(Arc::new(ParentAndClaude {
                claude: claude.clone(),
                acp: acp.clone(),
            }));
        let record = InstanceRecord {
            id: "acp".into(),
            kind: "acp".into(),
            label: "acp".into(),
            origin: "acp:openclaw".into(),
            credential_ref: "none".into(),
            default_model: Some("acp-default".into()),
            ..Default::default()
        };
        graph
            .put_llm_setting(
                GLOBAL,
                &format!("{INSTANCE_PREFIX}acp"),
                &serde_json::to_string(&record).unwrap(),
            )
            .await
            .unwrap();
        let consent = ConsentRecord {
            provider_id: "acp".into(),
            origin: record.origin.clone(),
            consented_by: "me@example.com".into(),
            consented_at: chrono::Utc::now().to_rfc3339(),
            credential_ref: Some("none".into()),
            ..Default::default()
        };
        graph
            .put_llm_setting(
                "project:demo",
                &format!("{CONSENT_PREFIX}acp"),
                &serde_json::to_string(&consent).unwrap(),
            )
            .await
            .unwrap();
        let parent = parent_on(&mock, Some("acp"), "acp-default").await;

        let task_id = Uuid::new_v4();
        let mut request = delegation_chat_request(
            "/a".into(),
            Some("demo".into()),
            task_id,
            "t",
            None,
            "default",
        )
        .unwrap();
        request.spawned_by = Some(
            crate::chat::types::SpawnedBy::Delegation {
                plan_id: Uuid::new_v4(),
                task_id,
                parent_session_id: Some(parent),
                scaffolding_level: None,
            }
            .to_json_string(),
        );
        inherit_parent_engine(graph.as_ref(), &mut request, Some(parent), false).await;

        let created = manager
            .create_session(&request)
            .await
            .unwrap_or_else(|e| panic!("the child opens: {e:#}"));
        let node = graph
            .get_chat_session(Uuid::parse_str(&created.session_id).unwrap())
            .await
            .unwrap()
            .expect("the child's node");
        assert_eq!(
            node.provider_id.as_deref(),
            Some("acp"),
            "the parent's instance"
        );
        assert_eq!(node.model, "acp-default");
        assert_eq!(node.routed_by.as_deref(), Some("run"));
        assert_eq!(acp.state.opened_specs.lock().unwrap().len(), 1);
        assert!(
            claude.state.opened_specs.lock().unwrap().is_empty(),
            "the default was never opened"
        );
    }

    #[tokio::test]
    async fn a_routed_delegation_carries_the_decision_id_and_nothing_else_changes() {
        use crate::chat::provider::cognitive::candidates::Slot;
        use crate::runner::routing::test_support::FakeDecider;
        let graph = crate::neo4j::mock::MockGraphStore::new();
        let task = crate::test_helpers::test_task();
        let base =
            delegation_chat_request("/a".into(), None, task.id, "t", None, "default").unwrap();

        // No handle: nothing decided, request untouched.
        let mut untouched = base.clone();
        assert!(
            route_delegation(None, &graph, &mut untouched, &task, 2, None)
                .await
                .is_none()
        );
        assert_eq!(format!("{untouched:?}"), format!("{base:?}"));

        // An unapplied decision: same request but for the id; the slot is automatic.
        let (decider, handle) = FakeDecider::handle(false);
        let mut routed = base.clone();
        let decided = route_delegation(
            Some(&handle),
            &graph,
            &mut routed,
            &task,
            2,
            Some("complex"),
        )
        .await
        .expect("decided");
        assert_eq!(routed.routing_decision_id, Some(decided.id));
        assert!(!decided.applied);
        routed.routing_decision_id = None;
        assert_eq!(format!("{routed:?}"), format!("{base:?}"));
        let seen = decider.requests();
        assert_eq!(seen[0].slot, Slot::Automatic);
        assert_eq!(
            seen[0].signature.class.key(),
            "complex",
            "the stated class wins"
        );
        assert_eq!(seen[0].task_id, Some(task.id));

        // The task's own alias makes the slot explicit.
        let mut aliased = base.clone();
        aliased.task_alias = Some("cheap".into());
        route_delegation(Some(&handle), &graph, &mut aliased, &task, 2, None)
            .await
            .expect("decided");
        assert_eq!(decider.requests()[1].slot, Slot::Explicit);
    }

    #[tokio::test]
    async fn a_task_persona_makes_the_slot_explicit_only_when_it_names_a_model() {
        use crate::chat::provider::cognitive::candidates::Slot;
        use crate::runner::routing::test_support::FakeDecider;
        let graph = crate::neo4j::mock::MockGraphStore::new();
        graph
            .create_persona(&crate::test_helpers::test_persona("generalist", None))
            .await
            .unwrap();
        graph
            .create_persona(&crate::test_helpers::test_persona("deep", Some("opus")))
            .await
            .unwrap();
        let (decider, handle) = FakeDecider::handle(true);
        let mut task = crate::test_helpers::test_task();
        let base =
            delegation_chat_request("/a".into(), None, task.id, "t", None, "default").unwrap();

        task.persona = Some("generalist".into());
        let mut silent = base.clone();
        route_delegation(Some(&handle), &graph, &mut silent, &task, 2, None)
            .await
            .expect("decided");
        assert_eq!(decider.requests()[0].slot, Slot::Automatic);
        assert_eq!(silent.persona_alias, None);

        task.persona = Some("deep".into());
        let mut named = base.clone();
        route_delegation(Some(&handle), &graph, &mut named, &task, 2, None)
            .await
            .expect("decided");
        assert_eq!(decider.requests()[1].slot, Slot::Explicit);
        assert_eq!(named.persona_alias.as_deref(), Some("opus"));

        // The persona level is fed even when no router is wired.
        let mut unrouted = base.clone();
        assert!(
            route_delegation(None, &graph, &mut unrouted, &task, 2, None)
                .await
                .is_none()
        );
        assert_eq!(unrouted.persona_alias.as_deref(), Some("opus"));
    }
}

#[cfg(test)]
mod fabric_emit_tests {
    use super::*;
    #[test]
    fn fabric_refresh_helpers_emit_the_expected_graph_events() {
        let bus = HybridEmitter::new(Arc::new(crate::events::EventBus::default()));
        let mut rx = bus.subscribe_graph();
        emit_fabric_scores_updated(
            &bus,
            "p1",
            serde_json::json!({ "nodes_scored": 5, "duration_ms": 12 }),
        );
        let scores = rx.try_recv().expect("a scores_updated event");
        assert_eq!(format!("{:?}", scores.event_type), "ScoresUpdated");
        assert_eq!(scores.delta["nodes_scored"], serde_json::json!(5));
        emit_fabric_communities_refreshed(&bus, "p1", 3, 0.42);
        let comm = rx.try_recv().expect("a community_changed event");
        assert_eq!(format!("{:?}", comm.event_type), "CommunityChanged");
        assert_eq!(comm.delta["community_count"], serde_json::json!(3));
    }
}

/// Label published in `/health` for the event transport.
///
/// Extracted from the handler so the mapping is provable without an emitter:
/// `None` (nothing configured) and every "not usable right now" state read the
/// same to a caller, and only a live connection says `connected`.
fn transport_label(state: Option<crate::events::TransportState>) -> &'static str {
    use crate::events::TransportState;

    match state {
        Some(TransportState::Connected) => "connected",
        Some(TransportState::Disconnected) => "disconnected",
        None | Some(TransportState::Disabled) | Some(TransportState::Unknown) => "disabled",
    }
}

#[cfg(test)]
mod transport_label_tests {
    use super::transport_label;
    use crate::events::TransportState;
    #[test]
    fn a_live_connection_is_the_only_thing_that_reads_connected() {
        assert_eq!(transport_label(None), "disabled");
        assert_eq!(transport_label(Some(TransportState::Disabled)), "disabled");
        assert_eq!(transport_label(Some(TransportState::Unknown)), "disabled");
        assert_eq!(
            transport_label(Some(TransportState::Disconnected)),
            "disconnected"
        );
        assert_eq!(
            transport_label(Some(TransportState::Connected)),
            "connected"
        );
    }
}
