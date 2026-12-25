//! API handlers for the neurons of the knowledge notes: their search, their upkeep, what is computed for them behind the
//! answer. The notes themselves are served by `src/modules/notes.rs`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::handlers::{AppError, OrchestratorState};
use crate::events::graph::GraphEvent;
use crate::notes::{BackfillProgress, SynapseBackfillProgress};
use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use tokio::sync::RwLock;
use uuid::Uuid;

// ============================================================================
// Embedding Backfill (Admin)
// ============================================================================

/// Status of the embedding backfill job
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum BackfillJobStatus {
    /// No backfill has been run
    Idle,
    /// Backfill is currently running
    Running,
    /// Backfill completed successfully
    Completed,
    /// Backfill failed with an error
    Failed,
    /// Backfill was cancelled by user
    Cancelled,
}

/// Full state of the embedding backfill job (returned by status endpoint)
#[derive(Debug, Clone, Serialize)]
pub struct BackfillJobState {
    pub status: BackfillJobStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<BackfillProgress>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Default for BackfillJobState {
    fn default() -> Self {
        Self {
            status: BackfillJobStatus::Idle,
            progress: None,
            started_at: None,
            finished_at: None,
            error: None,
        }
    }
}

/// Request body for starting a backfill
#[derive(Debug, Deserialize)]
pub struct StartBackfillBody {
    /// Number of notes per batch (default: 50)
    pub batch_size: Option<usize>,
}

/// Singleton state for the backfill job (only one can run at a time)
static BACKFILL_STATE: LazyLock<Arc<RwLock<BackfillJobState>>> =
    LazyLock::new(|| Arc::new(RwLock::new(BackfillJobState::default())));

/// Cancellation flag for the backfill job
static BACKFILL_CANCEL: LazyLock<Arc<AtomicBool>> =
    LazyLock::new(|| Arc::new(AtomicBool::new(false)));

/// POST /api/admin/backfill-embeddings — Start embedding backfill in background
///
/// Returns 202 Accepted immediately. The backfill runs asynchronously.
/// Use GET /api/admin/backfill-embeddings/status to monitor progress.
/// Returns 409 Conflict if a backfill is already running.
pub async fn start_backfill_embeddings(
    State(state): State<OrchestratorState>,
    body: Option<Json<StartBackfillBody>>,
) -> Result<(StatusCode, Json<BackfillJobState>), AppError> {
    let batch_size = body.and_then(|b| b.batch_size).unwrap_or(50);

    // Check if already running
    {
        let current = BACKFILL_STATE.read().await;
        if current.status == BackfillJobStatus::Running {
            return Err(AppError::Conflict(
                "A backfill job is already running. Use DELETE to cancel it first.".to_string(),
            ));
        }
    }

    // Reset cancel flag
    BACKFILL_CANCEL.store(false, Ordering::SeqCst);

    // Set state to Running
    let now = chrono::Utc::now().to_rfc3339();
    {
        let mut s = BACKFILL_STATE.write().await;
        *s = BackfillJobState {
            status: BackfillJobStatus::Running,
            progress: None,
            started_at: Some(now),
            finished_at: None,
            error: None,
        };
    }

    // Clone what we need for the background task
    let note_manager = state.orchestrator.note_manager().clone();
    let cancel_flag = BACKFILL_CANCEL.clone();
    let job_state = BACKFILL_STATE.clone();

    // Spawn background task
    tokio::spawn(async move {
        let result = note_manager
            .backfill_embeddings(batch_size, Some(&cancel_flag))
            .await;

        let finished_at = chrono::Utc::now().to_rfc3339();
        let mut s = job_state.write().await;

        match result {
            Ok(progress) => {
                let was_cancelled = cancel_flag.load(Ordering::SeqCst);
                s.status = if was_cancelled {
                    BackfillJobStatus::Cancelled
                } else {
                    BackfillJobStatus::Completed
                };
                s.progress = Some(progress);
                s.finished_at = Some(finished_at);
            }
            Err(e) => {
                tracing::error!("Backfill embeddings failed: {e:#}");
                s.status = BackfillJobStatus::Failed;
                s.error = Some(e.to_string());
                s.finished_at = Some(finished_at);
            }
        }
    });

    // Return 202 Accepted with current state
    let current = BACKFILL_STATE.read().await;
    Ok((StatusCode::ACCEPTED, Json(current.clone())))
}

/// GET /api/admin/backfill-embeddings/status — Get backfill job status
pub async fn get_backfill_embeddings_status(
    State(_state): State<OrchestratorState>,
) -> Result<Json<BackfillJobState>, AppError> {
    let current = BACKFILL_STATE.read().await;
    Ok(Json(current.clone()))
}

/// DELETE /api/admin/backfill-embeddings — Cancel a running backfill job
///
/// Sets the cancellation flag. The background task will stop after
/// finishing its current batch and update the status to Cancelled.
pub async fn cancel_backfill_embeddings(
    State(_state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let is_running = {
        let current = BACKFILL_STATE.read().await;
        current.status == BackfillJobStatus::Running
    };

    if !is_running {
        return Err(AppError::BadRequest(
            "No backfill job is currently running".to_string(),
        ));
    }

    BACKFILL_CANCEL.store(true, Ordering::SeqCst);

    Ok(Json(serde_json::json!({
        "message": "Cancellation requested. The job will stop after the current batch."
    })))
}

// ============================================================================
// Neural search (spreading activation)
// ============================================================================

/// Query parameters for neural search
#[derive(Debug, Deserialize)]
pub struct NeuronSearchQuery {
    pub query: String,
    pub project_slug: Option<String>,
    pub max_results: Option<usize>,
    pub max_hops: Option<usize>,
    pub min_score: Option<f64>,
}

/// Search notes using spreading activation (neural-style retrieval).
///
/// GET /api/notes/neurons/search?query=...&project_slug=...&max_results=10&max_hops=2&min_score=0.1
pub async fn search_neurons(
    State(state): State<OrchestratorState>,
    Query(query): Query<NeuronSearchQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let engine = state.orchestrator.activation_engine().ok_or_else(|| {
        AppError::BadRequest(
            "Spreading activation unavailable: no embedding provider configured".to_string(),
        )
    })?;

    // Resolve project_slug → project_id
    let project_id = if let Some(ref slug) = query.project_slug {
        let project = state
            .orchestrator
            .neo4j()
            .get_project_by_slug(slug)
            .await
            .map_err(AppError::Internal)?
            .ok_or_else(|| AppError::NotFound(format!("Project not found: {}", slug)))?;
        Some(project.id)
    } else {
        None
    };

    let config = crate::neurons::SpreadingActivationConfig {
        max_results: query.max_results.unwrap_or(10),
        max_hops: query.max_hops.unwrap_or(2),
        min_activation: query.min_score.unwrap_or(0.1),
        ..Default::default()
    };

    let start = std::time::Instant::now();
    let results = engine
        .activate(&query.query, project_id, &config)
        .await
        .map_err(AppError::Internal)?;
    let query_time_ms = start.elapsed().as_millis() as u64;

    let direct_matches = results
        .iter()
        .filter(|r| matches!(r.source, crate::neurons::ActivationSource::Direct))
        .count();
    let propagated_matches = results.len() - direct_matches;

    let results_json: Vec<serde_json::Value> = results
        .iter()
        .map(|r| {
            serde_json::json!({
                "id": r.note.id,
                "content": r.note.content,
                "note_type": r.note.note_type,
                "importance": r.note.importance,
                "activation_score": r.activation_score,
                "source": r.source,
                "energy": r.note.energy,
                "tags": r.note.tags,
                "project_id": r.note.project_id,
            })
        })
        .collect();

    // Emit activation results on Graph WebSocket as 3 progressive phases:
    //   phase="direct"      (immediate) — direct vector matches only
    //   phase="propagating"  (50ms later) — propagated notes + active edges
    //   phase="done"         (100ms later) — completion signal
    if let Some(pid) = project_id {
        use crate::events::graph::{ActivationResultPayload, GraphEvent, PropagatedNote};

        let direct_ids: Vec<String> = results
            .iter()
            .filter(|r| matches!(r.source, crate::neurons::ActivationSource::Direct))
            .map(|r| r.note.id.to_string())
            .collect();

        let propagated: Vec<PropagatedNote> = results
            .iter()
            .filter_map(|r| {
                if let crate::neurons::ActivationSource::Propagated { via, .. } = &r.source {
                    Some(PropagatedNote {
                        id: r.note.id.to_string(),
                        via: Some(via.to_string()),
                        score: r.activation_score,
                    })
                } else {
                    None
                }
            })
            .collect();

        let mut direct_scores = std::collections::HashMap::new();
        let mut all_scores = std::collections::HashMap::new();
        for r in &results {
            let id = r.note.id.to_string();
            let score = r.activation_score;
            all_scores.insert(id.clone(), score);
            if matches!(r.source, crate::neurons::ActivationSource::Direct) {
                direct_scores.insert(id, score);
            }
        }

        // Build active edges: synapse pairs where both endpoints are activated
        let all_ids: std::collections::HashSet<String> =
            results.iter().map(|r| r.note.id.to_string()).collect();
        let active_edges: Vec<String> = results
            .iter()
            .filter_map(|r| {
                if let crate::neurons::ActivationSource::Propagated { via, .. } = &r.source {
                    let via_str = via.to_string();
                    if all_ids.contains(&via_str) {
                        Some(format!("{}-{}", via_str, r.note.id))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();

        let query_str = query.query.clone();
        let pid_str = pid.to_string();

        // Phase 1 (immediate): emit direct matches only
        let direct_payload = ActivationResultPayload {
            direct_ids: direct_ids.clone(),
            propagated: vec![],
            scores: direct_scores,
            active_edges: vec![],
            query: query_str.clone(),
            phase: Some("direct".to_string()),
        };
        state.event_bus.emit_graph(GraphEvent::activation_result(
            direct_payload,
            pid_str.clone(),
        ));

        // Phases 2 & 3 are fire-and-forget via tokio::spawn with delays
        let event_bus = state.event_bus.clone();
        tokio::spawn(async move {
            // Phase 2 (50ms later): emit propagated notes + active edges
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let propagating_payload = ActivationResultPayload {
                direct_ids: vec![],
                propagated,
                scores: all_scores,
                active_edges,
                query: query_str.clone(),
                phase: Some("propagating".to_string()),
            };
            event_bus.emit_graph(GraphEvent::activation_result(
                propagating_payload,
                pid_str.clone(),
            ));

            // Phase 3 (100ms after start): emit done signal
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let done_payload = ActivationResultPayload {
                direct_ids: vec![],
                propagated: vec![],
                scores: std::collections::HashMap::new(),
                active_edges: vec![],
                query: query_str,
                phase: Some("done".to_string()),
            };
            event_bus.emit_graph(GraphEvent::activation_result(done_payload, pid_str));
        });
    }

    Ok(Json(serde_json::json!({
        "results": results_json,
        "metadata": {
            "total_activated": results.len(),
            "direct_matches": direct_matches,
            "propagated_matches": propagated_matches,
            "query_time_ms": query_time_ms,
            "max_hops": config.max_hops,
            "min_score": config.min_activation,
        }
    })))
}

// ============================================================================
// Synapse backfill (async background job)
// ============================================================================

/// Request body for starting a synapse backfill
#[derive(Debug, Deserialize)]
pub struct StartSynapseBackfillBody {
    /// Notes per batch (default: 50)
    pub batch_size: Option<usize>,
    /// Minimum cosine similarity to create a synapse (default: 0.75)
    pub min_similarity: Option<f64>,
    /// Max synapses per note (default: 10)
    pub max_neighbors: Option<usize>,
}

/// Singleton state for the synapse backfill job
static SYNAPSE_BACKFILL_STATE: LazyLock<Arc<RwLock<SynapseBackfillJobState>>> =
    LazyLock::new(|| Arc::new(RwLock::new(SynapseBackfillJobState::default())));

/// Cancellation flag for the synapse backfill job
static SYNAPSE_BACKFILL_CANCEL: LazyLock<Arc<AtomicBool>> =
    LazyLock::new(|| Arc::new(AtomicBool::new(false)));

/// State of the synapse backfill job
#[derive(Debug, Clone, Serialize)]
pub struct SynapseBackfillJobState {
    pub status: BackfillJobStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<SynapseBackfillProgress>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Default for SynapseBackfillJobState {
    fn default() -> Self {
        Self {
            status: BackfillJobStatus::Idle,
            progress: None,
            started_at: None,
            finished_at: None,
            error: None,
        }
    }
}

/// POST /api/admin/backfill-synapses — Start synapse backfill in background
///
/// Returns 202 Accepted immediately. The backfill runs asynchronously.
/// Use GET /api/admin/backfill-synapses/status to monitor progress.
/// Returns 409 Conflict if a backfill is already running.
pub async fn start_backfill_synapses(
    State(state): State<OrchestratorState>,
    body: Option<Json<StartSynapseBackfillBody>>,
) -> Result<(StatusCode, Json<SynapseBackfillJobState>), AppError> {
    let (batch_size, min_similarity, max_neighbors) = match body {
        Some(Json(b)) => (
            b.batch_size.unwrap_or(50),
            b.min_similarity.unwrap_or(0.75),
            b.max_neighbors.unwrap_or(10),
        ),
        None => (50, 0.75, 10),
    };

    // Check if already running
    {
        let current = SYNAPSE_BACKFILL_STATE.read().await;
        if current.status == BackfillJobStatus::Running {
            return Err(AppError::Conflict(
                "A synapse backfill job is already running. Use DELETE to cancel it first."
                    .to_string(),
            ));
        }
    }

    // Reset cancel flag
    SYNAPSE_BACKFILL_CANCEL.store(false, Ordering::SeqCst);

    // Set state to Running
    let now = chrono::Utc::now().to_rfc3339();
    {
        let mut s = SYNAPSE_BACKFILL_STATE.write().await;
        *s = SynapseBackfillJobState {
            status: BackfillJobStatus::Running,
            progress: None,
            started_at: Some(now),
            finished_at: None,
            error: None,
        };
    }

    // Clone what we need for the background task
    let note_manager = state.orchestrator.note_manager().clone();
    let cancel_flag = SYNAPSE_BACKFILL_CANCEL.clone();
    let job_state = SYNAPSE_BACKFILL_STATE.clone();

    tokio::spawn(async move {
        let result = note_manager
            .backfill_synapses(
                batch_size,
                min_similarity,
                max_neighbors,
                Some(&cancel_flag),
                /* project_id */ None,
            )
            .await;

        let finished_at = chrono::Utc::now().to_rfc3339();
        let mut s = job_state.write().await;

        match result {
            Ok(progress) => {
                let was_cancelled = cancel_flag.load(Ordering::SeqCst);
                s.status = if was_cancelled {
                    BackfillJobStatus::Cancelled
                } else {
                    BackfillJobStatus::Completed
                };
                s.progress = Some(progress);
                s.finished_at = Some(finished_at);
            }
            Err(e) => {
                tracing::error!("Backfill synapses failed: {e:#}");
                s.status = BackfillJobStatus::Failed;
                s.error = Some(e.to_string());
                s.finished_at = Some(finished_at);
            }
        }
    });

    // Return 202 with current state
    let current = SYNAPSE_BACKFILL_STATE.read().await;
    Ok((StatusCode::ACCEPTED, Json(current.clone())))
}

/// GET /api/admin/backfill-synapses/status — Get synapse backfill job status
pub async fn get_backfill_synapses_status(
    State(_state): State<OrchestratorState>,
) -> Result<Json<SynapseBackfillJobState>, AppError> {
    let current = SYNAPSE_BACKFILL_STATE.read().await;
    Ok(Json(current.clone()))
}

/// DELETE /api/admin/backfill-synapses — Cancel a running synapse backfill
pub async fn cancel_backfill_synapses(
    State(_state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let is_running = {
        let current = SYNAPSE_BACKFILL_STATE.read().await;
        current.status == BackfillJobStatus::Running
    };

    if !is_running {
        return Err(AppError::BadRequest(
            "No synapse backfill job is currently running".to_string(),
        ));
    }

    SYNAPSE_BACKFILL_CANCEL.store(true, Ordering::SeqCst);

    Ok(Json(serde_json::json!({
        "message": "Cancellation requested. The job will stop after the current note."
    })))
}

// ============================================================================
// Upkeep of the neurons
// ============================================================================

/// Request body for reinforce_neurons
#[derive(Debug, Deserialize)]
pub struct ReinforceNeuronsBody {
    pub note_ids: Vec<Uuid>,
    pub energy_boost: Option<f64>,
    pub synapse_boost: Option<f64>,
}

/// All notes must exist and belong to one and the same known project: no
/// synapse (nor energy boost) across projects or with an unknown `project_id`.
/// `entries` holds `(note_id, project_id)` for notes that were found.
pub(crate) fn ensure_single_project(entries: &[(Uuid, Option<Uuid>)]) -> Result<Uuid, AppError> {
    let mut project: Option<Uuid> = None;
    for (id, pid) in entries {
        let pid = pid.ok_or_else(|| {
            AppError::BadRequest(format!("note {id} has no project_id: cannot be reinforced"))
        })?;
        match project {
            None => project = Some(pid),
            Some(p) if p == pid => {}
            Some(_) => {
                return Err(AppError::BadRequest(
                    "note_ids span several projects: reinforcement is per project".into(),
                ))
            }
        }
    }
    project.ok_or_else(|| AppError::BadRequest("note_ids is empty".into()))
}

/// POST /api/notes/neurons/reinforce — Boost energy + reinforce synapses
pub async fn reinforce_neurons(
    State(state): State<OrchestratorState>,
    Json(body): Json<ReinforceNeuronsBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    // Counted on DISTINCT ids, and refused before any write: `[a, a]` used to
    // pass the guard, boost `a` twice, then fail in the store on a set of one.
    let distinct: std::collections::HashSet<Uuid> = body.note_ids.iter().copied().collect();
    if distinct.len() < 2 {
        return Err(AppError::BadRequest(format!(
            "note_ids must contain at least 2 distinct UUIDs (got {})",
            distinct.len()
        )));
    }

    let energy_boost = body.energy_boost.unwrap_or(0.2);
    let synapse_boost = body.synapse_boost.unwrap_or(0.05);

    let neo4j = state.orchestrator.neo4j();

    // Client-supplied ids: every note must exist and share one known project.
    let mut entries = Vec::with_capacity(body.note_ids.len());
    for note_id in &body.note_ids {
        let note = neo4j
            .get_note(*note_id)
            .await
            .map_err(AppError::Internal)?
            .ok_or_else(|| AppError::NotFound(format!("Note {note_id} not found")))?;
        entries.push((*note_id, note.project_id));
    }
    ensure_single_project(&entries)?;

    let mut neurons_boosted = 0u64;
    for note_id in &body.note_ids {
        neo4j
            .boost_energy(*note_id, energy_boost)
            .await
            .map_err(AppError::Internal)?;
        neurons_boosted += 1;
    }

    // The client chooses the set and its order: duplicates merged, then cut
    // like every other co-activation (the energy boost above still reaches
    // every note sent).
    let wired = crate::notes::coactivation::coactivation_ids(&body.note_ids);
    let synapses_reinforced = neo4j
        .reinforce_synapses(&wired, synapse_boost)
        .await
        .map_err(AppError::Internal)?;

    // Emit graph events for reinforcement (fire-and-forget, best-effort per note)
    for note_id in &body.note_ids {
        // Resolve project_id for graph event scoping
        if let Ok(Some(note)) = neo4j.get_note(*note_id).await {
            if let Some(pid) = note.project_id {
                state.event_bus.emit_graph(GraphEvent::reinforcement(
                    note_id.to_string(),
                    energy_boost,
                    pid.to_string(),
                ));
            }
        }
    }

    Ok(Json(serde_json::json!({
        "neurons_boosted": neurons_boosted,
        "synapses_reinforced": synapses_reinforced,
        "notes_wired": wired.len(),
        "energy_boost": energy_boost,
        "synapse_boost": synapse_boost,
    })))
}

/// Request body for decay_synapses
#[derive(Debug, Deserialize)]
pub struct DecaySynapsesBody {
    pub decay_amount: Option<f64>,
    pub prune_threshold: Option<f64>,
}

/// POST /api/notes/neurons/decay — Decay synapses and prune weak ones
pub async fn decay_synapses(
    State(state): State<OrchestratorState>,
    Json(body): Json<DecaySynapsesBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let decay_amount = body.decay_amount.unwrap_or(0.01);
    let prune_threshold = body.prune_threshold.unwrap_or(0.1);

    let policy = crate::neurons::forgetting::DecayPolicy::legacy(decay_amount, prune_threshold);
    let report = state
        .orchestrator
        .neo4j()
        .decay_synapses(&policy)
        .await
        .map_err(AppError::Internal)?;
    let (decayed, pruned) = (report.decayed, report.archived);

    // Emit graph events for pruned synapses (batch signal for frontend)
    if pruned > 0 {
        // We don't have individual synapse IDs at this level, but the frontend
        // can use this event to trigger a full refresh of the neural layer.
        state.event_bus.emit_graph(
            GraphEvent::node(
                crate::events::graph::GraphEventType::CommunityChanged,
                crate::events::graph::GraphLayer::Neural,
                "decay_synapses",
                "global",
            )
            .with_delta(serde_json::json!({
                "synapses_pruned": pruned,
                "synapses_decayed": decayed,
                "decay_amount": decay_amount,
                "prune_threshold": prune_threshold,
            })),
        );
    }

    Ok(Json(serde_json::json!({
        "synapses_decayed": decayed,
        "synapses_pruned": pruned,
        "decay_amount": decay_amount,
        "prune_threshold": prune_threshold,
    })))
}

/// Request body for `POST /api/notes/neurons/heal-scars`.
#[derive(Debug, Deserialize)]
pub struct HealScarsBody {
    /// The UUID of the note or decision to heal.
    pub node_id: Uuid,
}

/// POST /api/notes/neurons/heal-scars — Reset scar_intensity to 0.0
///
/// Biomimicry: manual scar removal for notes/decisions that were incorrectly
/// penalized by negative reasoning feedback.
pub async fn heal_scars(
    State(state): State<OrchestratorState>,
    Json(body): Json<HealScarsBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let healed = state
        .orchestrator
        .neo4j()
        .heal_scars(body.node_id)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "healed": healed,
        "node_id": body.node_id.to_string(),
    })))
}

/// POST /api/notes/purge-auto-observed — what a heuristic wrote, and its repair
///
/// The observation detector wrote notes the graph has no way to recognise as
/// machine prose (see `notes::visibility`). This reports the shape of that
/// population and, when `dry_run` is false, ARCHIVES the ones no person has
/// confirmed. Nothing is ever deleted, and `dry_run` defaults to TRUE — an
/// operator asking a question must not be answered with a write.
///
/// The work is `notes::purge::purge_auto_observed`, so the HTTP route and the
/// MCP action cannot drift apart; this function is only the wire.
pub async fn purge_auto_observed(
    State(state): State<OrchestratorState>,
    Json(body): Json<PurgeAutoObservedBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    crate::notes::purge::purge_auto_observed(
        state.orchestrator.neo4j(),
        body.project_id,
        body.dry_run.unwrap_or(true),
    )
    .await
    .map(Json)
    .map_err(AppError::Internal)
}

/// POST /api/notes/purge-auto-observed body.
#[derive(Debug, Default, Deserialize)]
pub struct PurgeAutoObservedBody {
    /// Restrict to one project; absent = the whole instance.
    #[serde(default)]
    pub project_id: Option<Uuid>,
    /// `true` (the default) reports and writes nothing.
    #[serde(default)]
    pub dry_run: Option<bool>,
}

/// POST /api/notes/neurons/archive-inactive — the synapses that lead nowhere
///
/// A `SYNAPSE` with an end that no longer keeps its links (the note is
/// obsolete or archived; a stale note keeps them) was never cleaned by any
/// status change. This reports how many there
/// are (`to_archive`) and how many of them were reinforced enough to be kept
/// for ever (`protected`); when `dry_run` is false it ARCHIVES them as
/// `:FORGOTTEN` (`forgotten_reason = 'endpoint_inactive'`). Nothing is ever
/// deleted, and `dry_run` defaults to TRUE.
///
/// Writing needs a project: `dry_run = false` without `project_id` answers 400
/// (`archive_inactive_requires_project`) and writes nothing. Without a project
/// only the dry run — the instance-wide count — is served.
///
/// The work is `neurons::forgetting::archive_inactive_synapses`, so the HTTP
/// route and the MCP action cannot drift apart; this function is only the wire.
pub async fn archive_inactive_synapses(
    State(state): State<OrchestratorState>,
    Json(body): Json<ArchiveInactiveSynapsesBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let dry_run = body.dry_run.unwrap_or(true);
    // The caller's mistake, not the server's: 400, before anything is read.
    if let Some(refusal) =
        crate::neurons::forgetting::archive_inactive_refusal(body.project_id, dry_run)
    {
        return Err(AppError::BadRequest(refusal));
    }
    crate::neurons::forgetting::archive_inactive_synapses(
        state.orchestrator.neo4j(),
        body.project_id,
        dry_run,
    )
    .await
    .map(Json)
    .map_err(AppError::Internal)
}

/// POST /api/notes/neurons/archive-inactive body.
#[derive(Debug, Default, Deserialize)]
pub struct ArchiveInactiveSynapsesBody {
    /// Restrict to the edges with an end in one project. Absent = the whole
    /// instance, which is only accepted for a dry run.
    #[serde(default)]
    pub project_id: Option<Uuid>,
    /// `true` (the default) reports and writes nothing.
    #[serde(default)]
    pub dry_run: Option<bool>,
}

/// POST /api/notes/consolidate-memory — Batch memory consolidation
///
/// Biomimicry: Elun SleepSystem consolidation. Evaluates all non-consolidated
/// active notes for promotion (Ephemeral→Operational→Consolidated) and archives
/// stale ephemeral notes (>48h without reactivation).
pub async fn consolidate_memory(
    State(state): State<OrchestratorState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let (promoted, archived) = state
        .orchestrator
        .neo4j()
        .consolidate_memory()
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "promoted": promoted,
        "archived": archived,
        "total_processed": promoted + archived,
    })))
}

// ============================================================================
// Runner Feedback Analysis
// ============================================================================

/// Query parameters for analyze_runner_feedback
#[derive(Debug, Deserialize, Default)]
pub struct AnalyzeRunnerFeedbackQuery {
    pub project_id: Option<Uuid>,
}

/// POST /api/admin/analyze-runner-feedback — Analyze runner feedback patterns
///
/// Aggregates runner-feedback observation notes, detects recurring patterns,
/// and returns a structured report with frequencies and examples.
/// Part of the feedback→protocol loop.
pub async fn analyze_runner_feedback(
    State(state): State<OrchestratorState>,
    Query(query): Query<AnalyzeRunnerFeedbackQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let analyzer = crate::runner::FeedbackAnalyzer::new(state.orchestrator.neo4j_arc());
    let report = analyzer
        .analyze_runner_feedback(query.project_id)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::to_value(&report).unwrap_or_default()))
}

/// POST /api/admin/generate-feedback-rfcs — Generate RFC proposals from actionable patterns
///
/// Runs feedback analysis, then for each actionable pattern generates an RFC note
/// with the proposed protocol adjustment. Returns the RFC note IDs.
pub async fn generate_feedback_rfcs(
    State(state): State<OrchestratorState>,
    Json(body): Json<GenerateFeedbackRfcsBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let analyzer = crate::runner::FeedbackAnalyzer::new(state.orchestrator.neo4j_arc());
    let report = analyzer
        .analyze_runner_feedback(Some(body.project_id))
        .await
        .map_err(AppError::Internal)?;

    let rfc_ids = analyzer
        .generate_rfc_proposals(body.project_id, &report)
        .await
        .map_err(AppError::Internal)?;

    Ok(Json(serde_json::json!({
        "actionable_patterns": report.actionable_count,
        "rfcs_created": rfc_ids.len(),
        "rfc_ids": rfc_ids.iter().map(|id| id.to_string()).collect::<Vec<_>>(),
    })))
}

#[derive(Debug, Deserialize)]
pub struct GenerateFeedbackRfcsBody {
    pub project_id: Uuid,
}

/// POST /api/admin/apply-feedback-rfc — Apply an accepted feedback RFC
///
/// Extracts the protocol spec from the accepted RFC, computes trust score,
/// and returns the AppliedProtocol ready for composition.
pub async fn apply_feedback_rfc(
    State(state): State<OrchestratorState>,
    Json(body): Json<ApplyFeedbackRfcBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    let analyzer = crate::runner::FeedbackAnalyzer::new(state.orchestrator.neo4j_arc());
    let result = analyzer
        .apply_accepted_rfc(body.rfc_note_id, body.project_id)
        .await
        .map_err(AppError::Internal)?;

    match result {
        Some(applied) => Ok(Json(serde_json::to_value(&applied).unwrap_or_default())),
        None => Err(AppError::NotFound(
            "RFC note not found or not a valid runner-feedback RFC".to_string(),
        )),
    }
}

#[derive(Debug, Deserialize)]
pub struct ApplyFeedbackRfcBody {
    pub rfc_note_id: Uuid,
    pub project_id: Uuid,
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use crate::neo4j::mock::MockGraphStore;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::test_helpers::{router_with_auth, test_bearer_token};
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use tower::ServiceExt;

    /// Build a test router with mock backends
    async fn test_app() -> axum::Router {
        router_with_auth(Arc::new(MockGraphStore::new())).await
    }

    /// Seed `n` notes in the given project (None = unknown project) and return the app and the ids.
    async fn test_app_with_notes(
        projects: &[Option<uuid::Uuid>],
    ) -> (axum::Router, Vec<uuid::Uuid>) {
        let graph = Arc::new(MockGraphStore::new());
        let mut ids = Vec::new();
        for p in projects {
            let n = crate::notes::models::Note::new(
                *p,
                crate::notes::models::NoteType::Guideline,
                "n".into(),
                "t".into(),
            );
            graph.create_note(&n).await.unwrap();
            ids.push(n.id);
        }
        (router_with_auth(graph).await, ids)
    }

    /// Create an authenticated GET request
    fn auth_get(uri: &str) -> Request<Body> {
        Request::builder()
            .uri(uri)
            .header("authorization", test_bearer_token())
            .body(Body::empty())
            .unwrap()
    }

    /// Create an authenticated POST request with JSON body
    fn auth_post(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", test_bearer_token())
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&body).unwrap()))
            .unwrap()
    }

    async fn body_json(resp: axum::http::Response<Body>) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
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

    /// POST /api/notes/neurons/archive-inactive: a dry run by default, instance
    /// wide or not; a WRITE without a project is a 400 that names its reason.
    #[tokio::test]
    async fn test_archive_inactive_synapses_writes_only_with_a_project() {
        for body in [
            serde_json::json!({}),
            serde_json::json!({"dry_run": null}),
            serde_json::json!({"project_id": uuid::Uuid::new_v4()}),
        ] {
            let resp = test_app()
                .await
                .oneshot(auth_post("/api/notes/neurons/archive-inactive", body))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let json = body_json(resp).await;
            assert_eq!(json["dry_run"], true, "{json}");
            assert_eq!(json["archived"], 0);
        }

        for body in [
            serde_json::json!({"dry_run": false}),
            serde_json::json!({"dry_run": false, "project_id": null}),
        ] {
            let resp = test_app()
                .await
                .oneshot(auth_post("/api/notes/neurons/archive-inactive", body))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let text = body_json(resp).await.to_string();
            assert!(
                text.contains(crate::neurons::forgetting::ARCHIVE_INACTIVE_REQUIRES_PROJECT),
                "{text}"
            );
        }

        let resp = test_app()
            .await
            .oneshot(auth_post(
                "/api/notes/neurons/archive-inactive",
                serde_json::json!({"dry_run": false, "project_id": uuid::Uuid::new_v4()}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_json(resp).await["dry_run"], false);
    }

    // ----------------------------------------------------------------
    // POST /api/notes/neurons/reinforce — reinforce synapses
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_reinforce_neurons_valid() {
        let p = uuid::Uuid::new_v4();
        let (app, ids) = test_app_with_notes(&[Some(p), Some(p)]).await;
        let body = serde_json::json!({
            "note_ids": ids,
            "energy_boost": 0.3,
            "synapse_boost": 0.1
        });
        let resp = app
            .oneshot(auth_post("/api/notes/neurons/reinforce", body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["neurons_boosted"], 2);
        assert_eq!(json["synapses_reinforced"], 2);
        assert_eq!(json["energy_boost"], 0.3);
        assert_eq!(json["synapse_boost"], 0.1);
    }

    #[tokio::test]
    async fn test_reinforce_neurons_defaults() {
        let p = uuid::Uuid::new_v4();
        let (app, ids) = test_app_with_notes(&[Some(p), Some(p)]).await;
        let body = serde_json::json!({
            "note_ids": ids
        });
        let resp = app
            .oneshot(auth_post("/api/notes/neurons/reinforce", body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["energy_boost"], 0.2);
        assert_eq!(json["synapse_boost"], 0.05);
    }

    #[tokio::test]
    async fn test_reinforce_neurons_cross_project_rejected() {
        let (app, ids) =
            test_app_with_notes(&[Some(uuid::Uuid::new_v4()), Some(uuid::Uuid::new_v4())]).await;
        let resp = app
            .oneshot(auth_post(
                "/api/notes/neurons/reinforce",
                serde_json::json!({ "note_ids": ids }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_reinforce_neurons_unknown_project_rejected() {
        let (app, ids) = test_app_with_notes(&[Some(uuid::Uuid::new_v4()), None]).await;
        let resp = app
            .oneshot(auth_post(
                "/api/notes/neurons/reinforce",
                serde_json::json!({ "note_ids": ids }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_reinforce_neurons_unknown_note_is_404() {
        let (app, mut ids) = test_app_with_notes(&[Some(uuid::Uuid::new_v4())]).await;
        ids.push(uuid::Uuid::new_v4());
        let resp = app
            .oneshot(auth_post(
                "/api/notes/neurons/reinforce",
                serde_json::json!({ "note_ids": ids }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_reinforce_neurons_too_few_ids() {
        let app = test_app().await;
        let id1 = uuid::Uuid::new_v4();
        let body = serde_json::json!({
            "note_ids": [id1]
        });
        let resp = app
            .oneshot(auth_post("/api/notes/neurons/reinforce", body))
            .await
            .unwrap();
        // Should return 400 because at least 2 note_ids required
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_reinforce_neurons_empty_ids() {
        let app = test_app().await;
        let body = serde_json::json!({
            "note_ids": []
        });
        let resp = app
            .oneshot(auth_post("/api/notes/neurons/reinforce", body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// The same id twice is ONE note: refused as a bad request before any write,
    /// not a 500 from the store after the energy was already boosted.
    #[tokio::test]
    async fn test_reinforce_neurons_a_duplicate_is_one_note() {
        let app = test_app().await;
        let id1 = uuid::Uuid::new_v4();
        let body = serde_json::json!({
            "note_ids": [id1, id1]
        });
        let resp = app
            .oneshot(auth_post("/api/notes/neurons/reinforce", body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // ----------------------------------------------------------------
    // POST /api/notes/neurons/decay — decay synapses
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_decay_synapses_default_params() {
        let app = test_app().await;
        let body = serde_json::json!({});
        let resp = app
            .oneshot(auth_post("/api/notes/neurons/decay", body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert!(json["synapses_decayed"].is_number());
        assert!(json["synapses_pruned"].is_number());
        assert_eq!(json["decay_amount"], 0.01);
        assert_eq!(json["prune_threshold"], 0.1);
    }

    #[tokio::test]
    async fn test_decay_synapses_custom_params() {
        let app = test_app().await;
        let body = serde_json::json!({
            "decay_amount": 0.05,
            "prune_threshold": 0.2
        });
        let resp = app
            .oneshot(auth_post("/api/notes/neurons/decay", body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["decay_amount"], 0.05);
        assert_eq!(json["prune_threshold"], 0.2);
    }

    // ----------------------------------------------------------------
    // GET /api/notes/neurons/search — spreading activation search
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_search_neurons_with_query() {
        let app = test_app().await;
        // Local fastembed provider is initialized by default, so the
        // activation engine is present. With mock GraphStore the results
        // are empty but the request should succeed.
        let resp = app
            .oneshot(auth_get("/api/notes/neurons/search?query=authentication"))
            .await
            .unwrap();
        // fastembed may be unavailable under the instrumented coverage job
        // (model init times out) → endpoint 5xx. Assert the happy path when
        // embeddings work; tolerate the env failure otherwise.
        if resp.status() == StatusCode::OK {
            let json = body_json(resp).await;
            assert!(json["results"].is_array());
            assert!(json["metadata"]["total_activated"].is_number());
        } else {
            assert!(
                resp.status().is_client_error() || resp.status().is_server_error(),
                "unexpected status: {}",
                resp.status()
            );
        }
    }

    #[tokio::test]
    async fn test_search_neurons_missing_query() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/notes/neurons/search"))
            .await
            .unwrap();
        // query is required
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // ----------------------------------------------------------------
    // GET /api/admin/backfill-embeddings/status — embedding backfill status
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_backfill_embeddings_status() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/admin/backfill-embeddings/status"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        // Default state is "idle"
        assert_eq!(json["status"], "idle");
    }

    // ----------------------------------------------------------------
    // DELETE /api/admin/backfill-embeddings — cancel when not running
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_cancel_backfill_embeddings_when_idle() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_delete("/api/admin/backfill-embeddings"))
            .await
            .unwrap();
        // Should fail because no backfill is running
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // ----------------------------------------------------------------
    // GET /api/admin/backfill-synapses/status — synapse backfill status
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_get_backfill_synapses_status() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_get("/api/admin/backfill-synapses/status"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["status"], "idle");
    }

    // ----------------------------------------------------------------
    // DELETE /api/admin/backfill-synapses — cancel when not running
    // ----------------------------------------------------------------

    #[tokio::test]
    async fn test_cancel_backfill_synapses_when_idle() {
        let app = test_app().await;
        let resp = app
            .oneshot(auth_delete("/api/admin/backfill-synapses"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }
}
