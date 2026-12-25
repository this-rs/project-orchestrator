//! What the notes that were written before still lack, computed behind the answer: one job of each kind at a time.
//!
//! - `POST/DELETE  /api/admin/{backfill-embeddings,backfill-synapses}`
//! - `GET          /api/admin/{backfill-embeddings,backfill-synapses}/status`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::notes::{BackfillProgress, SynapseBackfillProgress};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "backfills",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let embeddings = Router::new()
        .route(
            "/api/admin/backfill-embeddings",
            post(embed).delete(cancel::<BackfillProgress>),
        )
        .route(
            "/api/admin/backfill-embeddings/status",
            get(status::<BackfillProgress>),
        )
        .with_state(Job::new(state, "backfill", "batch"));
    let synapses = Router::new()
        .route(
            "/api/admin/backfill-synapses",
            post(connect).delete(cancel::<SynapseBackfillProgress>),
        )
        .route(
            "/api/admin/backfill-synapses/status",
            get(status::<SynapseBackfillProgress>),
        )
        .with_state(Job::new(state, "synapse backfill", "note"));
    vec![
        Entity::new("embedding_backfill", "embedding_backfills", embeddings),
        Entity::new("synapse_backfill", "synapse_backfills", synapses),
    ]
}

// ============================================================================
// A job, one at a time
// ============================================================================

/// Where a job stands
#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum JobStatus {
    /// None has run
    Idle,
    Running,
    Completed,
    Failed,
    /// Someone asked it to stop
    Cancelled,
}

/// The last job, or the one that runs
#[derive(Clone, Serialize)]
struct JobState<P> {
    status: JobStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    progress: Option<P>,
    #[serde(skip_serializing_if = "Option::is_none")]
    started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    finished_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

struct Job<P> {
    of: OrchestratorState,
    name: &'static str,
    /// What it finishes before it stops, when it is asked to.
    step: &'static str,
    last: RwLock<JobState<P>>,
    cancelled: AtomicBool,
}

type Shared<P> = Arc<Job<P>>;

fn now() -> Option<String> {
    Some(Utc::now().to_rfc3339())
}

impl<P: Clone + Send + Sync + 'static> Job<P> {
    fn new(of: &OrchestratorState, name: &'static str, step: &'static str) -> Shared<P> {
        Arc::new(Self {
            of: of.clone(),
            name,
            step,
            last: RwLock::new(JobState {
                status: JobStatus::Idle,
                progress: None,
                started_at: None,
                finished_at: None,
                error: None,
            }),
            cancelled: AtomicBool::new(false),
        })
    }

    /// Starts it behind the answer, unless it runs already: asked twice at once, it starts once.
    async fn start<W>(self: Arc<Self>, work: impl FnOnce(Shared<P>) -> W) -> Result<JobState<P>>
    where
        W: Future<Output = anyhow::Result<P>> + Send + 'static,
    {
        let mut last = self.last.write().await;
        if last.status == JobStatus::Running {
            return Err(AppError::Conflict(format!(
                "A {} job is already running. Use DELETE to cancel it first.",
                self.name
            )));
        }
        self.cancelled.store(false, Ordering::SeqCst);
        *last = JobState {
            status: JobStatus::Running,
            progress: None,
            started_at: now(),
            finished_at: None,
            error: None,
        };
        let started = last.clone();
        drop(last);

        let work = work(self.clone());
        tokio::spawn(async move {
            let done = work.await;
            let mut last = self.last.write().await;
            last.finished_at = now();
            match done {
                Ok(progress) => {
                    last.status = match self.cancelled.load(Ordering::SeqCst) {
                        true => JobStatus::Cancelled,
                        false => JobStatus::Completed,
                    };
                    last.progress = Some(progress);
                }
                Err(error) => {
                    tracing::error!(job = self.name, "failed: {error:#}");
                    last.status = JobStatus::Failed;
                    last.error = Some(error.to_string());
                }
            }
        });
        Ok(started)
    }
}

async fn status<P: Clone>(State(job): State<Shared<P>>) -> Json<JobState<P>> {
    Json(job.last.read().await.clone())
}

/// `DELETE` asks it to stop: it finishes what it has begun, and says then that it was cancelled.
async fn cancel<P>(State(job): State<Shared<P>>) -> Result<Json<Value>> {
    if job.last.read().await.status != JobStatus::Running {
        let why = format!("No {} job is currently running", job.name);
        return Err(AppError::BadRequest(why));
    }
    job.cancelled.store(true, Ordering::SeqCst);
    let step = job.step;
    let says = format!("Cancellation requested. The job will stop after the current {step}.");
    Ok(Json(json!({ "message": says })))
}

// ============================================================================
// What is computed
// ============================================================================

/// How many notes are read at once, when it is not said.
const BATCH: usize = 50;

/// Request to start a backfill
#[derive(Default, Deserialize)]
struct StartBackfillBody {
    batch_size: Option<usize>,
}

/// `POST`: the embeddings of the notes that have none.
async fn embed(
    State(job): State<Shared<BackfillProgress>>,
    body: Option<Json<StartBackfillBody>>,
) -> Result<(StatusCode, Json<JobState<BackfillProgress>>)> {
    let asked = body.map(|Json(asked)| asked).unwrap_or_default();
    let batch = asked.batch_size.unwrap_or(BATCH);
    let started = job.start(|job| async move {
        let notes = job.of.orchestrator.note_manager();
        notes.backfill_embeddings(batch, Some(&job.cancelled)).await
    });
    Ok((StatusCode::ACCEPTED, Json(started.await?)))
}

/// Request to start a synapse backfill
#[derive(Default, Deserialize)]
struct StartSynapseBackfillBody {
    batch_size: Option<usize>,
    /// How alike two notes have to be, by the cosine of their embeddings: 0.75 when it is not said.
    min_similarity: Option<f64>,
    /// Most synapses of one note: 10 when it is not said.
    max_neighbors: Option<usize>,
}

/// `POST`: the synapses between the notes that say almost the same.
async fn connect(
    State(job): State<Shared<SynapseBackfillProgress>>,
    body: Option<Json<StartSynapseBackfillBody>>,
) -> Result<(StatusCode, Json<JobState<SynapseBackfillProgress>>)> {
    let asked = body.map(|Json(asked)| asked).unwrap_or_default();
    let batch = asked.batch_size.unwrap_or(BATCH);
    let alike = asked.min_similarity.unwrap_or(0.75);
    let most = asked.max_neighbors.unwrap_or(10);
    let started = job.start(|job| async move {
        let notes = job.of.orchestrator.note_manager();
        let everywhere = None;
        let cancelled = Some(&job.cancelled);
        notes
            .backfill_synapses(batch, alike, most, cancelled, everywhere)
            .await
    });
    Ok((StatusCode::ACCEPTED, Json(started.await?)))
}
