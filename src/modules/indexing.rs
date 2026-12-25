//! The code of the projects: read when someone asks for it, watched the rest of the time.
//!
//! - `POST             /api/projects/{slug}/sync`
//! - `POST             /api/sync`
//! - `GET/POST/DELETE  /api/watch`
//!
//! What is done of it, and what follows, is in `orchestrator::indexing` and `orchestrator::watcher`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::path::{Path as FilePath, PathBuf};
use std::time::Duration;

use anyhow::Context;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::task::JoinHandle;
use uuid::Uuid;

use super::projects::{project, whole_path};
use super::{serve, Domain, Entity, Result, Served};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::neo4j::models::ProjectNode;
use crate::neo4j::GraphStore;
use crate::orchestrator::runner::SyncResult;
use crate::orchestrator::FileWatcher;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "indexing",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let read = Router::new()
        .route("/api/projects/{slug}/sync", post(read_project))
        .route("/api/sync", post(read_directory))
        .with_state(serve(state, state.clone()));
    let watch = Router::new()
        .route("/api/watch", get(watched).post(watch).delete(leave))
        .with_state(serve(state, state.clone()));
    vec![
        Entity::new("indexing", "indexings", read),
        Entity::new("watch", "watches", watch),
    ]
}

/// The project that a request says by its identifier.
async fn identified(store: &dyn GraphStore, id: &str) -> Result<ProjectNode> {
    let unread = |_| AppError::BadRequest(format!("Invalid project_id: {id}"));
    let found = store.get_project(id.parse().map_err(unread)?).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Project not found: {id}")))
}

/// The directory that a request says, when it is there.
fn directory(said: &str) -> Result<PathBuf> {
    let whole = PathBuf::from(whole_path("path", said)?);
    match whole.is_dir() {
        true => Ok(whole),
        false => Err(AppError::BadRequest(format!("No directory at '{said}'"))),
    }
}

/// The directory of a project, or the one inside it that a request says. Any other would put in the project what is not of
/// it.
fn directory_of(project: &ProjectNode, said: Option<&str>) -> Result<PathBuf> {
    let Some(root) = project.expanded_root_path() else {
        let why = format!("Project '{}' has no root_path", project.slug);
        return Err(AppError::BadRequest(why));
    };
    let root = directory(&root)?;
    let Some(said) = said.filter(|said| !said.trim().is_empty()) else {
        return Ok(root);
    };
    let asked = directory(said)?;
    // Two paths can lead to the same place.
    let real = |path: &FilePath| path.canonicalize().context("a directory that was there");
    match real(&asked)?.starts_with(real(&root)?) {
        true => Ok(asked),
        false => Err(AppError::BadRequest(format!(
            "'{said}' is not in the directory of project '{}' ({})",
            project.slug,
            root.display()
        ))),
    }
}

// ============================================================================
// Reading
// ============================================================================

#[derive(Serialize)]
struct SyncResponse {
    files_synced: usize,
    files_skipped: usize,
    files_deleted: usize,
    symbols_deleted: usize,
    errors: usize,
    /// Set when there was nothing to read.
    #[serde(skip_serializing_if = "Option::is_none")]
    skipped_reason: Option<String>,
}

impl From<SyncResult> for SyncResponse {
    fn from(read: SyncResult) -> Self {
        Self {
            files_synced: read.files_synced,
            files_skipped: read.files_skipped,
            files_deleted: read.files_deleted,
            symbols_deleted: read.symbols_deleted,
            errors: read.errors,
            skipped_reason: None,
        }
    }
}

/// How long a request waits for the code to be read. It is cut after a minute (`HTTP_REQUEST_TIMEOUT_SECS`), and would say
/// nothing.
const PATIENCE: Duration = Duration::from_secs(45);

/// What was read, or that it goes on: it does so whether or not anybody waits for it.
async fn waited(reading: JoinHandle<anyhow::Result<SyncResult>>) -> Result<Response> {
    let Ok(ended) = tokio::time::timeout(PATIENCE, reading).await else {
        let why = "the code is still being read: the project is dated when it is done";
        let goes_on = Json(json!({"status": "running", "reason": why}));
        return Ok((StatusCode::ACCEPTED, goes_on).into_response());
    };
    let read = ended.context("the code stopped being read")??;
    Ok(Json(SyncResponse::from(read)).into_response())
}

/// Query parameters for reading the code of a project
#[derive(Deserialize)]
struct Forced {
    /// What did not change is read again too.
    #[serde(default)]
    force: Option<bool>,
}

async fn read_project(
    State(served): State<Served<OrchestratorState>>,
    Path(slug): Path<String>,
    Query(asked): Query<Forced>,
) -> Result<Response> {
    let orchestrator = &served.resource.orchestrator;
    let project = project(orchestrator.neo4j(), &slug).await?;
    let nothing = |why: String| {
        let skipped_reason = Some(why);
        let nothing = SyncResponse {
            skipped_reason,
            ..SyncResult::default().into()
        };
        Ok(Json(nothing).into_response())
    };
    let Some(root) = project.expanded_root_path().map(PathBuf::from) else {
        return nothing("project has no root_path; nothing to sync".into());
    };
    if !root.is_dir() {
        let why = format!("no directory at {}; nothing to sync", root.display());
        return nothing(why);
    }
    waited(orchestrator.index_project(project, root, asked.force.unwrap_or(false))).await
}

/// Sync request
#[derive(Deserialize)]
struct SyncRequest {
    /// A directory
    path: String,
    /// The project that it is in: none for code of no project
    project_id: Option<String>,
}

async fn read_directory(
    State(served): State<Served<OrchestratorState>>,
    Json(req): Json<SyncRequest>,
) -> Result<Response> {
    let orchestrator = served.resource.orchestrator.clone();
    let Some(id) = &req.project_id else {
        let dir = directory(&req.path)?;
        let reading = async move { orchestrator.sync_directory(&dir).await };
        return waited(tokio::spawn(reading)).await;
    };
    let project = identified(orchestrator.neo4j(), id).await?;
    let dir = directory_of(&project, Some(&req.path))?;
    waited(orchestrator.index_project(project, dir, false)).await
}

// ============================================================================
// Watching
// ============================================================================

#[derive(Serialize)]
struct WatchStatus {
    running: bool,
    /// Their real paths.
    watched_paths: Vec<String>,
    /// A client knows a project by its id here: the real path of a directory is not the one that the project says when a
    /// link leads to it.
    watched_projects: Vec<WatchedProject>,
}

#[derive(Serialize)]
struct WatchedProject {
    project_id: Uuid,
    slug: String,
    path: String,
}

impl WatchStatus {
    async fn of(watcher: &FileWatcher) -> Self {
        let text = |path: PathBuf| path.to_string_lossy().into_owned();
        let paths = watcher.watched_paths().await;
        let projects = watcher.registered_projects().await.into_iter();
        let mut watched_projects: Vec<_> = projects
            .map(|(project_id, slug, path)| WatchedProject {
                project_id,
                slug,
                path: text(path),
            })
            .collect();
        watched_projects.sort_by(|a, b| a.path.cmp(&b.path));
        Self {
            running: !paths.is_empty(),
            watched_paths: paths.into_iter().map(text).collect(),
            watched_projects,
        }
    }
}

async fn watched(State(served): State<Served<OrchestratorState>>) -> Json<WatchStatus> {
    let watcher = served.resource.watcher.read().await;
    Json(WatchStatus::of(&watcher).await)
}

/// So that it is as it was when the server starts again. The answer says what goes on: it does not fail for that.
async fn remember(store: &dyn GraphStore, project: Uuid, watched: bool) {
    if let Err(error) = store.set_watch_enabled(project, watched).await {
        tracing::warn!(%project, watched, %error, "whether a project is watched was not kept");
    }
}

/// Watch request
#[derive(Deserialize)]
struct WatchRequest {
    /// A directory: that of the project when it does not say
    path: Option<String>,
    /// The project that it is in: none for code of no project
    project_id: Option<String>,
}

async fn watch(
    State(served): State<Served<OrchestratorState>>,
    Json(req): Json<WatchRequest>,
) -> Result<Json<WatchStatus>> {
    let store = served.resource.orchestrator.neo4j();
    let mut watcher = served.resource.watcher.write().await;
    match (&req.project_id, &req.path) {
        (Some(id), path) => {
            let project = identified(store, id).await?;
            let dir = directory_of(&project, path.as_deref())?;
            watcher
                .register_project(&dir, project.id, project.slug)
                .await?;
            remember(store, project.id, true).await;
        }
        (None, Some(path)) => watcher.watch(&directory(path)?).await?,
        (None, None) => {
            let why = "say what to watch: a `path`, or a `project_id`";
            return Err(AppError::BadRequest(why.into()));
        }
    }
    watcher.start().await?;
    Ok(Json(WatchStatus::of(&watcher).await))
}

/// Query parameters for stopping the watch
#[derive(Deserialize)]
struct Left {
    /// A project: all of them when it does not say
    project_id: Option<String>,
}

async fn leave(
    State(served): State<Served<OrchestratorState>>,
    Query(asked): Query<Left>,
) -> Result<Json<WatchStatus>> {
    let store = served.resource.orchestrator.neo4j();
    let mut watcher = served.resource.watcher.write().await;
    match asked.project_id {
        Some(id) => {
            let unread = |_| AppError::BadRequest(format!("Invalid project_id: {id}"));
            let project = id.parse().map_err(unread)?;
            watcher.unregister_project(project).await;
            remember(store, project, false).await;
        }
        None => {
            for (project, ..) in watcher.registered_projects().await {
                remember(store, project, false).await;
            }
            watcher.stop().await;
        }
    }
    Ok(Json(WatchStatus::of(&watcher).await))
}
