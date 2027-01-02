//! The commits: what each is of, and what they say of the files together.
//!
//! - `POST      /api/commits`
//! - `GET       /api/commits/{commit_sha}/files`
//! - `GET/POST  /api/tasks/{task_id}/commits`
//! - `DELETE    /api/tasks/{task_id}/commits/{commit_sha}`
//! - `GET/POST  /api/plans/{plan_id}/commits`
//! - `DELETE    /api/plans/{plan_id}/commits/{commit_sha}`
//! - `GET       /api/files/history`
//! - `GET       /api/files/co-changers`
//! - `GET       /api/projects/{project_id}/co-changes`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::routing::{get, post};
use axum::Router;
use chrono::{DateTime, Utc};
use po_contract::tasks::LinkCommitRequest;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{add, create, delete, list, serve, there, untie, Thing};
use super::{Add, Create, Delete, Domain, Entity, List, NoFilter, Resource, Result, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::links::HandLink;
use crate::graph::ReinforcementPayload;
use crate::neo4j::models::{
    deserialize_files_changed, CoChangePair, CoChanger, CommitFileInfo, CommitNode,
    FileChangedInfo, FileHistoryEntry,
};
use crate::neo4j::GraphStore;
use crate::orchestrator::Orchestrator;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "commits",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let commits = Router::new()
        .route("/api/commits", post(create::<Commits>))
        .with_state(serve(state, Commits(state.orchestrator.clone())));
    let files = Router::new()
        .route("/api/commits/{commit_sha}/files", get(list::<Files>))
        .with_state(serve(state, Files(store())));
    let of_tasks = Router::new()
        .route(
            "/api/tasks/{task_id}/commits",
            get(list::<OfTask>).post(add::<OfTask>),
        )
        .route(
            "/api/tasks/{task_id}/commits/{commit_sha}",
            axum::routing::delete(delete::<OfTask>),
        )
        .with_state(serve(state, OfTask(store())));
    let of_plans = Router::new()
        .route(
            "/api/plans/{plan_id}/commits",
            get(list::<OfPlan>).post(add::<OfPlan>),
        )
        .route(
            "/api/plans/{plan_id}/commits/{commit_sha}",
            axum::routing::delete(delete::<OfPlan>),
        )
        .with_state(serve(state, OfPlan(store())));
    let history = Router::new()
        .route("/api/files/history", get(list::<History>))
        .with_state(serve(state, History(store())));
    let co_changers = Router::new()
        .route("/api/files/co-changers", get(list::<CoChangers>))
        .with_state(serve(state, CoChangers(store())));
    let co_changes = Router::new()
        .route(
            "/api/projects/{project_id}/co-changes",
            get(list::<CoChanges>),
        )
        .with_state(serve(state, CoChanges(store())));
    let routes = commits
        .merge(files)
        .merge(of_tasks)
        .merge(of_plans)
        .merge(history)
        .merge(co_changers)
        .merge(co_changes);
    vec![Entity::new("commit", "commits", routes)]
}

fn event(hash: &str, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Commit, action, hash)
}

// ============================================================================
// Commits
// ============================================================================

struct Commits(Arc<Orchestrator>);

impl Resource for Commits {
    type Parent = ();
    type Id = String;
}

/// Request to create a commit
#[derive(Deserialize)]
struct CreateCommitRequest {
    hash: String,
    message: String,
    author: String,
    /// Now, when nothing is said.
    timestamp: Option<DateTime<Utc>>,
    /// Paths, `["a.rs"]`, or what changed in each, `[{"path": "a.rs", "additions": 10}]`.
    #[serde(default, deserialize_with = "deserialize_files_changed")]
    files_changed: Option<Vec<FileChangedInfo>>,
    /// With the files, what PO knows of them is refreshed. One that is no identifier is ignored.
    project_id: Option<String>,
}

/// Response to the creation of a commit
#[derive(Serialize)]
struct CreateCommitResponse {
    #[serde(flatten)]
    commit: CommitNode,
    sync_triggered: bool,
}

impl Create for Commits {
    type Request = CreateCommitRequest;
    type Answer = CreateCommitResponse;

    async fn create(
        &self,
        _: (),
        req: CreateCommitRequest,
    ) -> Result<Written<CreateCommitResponse>> {
        let store = self.0.neo4j();
        let commit = CommitNode {
            hash: req.hash,
            message: req.message,
            author: req.author,
            timestamp: req.timestamp.unwrap_or_else(Utc::now),
        };
        store.create_commit(&commit).await?;

        let project_id: Option<Uuid> = req.project_id.and_then(|id| id.parse().ok());
        let project = match project_id {
            Some(id) => store.get_project(id).await.ok().flatten(),
            None => None,
        };
        let mut files = req.files_changed.unwrap_or_default();
        // A file is known by its absolute path.
        let root = project.as_ref().and_then(|p| p.expanded_root_path());
        if let Some(root) = root.map(PathBuf::from) {
            for file in files
                .iter_mut()
                .filter(|f| Path::new(&f.path).is_relative())
            {
                file.path = root.join(&file.path).to_string_lossy().into_owned();
            }
        }
        let sync_triggered = !files.is_empty() && project_id.is_some();
        if !files.is_empty() {
            if let Err(error) = store.create_commit_touches(&commit.hash, &files).await {
                tracing::warn!(commit = %commit.hash, %error, "Failed to create TOUCHES relations");
            }
            let paths = files.into_iter().map(|f| f.path).collect();
            let of_project = project_id.map(|id| (id, project.map(|p| p.slug)));
            refresh(&self.0, paths, of_project);
        }

        let mut told = event(&commit.hash, CrudAction::Created)
            .with_payload(json!({"message": commit.message, "author": commit.author}));
        if let Some(id) = project_id {
            told = told.with_project_id(id.to_string());
        }
        Ok(Written {
            events: vec![told],
            answer: CreateCommitResponse {
                commit,
                sync_triggered,
            },
        })
    }
}

/// What PO knows of the files of a commit is refreshed behind the answer: the notes on them, and, with their
/// project (its id, its slug), their code, their cards, and what is learned from them.
fn refresh(
    orchestrator: &Arc<Orchestrator>,
    files: Vec<String>,
    project: Option<(Uuid, Option<String>)>,
) {
    let files: Arc<[String]> = files.into();
    let (store, paths) = (orchestrator.neo4j_arc(), files.clone());
    tokio::spawn(async move {
        match store.ping_freshness_for_files(&paths).await {
            Ok(notes) => tracing::debug!(notes, "Post-commit: notes refreshed"),
            Err(error) => tracing::warn!(%error, "Freshness ping failed"),
        }
    });
    let Some((project, slug)) = project else {
        return;
    };

    let (store, paths) = (orchestrator.neo4j_arc(), files.clone());
    tokio::spawn(async move {
        let project = project.to_string();
        if let Err(error) = store.invalidate_context_cards(&paths, &project).await {
            tracing::warn!(project, %error, "Failed to invalidate context cards");
        }
    });
    tokio::spawn(sync(orchestrator.clone(), project, slug, files.clone()));
    if orchestrator.auto_reinforcement_config().enabled {
        // Debounced: a rebase is one pass, not one for each of its commits.
        let used = ReinforcementPayload {
            project_id: project,
            file_paths: files.to_vec(),
        };
        orchestrator.neural_reinforcement_debouncer().trigger(used);
    }
    orchestrator.tell_protocols(project, "post_sync");
}

/// Reads the files of a commit again, then what comes from the code of the project.
async fn sync(
    orchestrator: Arc<Orchestrator>,
    project: Uuid,
    slug: Option<String>,
    files: Arc<[String]>,
) {
    let mut synced_any = false;
    for file in files.iter().map(Path::new).filter(|f| f.exists()) {
        synced_any = true;
        let read = orchestrator.sync_file_for_project(file, Some(project), slug.as_deref());
        if let Err(error) = read.await {
            tracing::warn!(file = %file.display(), %error, "Incremental sync failed");
        }
    }
    // None of them is under the root of the project (the worktree of an agent, another checkout): this commit
    // changes nothing in its graph.
    if !synced_any {
        tracing::debug!(%project, "Post-commit: no changed file under the project root, nothing to refresh");
        return;
    }
    let store = orchestrator.neo4j();
    if let Err(error) = store.update_project_synced(project).await {
        tracing::warn!(%project, %error, "Failed to update last_synced");
    }
    orchestrator.analytics_debouncer().trigger(project);
    orchestrator.co_change_debouncer().trigger(project);
    orchestrator.link_knowledge_in_turn(project).await;
}

struct Files(Arc<dyn GraphStore>);

impl Resource for Files {
    /// The hash of a commit.
    type Parent = String;
    type Id = String;
}

impl List for Files {
    type Filter = NoFilter;
    type Answer = Vec<CommitFileInfo>;

    async fn list(&self, commit: String, _: NoFilter) -> Result<Vec<CommitFileInfo>> {
        Ok(self.0.get_commit_files(&commit).await?)
    }
}

// ============================================================================
// The commits of a task, those of a plan
// ============================================================================

/// A commit is linked once it is known here, by its whole hash.
pub(super) async fn registered(store: &dyn GraphStore, hash: &str) -> Result<()> {
    let unknown = || format!("Commit {hash} not found: create it first, with its whole hash");
    let found = store.get_commit(hash).await?;
    found
        .map(|_| ())
        .ok_or_else(|| AppError::NotFound(unknown()))
}

struct OfTask(Arc<dyn GraphStore>);

impl Resource for OfTask {
    type Parent = Uuid;
    /// A task, and the hash of a commit.
    type Id = (Uuid, String);
}

impl List for OfTask {
    type Filter = NoFilter;
    type Answer = Vec<CommitNode>;

    async fn list(&self, task: Uuid, _: NoFilter) -> Result<Vec<CommitNode>> {
        Ok(self.0.get_task_commits(task).await?)
    }
}

impl Add for OfTask {
    type Request = LinkCommitRequest;

    async fn add(&self, task: Uuid, req: LinkCommitRequest) -> Result<Vec<CrudEvent>> {
        let hash = req.commit_hash;
        there(&*self.0, &[(Thing::Task, task)]).await?;
        registered(&*self.0, &hash).await?;
        self.0.link_commit_to_task(&hash, task).await?;
        Ok(vec![
            event(&hash, CrudAction::Linked).with_related(EntityType::Task, task.to_string())
        ])
    }
}

impl Delete for OfTask {
    async fn delete(&self, (task, hash): (Uuid, String)) -> Result<CrudEvent> {
        let commit = hash.clone();
        untie(&*self.0, HandLink::TaskCommit { task, commit }).await?;
        Ok(event(&hash, CrudAction::Unlinked).with_related(EntityType::Task, task.to_string()))
    }
}

struct OfPlan(Arc<dyn GraphStore>);

impl Resource for OfPlan {
    type Parent = Uuid;
    /// A plan, and the hash of a commit.
    type Id = (Uuid, String);
}

impl List for OfPlan {
    type Filter = NoFilter;
    type Answer = Vec<CommitNode>;

    async fn list(&self, plan: Uuid, _: NoFilter) -> Result<Vec<CommitNode>> {
        Ok(self.0.get_plan_commits(plan).await?)
    }
}

impl Add for OfPlan {
    type Request = LinkCommitRequest;

    async fn add(&self, plan: Uuid, req: LinkCommitRequest) -> Result<Vec<CrudEvent>> {
        let hash = req.commit_hash;
        there(&*self.0, &[(Thing::Plan, plan)]).await?;
        registered(&*self.0, &hash).await?;
        self.0.link_commit_to_plan(&hash, plan).await?;
        Ok(vec![
            event(&hash, CrudAction::Linked).with_related(EntityType::Plan, plan.to_string())
        ])
    }
}

impl Delete for OfPlan {
    async fn delete(&self, (plan, hash): (Uuid, String)) -> Result<CrudEvent> {
        let commit = hash.clone();
        untie(&*self.0, HandLink::PlanCommit { plan, commit }).await?;
        Ok(event(&hash, CrudAction::Unlinked).with_related(EntityType::Plan, plan.to_string()))
    }
}

// ============================================================================
// What the commits say of the files
// ============================================================================

struct History(Arc<dyn GraphStore>);

impl Resource for History {
    type Parent = ();
    type Id = String;
}

/// Query parameters for the history of a file
#[derive(Deserialize)]
#[serde(try_from = "FileHistorySaid")]
struct FileHistoryQuery {
    path: String,
    limit: Option<i64>,
}

/// The first interface asks with `file_path`, and was refused. Both can be said, as before: `path` is the one that is read,
/// where an alias would refuse them as the same field twice.
#[derive(Deserialize)]
struct FileHistorySaid {
    path: Option<String>,
    file_path: Option<String>,
    limit: Option<i64>,
}

impl TryFrom<FileHistorySaid> for FileHistoryQuery {
    type Error = &'static str;

    fn try_from(said: FileHistorySaid) -> std::result::Result<Self, Self::Error> {
        let path = said.path.or(said.file_path).ok_or("missing field `path`")?;
        let limit = said.limit;
        Ok(Self { path, limit })
    }
}

impl List for History {
    type Filter = FileHistoryQuery;
    type Answer = Vec<FileHistoryEntry>;

    async fn list(&self, _: (), of: FileHistoryQuery) -> Result<Vec<FileHistoryEntry>> {
        Ok(self.0.get_file_history(&of.path, of.limit).await?)
    }
}

struct CoChangers(Arc<dyn GraphStore>);

impl Resource for CoChangers {
    type Parent = ();
    type Id = String;
}

/// Query parameters for the files that change with one
#[derive(Deserialize)]
struct FileCoChangersQuery {
    path: String,
    min_count: Option<i64>,
    limit: Option<i64>,
}

impl List for CoChangers {
    type Filter = FileCoChangersQuery;
    type Answer = Vec<CoChanger>;

    async fn list(&self, _: (), of: FileCoChangersQuery) -> Result<Vec<CoChanger>> {
        let (min_count, limit) = (of.min_count.unwrap_or(3), of.limit.unwrap_or(50));
        let found = self.0.get_file_co_changers(&of.path, min_count, limit);
        Ok(found.await?)
    }
}

struct CoChanges(Arc<dyn GraphStore>);

impl Resource for CoChanges {
    /// A project.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Query parameters for the files of a project that change together
#[derive(Deserialize)]
struct CoChangeGraphQuery {
    min_count: Option<i64>,
    limit: Option<i64>,
}

impl List for CoChanges {
    type Filter = CoChangeGraphQuery;
    type Answer = Vec<CoChangePair>;

    async fn list(&self, project: Uuid, of: CoChangeGraphQuery) -> Result<Vec<CoChangePair>> {
        let (min_count, limit) = (of.min_count.unwrap_or(3), of.limit.unwrap_or(100));
        let found = self.0.get_co_change_graph(project, min_count, limit);
        Ok(found.await?)
    }
}
