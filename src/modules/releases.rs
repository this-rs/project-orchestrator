//! The releases of a project, with the tasks and the commits of each.
//!
//! - `GET/POST          /api/projects/{project_id}/releases`
//! - `GET/PATCH/DELETE  /api/releases/{release_id}`
//! - `POST              /api/releases/{release_id}/tasks`
//! - `POST              /api/releases/{release_id}/commits`
//! - `DELETE            /api/releases/{release_id}/commits/{commit_sha}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::routing::{get, post};
use axum::Router;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::commits::registered;
use super::{add, change, create, delete, list, read, serve, there, Thing};
use super::{
    Add, Change, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams, StatusFilter};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::{CommitNode, ReleaseNode, ReleaseStatus, TaskNode};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "releases",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let releases = Router::new()
        .route(
            "/api/projects/{project_id}/releases",
            get(list::<Releases>).post(create::<Releases>),
        )
        .route(
            "/api/releases/{release_id}",
            get(read::<Releases>)
                .patch(change::<Releases>)
                .delete(delete::<Releases>),
        )
        .with_state(serve(state, Releases(store())));
    let tasks = Router::new()
        .route("/api/releases/{release_id}/tasks", post(add::<Tasks>))
        .with_state(serve(state, Tasks(store())));
    let commits = Router::new()
        .route("/api/releases/{release_id}/commits", post(add::<Commits>))
        .route(
            "/api/releases/{release_id}/commits/{commit_sha}",
            axum::routing::delete(delete::<Commits>),
        )
        .with_state(serve(state, Commits(store())));
    let routes = releases.merge(tasks).merge(commits);
    vec![Entity::new("release", "releases", routes)]
}

fn event(release: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Release, action, release.to_string())
}

// ============================================================================
// Releases
// ============================================================================

struct Releases(Arc<dyn GraphStore>);

impl Resource for Releases {
    /// A project.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Query parameters for listing releases
#[derive(Debug, Deserialize, Default)]
pub struct ReleasesListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
}

impl List for Releases {
    type Filter = ReleasesListQuery;
    type Answer = PaginatedResponse<ReleaseNode>;

    async fn list(&self, project_id: Uuid, query: ReleasesListQuery) -> Result<Self::Answer> {
        let page = query.pagination;
        page.validate().map_err(AppError::BadRequest)?;
        let limit = page.validated_limit();
        let (releases, total) = self
            .0
            .list_releases_filtered(
                project_id,
                query.status_filter.to_vec(),
                limit,
                page.offset,
                page.sort_by.as_deref(),
                &page.sort_order,
            )
            .await?;
        Ok(PaginatedResponse::new(releases, total, limit, page.offset))
    }
}

/// Release details response
#[derive(Serialize)]
pub struct ReleaseDetailsResponse {
    pub release: ReleaseNode,
    pub tasks: Vec<TaskNode>,
    pub commits: Vec<CommitNode>,
}

impl Read for Releases {
    type Filter = NoFilter;
    type Answer = ReleaseDetailsResponse;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<ReleaseDetailsResponse> {
        let found = self.0.get_release_details(id).await?;
        let (release, tasks, commits) = found.ok_or_else(not_found)?;
        Ok(ReleaseDetailsResponse {
            release,
            tasks,
            commits,
        })
    }
}

fn not_found() -> AppError {
    AppError::NotFound("Release not found".into())
}

/// Request to create a release
#[derive(Deserialize)]
pub struct CreateReleaseRequest {
    pub version: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub target_date: Option<DateTime<Utc>>,
}

impl Create for Releases {
    type Request = CreateReleaseRequest;
    type Answer = ReleaseNode;

    async fn create(
        &self,
        project_id: Uuid,
        req: CreateReleaseRequest,
    ) -> Result<Written<ReleaseNode>> {
        let release = ReleaseNode {
            id: Uuid::new_v4(),
            version: req.version,
            title: req.title,
            description: req.description,
            status: ReleaseStatus::Planned,
            target_date: req.target_date,
            released_at: None,
            created_at: Utc::now(),
            project_id,
        };
        self.0.create_release(&release).await?;
        Ok(Written {
            events: vec![event(release.id, CrudAction::Created)
                .with_payload(json!({"version": release.version, "title": release.title}))
                .with_project_id(project_id.to_string())],
            answer: release,
        })
    }
}

/// Request to update a release
#[derive(Deserialize)]
pub struct UpdateReleaseRequest {
    pub status: Option<ReleaseStatus>,
    pub target_date: Option<DateTime<Utc>>,
    pub released_at: Option<DateTime<Utc>>,
    pub title: Option<String>,
    pub description: Option<String>,
}

impl Change for Releases {
    type Request = UpdateReleaseRequest;

    async fn change(&self, id: Uuid, req: UpdateReleaseRequest) -> Result<Vec<CrudEvent>> {
        let before = self.0.get_release(id).await?.ok_or_else(not_found)?;
        let told = match &req.status {
            Some(new) => event(id, CrudAction::StatusChanged).with_payload(json!({
                "old_status": before.status.to_string(), "new_status": new.to_string(),
            })),
            None => event(id, CrudAction::Updated)
                .with_payload(json!({"title": req.title, "description": req.description})),
        };
        self.0
            .update_release(
                id,
                req.status,
                req.target_date,
                req.released_at,
                req.title,
                req.description,
            )
            .await?;
        Ok(vec![told])
    }
}

impl Delete for Releases {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        self.0.delete_release(id).await?;
        Ok(event(id, CrudAction::Deleted))
    }
}

// ============================================================================
// What a release holds
// ============================================================================

struct Tasks(Arc<dyn GraphStore>);

impl Resource for Tasks {
    /// A release.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to add a task to a release
#[derive(Deserialize)]
pub struct AddTaskToReleaseRequest {
    pub task_id: Uuid,
}

impl Add for Tasks {
    type Request = AddTaskToReleaseRequest;

    async fn add(&self, release: Uuid, req: AddTaskToReleaseRequest) -> Result<Vec<CrudEvent>> {
        let named = [(Thing::Release, release), (Thing::Task, req.task_id)];
        there(&*self.0, &named).await?;
        self.0.add_task_to_release(release, req.task_id).await?;
        Ok(vec![event(release, CrudAction::Linked)
            .with_related(EntityType::Task, req.task_id.to_string())])
    }
}

struct Commits(Arc<dyn GraphStore>);

impl Resource for Commits {
    /// A release.
    type Parent = Uuid;
    /// A release, and the hash of a commit.
    type Id = (Uuid, String);
}

/// Request to add a commit to a release
#[derive(Deserialize)]
pub struct AddCommitToReleaseRequest {
    pub commit_hash: String,
}

impl Add for Commits {
    type Request = AddCommitToReleaseRequest;

    async fn add(&self, release: Uuid, req: AddCommitToReleaseRequest) -> Result<Vec<CrudEvent>> {
        let hash = req.commit_hash;
        there(&*self.0, &[(Thing::Release, release)]).await?;
        registered(&*self.0, &hash).await?;
        self.0.add_commit_to_release(release, &hash).await?;
        Ok(vec![
            event(release, CrudAction::Linked).with_payload(json!({ "commit_hash": hash }))
        ])
    }
}

impl Delete for Commits {
    async fn delete(&self, (release, hash): (Uuid, String)) -> Result<CrudEvent> {
        self.0.remove_commit_from_release(release, &hash).await?;
        Ok(event(release, CrudAction::Unlinked).with_payload(json!({ "commit_hash": hash })))
    }
}

#[cfg(test)]
#[test]
fn form_calendar_date_must_be_rfc3339() {
    let date = "2027-01-27T00:00:00Z";
    let created: CreateReleaseRequest =
        serde_json::from_value(serde_json::json!({"version":"v1","target_date":date})).unwrap();
    let changed: UpdateReleaseRequest =
        serde_json::from_value(serde_json::json!({"target_date":date})).unwrap();
    assert_eq!(created.target_date, changed.target_date);
    assert!(created.target_date.is_some());
    assert!(serde_json::from_value::<CreateReleaseRequest>(
        serde_json::json!({"version":"v1","target_date":"2027-01-27"})
    )
    .is_err());
}
