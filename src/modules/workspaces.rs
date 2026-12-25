//! The workspaces: what each is, the projects in it, and how much these weigh on each other.
//!
//! - `GET/POST          /api/workspaces`
//! - `GET/PATCH/DELETE  /api/workspaces/{slug}`
//! - `GET               /api/workspaces/{slug}/overview`
//! - `GET               /api/workspaces/{slug}/coupling-matrix`
//! - `GET/POST          /api/workspaces/{slug}/projects`
//! - `DELETE            /api/workspaces/{slug}/projects/{project_id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::{Arc, LazyLock};
use std::time::Instant;

use axum::http::StatusCode;
use axum::routing::get;
use axum::Router;
use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::components::ComponentResponse;
use super::resources::ResourceResponse;
use super::workspace_milestones::WorkspaceMilestoneResponse;
use super::{add, create, delete, list, read, read_id, serve, update, workspace};
use super::{
    Add, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Update, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::{ProjectNode, WorkspaceNode};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "workspaces",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let workspaces = Router::new()
        .route(
            "/api/workspaces",
            get(list::<Workspaces>).post(create::<Workspaces>),
        )
        .route(
            "/api/workspaces/{slug}",
            get(read::<Workspaces>)
                .patch(update::<Workspaces>)
                .delete(delete::<Workspaces>),
        )
        .with_state(serve(state, Workspaces(store())));
    let overview = Router::new()
        .route("/api/workspaces/{slug}/overview", get(read::<Overview>))
        .with_state(serve(state, Overview(store())));
    let coupling = Router::new()
        .route(
            "/api/workspaces/{slug}/coupling-matrix",
            get(read::<Coupling>),
        )
        .with_state(serve(state, Coupling(store())));
    let projects = Router::new()
        .route(
            "/api/workspaces/{slug}/projects",
            get(list::<Projects>).post(add::<Projects>),
        )
        .route(
            "/api/workspaces/{slug}/projects/{project_id}",
            axum::routing::delete(delete::<Projects>),
        )
        .with_state(serve(state, Projects(store())));
    let routes = workspaces.merge(overview).merge(coupling).merge(projects);
    vec![Entity::new("workspace", "workspaces", routes)]
}

fn event(workspace: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Workspace, action, workspace.to_string())
}

// ============================================================================
// Workspaces
// ============================================================================

struct Workspaces(Arc<dyn GraphStore>);

impl Resource for Workspaces {
    type Parent = ();
    /// Its slug.
    type Id = String;
}

impl Workspaces {
    /// Refuses a slug that a workspace other than this one has.
    async fn is_free(&self, slug: &str, this: Option<Uuid>) -> Result<()> {
        let has_it = self.0.get_workspace_by_slug(slug).await?;
        match has_it.filter(|w| Some(w.id) != this) {
            None => Ok(()),
            Some(_) => Err(AppError::Conflict(format!(
                "Slug '{slug}' is already taken by another workspace"
            ))),
        }
    }
}

#[derive(Serialize)]
struct WorkspaceResponse {
    id: Uuid,
    name: String,
    slug: String,
    description: Option<String>,
    created_at: String,
    updated_at: Option<String>,
    metadata: Value,
}

impl From<WorkspaceNode> for WorkspaceResponse {
    fn from(w: WorkspaceNode) -> Self {
        Self {
            id: w.id,
            name: w.name,
            slug: w.slug,
            description: w.description,
            created_at: w.created_at.to_rfc3339(),
            updated_at: w.updated_at.map(|at| at.to_rfc3339()),
            metadata: w.metadata,
        }
    }
}

impl List for Workspaces {
    type Filter = PaginationParams;
    type Answer = PaginatedResponse<WorkspaceResponse>;

    async fn list(&self, _: (), page: PaginationParams) -> Result<Self::Answer> {
        let found = self.0.list_workspaces().await?;
        let (total, limit) = (found.len(), page.validated_limit());
        let items = found.into_iter().skip(page.offset).take(limit);
        let items = items.map(Into::into).collect();
        Ok(PaginatedResponse::new(items, total, limit, page.offset))
    }
}

impl Read for Workspaces {
    type Filter = NoFilter;
    type Answer = WorkspaceResponse;

    async fn read(&self, slug: String, _: NoFilter) -> Result<WorkspaceResponse> {
        Ok(workspace(&*self.0, &slug).await?.into())
    }
}

/// Request to create a workspace
#[derive(Deserialize)]
struct CreateWorkspaceRequest {
    name: String,
    /// That of the name, when nothing is said.
    slug: Option<String>,
    description: Option<String>,
    #[serde(default)]
    metadata: Value,
}

impl Create for Workspaces {
    type Request = CreateWorkspaceRequest;
    type Answer = WorkspaceResponse;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(
        &self,
        _: (),
        req: CreateWorkspaceRequest,
    ) -> Result<Written<WorkspaceResponse>> {
        let slug = req.slug.unwrap_or_else(|| slug_of(&req.name));
        validate_slug(&slug)?;
        self.is_free(&slug, None).await?;
        let workspace = WorkspaceNode {
            id: Uuid::new_v4(),
            name: req.name,
            slug,
            description: req.description,
            created_at: Utc::now(),
            updated_at: None,
            metadata: req.metadata,
        };
        self.0.create_workspace(&workspace).await?;
        Ok(Written {
            events: vec![event(workspace.id, CrudAction::Created)
                .with_payload(json!({"name": workspace.name, "slug": workspace.slug}))],
            answer: workspace.into(),
        })
    }
}

/// Request to update a workspace
#[derive(Deserialize)]
struct UpdateWorkspaceRequest {
    name: Option<String>,
    description: Option<String>,
    metadata: Option<Value>,
    slug: Option<String>,
}

impl Update for Workspaces {
    type Request = UpdateWorkspaceRequest;
    type Answer = WorkspaceResponse;

    async fn update(
        &self,
        slug: String,
        req: UpdateWorkspaceRequest,
    ) -> Result<Written<WorkspaceResponse>> {
        let id = workspace(&*self.0, &slug).await?.id;
        if let Some(new) = &req.slug {
            validate_slug(new)?;
            self.is_free(new, Some(id)).await?;
        }
        self.0
            .update_workspace(id, req.name, req.description, req.metadata, req.slug)
            .await?;
        let now = self.0.get_workspace(id).await?;
        let gone = || AppError::NotFound(format!("Workspace '{slug}' not found"));
        Ok(Written {
            events: vec![event(id, CrudAction::Updated)],
            answer: now.ok_or_else(gone)?.into(),
        })
    }
}

impl Delete for Workspaces {
    async fn delete(&self, slug: String) -> Result<CrudEvent> {
        let id = workspace(&*self.0, &slug).await?.id;
        self.0.delete_workspace(id).await?;
        Ok(event(id, CrudAction::Deleted))
    }
}

/// The slug that a name gives: it may not be one ([`validate_slug`]).
fn slug_of(name: &str) -> String {
    let name = name.to_lowercase().replace(' ', "-");
    let kept = |c: &char| c.is_alphanumeric() || *c == '-';
    name.chars().filter(kept).collect()
}

/// From 2 to 64 lowercase letters, digits and hyphens; it begins and ends with a letter or a digit.
fn validate_slug(slug: &str) -> Result<()> {
    static SLUG: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9-]*[a-z0-9]$").unwrap());
    if !(2..=64).contains(&slug.len()) {
        return Err(AppError::BadRequest(format!(
            "Slug must be between 2 and 64 characters, got {}. \
             Expected format: ^[a-z0-9][a-z0-9-]*[a-z0-9]$",
            slug.len()
        )));
    }
    if !SLUG.is_match(slug) {
        return Err(AppError::BadRequest(format!(
            "Invalid slug '{slug}'. Slugs must match ^[a-z0-9][a-z0-9-]*[a-z0-9]$ \
             (lowercase alphanumeric + hyphens, no leading/trailing hyphens)"
        )));
    }
    Ok(())
}

// ============================================================================
// What a workspace holds, and how its projects weigh on each other
// ============================================================================

struct Overview(Arc<dyn GraphStore>);

impl Resource for Overview {
    type Parent = ();
    /// The slug of a workspace.
    type Id = String;
}

#[derive(Serialize)]
struct WorkspaceOverviewResponse {
    workspace: WorkspaceResponse,
    projects: Vec<ProjectSummary>,
    milestones: Vec<WorkspaceMilestoneResponse>,
    resources: Vec<ResourceResponse>,
    components: Vec<ComponentResponse>,
}

#[derive(Serialize)]
struct ProjectSummary {
    id: Uuid,
    name: String,
    slug: String,
    root_path: String,
    /// So that a client places it on a timeline.
    created_at: String,
}

impl From<ProjectNode> for ProjectSummary {
    fn from(p: ProjectNode) -> Self {
        Self {
            id: p.id,
            name: p.name,
            slug: p.slug,
            root_path: p.root_path,
            created_at: p.created_at.to_rfc3339(),
        }
    }
}

impl Read for Overview {
    type Filter = NoFilter;
    type Answer = WorkspaceOverviewResponse;

    async fn read(&self, slug: String, _: NoFilter) -> Result<WorkspaceOverviewResponse> {
        fn told<T, R: From<T>>(all: Vec<T>) -> Vec<R> {
            all.into_iter().map(Into::into).collect()
        }
        let workspace = workspace(&*self.0, &slug).await?;
        let id = workspace.id;
        Ok(WorkspaceOverviewResponse {
            workspace: workspace.into(),
            projects: told(self.0.list_workspace_projects(id).await?),
            milestones: told(self.0.list_workspace_milestones(id).await?),
            resources: told(self.0.list_workspace_resources(id).await?),
            components: told(self.0.list_components(id).await?),
        })
    }
}

struct Coupling(Arc<dyn GraphStore>);

impl Resource for Coupling {
    type Parent = ();
    /// The slug of a workspace.
    type Id = String;
}

impl Read for Coupling {
    type Filter = NoFilter;
    type Answer = Value;

    async fn read(&self, slug: String, _: NoFilter) -> Result<Value> {
        let workspace = workspace(&*self.0, &slug).await?;
        let begun = Instant::now();
        let matrix = self.0.compute_coupling_matrix(workspace.id).await?;
        Ok(json!({
            "workspace_id": matrix.workspace_id,
            "project_count": matrix.project_count,
            "entries": matrix.entries,
            "elapsed_ms": begun.elapsed().as_millis() as u64,
        }))
    }
}

// ============================================================================
// The projects of a workspace
// ============================================================================

struct Projects(Arc<dyn GraphStore>);

impl Resource for Projects {
    /// The slug of a workspace.
    type Parent = String;
    /// The slug of a workspace, and a project.
    type Id = (String, String);
}

impl List for Projects {
    type Filter = NoFilter;
    type Answer = Vec<ProjectNode>;

    async fn list(&self, slug: String, _: NoFilter) -> Result<Vec<ProjectNode>> {
        let id = workspace(&*self.0, &slug).await?.id;
        Ok(self.0.list_workspace_projects(id).await?)
    }
}

/// Request to add a project to a workspace
#[derive(Deserialize)]
struct AddProjectRequest {
    project_id: String,
}

impl Add for Projects {
    type Request = AddProjectRequest;
    const ADDED: StatusCode = StatusCode::CREATED;

    async fn add(&self, slug: String, req: AddProjectRequest) -> Result<Vec<CrudEvent>> {
        let id = workspace(&*self.0, &slug).await?.id;
        let project = read_id(&req.project_id, "project")?;
        self.0.add_project_to_workspace(id, project).await?;
        Ok(vec![
            event(id, CrudAction::Linked).with_payload(json!({ "project_id": project }))
        ])
    }
}

impl Delete for Projects {
    async fn delete(&self, (slug, project): (String, String)) -> Result<CrudEvent> {
        let id = workspace(&*self.0, &slug).await?.id;
        let project = read_id(&project, "project")?;
        self.0.remove_project_from_workspace(id, project).await?;
        Ok(event(id, CrudAction::Unlinked).with_payload(json!({ "project_id": project })))
    }
}

#[cfg(test)]
mod tests {
    use super::validate_slug;

    #[test]
    fn what_is_a_slug() {
        let longest = "a".repeat(64);
        for slug in ["ab", "a1", "00", "test-workspace-123", "a--b", &longest] {
            assert!(validate_slug(slug).is_ok(), "{slug}");
        }
        let too_long = "a".repeat(65);
        for slug in [
            "",
            "a",
            &too_long,
            "-bad",
            "bad-",
            "UPPER",
            "my workspace",
            "my_workspace",
            "my.workspace",
            "my@workspace",
            "my/workspace",
            "équipe",
        ] {
            assert!(validate_slug(slug).is_err(), "{slug}");
        }
    }
}
