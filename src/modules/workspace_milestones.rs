//! The milestones of a workspace, with the plans and the tasks of each, whatever their project.
//!
//! - `GET/POST          /api/workspaces/{slug}/milestones`
//! - `GET               /api/workspace-milestones`
//! - `GET/PATCH/DELETE  /api/workspace-milestones/{id}`
//! - `GET               /api/workspace-milestones/{id}/progress`
//! - `GET/POST          /api/workspace-milestones/{id}/tasks`
//! - `DELETE            /api/workspace-milestones/{id}/tasks/{task_id}`
//! - `POST              /api/workspace-milestones/{id}/plans`
//! - `DELETE            /api/workspace-milestones/{id}/plans/{plan_id}`
//!
//! Its API takes every identifier as a text, and says itself what it cannot read ([`read_id`]).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::milestones::{by_plan, MilestonePlan, MilestoneProgress};
use super::{
    add, create, delete, list, read, read_id, serve, there, untie, update, workspace, Thing,
};
use super::{
    Add, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Update, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{end_of, PaginatedResponse, PaginationParams, StatusFilter};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::links::HandLink;
use crate::neo4j::models::{MilestoneRef, MilestoneStatus, TaskWithPlan, WorkspaceMilestoneNode};
use crate::neo4j::GraphStore;
use po_contract::dates::DateChange;
use po_contract::objectives::{AddPlanRequest, CreateWorkspaceMilestoneRequest};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "workspace_milestones",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let milestones = Router::new()
        .route(
            "/api/workspaces/{slug}/milestones",
            get(list::<Milestones>).post(create::<Milestones>),
        )
        .route(
            "/api/workspace-milestones/{id}",
            get(read::<Milestones>)
                .patch(update::<Milestones>)
                .delete(delete::<Milestones>),
        )
        .with_state(serve(state, Milestones(store())));
    let everywhere = Router::new()
        .route("/api/workspace-milestones", get(list::<Everywhere>))
        .with_state(serve(state, Everywhere(store())));
    let progress = Router::new()
        .route(
            "/api/workspace-milestones/{id}/progress",
            get(read::<Progress>),
        )
        .with_state(serve(state, Progress(store())));
    let tasks = Router::new()
        .route(
            "/api/workspace-milestones/{id}/tasks",
            get(list::<Tasks>).post(add::<Tasks>),
        )
        .route(
            "/api/workspace-milestones/{id}/tasks/{task_id}",
            axum::routing::delete(delete::<Tasks>),
        )
        .with_state(serve(state, Tasks(store())));
    let plans = Router::new()
        .route("/api/workspace-milestones/{id}/plans", post(add::<Plans>))
        .route(
            "/api/workspace-milestones/{id}/plans/{plan_id}",
            axum::routing::delete(delete::<Plans>),
        )
        .with_state(serve(state, Plans(store())));
    let routes = milestones
        .merge(everywhere)
        .merge(progress)
        .merge(tasks)
        .merge(plans);
    vec![Entity::new(
        "workspace_milestone",
        "workspace_milestones",
        routes,
    )]
}

fn event(milestone: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(
        EntityType::WorkspaceMilestone,
        action,
        milestone.to_string(),
    )
}

fn read_status(text: &str) -> Result<MilestoneStatus> {
    Ok(match text.to_lowercase().as_str() {
        "planned" => MilestoneStatus::Planned,
        "open" => MilestoneStatus::Open,
        "in_progress" => MilestoneStatus::InProgress,
        "completed" => MilestoneStatus::Completed,
        "closed" => MilestoneStatus::Closed,
        other => {
            return Err(AppError::BadRequest(format!(
                "Invalid milestone status '{other}'. Valid: planned, open, in_progress, completed, closed"
            )))
        }
    })
}

// ============================================================================
// Milestones
// ============================================================================

struct Milestones(Arc<dyn GraphStore>);

impl Resource for Milestones {
    /// The slug of a workspace.
    type Parent = String;
    type Id = String;
}

#[derive(Serialize)]
pub struct WorkspaceMilestoneResponse {
    pub id: Uuid,
    pub workspace_id: Uuid,
    pub title: String,
    pub description: Option<String>,
    pub status: MilestoneStatus,
    pub target_date: Option<String>,
    pub closed_at: Option<String>,
    pub created_at: String,
    pub tags: Vec<String>,
}

impl From<WorkspaceMilestoneNode> for WorkspaceMilestoneResponse {
    fn from(m: WorkspaceMilestoneNode) -> Self {
        Self {
            id: m.id,
            workspace_id: m.workspace_id,
            title: m.title,
            description: m.description,
            status: m.status,
            target_date: m.target_date.map(|at| at.to_rfc3339()),
            closed_at: m.closed_at.map(|at| at.to_rfc3339()),
            created_at: m.created_at.to_rfc3339(),
            tags: m.tags,
        }
    }
}

/// Query parameters for listing the milestones of a workspace
#[derive(Debug, Deserialize)]
pub struct WorkspaceMilestonesListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
}

impl List for Milestones {
    type Filter = WorkspaceMilestonesListQuery;
    type Answer = PaginatedResponse<WorkspaceMilestoneResponse>;

    async fn list(
        &self,
        slug: String,
        query: WorkspaceMilestonesListQuery,
    ) -> Result<Self::Answer> {
        let page = query.pagination;
        page.validate().map_err(AppError::BadRequest)?;
        let workspace = workspace(&*self.0, &slug).await?;
        let limit = page.validated_limit();
        let status = query.status_filter.status.as_deref();
        let (found, total) = self
            .0
            .list_workspace_milestones_filtered(workspace.id, status, limit, page.offset)
            .await?;
        let found = found.into_iter().map(Into::into).collect();
        Ok(PaginatedResponse::new(found, total, limit, page.offset))
    }
}

/// Milestone details response
#[derive(Serialize)]
pub struct WorkspaceMilestoneDetailsResponse {
    #[serde(flatten)]
    pub milestone: WorkspaceMilestoneResponse,
    pub plans: Vec<MilestonePlan>,
    pub progress: MilestoneProgress,
}

impl Read for Milestones {
    type Filter = NoFilter;
    type Answer = WorkspaceMilestoneDetailsResponse;

    async fn read(&self, id: String, _: NoFilter) -> Result<Self::Answer> {
        let id = read_id(&id, "milestone")?;
        let found = self.0.get_workspace_milestone(id).await?;
        let milestone = found.ok_or_else(|| AppError::NotFound("Milestone not found".into()))?;
        Ok(WorkspaceMilestoneDetailsResponse {
            milestone: milestone.into(),
            plans: by_plan(
                self.0
                    .list_plans_of_milestone(MilestoneRef::OfWorkspace(id))
                    .await?,
                self.0.get_workspace_milestone_tasks(id).await?,
                self.0.get_workspace_milestone_steps(id).await?,
            ),
            progress: self.0.get_workspace_milestone_progress(id).await?.into(),
        })
    }
}

impl Create for Milestones {
    type Request = CreateWorkspaceMilestoneRequest;
    type Answer = WorkspaceMilestoneResponse;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(
        &self,
        slug: String,
        req: CreateWorkspaceMilestoneRequest,
    ) -> Result<Written<WorkspaceMilestoneResponse>> {
        let milestone = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: workspace(&*self.0, &slug).await?.id,
            title: req.title,
            description: req.description,
            status: MilestoneStatus::Open,
            target_date: req.target_date,
            closed_at: None,
            created_at: Utc::now(),
            tags: req.tags,
        };
        self.0.create_workspace_milestone(&milestone).await?;
        Ok(Written {
            events: vec![event(milestone.id, CrudAction::Created)
                .with_payload(json!({ "title": milestone.title }))],
            answer: milestone.into(),
        })
    }
}

/// Request to update a milestone
#[derive(Deserialize)]
pub struct UpdateWorkspaceMilestoneRequest {
    pub title: Option<String>,
    pub description: Option<String>,
    pub status: Option<String>,
    /// An empty text takes it away.
    #[serde(default)]
    pub target_date: DateChange,
    #[serde(default)]
    pub closed_at: DateChange,
}

impl Update for Milestones {
    type Request = UpdateWorkspaceMilestoneRequest;
    type Answer = WorkspaceMilestoneResponse;

    async fn update(
        &self,
        id: String,
        req: UpdateWorkspaceMilestoneRequest,
    ) -> Result<Written<WorkspaceMilestoneResponse>> {
        let id = read_id(&id, "milestone")?;
        let status = req.status.as_deref().map(read_status).transpose()?;
        let gone = || AppError::NotFound(format!("Workspace milestone {id} not found"));
        let before = self.0.get_workspace_milestone(id).await?.ok_or_else(gone)?;
        let is_over = status.as_ref().unwrap_or(&before.status).is_over();
        let ended = (before.status.is_over(), before.closed_at);
        let closed_at = end_of(req.closed_at, ended, is_over);
        let (title, description, target_date) = (req.title, req.description, req.target_date);
        self.0
            .update_workspace_milestone(id, title, description, status, target_date, closed_at)
            .await?;
        // Nothing to read is gone since.
        let now = self.0.get_workspace_milestone(id).await?;
        Ok(Written {
            answer: now.ok_or_else(gone)?.into(),
            events: vec![event(id, CrudAction::Updated)],
        })
    }
}

impl Delete for Milestones {
    async fn delete(&self, id: String) -> Result<CrudEvent> {
        let id = read_id(&id, "milestone")?;
        self.0.delete_workspace_milestone(id).await?;
        Ok(event(id, CrudAction::Deleted))
    }
}

// ============================================================================
// Those of every workspace
// ============================================================================

struct Everywhere(Arc<dyn GraphStore>);

impl Resource for Everywhere {
    type Parent = ();
    type Id = String;
}

/// A milestone, and the workspace it is of
#[derive(Serialize)]
pub struct WorkspaceMilestoneWithWorkspace {
    #[serde(flatten)]
    pub milestone: WorkspaceMilestoneResponse,
    pub workspace_name: String,
    pub workspace_slug: String,
}

/// Query parameters for listing the milestones of every workspace
#[derive(Debug, Deserialize)]
pub struct AllWorkspaceMilestonesQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
    pub workspace_id: Option<String>,
}

impl List for Everywhere {
    type Filter = AllWorkspaceMilestonesQuery;
    type Answer = PaginatedResponse<WorkspaceMilestoneWithWorkspace>;

    async fn list(&self, (): (), query: AllWorkspaceMilestonesQuery) -> Result<Self::Answer> {
        let page = query.pagination;
        page.validate().map_err(AppError::BadRequest)?;
        let workspace = query.workspace_id.filter(|id| !id.is_empty());
        let unread = |_| AppError::BadRequest("Invalid workspace_id UUID".to_string());
        let workspace = workspace.map(|id| id.parse().map_err(unread)).transpose()?;
        let status = query.status_filter.status.as_deref();
        let limit = page.validated_limit();
        let total = self
            .0
            .count_all_workspace_milestones(workspace, status)
            .await?;
        let found = self
            .0
            .list_all_workspace_milestones_filtered(workspace, status, limit, page.offset)
            .await?;
        let found =
            found.into_iter().map(
                |(milestone, _, name, slug)| WorkspaceMilestoneWithWorkspace {
                    milestone: milestone.into(),
                    workspace_name: name,
                    workspace_slug: slug,
                },
            );
        let found = found.collect();
        Ok(PaginatedResponse::new(found, total, limit, page.offset))
    }
}

// ============================================================================
// What a milestone holds
// ============================================================================

struct Progress(Arc<dyn GraphStore>);

impl Resource for Progress {
    type Parent = ();
    /// A milestone.
    type Id = String;
}

impl Read for Progress {
    type Filter = NoFilter;
    type Answer = MilestoneProgress;

    async fn read(&self, id: String, _: NoFilter) -> Result<MilestoneProgress> {
        let id = read_id(&id, "milestone")?;
        Ok(self.0.get_workspace_milestone_progress(id).await?.into())
    }
}

struct Tasks(Arc<dyn GraphStore>);

impl Resource for Tasks {
    /// A milestone.
    type Parent = String;
    /// A milestone, and a task.
    type Id = (String, String);
}

impl List for Tasks {
    type Filter = NoFilter;
    type Answer = Vec<TaskWithPlan>;

    async fn list(&self, milestone: String, _: NoFilter) -> Result<Vec<TaskWithPlan>> {
        let milestone = read_id(&milestone, "milestone")?;
        Ok(self.0.get_workspace_milestone_tasks(milestone).await?)
    }
}

/// Request to add a task to a milestone
#[derive(Deserialize)]
pub struct AddTaskRequest {
    pub task_id: String,
}

impl Add for Tasks {
    type Request = AddTaskRequest;
    const ADDED: StatusCode = StatusCode::CREATED;

    async fn add(&self, milestone: String, req: AddTaskRequest) -> Result<Vec<CrudEvent>> {
        let milestone = read_id(&milestone, "milestone")?;
        let task = read_id(&req.task_id, "task")?;
        let named = [(Thing::WorkspaceMilestone, milestone), (Thing::Task, task)];
        there(&*self.0, &named).await?;
        self.0
            .add_task_to_workspace_milestone(milestone, task)
            .await?;
        Ok(vec![
            event(milestone, CrudAction::Linked).with_payload(json!({ "task_id": task }))
        ])
    }
}

impl Delete for Tasks {
    async fn delete(&self, (milestone, task): (String, String)) -> Result<CrudEvent> {
        let milestone = read_id(&milestone, "milestone")?;
        let task = read_id(&task, "task")?;
        untie(
            &*self.0,
            HandLink::WorkspaceMilestoneTask { milestone, task },
        )
        .await?;
        Ok(event(milestone, CrudAction::Unlinked).with_payload(json!({ "task_id": task })))
    }
}

struct Plans(Arc<dyn GraphStore>);

impl Resource for Plans {
    /// A milestone.
    type Parent = String;
    /// A milestone, and a plan.
    type Id = (String, String);
}

impl Add for Plans {
    type Request = AddPlanRequest;
    const ADDED: StatusCode = StatusCode::CREATED;

    async fn add(&self, milestone: String, req: AddPlanRequest) -> Result<Vec<CrudEvent>> {
        let milestone = read_id(&milestone, "milestone")?;
        let plan = read_id(&req.plan_id, "plan")?;
        let named = [(Thing::WorkspaceMilestone, milestone), (Thing::Plan, plan)];
        there(&*self.0, &named).await?;
        self.0
            .link_plan_to_workspace_milestone(plan, milestone)
            .await?;
        Ok(vec![
            event(milestone, CrudAction::Linked).with_payload(json!({ "plan_id": plan }))
        ])
    }
}

impl Delete for Plans {
    async fn delete(&self, (milestone, plan): (String, String)) -> Result<CrudEvent> {
        let milestone = read_id(&milestone, "milestone")?;
        let plan = read_id(&plan, "plan")?;
        self.0
            .unlink_plan_from_workspace_milestone(plan, milestone)
            .await?;
        Ok(event(milestone, CrudAction::Unlinked).with_payload(json!({ "plan_id": plan })))
    }
}
