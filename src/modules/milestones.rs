//! The milestones of a project, with the plans and the tasks of each.
//!
//! - `GET/POST          /api/projects/{project_id}/milestones`
//! - `GET/PATCH/DELETE  /api/milestones/{milestone_id}`
//! - `GET               /api/milestones/{milestone_id}/progress`
//! - `POST              /api/milestones/{milestone_id}/tasks`
//! - `DELETE            /api/milestones/{milestone_id}/tasks/{task_id}`
//! - `POST              /api/milestones/{milestone_id}/plans`
//! - `DELETE            /api/milestones/{milestone_id}/plans/{plan_id}`
//!
//! What a milestone holds ([`by_plan`]) and how far it is ([`MilestoneProgress`]) are said in the same
//! words for those of a workspace (`workspace_milestones.rs`) and for the roadmap.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;
use std::sync::Arc;

use axum::routing::{get, post};
use axum::Router;
use chrono::Utc;
pub use po_contract::objectives::{CreateMilestoneRequest, UpdateMilestoneRequest};
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{add, change, create, delete, list, read, serve, there, untie, Thing};
use super::{
    Add, Change, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{end_of, PaginatedResponse, PaginationParams, StatusFilter};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::links::HandLink;
use crate::neo4j::models::{
    MilestoneNode, MilestoneRef, MilestoneStatus, PlanNode, StepNode, StepStatus, TaskNode,
    TaskStatus, TaskWithPlan,
};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "milestones",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let milestones = Router::new()
        .route(
            "/api/projects/{project_id}/milestones",
            get(list::<Milestones>).post(create::<Milestones>),
        )
        .route(
            "/api/milestones/{milestone_id}",
            get(read::<Milestones>)
                .patch(change::<Milestones>)
                .delete(delete::<Milestones>),
        )
        .with_state(serve(state, Milestones(store())));
    let progress = Router::new()
        .route(
            "/api/milestones/{milestone_id}/progress",
            get(read::<Progress>),
        )
        .with_state(serve(state, Progress(store())));
    let tasks = Router::new()
        .route("/api/milestones/{milestone_id}/tasks", post(add::<Tasks>))
        .route(
            "/api/milestones/{milestone_id}/tasks/{task_id}",
            axum::routing::delete(delete::<Tasks>),
        )
        .with_state(serve(state, Tasks(store())));
    let plans = Router::new()
        .route("/api/milestones/{milestone_id}/plans", post(add::<Plans>))
        .route(
            "/api/milestones/{milestone_id}/plans/{plan_id}",
            axum::routing::delete(delete::<Plans>),
        )
        .with_state(serve(state, Plans(store())));
    let routes = milestones.merge(progress).merge(tasks).merge(plans);
    vec![Entity::new("milestone", "milestones", routes)]
}

fn event(milestone: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Milestone, action, milestone.to_string())
}

// ============================================================================
// What a milestone holds
// ============================================================================

/// How far the tasks of a milestone are.
#[derive(Serialize)]
pub struct MilestoneProgress {
    pub total: u32,
    pub completed: u32,
    pub in_progress: u32,
    pub pending: u32,
    pub percentage: f64,
}

/// From the counts that the store gives: all of them, those done, in progress and waiting.
impl From<(u32, u32, u32, u32)> for MilestoneProgress {
    fn from((total, completed, in_progress, pending): (u32, u32, u32, u32)) -> Self {
        let percentage = match total {
            0 => 0.0,
            _ => f64::from(completed) / f64::from(total) * 100.0,
        };
        Self {
            total,
            completed,
            in_progress,
            pending,
            percentage,
        }
    }
}

/// A plan of a milestone, with those of its tasks that count in it.
#[derive(Serialize)]
pub struct MilestonePlan {
    pub id: Uuid,
    pub title: String,
    pub status: Option<String>,
    /// All its tasks count, those to come too. Otherwise they were put in the milestone one by one.
    pub linked: bool,
    pub tasks: Vec<MilestoneTask>,
}

#[derive(Serialize)]
pub struct MilestoneTask {
    pub id: Uuid,
    pub title: Option<String>,
    pub description: String,
    pub status: TaskStatus,
    pub priority: Option<i32>,
    pub tags: Vec<String>,
    pub created_at: String,
    pub completed_at: Option<String>,
    pub steps: Vec<MilestoneStep>,
}

#[derive(Serialize)]
pub struct MilestoneStep {
    pub id: Uuid,
    pub order: u32,
    pub description: String,
    pub status: StepStatus,
    pub verification: Option<String>,
}

/// The tasks of a milestone under the plan of each, in the order they come, with their steps; then the plans that are
/// linked to it and have no task yet.
pub fn by_plan(
    linked: Vec<PlanNode>,
    tasks: Vec<TaskWithPlan>,
    mut steps: HashMap<Uuid, Vec<StepNode>>,
) -> Vec<MilestonePlan> {
    let mut plans: Vec<MilestonePlan> = Vec::new();
    let mut places: HashMap<Uuid, usize> = HashMap::new();
    for of in tasks {
        let place = *places.entry(of.plan_id).or_insert(plans.len());
        if place == plans.len() {
            plans.push(MilestonePlan {
                id: of.plan_id,
                title: of.plan_title,
                status: of.plan_status,
                linked: linked.iter().any(|plan| plan.id == of.plan_id),
                tasks: Vec::new(),
            });
        }
        let task = of.task;
        let steps = steps.remove(&task.id).unwrap_or_default();
        let steps = steps.into_iter().map(|step| MilestoneStep {
            id: step.id,
            order: step.order,
            description: step.description,
            status: step.status,
            verification: step.verification,
        });
        plans[place].tasks.push(MilestoneTask {
            id: task.id,
            title: task.title,
            description: task.description,
            status: task.status,
            priority: task.priority,
            tags: task.tags,
            created_at: task.created_at.to_rfc3339(),
            completed_at: task.completed_at.map(|at| at.to_rfc3339()),
            steps: steps.collect(),
        });
    }
    let empty = linked
        .into_iter()
        .filter(|plan| !places.contains_key(&plan.id));
    plans.extend(empty.map(|plan| MilestonePlan {
        id: plan.id,
        title: plan.title,
        status: Some(plan.status.to_string()),
        linked: true,
        tasks: Vec::new(),
    }));
    plans
}

// ============================================================================
// Milestones
// ============================================================================

struct Milestones(Arc<dyn GraphStore>);

impl Resource for Milestones {
    /// A project.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Query parameters for listing milestones
#[derive(Debug, Deserialize, Default)]
pub struct MilestonesListQuery {
    #[serde(flatten)]
    pub pagination: PaginationParams,
    #[serde(flatten)]
    pub status_filter: StatusFilter,
}

impl List for Milestones {
    type Filter = MilestonesListQuery;
    type Answer = PaginatedResponse<MilestoneNode>;

    async fn list(&self, project_id: Uuid, query: MilestonesListQuery) -> Result<Self::Answer> {
        let page = query.pagination;
        page.validate().map_err(AppError::BadRequest)?;
        let limit = page.validated_limit();
        let (milestones, total) = self
            .0
            .list_milestones_filtered(
                project_id,
                query.status_filter.to_vec(),
                limit,
                page.offset,
                page.sort_by.as_deref(),
                &page.sort_order,
            )
            .await?;
        Ok(PaginatedResponse::new(
            milestones,
            total,
            limit,
            page.offset,
        ))
    }
}

/// Query parameters for reading a milestone
#[derive(Deserialize)]
pub struct MilestoneGetQuery {
    /// With the flat list of its tasks: yes, when nothing is said. Its plans come in any case.
    pub include_tasks: Option<bool>,
}

/// Milestone details response
#[derive(Serialize)]
pub struct MilestoneDetailsResponse {
    pub milestone: MilestoneNode,
    pub plans: Vec<MilestonePlan>,
    pub tasks: Vec<TaskNode>,
    pub progress: MilestoneProgress,
}

impl Read for Milestones {
    type Filter = MilestoneGetQuery;
    type Answer = MilestoneDetailsResponse;

    async fn read(&self, id: Uuid, query: MilestoneGetQuery) -> Result<MilestoneDetailsResponse> {
        let found = match query.include_tasks {
            Some(false) => self.0.get_milestone(id).await?.map(|m| (m, Vec::new())),
            _ => self.0.get_milestone_details(id).await?,
        };
        let (milestone, tasks) = found.ok_or_else(not_found)?;
        Ok(MilestoneDetailsResponse {
            milestone,
            plans: by_plan(
                self.0
                    .list_plans_of_milestone(MilestoneRef::OfProject(id))
                    .await?,
                self.0.get_milestone_tasks_with_plans(id).await?,
                self.0.get_milestone_steps_batch(id).await?,
            ),
            tasks,
            progress: self.0.get_milestone_progress(id).await?.into(),
        })
    }
}

fn not_found() -> AppError {
    AppError::NotFound("Milestone not found".into())
}

impl Create for Milestones {
    type Request = CreateMilestoneRequest;
    type Answer = MilestoneNode;

    async fn create(
        &self,
        project_id: Uuid,
        req: CreateMilestoneRequest,
    ) -> Result<Written<MilestoneNode>> {
        let milestone = MilestoneNode {
            id: Uuid::new_v4(),
            title: req.title,
            description: req.description,
            status: MilestoneStatus::Open,
            target_date: req.target_date,
            closed_at: None,
            created_at: Utc::now(),
            project_id,
        };
        self.0.create_milestone(&milestone).await?;
        let payload = json!({"title": milestone.title, "description": milestone.description});
        Ok(Written {
            events: vec![event(milestone.id, CrudAction::Created)
                .with_payload(payload)
                .with_project_id(project_id.to_string())],
            answer: milestone,
        })
    }
}

impl Change for Milestones {
    type Request = UpdateMilestoneRequest;

    async fn change(&self, id: Uuid, req: UpdateMilestoneRequest) -> Result<Vec<CrudEvent>> {
        let before = self.0.get_milestone(id).await?.ok_or_else(not_found)?;
        let is_over = req.status.as_ref().unwrap_or(&before.status).is_over();
        let ended = (before.status.is_over(), before.closed_at);
        let closed_at = end_of(req.closed_at, ended, is_over);
        let told = match &req.status {
            Some(new) => event(id, CrudAction::StatusChanged).with_payload(json!({
                "old_status": before.status.to_string(), "new_status": new.to_string(),
            })),
            None => event(id, CrudAction::Updated)
                .with_payload(json!({"title": req.title, "description": req.description})),
        };
        self.0
            .update_milestone(
                id,
                req.status,
                req.target_date,
                closed_at,
                req.title,
                req.description,
            )
            .await?;
        Ok(vec![told])
    }
}

impl Delete for Milestones {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        self.0.delete_milestone(id).await?;
        Ok(event(id, CrudAction::Deleted))
    }
}

struct Progress(Arc<dyn GraphStore>);

impl Resource for Progress {
    type Parent = ();
    /// A milestone.
    type Id = Uuid;
}

impl Read for Progress {
    type Filter = NoFilter;
    type Answer = MilestoneProgress;

    async fn read(&self, milestone: Uuid, _: NoFilter) -> Result<MilestoneProgress> {
        Ok(self.0.get_milestone_progress(milestone).await?.into())
    }
}

// ============================================================================
// What is put in a milestone
// ============================================================================

struct Tasks(Arc<dyn GraphStore>);

impl Resource for Tasks {
    /// A milestone.
    type Parent = Uuid;
    /// A milestone, and a task.
    type Id = (Uuid, Uuid);
}

/// Request to add a task to a milestone
#[derive(Deserialize)]
pub struct AddTaskToMilestoneRequest {
    pub task_id: Uuid,
}

impl Add for Tasks {
    type Request = AddTaskToMilestoneRequest;

    async fn add(&self, milestone: Uuid, req: AddTaskToMilestoneRequest) -> Result<Vec<CrudEvent>> {
        let named = [(Thing::Milestone, milestone), (Thing::Task, req.task_id)];
        there(&*self.0, &named).await?;
        self.0.add_task_to_milestone(milestone, req.task_id).await?;
        Ok(vec![event(milestone, CrudAction::Linked)
            .with_related(EntityType::Task, req.task_id.to_string())])
    }
}

impl Delete for Tasks {
    async fn delete(&self, (milestone, task): (Uuid, Uuid)) -> Result<CrudEvent> {
        untie(&*self.0, HandLink::MilestoneTask { milestone, task }).await?;
        Ok(event(milestone, CrudAction::Unlinked).with_related(EntityType::Task, task.to_string()))
    }
}

struct Plans(Arc<dyn GraphStore>);

impl Resource for Plans {
    /// A milestone.
    type Parent = Uuid;
    /// A milestone, and a plan.
    type Id = (Uuid, Uuid);
}

/// Request body for linking a plan to a milestone
#[derive(Deserialize)]
pub struct LinkPlanToMilestoneRequest {
    pub plan_id: Uuid,
}

impl Add for Plans {
    type Request = LinkPlanToMilestoneRequest;

    async fn add(
        &self,
        milestone: Uuid,
        req: LinkPlanToMilestoneRequest,
    ) -> Result<Vec<CrudEvent>> {
        let named = [(Thing::Milestone, milestone), (Thing::Plan, req.plan_id)];
        there(&*self.0, &named).await?;
        self.0
            .link_plan_to_milestone(req.plan_id, milestone)
            .await?;
        Ok(vec![event(milestone, CrudAction::Linked)
            .with_related(EntityType::Plan, req.plan_id.to_string())])
    }
}

impl Delete for Plans {
    async fn delete(&self, (milestone, plan): (Uuid, Uuid)) -> Result<CrudEvent> {
        self.0.unlink_plan_from_milestone(plan, milestone).await?;
        Ok(event(milestone, CrudAction::Unlinked).with_payload(json!({ "plan_id": plan })))
    }
}
