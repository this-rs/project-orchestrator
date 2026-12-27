//! The tasks of the plans, what each waits for, and its steps.
//!
//! - `GET               /api/tasks`
//! - `POST              /api/plans/{plan_id}/tasks`
//! - `GET/PATCH/DELETE  /api/tasks/{task_id}`
//! - `GET               /api/tasks/{task_id}/plan`
//! - `POST              /api/tasks/{task_id}/dependencies`
//! - `DELETE            /api/tasks/{task_id}/dependencies/{dep_id}`
//! - `GET               /api/tasks/{task_id}/blockers`
//! - `GET               /api/tasks/{task_id}/blocking`
//! - `GET/POST          /api/tasks/{task_id}/steps`
//! - `GET               /api/tasks/{task_id}/steps/progress`
//! - `GET/PATCH/DELETE  /api/steps/{step_id}`
//!
//! The stores change nothing when what they are asked to change is not there, and do not say so (issue #1189): it is
//! looked for first.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashSet;
use std::sync::Arc;

use axum::routing::{get, post};
use axum::{Json, Router};
use po_contract::plans::PlanProject;
use po_contract::tasks::{
    AddDependenciesRequest, ProjectNamed, SetTaskExecutionProjectRequest, TaskExecutionProject,
    TaskPlace,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::{act, add, amend, change, create, delete, list, read, serve};
use super::{
    Act, Add, Amend, Caller, Change, Create, Delete, Domain, Entity, List, NoFilter, Read,
    Resource, Result, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams, PriorityFilter, StatusFilter, TagsFilter};
use crate::chat::provider::store::aliases;
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::feedback::{learn, ExplicitFeedback, FeedbackTarget};
use crate::neo4j::models::{StepNode, StepStatus, TaskNode, TaskStatus, TaskWithPlan};
use crate::neo4j::GraphStore;
use crate::plan::models::{
    AddStepRequest, CreateTaskRequest, UpdateStepRequest, UpdateTaskRequest,
};
use crate::plan::PlanManager;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "tasks",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let plans = || state.orchestrator.plan_manager().clone();
    let all = Router::new()
        .route("/api/tasks", get(list::<Tasks>))
        .with_state(serve(state, Tasks(store())));
    let of_plan = Router::new()
        .route("/api/plans/{plan_id}/tasks", post(create::<OfPlan>))
        .with_state(serve(state, OfPlan(store(), plans())));
    let one = Router::new()
        .route(
            "/api/tasks/{task_id}",
            get(read::<Task>).patch(amend::<Task>).delete(act::<Task>),
        )
        .with_state(serve(state, Task(store(), plans())));
    let plan = Router::new()
        .route("/api/tasks/{task_id}/plan", get(read::<ItsPlan>))
        .with_state(serve(state, ItsPlan(store())));
    let execution_project = Router::new()
        .route(
            "/api/tasks/{task_id}/execution-project",
            get(read::<ExecutionProject>)
                .put(add::<ExecutionProject>)
                .delete(delete::<ExecutionProject>),
        )
        .with_state(serve(state, ExecutionProject(store())));
    let dependencies = Router::new()
        .route(
            "/api/tasks/{task_id}/dependencies",
            post(add::<Dependencies>),
        )
        .route(
            "/api/tasks/{task_id}/dependencies/{dep_id}",
            axum::routing::delete(delete::<Dependencies>),
        )
        .with_state(serve(state, Dependencies(store())));
    let blockers = Router::new()
        .route("/api/tasks/{task_id}/blockers", get(list::<Blockers>))
        .with_state(serve(state, Blockers(store())));
    let blocking = Router::new()
        .route("/api/tasks/{task_id}/blocking", get(list::<Blocking>))
        .with_state(serve(state, Blocking(store())));
    let tasks = all
        .merge(of_plan)
        .merge(one)
        .merge(plan)
        .merge(execution_project)
        .merge(dependencies)
        .merge(blockers)
        .merge(blocking);

    let steps = Router::new()
        .route(
            "/api/tasks/{task_id}/steps",
            get(list::<Steps>).post(create::<Steps>),
        )
        .route(
            "/api/steps/{step_id}",
            get(read::<Steps>)
                .patch(change::<Steps>)
                .delete(delete::<Steps>),
        )
        .with_state(serve(state, Steps(store(), plans())));
    let progress = Router::new()
        .route("/api/tasks/{task_id}/steps/progress", get(read::<Progress>))
        .with_state(serve(state, Progress(store())));
    vec![
        Entity::new("task", "tasks", tasks),
        Entity::new("step", "steps", steps.merge(progress)),
    ]
}

fn event(task: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Task, action, task.to_string())
}

/// A task that a request names.
async fn named(store: &dyn GraphStore, id: Uuid) -> Result<TaskNode> {
    let found = store.get_task(id).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Task {id} not found")))
}

// ============================================================================
// All of them
// ============================================================================

struct Tasks(Arc<dyn GraphStore>);

impl Resource for Tasks {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing the tasks
#[derive(Deserialize)]
struct Wanted {
    #[serde(flatten)]
    page: PaginationParams,
    #[serde(flatten)]
    status: StatusFilter,
    #[serde(flatten)]
    priority: PriorityFilter,
    #[serde(flatten)]
    tags: TagsFilter,
    /// Those of one plan: it wins over the project, which wins over the workspace.
    plan_id: Option<Uuid>,
    project_id: Option<Uuid>,
    workspace_slug: Option<String>,
    assigned_to: Option<String>,
}

impl List for Tasks {
    type Filter = Wanted;
    type Answer = PaginatedResponse<TaskWithPlan>;

    async fn list(&self, _: (), wanted: Wanted) -> Result<PaginatedResponse<TaskWithPlan>> {
        let page = &wanted.page;
        page.validate().map_err(AppError::BadRequest)?;
        let (limit, offset) = (page.validated_limit(), page.offset);
        let listed = self.0.list_all_tasks_filtered(
            wanted.plan_id,
            wanted.project_id,
            wanted.workspace_slug.as_deref(),
            wanted.status.to_vec(),
            wanted.priority.priority_min,
            wanted.priority.priority_max,
            wanted.tags.to_vec(),
            wanted.assigned_to.as_deref(),
            limit,
            offset,
            page.sort_by.as_deref(),
            &page.sort_order,
        );
        let (tasks, total) = listed.await?;
        Ok(PaginatedResponse::new(tasks, total, limit, offset))
    }
}

// ============================================================================
// Those of a plan
// ============================================================================

struct OfPlan(Arc<dyn GraphStore>, Arc<PlanManager>);

impl Resource for OfPlan {
    type Parent = Uuid;
    type Id = Uuid;
}

impl Create for OfPlan {
    type Request = CreateTaskRequest;
    type Answer = TaskNode;

    async fn create(&self, plan: Uuid, req: CreateTaskRequest) -> Result<Written<TaskNode>> {
        if self.0.get_plan(plan).await?.is_none() {
            return Err(AppError::NotFound(format!("Plan {plan} not found")));
        }
        for waited in req.depends_on.iter().flatten() {
            named(&*self.0, *waited).await?;
        }
        let (answer, events) = self.1.add_task(plan, req).await?;
        Ok(Written { answer, events })
    }
}

// ============================================================================
// One
// ============================================================================

struct Task(Arc<dyn GraphStore>, Arc<PlanManager>);

impl Resource for Task {
    type Parent = ();
    type Id = Uuid;
}

/// Where the settings of the providers keep the model of a task.
fn model_of(task: Uuid) -> (String, &'static str) {
    (format!("task:{task}"), "model_alias")
}

impl Read for Task {
    type Filter = NoFilter;
    type Answer = Value;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Value> {
        let found = self.0.get_task_with_full_details(id).await?;
        let found = found.ok_or_else(|| AppError::NotFound("Task not found".into()))?;
        let mut whole = serde_json::to_value(found).map_err(|e| AppError::Internal(e.into()))?;
        // Not there when the task takes the model of its plan.
        let (of, key) = model_of(id);
        if let Some(alias) = self.0.get_llm_setting(&of, key).await? {
            whole["task"][key] = alias.into();
        }
        Ok(whole)
    }
}

impl Amend for Task {
    type Request = UpdateTaskRequest;

    async fn amend(&self, id: Uuid, req: UpdateTaskRequest, by: Caller) -> Result<Vec<CrudEvent>> {
        let before = self.0.get_task(id).await?;
        let before = before.ok_or_else(|| AppError::NotFound(format!("Task not found: {id}")))?;
        // The automatic human verdict must have the same scope as an explicit
        // vote. Resolve it before mutating anything, including the model alias.
        let opinion = match req.status.as_ref().and_then(|status| verdict(status, &by)) {
            Some(score) => {
                let project = self.0.get_project_for_task(id).await?.map(|p| p.id);
                Some((score, project))
            }
            None => None,
        };
        if let Some(alias) = &req.model_alias {
            self.run_on(id, alias).await?;
        }
        let status = req.status.clone();
        let conversation = req.session_id.as_deref().or(by.conversation());
        let conversation = conversation.and_then(|id| id.parse().ok());

        let mut events = vec![self.1.update_task(id, req).await?];
        if let Some(status) = status {
            if let Some((score, project)) = opinion {
                judged(self.0.clone(), id, score, project).await;
            }
            if let (TaskStatus::InProgress, Some(conversation)) = (&status, conversation) {
                tokio::spawn(works_on(self.0.clone(), conversation, id));
            }
            let from_to = json!({
                "old_status": before.status.to_string(), "new_status": status.to_string(),
            });
            events.push(event(id, CrudAction::StatusChanged).with_payload(from_to));
        }
        Ok(events)
    }
}

impl Task {
    /// The model that works on the task, by the name of an alias; an empty one gives the choice back to the plan.
    async fn run_on(&self, id: Uuid, alias: &str) -> Result<()> {
        let (of, key) = model_of(id);
        if alias.is_empty() {
            self.0.delete_llm_setting(&of, key).await?;
            return Ok(());
        }
        let known = aliases(&*self.0).await?;
        if !known.iter().any(|a| a.alias == alias) {
            return Err(AppError::BadRequest(format!(
                "model_alias '{alias}' is not defined (see /api/chat/model-aliases)"
            )));
        }
        Ok(self.0.put_llm_setting(&of, key, alias).await?)
    }
}

/// Someone who ends a task says what the delivery is worth. An agent that says so of its own work proves nothing
/// (RM-2, RM-7, decision `3067a49f`).
fn verdict(status: &TaskStatus, by: &Caller) -> Option<f64> {
    match status {
        _ if by.is_an_agent() => None,
        TaskStatus::Completed => Some(1.0),
        TaskStatus::Failed => Some(-1.0),
        _ => None,
    }
}

/// The agents learn from it.
async fn judged(store: Arc<dyn GraphStore>, task: Uuid, score: f64, project: Option<Uuid>) {
    let verdict = ExplicitFeedback::new(FeedbackTarget::Task, task, score, "human".into());
    if let Some(mut verdict) = verdict {
        verdict.project_id = project;
        learn(store, verdict).await;
    }
}

/// A conversation that starts a task is linked to it, and to its plan. The task is started all the same without.
async fn works_on(store: Arc<dyn GraphStore>, conversation: Uuid, task: Uuid) {
    let plan = store
        .get_plan_id_for_task(task)
        .await
        .unwrap_or_else(|error| {
            tracing::warn!(%task, %error, "Auto-link: the plan of a task could not be read");
            None
        });
    for (kind, id) in [("Task", Some(task)), ("Plan", plan)] {
        let Some(id) = id else { continue };
        let linked = store.create_associated_with(conversation, kind, id, "auto");
        if let Err(error) = linked.await {
            tracing::warn!(%conversation, kind, %id, %error, "Auto-link failed");
        }
    }
}

/// What `DELETE` of a task took with it, and what it let go.
#[derive(Serialize)]
struct Deleted {
    deleted: bool,
    steps_deleted: usize,
    /// None since the decisions outlive their task: kept for those who read it.
    decisions_deleted: usize,
    deleted_decision_ids: Vec<Uuid>,
    /// They are still there, with what they change, and are of no task any more.
    detached_decision_ids: Vec<Uuid>,
}

impl Act for Task {
    type Answer = Json<Deleted>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<Deleted>>> {
        let report = self.0.delete_task(id).await?;
        tracing::info!(
            task_id = %id,
            steps_deleted = report.steps_deleted,
            decisions_deleted = report.deleted_decision_ids.len(),
            decisions_detached = report.detached_decision_ids.len(),
            "task deleted with its steps, its decisions detached"
        );
        let answer = Json(Deleted {
            deleted: true,
            steps_deleted: report.steps_deleted,
            decisions_deleted: report.deleted_decision_ids.len(),
            deleted_decision_ids: report.deleted_decision_ids,
            detached_decision_ids: report.detached_decision_ids,
        });
        let events = vec![event(id, CrudAction::Deleted)];
        Ok(Written { answer, events })
    }
}

/// That a plan has the task that a request names in it.
pub(super) async fn in_its_plan(store: &dyn GraphStore, plan: Uuid, task: Uuid) -> Result<()> {
    match store.get_plan_id_for_task(task).await? {
        Some(its) if its == plan => Ok(()),
        _ => Err(AppError::NotFound(format!(
            "Task {task} not found in plan {plan}"
        ))),
    }
}

struct ItsPlan(Arc<dyn GraphStore>);

impl Resource for ItsPlan {
    type Parent = ();
    /// A task.
    type Id = Uuid;
}

impl Read for ItsPlan {
    type Filter = NoFilter;
    type Answer = TaskPlace;

    async fn read(&self, task: Uuid, _: NoFilter) -> Result<TaskPlace> {
        let none = || AppError::NotFound(format!("Task {task} belongs to no plan"));
        let plan = self.0.get_plan_id_for_task(task).await?.ok_or_else(none)?;
        let plan = self.0.get_plan(plan).await?.ok_or_else(none)?;
        let project = self.0.get_project_for_task(task).await?;
        Ok(TaskPlace {
            task_id: task,
            plan_id: plan.id,
            plan_title: plan.title,
            project: project.map(|it| ProjectNamed {
                id: it.id,
                name: it.name,
                slug: it.slug,
            }),
        })
    }
}

// ============================================================================
// What they wait for
// ============================================================================

struct ExecutionProject(Arc<dyn GraphStore>);

impl Resource for ExecutionProject {
    type Parent = Uuid;
    type Id = Uuid;
}

async fn execution_project_options(
    store: &dyn GraphStore,
    task: Uuid,
) -> Result<TaskExecutionProject> {
    named(store, task).await?;
    let plan_id = store
        .get_plan_id_for_task(task)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Task {task} belongs to no plan")))?;
    let plan = store
        .get_plan(plan_id)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Plan {plan_id} not found")))?;
    let project_id = store.get_task_execution_project(task).await?;
    let mut projects = Vec::new();
    for slug in store.list_plan_project_slugs(plan_id).await? {
        if let Some(it) = store.get_project_by_slug(&slug).await? {
            projects.push(PlanProject {
                id: it.id,
                name: it.name,
                slug: it.slug,
            });
        }
    }
    projects.sort_by(|a, b| a.slug.cmp(&b.slug).then(a.id.cmp(&b.id)));
    projects.dedup_by_key(|p| p.id);
    // Keep an invalid explicit target visible for repair, never silently inherit.
    let target = project_id
        .or(plan.project_id)
        .or_else(|| (projects.len() == 1).then(|| projects[0].id));
    let effective_project_id = target.filter(|id| projects.iter().any(|p| p.id == *id));
    Ok(TaskExecutionProject {
        project_id,
        effective_project_id,
        projects,
    })
}

impl Read for ExecutionProject {
    type Filter = NoFilter;
    type Answer = TaskExecutionProject;

    async fn read(&self, task: Uuid, _: NoFilter) -> Result<TaskExecutionProject> {
        execution_project_options(&*self.0, task).await
    }
}

impl Add for ExecutionProject {
    type Request = SetTaskExecutionProjectRequest;

    async fn add(&self, task: Uuid, req: Self::Request) -> Result<Vec<CrudEvent>> {
        let state = execution_project_options(&*self.0, task).await?;
        if !state.projects.iter().any(|p| p.id == req.project_id) {
            return Err(AppError::BadRequest(
                "Execution project must belong to task plan".into(),
            ));
        }
        if named(&*self.0, task).await?.status == TaskStatus::InProgress {
            return Err(AppError::BadRequest("Cannot move a running task".into()));
        }
        self.0
            .set_task_execution_project(task, Some(req.project_id))
            .await?;
        Ok(vec![event(task, CrudAction::Updated).with_payload(
            json!({"execution_project_id": req.project_id}),
        )])
    }
}

impl Delete for ExecutionProject {
    async fn delete(&self, task: Uuid) -> Result<CrudEvent> {
        if named(&*self.0, task).await?.status == TaskStatus::InProgress {
            return Err(AppError::BadRequest("Cannot move a running task".into()));
        }
        self.0.set_task_execution_project(task, None).await?;
        Ok(event(task, CrudAction::Updated).with_payload(json!({"execution_project_id": null})))
    }
}

struct Dependencies(Arc<dyn GraphStore>);

impl Resource for Dependencies {
    /// The task that waits.
    type Parent = Uuid;
    /// The same, and the one that it waits for.
    type Id = (Uuid, Uuid);
}

impl Add for Dependencies {
    type Request = AddDependenciesRequest;

    async fn add(&self, task: Uuid, req: AddDependenciesRequest) -> Result<Vec<CrudEvent>> {
        for id in std::iter::once(&task).chain(&req.depends_on) {
            named(&*self.0, *id).await?;
        }
        if req.depends_on.contains(&task) {
            let never = format!("Task {task} would wait for itself");
            return Err(AppError::BadRequest(never));
        }
        if let Some(waited) = waits_already(&*self.0, &req.depends_on, task).await? {
            return Err(AppError::BadRequest(format!(
                "Task {waited} already waits for task {task}: neither could ever begin"
            )));
        }
        let mut events = Vec::with_capacity(req.depends_on.len());
        for waited in req.depends_on {
            self.0.add_task_dependency(task, waited).await?;
            events.push(told(CrudAction::Linked, task, waited));
        }
        Ok(events)
    }
}

impl Delete for Dependencies {
    async fn delete(&self, (task, waited): (Uuid, Uuid)) -> Result<CrudEvent> {
        self.0.remove_task_dependency(task, waited).await?;
        Ok(told(CrudAction::Unlinked, task, waited))
    }
}

/// The one of these that waits for `task` already, by itself or through others.
async fn waits_already(store: &dyn GraphStore, these: &[Uuid], task: Uuid) -> Result<Option<Uuid>> {
    let mut seen = HashSet::new();
    for &one in these {
        let mut next = vec![one];
        while let Some(id) = next.pop() {
            if id == task {
                return Ok(Some(one));
            }
            if seen.insert(id) {
                let waited = store.get_task_dependencies(id).await?;
                next.extend(waited.iter().map(|it| it.id));
            }
        }
    }
    Ok(None)
}

fn told(what: CrudAction, task: Uuid, waited: Uuid) -> CrudEvent {
    event(task, what).with_payload(json!({ "depends_on": waited }))
}

/// The tasks that one waits for, and that are not done.
struct Blockers(Arc<dyn GraphStore>);

impl Resource for Blockers {
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for Blockers {
    type Filter = NoFilter;
    type Answer = Vec<TaskNode>;

    async fn list(&self, task: Uuid, _: NoFilter) -> Result<Vec<TaskNode>> {
        Ok(self.0.get_task_blockers(task).await?)
    }
}

/// The tasks that wait for one.
struct Blocking(Arc<dyn GraphStore>);

impl Resource for Blocking {
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for Blocking {
    type Filter = NoFilter;
    type Answer = Vec<TaskNode>;

    async fn list(&self, task: Uuid, _: NoFilter) -> Result<Vec<TaskNode>> {
        Ok(self.0.get_tasks_blocked_by(task).await?)
    }
}

// ============================================================================
// Their steps
// ============================================================================

struct Steps(Arc<dyn GraphStore>, Arc<PlanManager>);

impl Resource for Steps {
    /// A task.
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for Steps {
    type Filter = NoFilter;
    type Answer = Vec<StepNode>;

    async fn list(&self, task: Uuid, _: NoFilter) -> Result<Vec<StepNode>> {
        Ok(self.0.get_task_steps(task).await?)
    }
}

impl Create for Steps {
    type Request = AddStepRequest;
    type Answer = StepNode;

    async fn create(&self, task: Uuid, req: AddStepRequest) -> Result<Written<StepNode>> {
        named(&*self.0, task).await?;
        // After the last one: once a step is deleted, their number is the order of another.
        let steps = self.0.get_task_steps(task).await?;
        let order = steps.iter().map(|step| step.order + 1).max().unwrap_or(0);
        let step = StepNode::new(order, req.description, req.verification);
        let events = vec![self.1.add_step(task, &step).await?];
        Ok(Written {
            answer: step,
            events,
        })
    }
}

impl Read for Steps {
    type Filter = NoFilter;
    type Answer = StepNode;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<StepNode> {
        let found = self.0.get_step(id).await?;
        found.ok_or_else(|| AppError::NotFound("Step not found".into()))
    }
}

impl Change for Steps {
    type Request = UpdateStepRequest;

    async fn change(&self, id: Uuid, req: UpdateStepRequest) -> Result<Vec<CrudEvent>> {
        if self.0.get_step(id).await?.is_none() {
            return Err(AppError::NotFound(format!("Step not found: {id}")));
        }
        let mut events = Vec::new();
        if let Some(status) = req.status.clone() {
            let done = status == StepStatus::Completed;
            events.push(self.1.update_step_status(id, status).await?);
            // A step that is done eases the task: it is stuck a little less.
            if let (true, Ok(Some(task))) = (done, self.0.get_step_parent_task_id(id).await) {
                let _ = self.0.decrement_frustration(task, 0.1).await;
            }
        }
        if req.description.is_some() || req.verification.is_some() {
            events.push(self.1.update_step(id, &req).await?);
        }
        Ok(events)
    }
}

impl Delete for Steps {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        Ok(self.1.delete_step(id).await?)
    }
}

struct Progress(Arc<dyn GraphStore>);

impl Resource for Progress {
    type Parent = ();
    /// A task.
    type Id = Uuid;
}

/// How far a task is
#[derive(Serialize)]
struct StepProgress {
    completed: u32,
    total: u32,
    percentage: f32,
}

impl Read for Progress {
    type Filter = NoFilter;
    type Answer = StepProgress;

    async fn read(&self, task: Uuid, _: NoFilter) -> Result<StepProgress> {
        let (completed, total) = self.0.get_task_step_progress(task).await?;
        let percentage = match total {
            0 => 0.0,
            _ => (completed as f32 / total as f32) * 100.0,
        };
        Ok(StepProgress {
            completed,
            total,
            percentage,
        })
    }
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderMap;

    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::test_helpers::{
        mock_app_state_with_graph, server_state_from, test_decision, test_step, test_task,
    };

    #[test]
    fn only_someone_who_ends_a_task_judges_it() {
        let asked = |by: Option<&str>| {
            let mut headers = HeaderMap::new();
            if let Some(conversation) = by {
                headers.insert("x-session-id", conversation.parse().unwrap());
            }
            Caller {
                claims: None,
                headers,
            }
        };
        let (someone, agent) = (asked(None), asked(Some("a conversation")));
        assert_eq!(verdict(&TaskStatus::Completed, &someone), Some(1.0));
        assert_eq!(verdict(&TaskStatus::Failed, &someone), Some(-1.0));
        for going_on in [
            TaskStatus::Pending,
            TaskStatus::InProgress,
            TaskStatus::Blocked,
            TaskStatus::Interrupted,
        ] {
            assert_eq!(verdict(&going_on, &someone), None, "{going_on}");
        }
        assert_eq!(verdict(&TaskStatus::Completed, &agent), None);
        assert_eq!(verdict(&TaskStatus::Failed, &agent), None);
    }

    /// What the agents learnt is of the whole process: the test looks at what it adds.
    #[tokio::test]
    async fn a_verdict_is_learnt() {
        let learnt = || async {
            let learnt = crate::feedback::OutcomeTracker::global();
            let learnt = learnt.get_learning_stats().await;
            learnt.total_explicit_feedback
        };
        let before = learnt().await;
        judged(Arc::new(MockGraphStore::new()), Uuid::new_v4(), 1.0, None).await;
        assert!(learnt().await > before);
    }

    /// The log keeps what the cascade removed: the line an operator greps for
    /// after a task disappeared, with the counts (issue #1189, review U5).
    #[derive(Clone, Default)]
    struct EventText(Arc<std::sync::Mutex<Vec<String>>>);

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
        let graph = Arc::new(MockGraphStore::new());
        let task = test_task();
        graph.create_task(Uuid::new_v4(), &task).await.unwrap();
        for why in ["one", "two"] {
            let decision = test_decision("d", why);
            graph.create_decision(task.id, &decision).await.unwrap();
        }
        let step = test_step(0, "a step");
        graph.create_step(task.id, &step).await.unwrap();
        let state = server_state_from(mock_app_state_with_graph(graph.clone())).await;
        let plans = state.orchestrator.plan_manager().clone();
        Task(graph, plans).act(task.id).await.unwrap();

        // The line of THIS task: other tests delete tasks in parallel.
        let events = capture.0.lock().unwrap().clone();
        let deletion = "task deleted with its steps, its decisions detached";
        let its = |line: &&String| line.contains(deletion) && line.contains(&task.id.to_string());
        let line = events.iter().find(its).expect("a line for this task");
        for says in [
            "decisions_detached=2",
            "decisions_deleted=0",
            "steps_deleted=1",
        ] {
            assert!(line.contains(says), "{line}");
        }
    }
}
