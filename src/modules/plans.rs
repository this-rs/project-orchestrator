//! The plans: what each is held to, the project that it is for, and the order of its tasks.
//!
//! - `GET/POST          /api/plans`
//! - `GET/PATCH/DELETE  /api/plans/{plan_id}`
//! - `GET/PUT/DELETE    /api/plans/{plan_id}/project`
//! - `GET               /api/plans/{plan_id}/next-task`
//! - `GET               /api/plans/{plan_id}/critical-path`
//! - `GET               /api/plans/{plan_id}/waves`
//! - `GET               /api/plans/{plan_id}/dependency-graph`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashSet;
use std::sync::Arc;

use axum::routing::get;
use axum::Router;
use po_contract::plans::{LinkPlanToProjectRequest, PlanProject, UpdatePlanFullRequest};
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{add, change, create, delete, list, read, serve};
use super::{
    Add, Change, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams, PriorityFilter, SearchFilter, StatusFilter};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::{PlanNode, TaskNode, TaskStatus};
use crate::neo4j::plan::{
    compute_file_conflicts, FileConflict, StepSummary, TaskDiscussedFile, TaskEnrichmentData,
    WaveComputationResult,
};
use crate::neo4j::GraphStore;
use crate::plan::models::{CreatePlanRequest, PlanDetails};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "plans",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let plans = Router::new()
        .route("/api/plans", get(list::<Plans>).post(create::<Plans>))
        .route(
            "/api/plans/{plan_id}",
            get(read::<Plans>)
                .patch(change::<Plans>)
                .delete(delete::<Plans>),
        )
        .with_state(serve(state, Plans(state.clone())));
    let project = Router::new()
        .route(
            "/api/plans/{plan_id}/project",
            get(read::<ItsProject>)
                .put(add::<ItsProject>)
                .delete(delete::<ItsProject>),
        )
        .with_state(serve(state, ItsProject(store())));
    let next = Router::new()
        .route("/api/plans/{plan_id}/next-task", get(read::<NextTask>))
        .with_state(serve(state, NextTask(store())));
    let longest = Router::new()
        .route(
            "/api/plans/{plan_id}/critical-path",
            get(read::<CriticalPath>),
        )
        .with_state(serve(state, CriticalPath(store())));
    let waves = Router::new()
        .route("/api/plans/{plan_id}/waves", get(read::<Waves>))
        .with_state(serve(state, Waves(store())));
    let graph = Router::new()
        .route(
            "/api/plans/{plan_id}/dependency-graph",
            get(read::<Dependencies>),
        )
        .with_state(serve(state, Dependencies(state.clone())));
    let routes = plans
        .merge(project)
        .merge(next)
        .merge(longest)
        .merge(waves)
        .merge(graph);
    vec![Entity::new("plan", "plans", routes)]
}

fn event(plan: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Plan, action, plan.to_string())
}

struct Plans(OrchestratorState);

impl Resource for Plans {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing the plans
#[derive(Deserialize)]
struct Wanted {
    #[serde(flatten)]
    page: PaginationParams,
    #[serde(flatten)]
    status: StatusFilter,
    #[serde(flatten)]
    priority: PriorityFilter,
    #[serde(flatten)]
    words: SearchFilter,
    /// Those of one project: it wins over the workspace.
    project_id: Option<String>,
    /// Those of the projects of one workspace.
    workspace_slug: Option<String>,
}

impl List for Plans {
    type Filter = Wanted;
    type Answer = PaginatedResponse<PlanNode>;

    async fn list(&self, _: (), wanted: Wanted) -> Result<PaginatedResponse<PlanNode>> {
        let page = &wanted.page;
        page.validate().map_err(AppError::BadRequest)?;
        let unread = |_| AppError::BadRequest("Invalid project_id UUID".into());
        let project = wanted.project_id.as_deref().filter(|id| !id.is_empty());
        let project: Option<Uuid> = project.map(str::parse).transpose().map_err(unread)?;
        let (limit, offset) = (page.validated_limit(), page.offset);
        let store = self.0.orchestrator.neo4j();
        let listed = store.list_plans_filtered(
            project,
            wanted.workspace_slug.as_deref(),
            wanted.status.to_vec(),
            wanted.priority.priority_min,
            wanted.priority.priority_max,
            wanted.words.search.as_deref(),
            limit,
            offset,
            page.sort_by.as_deref(),
            &page.sort_order,
        );
        let (plans, total) = listed.await?;
        Ok(PaginatedResponse::new(plans, total, limit, offset))
    }
}

impl Create for Plans {
    type Request = CreatePlanRequest;
    type Answer = PlanNode;

    async fn create(&self, _: (), req: CreatePlanRequest) -> Result<Written<PlanNode>> {
        let plans = self.0.orchestrator.plan_manager();
        let (answer, events) = plans.create_plan(req, "orchestrator").await?;
        Ok(Written { answer, events })
    }
}

impl Read for Plans {
    type Filter = NoFilter;
    type Answer = PlanDetails;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<PlanDetails> {
        let plans = self.0.orchestrator.plan_manager();
        let found = plans.get_plan_details(id).await?;
        found.ok_or_else(|| AppError::NotFound("Plan not found".into()))
    }
}

impl Change for Plans {
    type Request = UpdatePlanFullRequest;

    async fn change(&self, id: Uuid, req: UpdatePlanFullRequest) -> Result<Vec<CrudEvent>> {
        let store = self.0.orchestrator.neo4j();
        // The stores change nothing when there is no such plan, and do not say so (issue #1189).
        let before = store.get_plan(id).await?;
        let before = before.ok_or_else(|| AppError::NotFound(format!("Plan not found: {id}")))?;

        let UpdatePlanFullRequest { fields, status } = req;
        let mut events = Vec::new();
        if let Some(status) = status {
            store.update_plan_status(id, status.clone()).await?;
            let from_to = json!({
                "old_status": before.status.to_string(), "new_status": status.to_string(),
            });
            events.push(event(id, CrudAction::Updated).with_payload(json!({ "status": status })));
            events.push(event(id, CrudAction::StatusChanged).with_payload(from_to));
        }
        if fields.title.is_some() || fields.description.is_some() || fields.priority.is_some() {
            store.update_plan(id, &fields).await?;
            events.push(event(id, CrudAction::Updated).with_payload(json!(fields)));
        }
        Ok(events)
    }
}

/// Its tasks go with it, their steps, and what it was held to. The decisions outlive their tasks.
impl Delete for Plans {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        self.0.orchestrator.neo4j().delete_plan(id).await?;
        Ok(event(id, CrudAction::Deleted))
    }
}

// ============================================================================
// The project that it is for
// ============================================================================

struct ItsProject(Arc<dyn GraphStore>);

impl Resource for ItsProject {
    /// A plan.
    type Parent = Uuid;
    type Id = Uuid;
}

impl Read for ItsProject {
    type Filter = NoFilter;
    type Answer = Vec<PlanProject>;

    async fn read(&self, plan: Uuid, _: NoFilter) -> Result<Self::Answer> {
        if self.0.get_plan(plan).await?.is_none() {
            return Err(AppError::NotFound(format!("Plan {plan} not found")));
        }
        let mut projects = Vec::new();
        for slug in self.0.list_plan_project_slugs(plan).await? {
            if let Some(project) = self.0.get_project_by_slug(&slug).await? {
                projects.push(PlanProject {
                    id: project.id,
                    slug: project.slug,
                    name: project.name,
                });
            }
        }
        projects.sort_by(|a, b| a.slug.cmp(&b.slug).then(a.id.cmp(&b.id)));
        projects.dedup_by_key(|p| p.id);
        Ok(projects)
    }
}

impl Add for ItsProject {
    type Request = LinkPlanToProjectRequest;

    async fn add(&self, plan: Uuid, req: LinkPlanToProjectRequest) -> Result<Vec<CrudEvent>> {
        let project = req.project_id;
        // Nothing is linked when one of them is not there, and the stores do not say so (issue #1189).
        if self.0.get_plan(plan).await?.is_none() {
            return Err(AppError::NotFound(format!("Plan {plan} not found")));
        }
        if self.0.get_project(project).await?.is_none() {
            return Err(AppError::NotFound(format!("Project {project} not found")));
        }
        self.0.link_plan_to_project(plan, project).await?;
        let to = json!({ "project_id": project });
        Ok(vec![event(plan, CrudAction::Linked).with_payload(to)])
    }
}

impl Delete for ItsProject {
    async fn delete(&self, plan: Uuid) -> Result<CrudEvent> {
        self.0.unlink_plan_from_project(plan).await?;
        Ok(event(plan, CrudAction::Unlinked))
    }
}

// ============================================================================
// The order of its tasks
// ============================================================================

/// The one to do now: nothing that it waits for is left.
struct NextTask(Arc<dyn GraphStore>);

impl Resource for NextTask {
    type Parent = ();
    /// A plan.
    type Id = Uuid;
}

impl Read for NextTask {
    type Filter = NoFilter;
    type Answer = Option<TaskNode>;

    async fn read(&self, plan: Uuid, _: NoFilter) -> Result<Option<TaskNode>> {
        Ok(self.0.get_next_available_task(plan).await?)
    }
}

/// The longest chain of tasks that wait for one another.
struct CriticalPath(Arc<dyn GraphStore>);

impl Resource for CriticalPath {
    type Parent = ();
    /// A plan.
    type Id = Uuid;
}

#[derive(Serialize)]
struct Chain {
    tasks: Vec<TaskNode>,
    length: usize,
}

impl Read for CriticalPath {
    type Filter = NoFilter;
    type Answer = Chain;

    async fn read(&self, plan: Uuid, _: NoFilter) -> Result<Chain> {
        let tasks = self.0.get_plan_critical_path(plan).await?;
        let length = tasks.len();
        Ok(Chain { tasks, length })
    }
}

/// What can be done at the same time, one group after the other.
struct Waves(Arc<dyn GraphStore>);

impl Resource for Waves {
    type Parent = ();
    /// A plan.
    type Id = Uuid;
}

impl Read for Waves {
    type Filter = NoFilter;
    type Answer = WaveComputationResult;

    async fn read(&self, plan: Uuid, _: NoFilter) -> Result<WaveComputationResult> {
        Ok(self.0.compute_waves(plan).await?)
    }
}

/// All of it, to be drawn.
struct Dependencies(OrchestratorState);

impl Resource for Dependencies {
    type Parent = ();
    /// A plan.
    type Id = Uuid;
}

#[derive(Serialize)]
pub struct DependencyGraph {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    /// The tasks that would change the same files.
    conflicts: Vec<FileConflict>,
    /// Those of the project that the plan is for.
    feature_graphs: Vec<FeatureGraph>,
}

#[derive(Serialize)]
struct Node {
    id: Uuid,
    title: Option<String>,
    description: String,
    status: TaskStatus,
    priority: Option<i32>,
    tags: Vec<String>,
    affected_files: Vec<String>,
    assigned_to: Option<String>,
    acceptance_criteria: Vec<String>,
    step_count: usize,
    completed_step_count: usize,
    note_count: usize,
    decision_count: usize,
    steps: Vec<Step>,
    /// The conversations about it, those that go on, and those that they started.
    session_count: usize,
    active_session_count: usize,
    child_session_count: usize,
    /// The files that they speak of.
    discussed_files: Vec<TaskDiscussedFile>,
}

#[derive(Serialize)]
struct Step {
    id: String,
    order: u32,
    description: String,
    status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    verification: Option<String>,
}

#[derive(Serialize)]
struct Edge {
    from: Uuid,
    to: Uuid,
}

#[derive(Serialize)]
struct FeatureGraph {
    id: String,
    name: String,
    /// Not counted here.
    entity_count: usize,
}

impl DependencyGraph {
    /// The tasks and what they wait for, with nothing more said of them.
    pub(crate) fn plain(tasks: Vec<TaskNode>, edges: Vec<(Uuid, Uuid)>) -> Self {
        let nobody = HashSet::new();
        let nodes = tasks.into_iter();
        let nodes = nodes.map(|task| Node::of(task, TaskEnrichmentData::default(), &nobody));
        Self {
            nodes: nodes.collect(),
            edges: edges.into_iter().map(Edge::from).collect(),
            conflicts: Vec::new(),
            feature_graphs: Vec::new(),
        }
    }
}

impl From<(Uuid, Uuid)> for Edge {
    fn from((from, to): (Uuid, Uuid)) -> Self {
        Self { from, to }
    }
}

impl Node {
    /// `live` holds the conversations that go on: what is stored of one does not say it.
    fn of(task: TaskNode, more: TaskEnrichmentData, live: &HashSet<Uuid>) -> Self {
        let goes_on = |id: &str| id.parse().is_ok_and(|id: Uuid| live.contains(&id));
        let sessions = &more.sessions;
        Self {
            id: task.id,
            title: task.title,
            description: task.description,
            status: task.status,
            priority: task.priority,
            tags: task.tags,
            affected_files: task.affected_files,
            assigned_to: task.assigned_to,
            acceptance_criteria: task.acceptance_criteria,
            step_count: more.counts.step_count,
            completed_step_count: more.counts.completed_step_count,
            note_count: more.counts.note_count,
            decision_count: more.counts.decision_count,
            session_count: sessions.len(),
            active_session_count: sessions.iter().filter(|s| goes_on(&s.session_id)).count(),
            child_session_count: sessions.iter().map(|s| s.child_count).sum(),
            steps: more.steps.into_iter().map(Step::from).collect(),
            discussed_files: more.discussed_files,
        }
    }
}

impl From<StepSummary> for Step {
    fn from(step: StepSummary) -> Self {
        Self {
            id: step.id,
            order: step.order,
            description: step.description,
            status: step.status,
            verification: step.verification,
        }
    }
}

impl Read for Dependencies {
    type Filter = NoFilter;
    type Answer = DependencyGraph;

    async fn read(&self, plan: Uuid, _: NoFilter) -> Result<DependencyGraph> {
        let store = self.0.orchestrator.neo4j();
        let (tasks, edges) = store.get_plan_dependency_graph(plan).await?;
        let ids: Vec<String> = tasks.iter().map(|task| task.id.to_string()).collect();
        // Left out when it cannot be read, it would say that there is nothing to do.
        let mut more = store.get_task_enrichment_data(&ids).await?;
        let live = match &self.0.chat_manager {
            Some(chat) => chat.live_session_snapshot().await.live,
            None => HashSet::new(),
        };
        let nodes = tasks.into_iter().map(|task| {
            let more = more.remove(&task.id.to_string()).unwrap_or_default();
            Node::of(task, more, &live)
        });
        let nodes: Vec<Node> = nodes.collect();
        let files = nodes.iter().map(|n| (n.id, n.affected_files.as_slice()));
        let conflicts = compute_file_conflicts(&files.collect::<Vec<_>>());

        let of = store.get_plan(plan).await.ok().flatten();
        let features = match of.and_then(|plan| plan.project_id) {
            Some(project) => store.list_feature_graphs(Some(project)).await,
            None => Ok(Vec::new()),
        };
        let features = features.unwrap_or_default().into_iter();
        Ok(DependencyGraph {
            nodes,
            edges: edges.into_iter().map(Edge::from).collect(),
            conflicts,
            feature_graphs: features
                .map(|graph| FeatureGraph {
                    id: graph.id.to_string(),
                    name: graph.name,
                    entity_count: 0,
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::manager::test_support::{chat_config, insert_live_session_without_cli};
    use crate::chat::ChatManager;
    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::plan::TaskSessionSummary;
    use crate::test_helpers::{
        mock_app_state_with_graph, server_state_from, server_state_with_chat, test_task,
    };

    /// Which conversations go on is for the server to say, whatever its base remembers of them.
    #[tokio::test]
    async fn the_sessions_of_a_task_that_go_on_are_those_of_the_server_that_runs() {
        let [goes_on, over] = [(); 2].map(|()| Uuid::new_v4());
        let counted = async |linked: &str, with_conversations: bool| {
            let graph = Arc::new(MockGraphStore::new());
            let (plan, task) = (Uuid::new_v4(), test_task());
            graph.create_task(plan, &task).await.unwrap();
            let linked = TaskSessionSummary {
                session_id: linked.to_string(),
                title: None,
                child_count: 0,
            };
            graph
                .task_sessions
                .write()
                .await
                .insert(task.id, vec![linked]);
            let app = mock_app_state_with_graph(graph.clone());
            let state = match with_conversations {
                true => {
                    let chat = ChatManager::new_without_memory(app.neo4j, app.meili, chat_config());
                    insert_live_session_without_cli(&chat, &goes_on.to_string()).await;
                    server_state_with_chat(Arc::new(chat), graph).await
                }
                false => server_state_from(app).await,
            };
            let drawn = Dependencies(state).read(plan, NoFilter {}).await.unwrap();
            let task = &drawn.nodes[0];
            (task.session_count, task.active_session_count)
        };
        assert_eq!(counted(&goes_on.to_string(), true).await, (1, 1));
        assert_eq!(counted(&goes_on.to_string(), false).await, (1, 0));
        assert_eq!(counted(&over.to_string(), true).await, (1, 0));
        assert_eq!(counted("not-a-uuid", true).await, (1, 0));
    }
}
