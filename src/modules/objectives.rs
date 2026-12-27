//! The milestones that one goes toward, wherever they are kept: those of a workspace, and those of its projects.
//!
//! - `GET  /api/workspaces/{slug}/objectives`
//! - `GET  /api/plans/{plan_id}/objectives`
//! - `GET  /api/tasks/{task_id}/objectives`
//!
//! They are written where they are kept (`milestones.rs`, `workspace_milestones.rs`).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::routing::get;
use axum::Router;
use futures::future::try_join_all;
use po_contract::objectives::{ObjectiveSeen, ObjectivesOf};
use serde::Deserialize;
use uuid::Uuid;

use super::{list, serve, there, workspace, Thing};
use super::{Domain, Entity, List, NoFilter, Resource, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams, SearchFilter, StatusFilter};
use crate::neo4j::models::{MilestoneNode, MilestoneRef, WorksToward, WorkspaceMilestoneNode};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "objectives",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let of_workspace = Router::new()
        .route(
            "/api/workspaces/{slug}/objectives",
            get(list::<OfWorkspace>),
        )
        .with_state(serve(state, OfWorkspace(store())));
    let of_plan = Router::new()
        .route("/api/plans/{plan_id}/objectives", get(list::<OfPlan>))
        .with_state(serve(state, OfPlan(store())));
    let of_task = Router::new()
        .route("/api/tasks/{task_id}/objectives", get(list::<OfTask>))
        .with_state(serve(state, OfTask(store())));
    let routes = of_workspace.merge(of_plan).merge(of_task);
    vec![Entity::new("objective", "objectives", routes)]
}

fn of_project(it: MilestoneNode) -> ObjectiveSeen {
    ObjectiveSeen {
        id: it.id,
        title: it.title,
        description: it.description,
        status: it.status,
        target_date: it.target_date,
        closed_at: it.closed_at,
        created_at: it.created_at,
        project_id: Some(it.project_id),
        tags: Vec::new(),
    }
}

fn of_workspace(it: WorkspaceMilestoneNode) -> ObjectiveSeen {
    ObjectiveSeen {
        id: it.id,
        title: it.title,
        description: it.description,
        status: it.status,
        target_date: it.target_date,
        closed_at: it.closed_at,
        created_at: it.created_at,
        project_id: None,
        tags: it.tags,
    }
}

struct OfWorkspace(Arc<dyn GraphStore>);

impl Resource for OfWorkspace {
    /// The slug of a workspace.
    type Parent = String;
    type Id = ();
}

#[derive(Debug, Deserialize)]
pub struct ObjectivesQuery {
    #[serde(flatten)]
    pagination: PaginationParams,
    #[serde(flatten)]
    status: StatusFilter,
    /// In the title, the description or the tags, whatever the case.
    #[serde(flatten)]
    search: SearchFilter,
    /// Those of the workspace, or those of its projects: both, when nothing is said.
    of: Option<ObjectivesOf>,
    /// Those of this project.
    project_id: Option<Uuid>,
}

impl ObjectivesQuery {
    fn keeps(&self, it: &ObjectiveSeen) -> bool {
        let status = self.status.to_vec().filter(|all| !all.is_empty());
        let words = self.search.search.as_deref().unwrap_or_default();
        let words = words.trim().to_lowercase();
        let says = [Some(&it.title), it.description.as_ref()];
        let mut says = says.into_iter().flatten().chain(&it.tags);
        status.is_none_or(|all| all.contains(&it.status.to_string()))
            && says.any(|text| text.to_lowercase().contains(&words))
    }
}

impl List for OfWorkspace {
    type Filter = ObjectivesQuery;
    type Answer = PaginatedResponse<ObjectiveSeen>;

    /// In the order of [`ObjectiveSeen::place`]: what goes on by its date, what has none, then what is over.
    ///
    /// All those of the workspace are read at each page: there are as many as people wrote.
    async fn list(&self, slug: String, query: ObjectivesQuery) -> Result<Self::Answer> {
        let page = &query.pagination;
        page.validate().map_err(AppError::BadRequest)?;
        let store = &*self.0;
        let workspace = workspace(store, &slug).await?;
        let mut all: Vec<ObjectiveSeen> = Vec::new();
        if query.of != Some(ObjectivesOf::Projects) && query.project_id.is_none() {
            let found = store.list_workspace_milestones(workspace.id).await?;
            all.extend(found.into_iter().map(of_workspace));
        }
        if query.of != Some(ObjectivesOf::Workspace) {
            let mut projects = store.list_workspace_projects(workspace.id).await?;
            projects.retain(|it| query.project_id.is_none_or(|id| it.id == id));
            let found = projects
                .iter()
                .map(|it| store.list_project_milestones(it.id));
            let found = try_join_all(found).await?;
            all.extend(found.into_iter().flatten().map(of_project));
        }
        all.retain(|it| query.keeps(it));
        all.sort_by_key(ObjectiveSeen::place);
        let (total, limit) = (all.len(), page.validated_limit());
        let shown = all.into_iter().skip(page.offset).take(limit).collect();
        Ok(PaginatedResponse::new(shown, total, limit, page.offset))
    }
}

struct OfPlan(Arc<dyn GraphStore>);

impl Resource for OfPlan {
    /// A plan.
    type Parent = Uuid;
    type Id = ();
}

impl List for OfPlan {
    type Filter = NoFilter;
    type Answer = Vec<ObjectiveSeen>;

    async fn list(&self, plan: Uuid, _: NoFilter) -> Result<Vec<ObjectiveSeen>> {
        there(&*self.0, &[(Thing::Plan, plan)]).await?;
        objectives_of(&*self.0, WorksToward::Plan(plan)).await
    }
}

/// The milestones where a task was put by itself. Those that its plan targets are those of the plan.
struct OfTask(Arc<dyn GraphStore>);

impl Resource for OfTask {
    /// A task.
    type Parent = Uuid;
    type Id = ();
}

impl List for OfTask {
    type Filter = NoFilter;
    type Answer = Vec<ObjectiveSeen>;

    async fn list(&self, task: Uuid, _: NoFilter) -> Result<Vec<ObjectiveSeen>> {
        there(&*self.0, &[(Thing::Task, task)]).await?;
        objectives_of(&*self.0, WorksToward::Task(task)).await
    }
}

async fn objectives_of(store: &dyn GraphStore, of: WorksToward) -> Result<Vec<ObjectiveSeen>> {
    let mut all = Vec::new();
    for milestone in store.list_milestones_of(of).await? {
        // One that is gone since is not one of its objectives any more.
        all.extend(match milestone {
            MilestoneRef::OfProject(id) => store.get_milestone(id).await?.map(of_project),
            MilestoneRef::OfWorkspace(id) => {
                store.get_workspace_milestone(id).await?.map(of_workspace)
            }
        });
    }
    all.sort_by_key(ObjectiveSeen::place);
    Ok(all)
}
