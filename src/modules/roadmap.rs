//! Where the work is: the roadmap of a project, and the counts that the cards of a list show.
//!
//! - `GET  /api/projects/{project}/roadmap`
//! - `GET  /api/progress`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;
use std::sync::Arc;

use axum::routing::get;
use axum::Router;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::milestones::MilestoneProgress;
use super::plans::DependencyGraph;
use super::projects::project;
use super::{in_a_project, Domain, Entity, NoFilter, Read, Resource, Result};
use super::{read, serve};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::neo4j::models::{CommitNode, MilestoneNode, ReleaseNode, TaskNode};
use crate::neo4j::{GraphStore, ProgressKind, TaskCounts};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "roadmap",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let roadmap = Router::new()
        .route("/api/projects/{project}/roadmap", get(read::<Roadmap>))
        .with_state(serve(state, Roadmap(store())));
    let progress = Router::new()
        .route("/api/progress", get(read::<Progress>))
        .with_state(serve(state, Progress(store())));
    vec![
        Entity::new("roadmap", "roadmaps", roadmap),
        Entity::new("progress", "progress", progress),
    ]
}

// ============================================================================
// The roadmap of a project
// ============================================================================

struct Roadmap(Arc<dyn GraphStore>);

impl Resource for Roadmap {
    type Parent = ();
    /// A project, or its slug: what the agents say.
    type Id = String;
}

#[derive(Serialize)]
struct RoadmapResponse {
    milestones: Vec<RoadmapMilestone>,
    releases: Vec<RoadmapRelease>,
    progress: ProjectProgress,
    /// What each task of the project waits for.
    dependency_graph: DependencyGraph,
}

#[derive(Serialize)]
struct RoadmapMilestone {
    milestone: MilestoneNode,
    tasks: Vec<TaskNode>,
    progress: MilestoneProgress,
}

#[derive(Serialize)]
struct RoadmapRelease {
    release: ReleaseNode,
    tasks: Vec<TaskNode>,
    commits: Vec<CommitNode>,
}

#[derive(Serialize)]
struct ProjectProgress {
    total_tasks: u32,
    completed_tasks: u32,
    in_progress_tasks: u32,
    pending_tasks: u32,
    percentage: f64,
}

impl Read for Roadmap {
    type Filter = NoFilter;
    type Answer = RoadmapResponse;

    async fn read(&self, named: String, _: NoFilter) -> Result<RoadmapResponse> {
        let store = &*self.0;
        let id = match Uuid::parse_str(&named) {
            Ok(id) => {
                in_a_project(store, Some(id)).await?;
                id
            }
            Err(_) => project(store, &named).await?.id,
        };
        let mut milestones = Vec::new();
        for milestone in store.list_project_milestones(id).await? {
            milestones.push(RoadmapMilestone {
                tasks: store.get_milestone_tasks(milestone.id).await?,
                progress: store.get_milestone_progress(milestone.id).await?.into(),
                milestone,
            });
        }
        let mut releases = Vec::new();
        for release in store.list_project_releases(id).await? {
            // One that went since is not there any more.
            let details = store.get_release_details(release.id).await?;
            releases.extend(details.map(|(release, tasks, commits)| RoadmapRelease {
                release,
                tasks,
                commits,
            }));
        }
        let counts: MilestoneProgress = store.get_project_progress(id).await?.into();
        let tasks = store.get_project_tasks(id).await?;
        let edges = store.get_project_task_dependencies(id).await?;
        Ok(RoadmapResponse {
            milestones,
            releases,
            progress: ProjectProgress {
                total_tasks: counts.total,
                completed_tasks: counts.completed,
                in_progress_tasks: counts.in_progress,
                pending_tasks: counts.pending,
                percentage: counts.percentage,
            },
            dependency_graph: DependencyGraph::plain(tasks, edges),
        })
    }
}

// ============================================================================
// The counts of a card
// ============================================================================

struct Progress(Arc<dyn GraphStore>);

impl Resource for Progress {
    type Parent = ();
    type Id = ();
}

/// Query parameters for the progress of several plans, projects or milestones
#[derive(Deserialize)]
struct Asked {
    /// `plan`, `project`, `milestone` or `workspace_milestone`
    kind: ProgressKind,
    /// Up to [`MOST`], separated by commas
    ids: String,
}

/// The most that one request asks for.
const MOST: usize = 200;

#[derive(Serialize)]
struct Counts {
    #[serde(flatten)]
    counts: TaskCounts,
    /// Of its tasks that are done.
    percentage: f64,
}

impl Read for Progress {
    type Filter = Asked;
    type Answer = HashMap<Uuid, Counts>;

    async fn read(&self, _: (), asked: Asked) -> Result<HashMap<Uuid, Counts>> {
        let ids = asked.ids.split(',').map(str::trim);
        let ids = ids.filter(|id| !id.is_empty()).map(|id| {
            let unread = |_| AppError::BadRequest(format!("Invalid UUID: {id}"));
            Uuid::parse_str(id).map_err(unread)
        });
        let ids = ids.collect::<Result<Vec<_>>>()?;
        if ids.len() > MOST {
            let why = format!("At most {MOST} ids per request");
            return Err(AppError::BadRequest(why));
        }
        let found = self.0.get_progress_batch(asked.kind, &ids).await?;
        let counted = found.into_iter().map(|(id, counts)| {
            let percentage = match counts.total {
                0 => 0.0,
                total => counts.completed as f64 / total as f64 * 100.0,
            };
            (id, Counts { counts, percentage })
        });
        Ok(counted.collect())
    }
}
