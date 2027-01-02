//! The runs of the protocols: where each is, how it goes on, and those that it waits for.
//!
//! - `GET/POST    /api/protocols/{protocol_id}/runs`
//! - `GET         /api/protocols/runs`
//! - `GET/DELETE  /api/protocols/runs/{run_id}`
//! - `GET         /api/protocols/runs/{run_id}/{children,tree}`
//! - `POST        /api/protocols/runs/{run_id}/{transition,progress,cancel,fail}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashSet;
use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use neural_routing_runtime::{DecisionRecord, ToolUsage, TouchedEntity};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::{act, add, create, delete, list, protocols, read, serve};
use super::{
    Act, Add, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written,
};
use crate::api::handlers::{normalize_slug, AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::GraphStore;
use crate::protocol::{engine, ProtocolRun, ProtocolRunProgress, RunStatus, TransitionResult};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "protocol runs",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let of_protocol = Router::new()
        .route(
            "/api/protocols/{protocol_id}/runs",
            get(list::<OfProtocol>).post(create::<OfProtocol>),
        )
        .with_state(serve(state, OfProtocol(store())));
    let every = Router::new()
        .route("/api/protocols/runs", get(list::<Every>))
        .with_state(serve(state, Every(store())));
    let runs = Router::new()
        .route(
            "/api/protocols/runs/{run_id}",
            get(read::<Runs>).delete(delete::<Runs>),
        )
        .route("/api/protocols/runs/{run_id}/cancel", post(act::<Runs>))
        .route("/api/protocols/runs/{run_id}/progress", post(add::<Runs>))
        .with_state(serve(state, Runs(store())));
    let children = Router::new()
        .route(
            "/api/protocols/runs/{run_id}/children",
            get(list::<Children>),
        )
        .route("/api/protocols/runs/{run_id}/tree", get(read::<Children>))
        .with_state(serve(state, Children(store())));
    let transition = Router::new()
        .route(
            "/api/protocols/runs/{run_id}/transition",
            post(create::<Goes>),
        )
        .with_state(serve(state, Goes(state.clone())));
    let failure = Router::new()
        .route("/api/protocols/runs/{run_id}/fail", post(create::<Failure>))
        .with_state(serve(state, Failure(store())));
    let routes = of_protocol
        .merge(every)
        .merge(runs)
        .merge(children)
        .merge(transition)
        .merge(failure);
    vec![Entity::new("protocol_run", "protocol_runs", routes)]
}

/// The run that a path names.
async fn named(store: &dyn GraphStore, id: Uuid) -> Result<ProtocolRun> {
    let found = store.get_protocol_run(id).await?;
    found.ok_or_else(|| lost(id))
}

fn lost(id: Uuid) -> AppError {
    AppError::NotFound(format!("ProtocolRun {id} not found"))
}

/// A run as it is now, to tell of it: what it did is done, whether it can be read again or not.
async fn now(store: &dyn GraphStore, id: Uuid) -> Option<ProtocolRun> {
    let run = store.get_protocol_run(id).await;
    if let Err(error) = &run {
        tracing::warn!(run = %id, %error, "a run that moved could not be read");
    }
    run.ok().flatten()
}

/// What is told of a run, to those who follow the project that it is run in: its own, or that of its protocol. To
/// everyone when it has none, or when that cannot be read: the run went on all the same.
async fn event(store: &dyn GraphStore, run: &ProtocolRun, action: CrudAction) -> CrudEvent {
    let project = match run.project_id {
        None => match store.get_protocol(run.protocol_id).await {
            Ok(protocol) => protocol.and_then(|protocol| protocol.project_id),
            Err(error) => {
                tracing::warn!(run = %run.id, %error, "the protocol of a run could not be read");
                None
            }
        },
        its => its,
    };
    CrudEvent::new(EntityType::ProtocolRun, action, run.id.to_string()).in_project(project)
}

/// Where a run is now that it moved, and what made it.
pub(super) async fn moved(store: &dyn GraphStore, run: &ProtocolRun) -> CrudEvent {
    let last = run.states_visited.last();
    let event = event(store, run, CrudAction::Updated).await;
    event.with_payload(json!({
        "protocol_id": run.protocol_id,
        "trigger": last.and_then(|visit| visit.trigger.as_deref()),
        "current_state": run.current_state,
        "current_state_name": last.map(|visit| visit.state_name.as_str()),
        "run_completed": run.is_finished(),
        "status": run.status.to_string(),
    }))
}

/// What is told of a run that waited for another, now that this one has ended: how it did, and where that leaves the
/// first, when it goes on or stops because of it.
async fn of_parent(store: &dyn GraphStore, child: &ProtocolRun) -> Vec<CrudEvent> {
    let Some(ended) = child.completed_at else {
        return Vec::new();
    };
    let parent = match child.parent_run_id {
        Some(parent) => now(store, parent).await,
        None => None,
    };
    let Some(parent) = parent else {
        return Vec::new();
    };
    let what = match child.status {
        RunStatus::Failed => "child_failed",
        _ => "child_completed",
    };
    let told = event(store, &parent, CrudAction::Updated).await;
    let mut events = vec![told.with_payload(json!({
        "event": what,
        "parent_run_id": parent.id,
        "child_run_id": child.id,
        "protocol_id": child.protocol_id,
        "child_status": child.status.to_string(),
    }))];
    let entered = parent.states_visited.last().map(|visit| visit.entered_at);
    if entered.max(parent.completed_at) >= Some(ended) {
        events.push(moved(store, &parent).await);
    }
    events
}

// ============================================================================
// Those of a protocol
// ============================================================================

struct OfProtocol(Arc<dyn GraphStore>);

impl Resource for OfProtocol {
    /// A protocol.
    type Parent = Uuid;
    type Id = Uuid;
}

/// `running`, `completed`, `failed` or `cancelled`. What cannot be read is refused: all of them would be no answer to who
/// asks for some.
fn status(said: Option<&str>) -> Result<Option<RunStatus>> {
    let said = said.map(str::trim).filter(|said| !said.is_empty());
    let read = |said: &str| {
        let unknown = |_| AppError::BadRequest(format!("Invalid run status: {said}"));
        said.parse().map_err(unknown)
    };
    said.map(read).transpose()
}

/// Query parameters for listing the runs of a protocol
#[derive(Deserialize)]
struct RunsListQuery {
    #[serde(flatten)]
    page: PaginationParams,
    status: Option<String>,
}

impl List for OfProtocol {
    type Filter = RunsListQuery;
    type Answer = PaginatedResponse<ProtocolRun>;

    async fn list(
        &self,
        protocol: Uuid,
        asked: RunsListQuery,
    ) -> Result<PaginatedResponse<ProtocolRun>> {
        let status = status(asked.status.as_deref())?;
        protocols::named(&*self.0, protocol).await?;
        let (limit, offset) = (asked.page.limit.clamp(1, 100), asked.page.offset);
        let listed = self.0.list_protocol_runs(protocol, status, limit, offset);
        let (runs, total) = listed.await?;
        Ok(PaginatedResponse::new(runs, total, limit, offset))
    }
}

/// Request to run a protocol
#[derive(Deserialize)]
struct StartRunBody {
    plan_id: Option<Uuid>,
    task_id: Option<Uuid>,
    /// The run that waits for this one, which is then for the same plan and the same task
    parent_run_id: Option<Uuid>,
}

impl Create for OfProtocol {
    type Request = StartRunBody;
    type Answer = ProtocolRun;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, protocol: Uuid, req: StartRunBody) -> Result<Written<ProtocolRun>> {
        let store = &*self.0;
        let run = match req.parent_run_id {
            Some(parent) => {
                let parent = named(store, parent).await?;
                engine::start_child_run(store, &parent, protocol).await
            }
            None => engine::start_run(store, protocol, req.plan_id, req.task_id, None).await,
        };
        let run = run.map_err(not_started)?;
        let created = event(store, &run, CrudAction::Created).await;
        let says = json!({
            "protocol_id": run.protocol_id,
            "current_state": run.current_state,
            "status": run.status.to_string(),
        });
        Ok(Written {
            events: vec![created.with_payload(says)],
            answer: run,
        })
    }
}

/// Why a run does not start. That another one is running is told by the engine, or by the store under it: the whole
/// chain is looked at.
fn not_started(error: anyhow::Error) -> AppError {
    let (said, chain) = (error.to_string(), format!("{error:#}"));
    if said.contains("not found") {
        AppError::NotFound(said)
    } else if chain.contains("concurrent run") {
        AppError::Conflict(chain)
    } else if said.contains("hierarchy") {
        // Too deep, or in itself.
        AppError::BadRequest(said)
    } else {
        AppError::Internal(error)
    }
}

// ============================================================================
// Each of them
// ============================================================================

/// Those of all the protocols.
struct Every(Arc<dyn GraphStore>);

impl Resource for Every {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing the runs of all the protocols
#[derive(Deserialize)]
struct AllRunsListQuery {
    #[serde(flatten)]
    page: PaginationParams,
    status: Option<String>,
    /// Those that are run in it. It goes before the workspace.
    project_id: Option<Uuid>,
    /// The slug of a workspace: the runs of its projects
    workspace_slug: Option<String>,
}

/// A run, and the name of its protocol.
#[derive(Serialize)]
struct Named {
    #[serde(flatten)]
    run: ProtocolRun,
    /// None when the protocol is no longer there.
    protocol_name: Option<String>,
}

impl List for Every {
    type Filter = AllRunsListQuery;
    type Answer = PaginatedResponse<Named>;

    async fn list(&self, _: (), asked: AllRunsListQuery) -> Result<PaginatedResponse<Named>> {
        let status = status(asked.status.as_deref())?;
        let (limit, offset) = (asked.page.limit.clamp(1, 100), asked.page.offset);
        let workspace = normalize_slug(asked.workspace_slug.as_deref());
        let (runs, total) = self
            .0
            .list_all_protocol_runs(status, asked.project_id, workspace, limit, offset)
            .await?;
        let of: HashSet<Uuid> = runs.iter().map(|run| run.protocol_id).collect();
        let of: Vec<Uuid> = of.into_iter().collect();
        let names = self.0.protocol_names(&of).await?;
        let named = runs.into_iter().map(|run| Named {
            protocol_name: names.get(&run.protocol_id).cloned(),
            run,
        });
        Ok(PaginatedResponse::new(
            named.collect(),
            total,
            limit,
            offset,
        ))
    }
}

struct Runs(Arc<dyn GraphStore>);

impl Resource for Runs {
    /// A run.
    type Parent = Uuid;
    type Id = Uuid;
}

/// A run, and how many wait to be told to it.
#[derive(Serialize)]
struct RunAndChildren {
    #[serde(flatten)]
    run: ProtocolRun,
    children_count: usize,
}

impl Read for Runs {
    type Filter = NoFilter;
    type Answer = RunAndChildren;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<RunAndChildren> {
        Ok(RunAndChildren {
            run: named(&*self.0, id).await?,
            children_count: self.0.count_child_runs(id).await?,
        })
    }
}

impl Delete for Runs {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        let run = named(&*self.0, id).await?;
        if !self.0.delete_protocol_run(id).await? {
            return Err(lost(id));
        }
        Ok(event(&*self.0, &run, CrudAction::Deleted).await)
    }
}

/// Request to say how far a run is in the state that it is in
#[derive(Deserialize)]
struct ReportProgressBody {
    state_name: String,
    sub_action: String,
    /// How many parts of `total` are done
    processed: usize,
    total: usize,
    /// Since it entered the state, in milliseconds
    #[serde(default)]
    elapsed_ms: u64,
}

/// It is told to those who look at the run, and kept nowhere.
impl Add for Runs {
    type Request = ReportProgressBody;
    const ADDED: StatusCode = StatusCode::ACCEPTED;

    async fn add(&self, id: Uuid, done: ReportProgressBody) -> Result<Vec<CrudEvent>> {
        let run = named(&*self.0, id).await?;
        if !run.is_active() {
            let why = format!("Cannot report progress on a {} run", run.status);
            return Err(AppError::BadRequest(why));
        }
        let progress = ProtocolRunProgress::new(
            id,
            done.state_name,
            done.sub_action,
            done.processed,
            done.total,
            done.elapsed_ms,
        );
        let told = event(&*self.0, &run, CrudAction::Progress).await;
        Ok(vec![told.with_payload(json!(progress))])
    }
}

/// Why a run cannot be ended: it is not there, or it has ended already.
fn not_ended(error: anyhow::Error) -> AppError {
    let said = error.to_string();
    if said.contains("not found") {
        AppError::NotFound(said)
    } else if said.starts_with("Cannot ") {
        AppError::BadRequest(said)
    } else {
        AppError::Internal(error)
    }
}

/// `POST /cancel`.
impl Act for Runs {
    type Answer = Json<ProtocolRun>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<ProtocolRun>>> {
        let run = engine::cancel_run(&*self.0, id).await.map_err(not_ended)?;
        let told = event(&*self.0, &run, CrudAction::Updated).await;
        let says = json!({"protocol_id": run.protocol_id, "status": "cancelled"});
        Ok(Written {
            events: vec![told.with_payload(says)],
            answer: Json(run),
        })
    }
}

/// `POST /fail`.
struct Failure(Arc<dyn GraphStore>);

impl Resource for Failure {
    /// A run.
    type Parent = Uuid;
    type Id = Uuid;
}

impl Create for Failure {
    /// `{"error": "why"}`
    type Request = Value;
    type Answer = ProtocolRun;

    async fn create(&self, id: Uuid, said: Value) -> Result<Written<ProtocolRun>> {
        let why = said["error"].as_str().unwrap_or("Unknown error");
        let failed = engine::fail_run(&*self.0, id, why).await;
        let run = failed.map_err(not_ended)?;
        let told = event(&*self.0, &run, CrudAction::Updated).await;
        let says = json!({"protocol_id": run.protocol_id, "status": "failed", "error": why});
        let mut events = vec![told.with_payload(says)];
        events.extend(of_parent(&*self.0, &run).await);
        Ok(Written {
            answer: run,
            events,
        })
    }
}

/// The runs that a run waits for, and those that these wait for.
struct Children(Arc<dyn GraphStore>);

impl Resource for Children {
    /// A run.
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for Children {
    type Filter = NoFilter;
    type Answer = Vec<ProtocolRun>;

    async fn list(&self, run: Uuid, _: NoFilter) -> Result<Vec<ProtocolRun>> {
        named(&*self.0, run).await?;
        Ok(self.0.list_child_runs(run).await?)
    }
}

#[derive(Serialize)]
struct RunTree {
    #[serde(flatten)]
    run: Named,
    children: Vec<RunTree>,
}

impl RunTree {
    /// Deeper than any run can go (`protocol::engine`).
    const DEEPEST: usize = 10;

    async fn of(store: &dyn GraphStore, run: ProtocolRun, depth: usize) -> Result<Self> {
        let mut children = Vec::new();
        if depth <= Self::DEEPEST {
            for child in store.list_child_runs(run.id).await? {
                children.push(Box::pin(Self::of(store, child, depth + 1)).await?);
            }
        }
        let names = store.protocol_names(&[run.protocol_id]).await?;
        let protocol_name = names.into_values().next();
        let run = Named { run, protocol_name };
        Ok(Self { run, children })
    }
}

impl Read for Children {
    type Filter = NoFilter;
    type Answer = RunTree;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<RunTree> {
        let run = named(&*self.0, id).await?;
        RunTree::of(&*self.0, run, 0).await
    }
}

// ============================================================================
// From a state to the next
// ============================================================================

struct Goes(OrchestratorState);

impl Resource for Goes {
    /// A run.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to make a run go on
#[derive(Deserialize)]
struct FireTransitionBody {
    trigger: String,
}

impl Create for Goes {
    type Request = FireTransitionBody;
    type Answer = TransitionResult;

    async fn create(&self, id: Uuid, req: FireTransitionBody) -> Result<Written<TransitionResult>> {
        let store = self.0.orchestrator.neo4j();
        let went = engine::fire_transition(store, id, &req.trigger).await;
        let went = went.map_err(not_moved)?;
        let mut events = Vec::new();
        if went.success {
            if let Some(run) = now(store, id).await {
                events.push(moved(store, &run).await);
                events.extend(of_parent(store, &run).await);
                super::rfcs::follow(&self.0, &run).await;
            }
        }
        self.remember(id, &req.trigger, &went);
        Ok(Written {
            answer: went,
            events,
        })
    }
}

/// Why a run does not move: it is not there, or another write moved it meanwhile.
pub(super) fn not_moved(error: anyhow::Error) -> AppError {
    let said = error.to_string();
    if said.contains("not found") {
        AppError::NotFound(said)
    } else if format!("{error:#}").contains("OptimisticLockError") {
        AppError::Conflict(said)
    } else {
        AppError::Internal(error)
    }
}

impl Goes {
    /// What the neural routing learns from, when it does: which way was taken, and whether it was the right one.
    fn remember(&self, run: Uuid, trigger: &str, went: &TransitionResult) {
        let collector = self.0.trajectory_collector.read();
        let collector = collector.unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(collector) = &*collector else {
            return;
        };
        collector.record_decision(DecisionRecord {
            session_id: format!("protocol-run:{run}"),
            context_embedding: vec![],
            action_type: "protocol.transition".to_string(),
            action_params: json!({
                "run_id": run,
                "trigger": trigger,
                "success": went.success,
                "current_state_name": went.current_state_name,
                "run_completed": went.run_completed,
            }),
            alternatives_count: 1,
            chosen_index: 0,
            confidence: if went.success { 0.9 } else { 0.1 },
            protocol_run_id: Some(run),
            protocol_state: Some(went.current_state_name.clone()),
            tool_usages: vec![ToolUsage {
                tool_name: "protocol".to_string(),
                action: "transition".to_string(),
                params_hash: format!("trigger:{trigger}"),
                duration_ms: None,
                success: went.success,
            }],
            touched_entities: vec![TouchedEntity {
                entity_type: "ProtocolRun".to_string(),
                entity_id: run.to_string(),
                access_mode: "write".to_string(),
                relevance: Some(1.0),
            }],
            timestamp_ms: 0,
            query_embedding: vec![],
            node_features: vec![],
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;

    /// Two requests at once: the engine lets both by, and the store refuses the second, under a context of the engine.
    #[test]
    fn what_the_store_refuses_to_a_run_is_told_apart_from_a_failure() {
        let busy = anyhow!("Skipped: concurrent run already running for protocol p");
        let refused = not_started(busy.context("Failed to create protocol run"));
        assert!(matches!(refused, AppError::Conflict(why) if why.contains("already running")));

        let late = anyhow!("OptimisticLockError: version 1, expected 2");
        let refused = not_moved(late.context("Failed to update protocol run after transition"));
        assert!(matches!(refused, AppError::Conflict(_)));

        for failure in [not_started, not_moved, not_ended] {
            assert!(matches!(failure(anyhow!("no disk")), AppError::Internal(_)));
            let lost = failure(anyhow!("ProtocolRun not found: r"));
            assert!(matches!(lost, AppError::NotFound(_)));
        }
    }
}
