//! The runs of the plans: what the agents do of the tasks of a plan, one run at a time.
//!
//! - `POST   /api/plans/{plan_id}/run`
//! - `GET    /api/plans/{plan_id}/run/status`
//! - `POST   /api/plans/{plan_id}/run/cancel`
//! - `POST   /api/plans/{plan_id}/run/force-cancel`
//! - `PATCH  /api/plans/{plan_id}/run/budget`
//! - `POST   /api/plans/{plan_id}/run/auto-pr`
//! - `POST   /api/plans/{plan_id}/run/tasks/{task_id}/retry`
//! - `GET    /api/plans/{plan_id}/runs`
//! - `POST   /api/plans/{plan_id}/runs/compare`
//! - `POST   /api/plans/{plan_id}/runs/predict`
//! - `GET    /api/runs`
//! - `GET    /api/runs/{run_id}`
//! - `GET    /api/runs/{run_id}/agent-executions`
//! - `GET    /api/runs/{run_id}/gates`
//! - `GET    /api/runs/{run_id}/progress`
//! - `GET    /api/runner/cost-breakdown`
//!
//! The run that is under way is in the memory of the process that drives it (`runner::RUNNER_STATE`); all of them are in
//! the store.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{hash_map::Entry, HashMap};
use std::path::Path as FilePath;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use chrono::{DateTime, Duration, Utc};
use po_contract::plans::ExpectedPlan;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::{act, create, list, read, serve, sign, update};
use super::{
    Act, Caller, Create, Domain, Entity, List, NoFilter, Read, Resource, Result, Served, Sign,
    Update, Written,
};
use crate::api::handlers::{normalize_slug, AppError, OrchestratorState};
use crate::chat::provider::{resolver, store as providers};
use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
use crate::neo4j::agent_execution::{AgentExecutionNode, CostBreakdownRow, CostGroupBy};
use crate::neo4j::models::{PlanNode, PlanStatus, TaskStatus};
use crate::neo4j::GraphStore;
use crate::runner::pull_request::{self, PullRequest};
use crate::runner::repositories::{ExpectedMultiProjectScope, PlanApproval};
use crate::runner::vector::{
    compare_vectors, predict_run, ComparisonResult, ExecutionVector, RunPrediction,
};
use crate::runner::{
    PlanRunStatus, PlanRunner, PlanRunnerFactory, RunOptions, RunRefused, RunStatus, RunnerState,
    StartResult, TriggerSource,
};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "plan-runs",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let under_way = Router::new()
        .route("/api/plans/{plan_id}/run", post(sign::<UnderWay>))
        .route("/api/plans/{plan_id}/run/status", get(read::<UnderWay>))
        .route("/api/plans/{plan_id}/run/budget", patch(update::<UnderWay>))
        .route(
            "/api/plans/{plan_id}/run/tasks/{task_id}/retry",
            post(again),
        )
        .with_state(serve(state, UnderWay(state.clone())));
    let stop = |by_force| {
        let state = state.clone();
        serve(&state.clone(), Stop { state, by_force })
    };
    let cancel = Router::new()
        .route("/api/plans/{plan_id}/run/cancel", post(act::<Stop>))
        .with_state(stop(false));
    let force = Router::new()
        .route("/api/plans/{plan_id}/run/force-cancel", post(act::<Stop>))
        .with_state(stop(true));
    let done = Router::new()
        .route("/api/plans/{plan_id}/run/auto-pr", post(act::<Done>))
        .with_state(serve(state, Done(store())));
    let of_plan = Router::new()
        .route("/api/plans/{plan_id}/runs", get(list::<OfPlan>))
        .route("/api/plans/{plan_id}/runs/compare", post(create::<OfPlan>))
        .route("/api/plans/{plan_id}/runs/predict", post(act::<OfPlan>))
        .with_state(serve(state, OfPlan(store())));
    let runs = Router::new()
        .route("/api/runs", get(list::<Runs>))
        .route("/api/runs/{run_id}", get(read::<Runs>))
        .with_state(serve(state, Runs(store())));
    let agents = Router::new()
        .route("/api/runs/{run_id}/agent-executions", get(list::<Agents>))
        .with_state(serve(state, Agents(store())));
    let gates = Router::new()
        .route("/api/runs/{run_id}/gates", get(read::<Gates>))
        .with_state(serve(state, Gates(store())));
    let score = Router::new()
        .route("/api/runs/{run_id}/progress", get(read::<Score>))
        .with_state(serve(state, Score(store())));
    let costs = Router::new()
        .route("/api/runner/cost-breakdown", get(read::<Costs>))
        .with_state(serve(state, Costs(store())));
    let of_plans = under_way
        .merge(cancel)
        .merge(force)
        .merge(done)
        .merge(of_plan);
    let runs = runs.merge(agents).merge(gates).merge(score).merge(costs);
    vec![Entity::new("plan_run", "plan_runs", of_plans.merge(runs))]
}

/// The plan that a path names.
pub(super) async fn plan(store: &dyn GraphStore, id: Uuid) -> Result<PlanNode> {
    let found = store.get_plan(id).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Plan {id} not found")))
}

/// The run that a path names.
async fn run(store: &dyn GraphStore, id: Uuid) -> Result<RunnerState> {
    let found = store.get_plan_run(id).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Run {id} not found")))
}

// ============================================================================
// The one that is under way
// ============================================================================

struct UnderWay(OrchestratorState);

impl Resource for UnderWay {
    /// A plan.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to run a plan
#[derive(Deserialize)]
struct RunPlanRequest {
    /// Where its agents work; `.` for the directory of the project
    cwd: String,
    project_slug: Option<String>,
    /// `manual` when it does not say, `chat` or `schedule`
    triggered_by: Option<String>,
    /// In USD, for the run as a whole. That of the server (`RunnerConfig::max_cost_usd`) when it does not say
    max_cost_usd: Option<f64>,
    /// The provider of its sessions: the rules decide when it does not say
    provider: Option<String>,
    /// The model of its sessions, or an alias
    model: Option<String>,
    /// For each session: the only budget that a provider without prices can have
    max_tokens: Option<u64>,
    /// Optional precondition on the primary project and every task's effective
    /// project in the prepared waves. Requires two or more actual checkouts.
    expected_multi_project_scope: Option<ExpectedMultiProjectScope>,
    /// Full precondition of a reviewed start. Omission keeps older clients
    /// compatible. A present but null or incomplete review must fail closed.
    #[serde(default, deserialize_with = "review")]
    expected_plan: Option<ExpectedPlan>,
}

fn review<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<Option<ExpectedPlan>, D::Error> {
    ExpectedPlan::deserialize(input).map(Some)
}

/// What makes the runs of this server, whoever starts them: nothing does on a server that has no conversations.
pub(super) fn factory(state: &OrchestratorState) -> Result<PlanRunnerFactory> {
    let chat = state.chat()?;
    Ok(PlanRunnerFactory::new(
        chat.clone(),
        state.orchestrator.neo4j_arc(),
        state.orchestrator.context_builder().clone(),
        state.orchestrator.runner_config(),
        Some(state.event_bus.clone() as Arc<dyn EventEmitter>),
    ))
}

/// Why a run did not start: it cannot, or something went wrong.
fn not_started(error: anyhow::Error) -> AppError {
    match error.downcast_ref::<RunRefused>() {
        Some(RunRefused::Busy(why)) => AppError::Conflict(why.clone()),
        Some(RunRefused::Unfit(why)) => AppError::BadRequest(why.clone()),
        None => AppError::Internal(error),
    }
}

/// Refuses a provider that is not there before a run starts. Whether it can be used is seen for each session.
async fn is_a_provider(store: &dyn GraphStore, named: Option<&str>) -> Result<()> {
    let Some(named) = named.filter(|named| !named.is_empty() && *named != resolver::CLAUDE_CODE)
    else {
        return Ok(());
    };
    match providers::instance(store, named).await? {
        Some(_) => Ok(()),
        None => Err(AppError::NotFound(format!(
            "unknown provider instance '{named}'"
        ))),
    }
}

/// Its agents act for who starts it.
impl Sign for UnderWay {
    type Request = RunPlanRequest;
    type Answer = StartResult;
    const SIGNED: StatusCode = StatusCode::ACCEPTED;

    async fn sign(
        &self,
        id: Uuid,
        req: RunPlanRequest,
        by: Caller,
    ) -> Result<Written<StartResult>> {
        let source = match req.triggered_by.as_deref() {
            Some("chat") => TriggerSource::Chat { session_id: None },
            Some("schedule") => TriggerSource::Schedule {
                trigger_id: Uuid::nil(),
            },
            _ => TriggerSource::Manual,
        };
        let store = self.0.orchestrator.neo4j();
        plan(store, id).await?;
        is_a_provider(store, req.provider.as_deref()).await?;
        let runner = factory(&self.0)?.build(RunOptions {
            claims: Some(by.identity()?),
            max_cost_usd: req.max_cost_usd,
            provider: req.provider,
            model: req.model,
            max_tokens: req.max_tokens,
        });
        let start = runner
            .start_with_scope(
                id,
                source,
                req.cwd,
                req.project_slug,
                req.expected_multi_project_scope,
                req.expected_plan.map(|expected| PlanApproval {
                    expected,
                    max_cost_usd: req.max_cost_usd,
                    max_tokens: req.max_tokens,
                }),
            )
            .await;
        // The run tells of itself.
        Ok(Written::quietly(start.map_err(not_started)?))
    }
}

/// `POST` of a task that failed, to do it again: it is to be done, and so is all that the plan has left to do, by a new
/// run.
async fn again(
    State(served): State<Served<UnderWay>>,
    Path((id, task)): Path<(Uuid, Uuid)>,
    by: Caller,
) -> Result<(StatusCode, Json<StartResult>)> {
    let state = &served.resource.0;
    let options = RunOptions {
        claims: Some(by.identity()?),
        ..Default::default()
    };
    // Nothing is written on a server that runs nothing.
    let runner = factory(state)?.build(options);
    let store = state.orchestrator.neo4j();
    let project = store.get_plan(id).await?.and_then(|plan| plan.project_id);
    let is_now = |status: TaskStatus| {
        let told = CrudEvent::new(EntityType::Task, CrudAction::Updated, task.to_string());
        let told = told.with_payload(json!({ "status": status }));
        served.tell([told.in_project(project)]);
    };
    to_do_again(store, id, task).await?;
    is_now(TaskStatus::Pending);
    let start = runner.start(id, TriggerSource::Manual, ".".into(), None);
    match start.await {
        Ok(start) => Ok((StatusCode::ACCEPTED, Json(start))),
        Err(error) => {
            // It is not taken up again: it failed, as before.
            store.update_task_status(task, TaskStatus::Failed).await?;
            is_now(TaskStatus::Failed);
            Err(not_started(error))
        }
    }
}

/// Puts a task that failed among those to do. Nothing is written of one that did not fail, nor while its plan runs: the
/// runner cannot take a task into a run that is under way.
pub(crate) async fn to_do_again(store: &dyn GraphStore, plan: Uuid, task: Uuid) -> Result<()> {
    let tasks = store.get_plan_tasks(plan).await?;
    let found = tasks.into_iter().find(|t| t.id == task);
    let lost = || AppError::NotFound(format!("Task {task} not found in plan {plan}"));
    let status = found.ok_or_else(lost)?.status;
    if status != TaskStatus::Failed {
        let why = format!("Task {task} is {status:?}, only failed tasks can be retried");
        return Err(AppError::Conflict(why));
    }
    let under_way = store.list_active_plan_runs().await?;
    if let Some(run) = under_way.iter().find(|run| run.plan_id == plan) {
        return Err(AppError::Conflict(format!(
            "Plan {plan} has an active run ({}); wait for it to finish or cancel it before retrying a task",
            run.run_id
        )));
    }
    store.update_task_status(task, TaskStatus::Pending).await?;
    Ok(())
}

impl Read for UnderWay {
    type Filter = NoFilter;
    type Answer = RunStatus;

    /// That of another plan says nothing of this one.
    async fn read(&self, plan: Uuid, _: NoFilter) -> Result<RunStatus> {
        let status = PlanRunner::status().await;
        let of_another = status.plan_id.is_some_and(|of| of != plan);
        Ok(match of_another {
            true => RunStatus::default(),
            false => status,
        })
    }
}

/// The run of a plan, while it is under way.
async fn going(plan: Uuid) -> Result<Uuid> {
    let run = PlanRunner::active_run_id_for_plan(plan).await;
    run.map_err(|error| AppError::NotFound(error.to_string()))
}

/// It ended between the moment when it was found and that when it was told what to do.
fn over(error: anyhow::Error) -> AppError {
    AppError::Conflict(error.to_string())
}

/// Request to change what a run can cost
#[derive(Deserialize)]
struct BudgetRequest {
    max_cost_usd: Option<f64>,
}

impl Update for UnderWay {
    type Request = BudgetRequest;
    type Answer = Value;

    async fn update(&self, plan: Uuid, req: BudgetRequest) -> Result<Written<Value>> {
        let usd = req.max_cost_usd.ok_or_else(|| {
            let why = "Missing or invalid 'max_cost_usd' (must be a positive number)";
            AppError::BadRequest(why.into())
        })?;
        if usd <= 0.0 {
            let why = "max_cost_usd must be positive";
            return Err(AppError::BadRequest(why.into()));
        }
        let run = going(plan).await?;
        // A disconnected client must not cancel the in-memory publication
        // while the store's blocking worker is still committing this change.
        use crate::runner::runner::BudgetUpdateError;
        let graph = self.0.orchestrator.neo4j_arc();
        tokio::spawn(async move { PlanRunner::update_budget(graph.as_ref(), run, usd).await })
            .await
            .map_err(|why| AppError::Internal(why.into()))?
            .map_err(|why| match why {
                BudgetUpdateError::Refused(message) => AppError::Conflict(message),
                BudgetUpdateError::Persistence(error) => AppError::Internal(error),
            })?;
        let answer = json!({"updated": true, "run_id": run, "max_cost_usd": usd});
        Ok(Written::quietly(answer))
    }
}

/// `POST` that stops a run: it is asked to, and tells of its end itself, or it is taken away at once, when its agents
/// no longer answer.
struct Stop {
    state: OrchestratorState,
    by_force: bool,
}

impl Resource for Stop {
    type Parent = ();
    /// A plan.
    type Id = Uuid;
}

impl Act for Stop {
    type Answer = Json<Value>;

    async fn act(&self, plan: Uuid) -> Result<Written<Json<Value>>> {
        let run = going(plan).await?;
        let chat = self.state.chat_manager.clone();
        if !self.by_force {
            PlanRunner::cancel(run, chat).await.map_err(over)?;
            let answer = json!({"cancelled": true, "run_id": run});
            return Ok(Written::quietly(Json(answer)));
        }
        let store = self.state.orchestrator.neo4j_arc();
        let events = PlanRunner::force_cancel(run, store, chat).await;
        Ok(Written {
            events: events.map_err(over)?,
            answer: Json(json!({"force_cancelled": true, "run_id": run})),
        })
    }
}

/// `POST` of the pull request of a plan that is done.
struct Done(Arc<dyn GraphStore>);

impl Resource for Done {
    type Parent = ();
    /// A plan.
    type Id = Uuid;
}

impl Act for Done {
    type Answer = Json<PullRequest>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<PullRequest>>> {
        let plan = plan(&*self.0, id).await?;
        if plan.status != PlanStatus::Completed {
            let why = format!(
                "Plan is not completed (status: {:?}). Cannot create PR.",
                plan.status
            );
            return Err(AppError::BadRequest(why));
        }
        let cwd = self.where_it_ran(&plan).await?;
        let opened = pull_request::open(&*self.0, &plan, FilePath::new(&cwd)).await?;
        Ok(Written::quietly(Json(opened)))
    }
}

impl Done {
    /// The directory of the last run of a plan, or that of its project when it was done by hand.
    async fn where_it_ran(&self, plan: &PlanNode) -> Result<String> {
        let last = self.0.list_plan_runs(plan.id, 1).await?;
        if let Some(cwd) = last.into_iter().find_map(|run| run.cwd) {
            return Ok(cwd);
        }
        let project = match plan.project_id {
            Some(project) => self.0.get_project(project).await?,
            None => None,
        };
        let nowhere = || {
            let why = "no directory is known for this plan: it never ran, and goes with no project";
            AppError::BadRequest(why.into())
        };
        Ok(crate::expand_tilde(&project.ok_or_else(nowhere)?.root_path))
    }
}

// ============================================================================
// All of them
// ============================================================================

/// The runs of a plan, and what they say of the next one.
struct OfPlan(Arc<dyn GraphStore>);

impl Resource for OfPlan {
    /// A plan.
    type Parent = Uuid;
    type Id = Uuid;
}

/// The most that a list answers at once.
const MOST: usize = 200;

/// Query parameters for listing the runs of a plan
#[derive(Deserialize)]
struct Latest {
    limit: Option<usize>,
}

impl List for OfPlan {
    type Filter = Latest;
    type Answer = Vec<RunnerState>;

    async fn list(&self, plan: Uuid, asked: Latest) -> Result<Vec<RunnerState>> {
        let limit = asked.limit.unwrap_or(20).min(MOST);
        Ok(self.0.list_plan_runs(plan, limit as i64).await?)
    }
}

/// Request to compare runs of a plan
#[derive(Deserialize)]
struct CompareRequest {
    run_ids: Vec<Uuid>,
}

impl Create for OfPlan {
    type Request = CompareRequest;
    type Answer = ComparisonResult;

    async fn create(&self, plan: Uuid, req: CompareRequest) -> Result<Written<ComparisonResult>> {
        if req.run_ids.len() < 2 {
            let why = "At least 2 run_ids required for comparison";
            return Err(AppError::BadRequest(why.into()));
        }
        let mut vectors = Vec::with_capacity(req.run_ids.len());
        for id in req.run_ids {
            let run = run(&*self.0, id).await?;
            if run.plan_id != plan {
                return Err(AppError::BadRequest(format!(
                    "Run {id} belongs to plan {}, not {plan}",
                    run.plan_id
                )));
            }
            vectors.push(ExecutionVector::from_runner_state(&run));
        }
        Ok(Written::quietly(compare_vectors(&vectors)))
    }
}

/// `POST /predict`.
impl Act for OfPlan {
    type Answer = Json<RunPrediction>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<RunPrediction>>> {
        plan(&*self.0, id).await?;
        let latest_first = self.0.list_plan_runs(id, 50).await?;
        let vectors = latest_first.iter().rev();
        let vectors: Vec<_> = vectors.map(ExecutionVector::from_runner_state).collect();
        Ok(Written::quietly(Json(predict_run(&vectors))))
    }
}

/// The runs of every plan.
struct Runs(Arc<dyn GraphStore>);

impl Resource for Runs {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing runs
#[derive(Deserialize)]
struct RunsQuery {
    limit: Option<usize>,
    offset: Option<usize>,
    status: Option<String>,
    /// The slug of a workspace: the runs of the plans of its projects
    workspace_slug: Option<String>,
}

/// A run, and what the plan that it is of is called.
#[derive(Serialize)]
struct Titled {
    #[serde(flatten)]
    run: RunnerState,
    plan_title: String,
}

impl List for Runs {
    type Filter = RunsQuery;
    type Answer = Vec<Titled>;

    async fn list(&self, _: (), asked: RunsQuery) -> Result<Vec<Titled>> {
        let limit = asked.limit.unwrap_or(50).min(MOST);
        let offset = asked.offset.unwrap_or(0);
        let status = asked.status.filter(|status| !status.is_empty());
        if let Some(status) = &status {
            let known = serde_json::from_value::<PlanRunStatus>(json!(status));
            known.map_err(|_| AppError::BadRequest(format!("Unknown run status: {status}")))?;
        }
        let workspace = normalize_slug(asked.workspace_slug.as_deref());
        let runs = self
            .0
            .list_all_plan_runs(limit as i64, offset as i64, status.as_deref(), workspace)
            .await?;
        let mut titles = HashMap::new();
        for run in &runs {
            if let Entry::Vacant(untold) = titles.entry(run.plan_id) {
                // The run says what it is of: that its plan is gone does not hide it.
                let plan = self.0.get_plan(run.plan_id).await?;
                untold.insert(plan.map(|plan| plan.title).unwrap_or_default());
            }
        }
        let titled = runs.into_iter().map(|run| Titled {
            plan_title: titles.get(&run.plan_id).cloned().unwrap_or_default(),
            run,
        });
        Ok(titled.collect())
    }
}

impl Read for Runs {
    type Filter = NoFilter;
    type Answer = Value;

    /// What the store has of a run that is under way is behind: what this process knows of it goes over.
    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Value> {
        let mut says = json!(run(&*self.0, id).await?);
        let now = PlanRunner::status().await;
        if now.running && now.run_id == Some(id) {
            says["current_wave"] = json!(now.current_wave);
            says["active_agents"] = json!(now.active_agents);
            says["cost_usd"] = json!(now.cost_usd);
            says["progress_pct"] = json!(now.progress_pct);
            says["tasks_completed"] = json!(now.tasks_completed);
        }
        Ok(says)
    }
}

/// What each agent did in a run.
struct Agents(Arc<dyn GraphStore>);

impl Resource for Agents {
    /// A run.
    type Parent = Uuid;
    type Id = ();
}

impl List for Agents {
    type Filter = NoFilter;
    type Answer = Vec<AgentExecutionNode>;

    async fn list(&self, id: Uuid, _: NoFilter) -> Result<Vec<AgentExecutionNode>> {
        run(&*self.0, id).await?;
        Ok(self.0.get_agent_executions_for_run(id).await?)
    }
}

/// What the gates of a run said. The runner keeps none of it yet.
struct Gates(Arc<dyn GraphStore>);

impl Resource for Gates {
    type Parent = ();
    type Id = Uuid;
}

impl Read for Gates {
    type Filter = NoFilter;
    type Answer = Value;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Value> {
        run(&*self.0, id).await?;
        Ok(json!({"run_id": id, "gates": []}))
    }
}

/// How well a run goes. The runner keeps none of it yet.
struct Score(Arc<dyn GraphStore>);

impl Resource for Score {
    type Parent = ();
    type Id = Uuid;
}

impl Read for Score {
    type Filter = NoFilter;
    type Answer = Value;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Value> {
        run(&*self.0, id).await?;
        Ok(json!({
            "run_id": id, "score": 0.0, "delta": null,
            "dimensions": {"build": 0.0, "tests": 0.0, "coverage": 0.0, "steps": 0.0},
            "trend": "unknown", "total_checkpoints": 0, "best_score": 0.0, "worst_score": 0.0,
        }))
    }
}

/// What the agents cost.
struct Costs(Arc<dyn GraphStore>);

impl Resource for Costs {
    type Parent = ();
    type Id = ();
}

/// Query parameters for the cost breakdown
#[derive(Deserialize)]
struct CostBreakdownQuery {
    /// `model` when it does not say, `provider`, `task_class` or `routed_by`
    group_by: Option<String>,
    /// From that moment on (RFC 3339): thirty days before the end when it does not say
    from: Option<String>,
    /// Up to that moment (RFC 3339), not included: now when it does not say
    to: Option<String>,
}

#[derive(Serialize)]
struct CostBreakdown {
    group_by: CostGroupBy,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    /// By key. What was paid, what would have been and what is not known are never added up.
    groups: Vec<CostBreakdownRow>,
}

impl Read for Costs {
    type Filter = CostBreakdownQuery;
    type Answer = CostBreakdown;

    async fn read(&self, _: (), asked: CostBreakdownQuery) -> Result<CostBreakdown> {
        let said = |text: Option<String>| text.filter(|text| !text.is_empty());
        let group_by = match said(asked.group_by) {
            None => CostGroupBy::Model,
            Some(by) => CostGroupBy::parse(&by).ok_or_else(|| {
                let known = CostGroupBy::ALL.join(", ");
                let why = format!("unknown group_by '{by}' (expected one of: {known})");
                AppError::BadRequest(why)
            })?,
        };
        let moment = |name: &str, text: Option<String>| -> Result<Option<DateTime<Utc>>> {
            let read = said(text).map(|text| DateTime::parse_from_rfc3339(&text));
            let read = read.transpose().map_err(|error| {
                AppError::BadRequest(format!("'{name}' is not an RFC 3339 date: {error}"))
            })?;
            Ok(read.map(|moment| moment.with_timezone(&Utc)))
        };
        let to = moment("to", asked.to)?.unwrap_or_else(Utc::now);
        let from = moment("from", asked.from)?.unwrap_or(to - Duration::days(30));
        if from >= to {
            let why = format!("'from' ({from}) must be before 'to' ({to})");
            return Err(AppError::BadRequest(why));
        }
        let groups = self.0.agent_execution_cost_breakdown(group_by, from, to);
        Ok(CostBreakdown {
            group_by,
            from,
            to,
            groups: groups.await?,
        })
    }
}

#[cfg(test)]
pub(crate) mod scope_tests {
    use super::RunPlanRequest;
    use serde_json::json;
    use uuid::Uuid;

    // Let the repository restart fixture exercise the actual POST decoder
    // without constructing a chat manager or dispatching a plan.
    #[cfg(all(
        feature = "obrain-backend",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub(crate) fn restart_request(
        body: serde_json::Value,
    ) -> (
        super::ExpectedMultiProjectScope,
        super::PlanApproval,
        crate::runner::state::RunLimits,
    ) {
        let req: RunPlanRequest = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(req.cwd, body["cwd"].as_str().unwrap());
        assert_eq!(req.project_slug.as_deref(), body["project_slug"].as_str());
        assert_eq!(req.triggered_by.as_deref(), Some("manual"));
        assert!(req.provider.is_none() && req.model.is_none());
        let limits = crate::runner::state::RunLimits {
            budget: crate::runner::state::RunBudget {
                max_cost_usd: req.max_cost_usd.unwrap(),
                // A separate server-wide run cap, never the per-session limit.
                max_tokens: Some(48),
            },
            session_max_tokens: req.max_tokens,
        };
        let approval = super::PlanApproval {
            expected: req.expected_plan.unwrap(),
            max_cost_usd: req.max_cost_usd,
            max_tokens: req.max_tokens,
        };
        (req.expected_multi_project_scope.unwrap(), approval, limits)
    }

    #[test]
    fn a_malformed_review_cannot_downgrade_to_an_unguarded_request() {
        let task = json!({"task_id": Uuid::from_u128(10), "project_id": Uuid::from_u128(1),
            "status":"pending","depends_on":[]});
        let body = json!({"cwd":"/repo","expected_plan":{"primary_project_id":Uuid::from_u128(1),
            "multi_project":false, "tasks":[task]}});
        let decoded: RunPlanRequest = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(decoded.expected_plan.unwrap()).unwrap(),
            body["expected_plan"]
        );
        for field in [
            "/expected_plan",
            "/expected_plan/multi_project",
            "/expected_plan/tasks/0/project_id",
            "/expected_plan/tasks/0/status",
            "/expected_plan/tasks/0/depends_on",
        ] {
            let mut invalid = body.clone();
            *invalid.pointer_mut(field).unwrap() = serde_json::Value::Null;
            assert!(
                serde_json::from_value::<RunPlanRequest>(invalid).is_err(),
                "{field}"
            );
        }
        let mut invalid = body;
        invalid["expected_plan"]["tasks"][0]["extra"] = json!(true);
        assert!(serde_json::from_value::<RunPlanRequest>(invalid).is_err());
    }

    #[test]
    fn existing_requests_need_no_scope_and_a_guard_needs_effective_targets() {
        let mut body = json!({"cwd":".","triggered_by":"manual","max_cost_usd":8.0});
        let old: RunPlanRequest = serde_json::from_value(body.clone()).unwrap();
        assert!(old.expected_multi_project_scope.is_none() && old.expected_plan.is_none());
        body["expected_multi_project_scope"] = json!({
            "primary_project_id":Uuid::from_u128(1),
            "tasks":[{"task_id":Uuid::from_u128(10),"project_id":Uuid::from_u128(2)}]
        });
        let guarded: RunPlanRequest = serde_json::from_value(body.clone()).unwrap();
        assert!(guarded.expected_multi_project_scope.is_some());
        assert_eq!(guarded.max_cost_usd, Some(8.0));
        body["expected_multi_project_scope"]["tasks"][0]["project_id"] = json!(null);
        assert!(serde_json::from_value::<RunPlanRequest>(body).is_err());
    }
}
