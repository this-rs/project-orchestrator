//! PlanRunner — Main execution loop for autonomous plan execution.
//!
//! Orchestrates: get_next_task → spawn agent → monitor → verify → update_status → next.
//! The Runner owns task status transitions — agents update step statuses in real-time via MCP.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::chat::manager::ChatManager;
use crate::chat::provider::cognitive::signature::{ContextHints, TaskSignature};
use crate::chat::types::{ChatEvent, ChatRequest};
use crate::chat::untrusted;
use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};
use crate::neo4j::models::{PlanStatus, TaskStatus};
use crate::neo4j::traits::GraphStore;
use crate::orchestrator::context::{directories, ContextBuilder, NamedFile};
use crate::runner::enricher::TaskEnricher;
use crate::runner::git;
use crate::runner::guard::{AgentGuard, ChatManagerHintSender, GuardConfig, GuardVerdict};
use crate::runner::lifecycle;
use crate::runner::models::{
    ActiveAgent, ActiveAgentSnapshot, CwdValidation, PerTaskCap, PlanRunStatus, RunnerConfig,
    RunnerEvent, StepBreakdown, TaskExecutionReport, TaskResult, TaskRunStatus, TriggerSource,
};
use crate::runner::persona::{
    activate_skills_for_task, complexity_directive, profile_task, record_skill_feedback, Complexity,
};
#[cfg(test)]
use crate::runner::prompt::{build_runner_constraints, RunnerPromptContext};
use crate::runner::pull_request;
use crate::runner::repositories::{ExpectedMultiProjectScope, PlanApproval, RepositoryRun};
use crate::runner::state::{AttemptCost, BudgetBreach, RunBudget, RunLimits, RunnerState};
use crate::runner::vector::VectorCollector;
use crate::runner::verifier::TaskVerifier;

#[allow(unused_imports)]
use anyhow::{anyhow, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;
use tokio::sync::{broadcast, RwLock};
use tracing::{debug, error, info, warn};
use uuid::Uuid;

// ============================================================================
// Pure helper functions (testable without PlanRunner)
// ============================================================================

/// Result of CWD validation — either the resolved cwd or an error.
#[derive(Debug, Clone, PartialEq)]
pub enum CwdResolution {
    /// CWD was empty/dot, replaced by root_path
    FallbackToRoot { resolved_cwd: String },
    /// CWD matches root_path (or no root_path to compare)
    Match { resolved_cwd: String },
    /// CWD differs from root_path — warn mode allows it
    Mismatch {
        resolved_cwd: String,
        root_path: String,
    },
    /// CWD differs from root_path — strict mode rejects it
    StrictMismatch { cwd: String, root_path: String },
    /// No root_path configured — use cwd as-is
    NoRootPath { resolved_cwd: String },
}

/// Validate and resolve the working directory against the project root_path.
///
/// Pure function — no side effects, fully testable.
/// The caller is responsible for emitting events/logs based on the result.
pub fn validate_cwd(
    cwd: &str,
    root_path: Option<&str>,
    validation: &CwdValidation,
) -> CwdResolution {
    let root_path = match root_path {
        Some(rp) if !rp.is_empty() => rp,
        _ => {
            return CwdResolution::NoRootPath {
                resolved_cwd: cwd.to_string(),
            }
        }
    };

    // Expand ~ in root_path
    let root_path_expanded = if root_path.starts_with('~') {
        root_path.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1)
    } else {
        root_path.to_string()
    };

    // Fallback: empty/dot cwd → use root_path
    if cwd == "." || cwd.is_empty() {
        return CwdResolution::FallbackToRoot {
            resolved_cwd: root_path_expanded,
        };
    }

    // Compare canonicalized paths
    let cwd_canon = std::fs::canonicalize(cwd).unwrap_or_else(|_| std::path::PathBuf::from(cwd));
    let root_canon = std::fs::canonicalize(&root_path_expanded)
        .unwrap_or_else(|_| std::path::PathBuf::from(&root_path_expanded));

    if cwd_canon == root_canon {
        return CwdResolution::Match {
            resolved_cwd: cwd.to_string(),
        };
    }

    // Mismatch detected
    match validation {
        CwdValidation::Strict => CwdResolution::StrictMismatch {
            cwd: cwd.to_string(),
            root_path: root_path_expanded,
        },
        CwdValidation::Warn => CwdResolution::Mismatch {
            resolved_cwd: cwd.to_string(),
            root_path: root_path_expanded,
        },
    }
}

/// Check whether the step completion guard should trigger.
///
/// Returns `true` if the task has steps but none were completed (all skipped/pending),
/// meaning the agent likely didn't do real work.
pub fn should_step_guard_trigger(breakdown: &StepBreakdown) -> bool {
    breakdown.total > 0 && breakdown.completed == 0
}

/// Compute the final run status based on task outcomes.
///
/// Pure function — no side effects. Extracted from execute_wave for testability.
/// - If any task is Failed, Blocked, or Pending → CompletedWithErrors
/// - Otherwise → Completed
pub fn compute_final_status(tasks: &[crate::neo4j::models::TaskNode]) -> PlanRunStatus {
    use crate::neo4j::models::TaskStatus;
    let has_failed = tasks.iter().any(|t| t.status == TaskStatus::Failed);
    let has_blocked = tasks.iter().any(|t| t.status == TaskStatus::Blocked);
    let has_pending = tasks.iter().any(|t| t.status == TaskStatus::Pending);

    if has_failed || has_blocked || has_pending {
        PlanRunStatus::CompletedWithErrors
    } else {
        PlanRunStatus::Completed
    }
}

/// Validate that at least one affected file exists on disk before spawning an agent.
///
/// Returns `(valid, missing)` where:
/// - `valid` = true if at least one file exists (or if affected_files is empty — no constraint)
/// - `missing` = list of files that don't exist on disk
///
/// Relative paths are looked up under `cwd`, then under its parent (the workspace
/// root of a multi-repo plan).
///
/// Pure function — no side effects.
pub fn validate_affected_files(affected_files: &[String], cwd: &str) -> (bool, Vec<String>) {
    if affected_files.is_empty() {
        return (true, vec![]);
    }

    let cwd_path = std::path::Path::new(cwd);
    let mut missing = Vec::new();
    let mut at_least_one_exists = false;

    for file in affected_files {
        let file_path = std::path::Path::new(file);
        // A relative path is resolved from the run's cwd first. Plans spanning
        // several repositories (backend/, frontend/, nexus/...) write their paths
        // relative to the WORKSPACE ROOT, i.e. the parent of the repo the run was
        // started in: without this fallback every such task is wrongly `blocked`.
        let exists = file_path.is_absolute() && file_path.exists()
            || !file_path.is_absolute()
                && (cwd_path.join(file_path).exists()
                    || cwd_path
                        .parent()
                        .is_some_and(|root| root.join(file_path).exists()));

        if exists {
            at_least_one_exists = true;
        } else {
            missing.push(file.clone());
        }
    }

    (at_least_one_exists, missing)
}

// ============================================================================
// Global state — LazyLock pattern (no fields on OrchestratorState)
// ============================================================================

/// Global runner state — persisted in Neo4j for crash recovery.
/// Only one run can be active at a time (enforced by start()).
pub static RUNNER_STATE: LazyLock<Arc<RwLock<Option<RunnerState>>>> =
    LazyLock::new(|| Arc::new(RwLock::new(None)));

/// Cancel flag of the process's run — set to true to request graceful
/// cancellation; checked before each wave, each retry and each event a task
/// listens for.
///
/// It is a process-wide flag because the process drives ONE run at a time
/// (`active_run_refusal`): `cancel`/`force_cancel` identify the run by
/// `RUNNER_STATE` and raise this flag. Every runner built by [`PlanRunner::new`]
/// reads it through its own `cancel` handle, so a runner only ever answers for
/// the run it drives; a test runner gets a flag of its own instead
/// (`with_own_cancel_flag`) and cannot be cancelled by a neighbour.
pub static RUNNER_CANCEL: LazyLock<Arc<AtomicBool>> =
    LazyLock::new(|| Arc::new(AtomicBool::new(false)));

/// Serializes `PlanRunner::start`: the check that no run is active and the
/// write of the new run into the globals happen as one step.
static RUNNER_START_LOCK: LazyLock<tokio::sync::Mutex<()>> =
    LazyLock::new(|| tokio::sync::Mutex::new(()));

/// The claims a task agent of run `run_id` opens its session with: the run's
/// caller (a `plan(run)` caller, a webhook caller, a trigger's author), whose
/// lineage `ChatManager::po_mcp_env` signs into the agent's token; a service
/// account only when the run has none.
pub(crate) fn agent_claims(
    user_claims: Option<&crate::auth::jwt::Claims>,
    run_id: Uuid,
) -> crate::auth::jwt::Claims {
    user_claims.cloned().unwrap_or_else(|| {
        crate::auth::jwt::Claims::service_account(&format!("runner-agent:{}", run_id))
    })
}

/// Why a new run cannot start while `state` holds the process's run: the
/// runner has a single global run state (state, cancel flag, budget, vector
/// collector), so a second run would take over the first one's. `None` when
/// there is no run or it has ended.
pub(crate) fn active_run_refusal(state: Option<&RunnerState>, plan_id: Uuid) -> Option<String> {
    let s = state.filter(|s| s.status == PlanRunStatus::Running)?;
    Some(if s.plan_id == plan_id {
        format!(
            "Plan {} already has an active run: {} (status: {}). Cancel it first.",
            plan_id, s.run_id, s.status
        )
    } else {
        format!(
            "Plan {} not started: another plan run is active (run {} of plan {}), one run at a time.",
            plan_id, s.run_id, s.plan_id
        )
    })
}

/// What the clients of the events are told of a run.
fn told(event: &RunnerEvent, project: Option<Uuid>) -> CrudEvent {
    let action = match event {
        RunnerEvent::PlanStarted { .. } => CrudAction::Created,
        RunnerEvent::LifecycleTransition { .. } => CrudAction::StatusChanged,
        _ => CrudAction::Updated,
    };
    CrudEvent::new(EntityType::Runner, action, event.run_id().to_string())
        .with_payload(serde_json::to_value(event).unwrap_or_default())
        .in_project(project)
}

/// How a run ended, whatever the way.
fn ended(state: &RunnerState, pr_url: Option<String>) -> RunnerEvent {
    RunnerEvent::PlanCompleted {
        run_id: state.run_id,
        plan_id: state.plan_id,
        status: state.status,
        total_cost_usd: state.cost_usd,
        total_duration_secs: state.elapsed_secs(),
        tasks_completed: state.completed_tasks.len(),
        tasks_failed: state.failed_tasks.len(),
        pr_url,
    }
}

/// Changes the status of a plan that nobody changes by hand, and says what is told of it, as when someone does: nothing
/// when it does not change, or cannot.
pub(crate) async fn move_plan(
    graph: &dyn GraphStore,
    plan_id: Uuid,
    to: PlanStatus,
) -> Vec<CrudEvent> {
    let plan = match graph.get_plan(plan_id).await {
        Ok(plan) => plan,
        Err(error) => {
            warn!(%plan_id, %error, "a plan could not be read as its status changes");
            None
        }
    };
    if let Err(error) = graph.update_plan_status(plan_id, to.clone()).await {
        warn!(%plan_id, status = %to, %error, "the status of a plan could not change");
        return Vec::new();
    }
    info!(%plan_id, status = %to, "the status of a plan changed");
    let Some(plan) = plan.filter(|plan| plan.status != to) else {
        return Vec::new();
    };
    let event = |action, says| {
        CrudEvent::new(EntityType::Plan, action, plan_id.to_string())
            .with_payload(says)
            .in_project(plan.project_id)
    };
    let (before, now) = (plan.status.to_string(), to.to_string());
    let from_to = serde_json::json!({"old_status": before, "new_status": now});
    vec![
        event(CrudAction::Updated, serde_json::json!({ "status": to })),
        event(CrudAction::StatusChanged, from_to),
    ]
}

/// Serializes the tests (runner and API handlers) that touch the runner globals.
#[cfg(any(test, feature = "mock-store"))]
pub static RUNNER_GLOBALS_TEST_LOCK: LazyLock<tokio::sync::Mutex<()>> =
    LazyLock::new(|| tokio::sync::Mutex::new(()));

/// Budget override — allows updating max_cost_usd during a running execution.
/// Stores f64 bits in an AtomicU64 (0 = no override, use config default).
/// Set via PATCH /api/plans/{plan_id}/run/budget.
pub static RUNNER_BUDGET: LazyLock<Arc<std::sync::atomic::AtomicU64>> =
    LazyLock::new(|| Arc::new(std::sync::atomic::AtomicU64::new(0)));

/// Token budget of the running execution (`RunnerConfig::max_tokens`), for the
/// status snapshot; 0 = none. Set at start.
pub static RUNNER_MAX_TOKENS: LazyLock<Arc<std::sync::atomic::AtomicU64>> =
    LazyLock::new(|| Arc::new(std::sync::atomic::AtomicU64::new(0)));

/// Vector collector — accumulates drift/knowledge metrics during execution.
/// Reset at the start of each run, finalized at the end.
static VECTOR_COLLECTOR: LazyLock<Arc<RwLock<VectorCollector>>> =
    LazyLock::new(|| Arc::new(RwLock::new(VectorCollector::new())));

// ============================================================================
// Liveness — which runs does THIS process actually drive?
// ============================================================================

/// Plan runs driven by this process. A `running` PlanRun that is not in here
/// (and is not the `RUNNER_STATE` run) has no one executing it: its process is
/// gone. Registered before the PlanRun is persisted (`start`) or before the
/// resumed task is spawned (`recover_interrupted_runs`), so the reconciliation
/// sweep can never see a live run as dead.
static LIVE_PLAN_RUNS: LazyLock<std::sync::Mutex<std::collections::HashSet<Uuid>>> =
    LazyLock::new(|| std::sync::Mutex::new(std::collections::HashSet::new()));

/// RAII proof of life for one plan run: registered on creation, removed on drop
/// (when the execution task ends, however it ends).
pub struct LiveRunGuard {
    run_id: Uuid,
}

impl LiveRunGuard {
    pub fn register(run_id: Uuid) -> Self {
        if let Ok(mut live) = LIVE_PLAN_RUNS.lock() {
            live.insert(run_id);
        }
        Self { run_id }
    }
}

impl Drop for LiveRunGuard {
    fn drop(&mut self) {
        if let Ok(mut live) = LIVE_PLAN_RUNS.lock() {
            live.remove(&self.run_id);
        }
    }
}

/// Is `run_id` driven by the current process? True when it holds a
/// [`LiveRunGuard`] or is the still-running run held in `RUNNER_STATE`.
pub async fn is_plan_run_live(run_id: Uuid) -> bool {
    if LIVE_PLAN_RUNS
        .lock()
        .map(|live| live.contains(&run_id))
        .unwrap_or(false)
    {
        return true;
    }
    let global = RUNNER_STATE.read().await;
    global
        .as_ref()
        .is_some_and(|s| s.run_id == run_id && s.status == PlanRunStatus::Running)
}

/// What one [`reconcile_stale_runs`] sweep changed.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReconcileReport {
    /// `running` PlanRuns nobody drives, now `interrupted`.
    pub plan_runs_interrupted: usize,
    /// `running` AgentExecutions of a dead/terminal/absent run, now `interrupted`.
    pub agent_executions_interrupted: usize,
    /// Items that could not be read or written (logged, never fatal).
    pub errors: usize,
}

// ============================================================================
// PlanRunner — the execution engine
// ============================================================================

/// Close every `running` PlanRun / AgentExecution that has no proof of life in
/// this process.
///
/// Proof of life is [`is_plan_run_live`]: the run is driven by THIS process. Anything
/// else still `running` was left behind by a process that no longer exists (restart,
/// crash) or by a run that ended without closing it, and is set to `interrupted`
/// (neither `completed` nor `failed`: whether it finished is unknown).
///
/// - A `running` PlanRun nobody drives becomes `interrupted` (completed_at = now).
/// - A `running` AgentExecution whose PlanRun is live is left alone. Otherwise it
///   becomes `interrupted`, with `completed_at` = the end date of its PlanRun when
///   that exists, else now.
///
/// Every element is handled independently: an error on one is logged and counted in
/// [`ReconcileReport::errors`], never propagated. Idempotent: a second sweep finds
/// nothing. Tasks and plans are deliberately NOT touched (a task `in_progress` may be
/// a claim made by hand).
///
/// `grace_secs`: an AgentExecution whose PlanRun ended less than this many seconds
/// ago is skipped, because a detached finalizer may still be writing its result.
/// Use 0 at boot (no such task can exist yet).
pub async fn reconcile_stale_runs(graph: &dyn GraphStore, grace_secs: i64) -> ReconcileReport {
    let mut report = ReconcileReport::default();
    let now = chrono::Utc::now();

    // (b) PlanRuns `running` that nobody drives.
    match graph.list_active_plan_runs().await {
        Ok(active) => {
            for snapshot in active {
                if is_plan_run_live(snapshot.run_id).await {
                    continue;
                }
                // The listing is a snapshot: the run may have ended (and dropped its
                // LiveRunGuard) since. Re-read it right before writing and only close
                // a run that is STILL `running` and STILL not driven by this process,
                // otherwise a `completed` run would be overwritten by `interrupted`
                // (and its state by a stale copy).
                let mut run = match graph.get_plan_run(snapshot.run_id).await {
                    Ok(Some(fresh)) if fresh.status == PlanRunStatus::Running => fresh,
                    Ok(_) => continue,
                    Err(e) => {
                        error!(run_id = %snapshot.run_id, "Cannot re-read PlanRun before interrupting it: {}", e);
                        report.errors += 1;
                        continue;
                    }
                };
                if is_plan_run_live(run.run_id).await {
                    continue;
                }
                run.finalize(PlanRunStatus::Interrupted);
                match graph.update_plan_run(&run).await {
                    Ok(()) => {
                        warn!(
                            run_id = %run.run_id,
                            plan_id = %run.plan_id,
                            "PlanRun was `running` with no live runner in this process: marked interrupted"
                        );
                        report.plan_runs_interrupted += 1;
                    }
                    Err(e) => {
                        error!(run_id = %run.run_id, "Failed to interrupt stale PlanRun: {}", e);
                        report.errors += 1;
                    }
                }
            }
        }
        Err(e) => {
            error!("Reconciliation: cannot list running PlanRuns: {}", e);
            report.errors += 1;
        }
    }

    // (a) AgentExecutions `running` whose PlanRun is terminal, absent, or not alive.
    let executions = match graph.list_running_agent_executions().await {
        Ok(v) => v,
        Err(e) => {
            error!("Reconciliation: cannot list running AgentExecutions: {}", e);
            report.errors += 1;
            return report;
        }
    };
    let mut parents: std::collections::HashMap<Uuid, Option<RunnerState>> =
        std::collections::HashMap::new();
    for mut ae in executions {
        if is_plan_run_live(ae.run_id).await {
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(slot) = parents.entry(ae.run_id) {
            match graph.get_plan_run(ae.run_id).await {
                Ok(parent) => {
                    slot.insert(parent);
                }
                Err(e) => {
                    error!(execution_id = %ae.id, "Cannot read the PlanRun of an AgentExecution: {}", e);
                    report.errors += 1;
                    continue;
                }
            }
        }
        let parent_ended = parents
            .get(&ae.run_id)
            .and_then(|p| p.as_ref())
            .and_then(|p| p.completed_at);
        if let Some(ended) = parent_ended {
            if grace_secs > 0 && (now - ended).num_seconds() < grace_secs {
                continue;
            }
        }
        let closed_at = parent_ended.unwrap_or(now).max(ae.started_at);
        let reason = match parents.get(&ae.run_id).and_then(|p| p.as_ref()) {
            None => "its PlanRun no longer exists",
            Some(_) if parent_ended.is_some() => "its PlanRun already ended",
            Some(_) => "its PlanRun has no live runner in this process",
        };
        ae.status = crate::neo4j::agent_execution::AgentExecutionStatus::Interrupted;
        ae.completed_at = Some(closed_at);
        match graph.update_agent_execution(&ae).await {
            Ok(()) => {
                info!(
                    execution_id = %ae.id,
                    run_id = %ae.run_id,
                    "AgentExecution was `running` but {}: marked interrupted",
                    reason
                );
                report.agent_executions_interrupted += 1;
            }
            Err(e) => {
                error!(execution_id = %ae.id, "Failed to interrupt stale AgentExecution: {}", e);
                report.errors += 1;
            }
        }
    }

    if report.plan_runs_interrupted + report.agent_executions_interrupted > 0 {
        info!(
            plan_runs = report.plan_runs_interrupted,
            agent_executions = report.agent_executions_interrupted,
            errors = report.errors,
            "Reconciliation closed stale running states"
        );
    }
    report
}

/// Tasks of a wave the runner will execute, per the shared eligibility rule
/// (the resume preview uses the same rule). Logs a warning per skipped blocked task.
pub(crate) fn eligible_wave_tasks(
    wave: &crate::neo4j::plan::Wave,
) -> Vec<&crate::neo4j::plan::WaveTask> {
    use super::eligibility::{task_eligibility, Eligibility};
    wave.tasks
        .iter()
        .filter(|t| match task_eligibility(&t.status) {
            Eligibility::Run => true,
            Eligibility::SkipDone => false,
            Eligibility::SkipBlocked => {
                warn!(
                    "Skipping blocked task {}: {}",
                    t.id,
                    t.title.as_deref().unwrap_or("untitled")
                );
                false
            }
            Eligibility::SkipInterrupted => {
                warn!(
                    "Skipping interrupted task {}: {} (resume it explicitly to run it)",
                    t.id,
                    t.title.as_deref().unwrap_or("untitled")
                );
                false
            }
        })
        .collect()
}

/// A task session the runner opened, and the fallback it took to open it, if any (B18).
struct OpenedTaskSession {
    session: crate::chat::types::CreateSessionResponse,
    fallback: Option<ProviderFallback>,
}

/// The run's provider failed its health check: the task runs on the project's default.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ProviderFallback {
    /// The instance the run named.
    from_provider: String,
    /// The kind of the health failure (`endpoint_unreachable`, `auth_required`...).
    reason: String,
}

impl ProviderFallback {
    /// What goes in `AgentExecution.fallback_reason`: `<reason> on <provider>`.
    fn record(&self) -> String {
        format!("{} on {}", self.reason, self.from_provider)
    }
}

/// The provider the run names when it is what the resolution opens on: nothing more
/// explicit (a provider on the request, a task alias, a persona preference) stands above
/// it (A16). `None` when the run names none, or when a higher level decides.
fn run_level_provider(request: &ChatRequest) -> Option<&str> {
    if request.provider.is_some() || request.task_alias.is_some() || request.persona_alias.is_some()
    {
        return None;
    }
    request.run_provider.as_deref().filter(|p| !p.is_empty())
}

/// The kind of a health failure in an opening error, `None` for any other refusal. What
/// `AgentProvider::health` reports when the instance cannot open sessions now: the
/// endpoint is unreachable, the login is missing, the CLI is absent, the credential is
/// locked or rejected, the answer did not come. A configuration refusal (unknown
/// instance, no consent, endpoint guard), a model refusal (no tools, window too small)
/// or a protocol error is not one: nothing is substituted for those.
fn health_failure(error: &anyhow::Error) -> Option<&'static str> {
    use nexus_claude::agent::ProviderError;
    let typed = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<ProviderError>())?;
    matches!(
        typed,
        ProviderError::EndpointUnreachable { .. }
            | ProviderError::AuthRequired { .. }
            | ProviderError::CliNotFound { .. }
            | ProviderError::CredentialsLocked
            | ProviderError::Unauthorized
            | ProviderError::Timeout { .. }
            | ProviderError::Overloaded
    )
    .then(|| typed.kind())
}

/// Autonomous plan execution engine.
///
/// Spawns Claude Code agents for each task, monitors execution,
/// and manages the full lifecycle of a plan run.
pub struct PlanRunner {
    chat_manager: Arc<ChatManager>,
    graph: Arc<dyn GraphStore>,
    context_builder: Arc<ContextBuilder>,
    config: RunnerConfig,
    event_tx: broadcast::Sender<RunnerEvent>,
    /// Optional event emitter to bridge RunnerEvents into the CrudEvent system
    /// for WebSocket delivery. When set, every RunnerEvent is also emitted as a
    /// CrudEvent with entity_type=Runner so WS clients can filter on it.
    event_emitter: Option<Arc<dyn EventEmitter>>,
    /// User claims inherited from the caller who started the plan run.
    /// When set, runner agent sessions authenticate as this user instead of
    /// a synthetic service account — avoids 403 when email domain checks are
    /// configured in the auth middleware.
    user_claims: Option<crate::auth::jwt::Claims>,
    /// Only present on a worker bound to a frozen multi-project run.
    repositories: Option<(Uuid, Arc<RepositoryRun>)>,
    /// Provider/model/token budget named by the run request (A16 level "run").
    run_provider: Option<String>,
    run_model: Option<String>,
    run_max_tokens: Option<u64>,
    /// Cognitive routing (B-R7): decides each attempt's model before its
    /// session opens and learns from how the attempt ends. `None` = nothing
    /// decided, nothing recorded.
    routing: Option<Arc<crate::runner::routing::RoutingHandle>>,
    /// The plan's third-party mark (`third_party_written_at`) when this run
    /// started: `Some(None)` when there was none. `None` when unknown (a run
    /// resumed after a restart): agents then compare the mark with the run's
    /// start time. See [`Self::claims_for_agent`].
    plan_mark_at_start: Arc<std::sync::Mutex<Option<Option<chrono::DateTime<chrono::Utc>>>>>,
    /// The project of the plan that runs, set when it starts: what is told of the run goes to those who follow it.
    project: Arc<std::sync::OnceLock<Uuid>>,
    /// The cancel flag of the run this runner drives: the only flag its waves,
    /// retries and listens consult. In production it IS the process flag
    /// [`RUNNER_CANCEL`] (one run per process); a test runner holds its own.
    cancel: Arc<AtomicBool>,
    /// Every session request this runner built (tests read what was asked).
    #[cfg(test)]
    request_spy: Arc<std::sync::Mutex<Vec<ChatRequest>>>,
}

/// Why a plan does not run, when nothing went wrong: it cannot.
#[derive(Debug, thiserror::Error)]
pub enum RunRefused {
    /// Another run is under way.
    #[error("{0}")]
    Busy(String),
    /// What is asked for cannot be run.
    #[error("{0}")]
    Unfit(String),
}

/// Result of starting a plan run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StartResult {
    pub run_id: Uuid,
    pub plan_id: Uuid,
    pub total_waves: usize,
    pub total_tasks: usize,
}

/// Result of executing an entire wave of tasks in parallel.
#[derive(Debug)]
struct WaveResult {
    /// Task IDs that completed successfully
    pub tasks_completed: Vec<Uuid>,
    /// Task IDs that failed, with their error reason
    pub tasks_failed: Vec<(Uuid, String)>,
    /// Total cost in USD for the wave
    pub wave_cost_usd: f64,
    /// Whether the wave was aborted due to budget or cancellation
    pub aborted: bool,
}

/// Which side of the retry loop a verification pass runs on.
///
/// The pass decides nothing by itself — it decides what a *failure* means: a
/// retry opportunity before the loop, a final verdict after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerifyPass {
    /// Between the JoinSet and the retry loop: a task whose work does not
    /// verify is retried, exactly like a task whose agent failed.
    BeforeRetry,
    /// After the retries: they already happened, so a task that still does not
    /// verify is `Failed` — never back to Pending, where no retry loop is left
    /// to pick it up.
    AfterRetry,
}

/// Summary of a completed task, used for inter-task continuity in a PlanRun.
#[derive(Debug, Clone)]
struct TaskSummary {
    #[allow(dead_code)]
    task_id: Uuid,
    title: String,
    wave_number: usize,
    status: String, // "completed" or "failed"
    commits: Vec<String>,
    files_modified: Vec<String>,
}

/// Cumulative memory across waves in a PlanRun, providing continuity context
/// to subsequent tasks so they know what was accomplished by previous tasks.
#[derive(Debug, Clone, Default)]
struct RunMemory {
    summaries: Vec<TaskSummary>,
}

impl RunMemory {
    /// Render the accumulated memory as a markdown section for prompt injection.
    fn to_markdown(&self) -> String {
        if self.summaries.is_empty() {
            return String::new();
        }
        let mut md = String::from("\n## Previous Tasks (Continuity Context)\n\n");
        md.push_str("The following tasks have already been completed in this plan run. ");
        md.push_str("Build on their work — do NOT redo what is already done.\n\n");
        for s in &self.summaries {
            md.push_str(&format!(
                "### Wave {} — {} ({})\n",
                s.wave_number, s.title, s.status
            ));
            if !s.commits.is_empty() {
                md.push_str("**Commits:**\n");
                for c in &s.commits {
                    md.push_str(&format!("- `{}`\n", c));
                }
            }
            if !s.files_modified.is_empty() {
                md.push_str("**Files modified:**\n");
                for f in &s.files_modified {
                    md.push_str(&format!("- `{}`\n", f));
                }
            }
            md.push('\n');
        }
        md
    }

    /// Add a task summary from a completed task.
    fn record_completed(
        &mut self,
        task_id: Uuid,
        title: String,
        wave_number: usize,
        commits: Vec<String>,
        files_modified: Vec<String>,
    ) {
        self.summaries.push(TaskSummary {
            task_id,
            title,
            wave_number,
            status: "completed".to_string(),
            commits,
            files_modified,
        });
    }

    /// Add a summary for a failed task.
    fn record_failed(&mut self, task_id: Uuid, title: String, wave_number: usize, reason: &str) {
        self.summaries.push(TaskSummary {
            task_id,
            title,
            wave_number,
            status: format!(
                "failed: {}",
                &reason[..crate::utils::floor_char_boundary(reason, 200)]
            ),
            commits: vec![],
            files_modified: vec![],
        });
    }
}

/// Result of execute_task — wraps TaskResult with the session_id for enricher.
#[derive(Debug)]
struct TaskExecutionResult {
    pub result: TaskResult,
    pub session_id: Option<Uuid>,
    /// Skill IDs activated during this task (for post-task feedback).
    pub activated_skill_ids: Vec<Uuid>,
    /// Persona IDs activated during this task (for post-task feedback).
    pub persona_ids: Vec<Uuid>,
    /// AgentExecution UUID created for this task (for USED_SKILL relations).
    pub agent_execution_id: Uuid,
    /// The AgentExecution node opened for this attempt, still `running`, with
    /// what the provider reported (turns, cost basis) already filled in. The
    /// caller closes it with [`PlanRunner::close_attempt`]. `None` when no node
    /// was created (the session never spawned).
    pub agent_execution: Option<AgentExecutionNode>,
    /// Structured execution report with tool usage metrics and confidence score.
    pub report: Option<TaskExecutionReport>,
}

impl TaskExecutionResult {
    fn session_id(&self) -> Option<Uuid> {
        self.session_id
    }
}

/// Snapshot of the current runner status (for the status endpoint).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RunStatus {
    pub running: bool,
    pub run_id: Option<Uuid>,
    pub plan_id: Option<Uuid>,
    pub status: Option<PlanRunStatus>,
    pub current_wave: Option<usize>,
    /// Deprecated: use `active_agents` instead. Kept for backward compatibility.
    /// Returns the task_id of the first active agent when there is exactly one.
    pub current_task_id: Option<Uuid>,
    /// Deprecated: use `active_agents` instead.
    pub current_task_title: Option<String>,
    /// All currently active agents (may be multiple in parallel waves).
    pub active_agents: Vec<ActiveAgentSnapshot>,
    pub progress_pct: f64,
    pub tasks_completed: usize,
    pub tasks_total: usize,
    pub elapsed_secs: f64,
    /// Marginal counter: the real spend of the run (A21).
    pub cost_usd: f64,
    /// Current effective budget limit (from override or config).
    pub max_cost_usd: f64,
    /// Notional counter: subscription / free usage at its stated amount (A21).
    pub notional_usd: f64,
    /// Tokens (input + output) of every attempt of the run.
    pub tokens_used: u64,
    /// Token budget of the run, when it has one.
    pub max_tokens: Option<u64>,
}

/// Refusal to change an inactive run differs from a storage failure.
#[derive(Debug, thiserror::Error)]
pub enum BudgetUpdateError {
    #[error("{0}")]
    Refused(String),
    #[error(transparent)]
    Persistence(#[from] anyhow::Error),
}

impl PlanRunner {
    // At start we cannot use effective_budget(): a previous run can still
    // own the process-wide override. Only this instance knows the request.
    fn configured_limits(&self) -> RunLimits {
        RunLimits {
            budget: RunBudget {
                max_cost_usd: self.config.max_cost_usd,
                max_tokens: self.config.max_tokens,
            },
            session_max_tokens: self.run_max_tokens,
        }
    }

    fn restore_limits(&mut self, state: &RunnerState) {
        if let Some(limits) = state.limits {
            self.config.max_cost_usd = limits.budget.max_cost_usd;
            self.config.max_tokens = limits.budget.max_tokens;
            self.run_max_tokens = limits.session_max_tokens;
        }
    }

    // Called with the runner's state write lock held, after the admission
    // checks. A failed recovery cannot change another run's budget.
    fn install_run(&self, slot: &mut Option<RunnerState>, mut state: RunnerState) {
        let limits = self.configured_limits();
        state.limits = Some(limits);
        RUNNER_BUDGET.store(limits.budget.max_cost_usd.to_bits(), Ordering::Relaxed);
        RUNNER_MAX_TOKENS.store(limits.budget.max_tokens.unwrap_or(0), Ordering::Relaxed);
        *slot = Some(state);
    }

    /// Get the effective max_cost_usd, checking for a runtime override.
    pub fn effective_budget(&self) -> f64 {
        let bits = RUNNER_BUDGET.load(std::sync::atomic::Ordering::Relaxed);
        if bits == 0 {
            self.config.max_cost_usd
        } else {
            f64::from_bits(bits)
        }
    }

    /// The limits of the run: the effective USD ceiling on the marginal counter
    /// and the token ceiling of the configuration (A21).
    pub fn run_budget(&self) -> RunBudget {
        RunBudget {
            max_cost_usd: self.effective_budget(),
            max_tokens: self.config.max_tokens,
        }
    }

    /// Why this run cannot be budgeted, when it cannot (A21): the provider named
    /// at the run level states no price, so the USD budget would never move, and
    /// nothing bounds the run in tokens (neither `runner.max_tokens` nor the
    /// run's per-session `max_tokens`). `None` when the run can start. A
    /// provider the rules pick per task cannot be judged here.
    async fn unbudgetable_run_refusal(&self) -> Option<String> {
        let provider = self.run_provider.as_deref()?;
        if self.config.max_cost_usd <= 0.0
            || self.config.max_tokens.is_some()
            || self.run_max_tokens.is_some()
            || provider == crate::chat::provider::resolver::CLAUDE_CODE
        {
            return None;
        }
        let record =
            match crate::chat::provider::store::instance(self.graph.as_ref(), provider).await {
                Ok(record) => record?,
                Err(e) => {
                    warn!(provider, "Provider instance unreadable at run start: {e:#}");
                    return None;
                }
            };
        budget_refusal_for_cost_source(provider, &record.cost_source, self.config.max_cost_usd)
    }

    /// Update the budget override for the currently running execution.
    /// The new value takes effect on the next budget check in the execution loop.
    pub async fn update_budget(
        graph: &dyn GraphStore,
        run_id: Uuid,
        new_budget: f64,
    ) -> Result<(), BudgetUpdateError> {
        if !new_budget.is_finite() || new_budget <= 0.0 {
            return Err(BudgetUpdateError::Refused("Budget must be positive".into()));
        }
        let mut global = RUNNER_STATE.write().await;
        match global.as_mut() {
            Some(state) if state.run_id == run_id && state.status == PlanRunStatus::Running => {
                // Serialize with task checkpoints. A failed write must not
                // acknowledge the PATCH or publish a different live limit.
                let mut next = state.clone();
                let limits = next.limits.get_or_insert_with(|| RunLimits {
                    budget: RunBudget {
                        max_cost_usd: new_budget,
                        max_tokens: Self::current_max_tokens(),
                    },
                    session_max_tokens: None,
                });
                limits.budget.max_cost_usd = new_budget;
                graph.update_plan_run(&next).await?;
                *state = next;
                RUNNER_BUDGET.store(new_budget.to_bits(), Ordering::Relaxed);
                info!("Budget updated to ${:.2} for run {}", new_budget, run_id);
                Ok(())
            }
            Some(state) if state.run_id != run_id => Err(BudgetUpdateError::Refused(format!(
                "Run {run_id} is no longer active"
            ))),
            Some(state) => Err(BudgetUpdateError::Refused(format!(
                "Run {run_id} is not running (status: {})",
                state.status
            ))),
            None => Err(BudgetUpdateError::Refused("No active run".into())),
        }
    }

    /// The token budget of the running execution (static, no &self needed).
    pub fn current_max_tokens() -> Option<u64> {
        match RUNNER_MAX_TOKENS.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        }
    }

    /// Get the current effective budget (static, no &self needed).
    pub fn current_budget() -> f64 {
        let bits = RUNNER_BUDGET.load(std::sync::atomic::Ordering::Relaxed);
        if bits == 0 {
            0.0
        } else {
            f64::from_bits(bits)
        }
    }

    /// Create a new PlanRunner.
    pub fn new(
        chat_manager: Arc<ChatManager>,
        graph: Arc<dyn GraphStore>,
        context_builder: Arc<ContextBuilder>,
        config: RunnerConfig,
        event_tx: broadcast::Sender<RunnerEvent>,
    ) -> Self {
        Self {
            chat_manager,
            graph,
            context_builder,
            config,
            event_tx,
            event_emitter: None,
            user_claims: None,
            repositories: None,
            run_provider: None,
            run_model: None,
            run_max_tokens: None,
            routing: None,
            plan_mark_at_start: Default::default(),
            project: Default::default(),
            cancel: Arc::clone(&RUNNER_CANCEL),
            #[cfg(test)]
            request_spy: Default::default(),
        }
    }

    /// A cancel flag nobody else holds: this runner answers to no
    /// `cancel`/`force_cancel` of the process and no neighbouring test.
    #[cfg(test)]
    fn with_own_cancel_flag(mut self) -> Self {
        self.cancel = Arc::new(AtomicBool::new(false));
        self
    }

    /// Routes every attempt of this run through the cognitive decider and
    /// closes each decision when its attempt ends.
    pub fn with_routing(
        mut self,
        routing: Option<Arc<crate::runner::routing::RoutingHandle>>,
    ) -> Self {
        self.routing = routing;
        self
    }

    /// The claims the next agent of run `run_id` opens its session with, read
    /// again before EACH launch: the run's caller ([`agent_claims`]), with a
    /// third-party lineage when a third-party session wrote the plan's content
    /// after the run started — what the agent is about to execute was then
    /// approved by nobody, and it runs restricted like the rest of the run
    /// from there on. Compared with the mark seen at start (no clock
    /// involved); for a run resumed after a restart, with its start time. A
    /// mark that cannot be read restricts.
    pub(crate) async fn claims_for_agent(
        &self,
        run_id: Uuid,
        plan_id: Uuid,
    ) -> crate::auth::jwt::Claims {
        let claims = agent_claims(self.user_claims.as_ref(), run_id);
        if crate::auth::jwt::agent_session_binding(&claims).is_some_and(|b| b.third_party) {
            return claims;
        }
        let restricted =
            |claims| crate::auth::jwt::with_third_party_lineage(claims, &format!("run-{run_id}"));
        let current = match self.graph.plan_third_party_written_at(plan_id).await {
            Ok(Some(mark)) => mark,
            Ok(None) => return claims,
            Err(e) => {
                warn!(%run_id, "Third-party mark of plan {plan_id} unreadable: agent restricted: {e:#}");
                return restricted(claims);
            }
        };
        let baseline = *self
            .plan_mark_at_start
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let newer = match baseline {
            Some(seen) => seen != Some(current),
            None => {
                let started = RUNNER_STATE
                    .read()
                    .await
                    .as_ref()
                    .filter(|s| s.run_id == run_id)
                    .map(|s| s.started_at);
                started.is_none_or(|start| current > start)
            }
        };
        if newer {
            warn!(
                %run_id,
                "Plan {plan_id} was written by a third-party session during the run: \
                 the next agents run restricted"
            );
            restricted(claims)
        } else {
            claims
        }
    }

    /// Set user claims inherited from the caller who started the run.
    /// Runner agent sessions will authenticate as this user instead of
    /// using a synthetic service account.
    pub fn with_user_claims(mut self, claims: crate::auth::jwt::Claims) -> Self {
        self.user_claims = Some(claims);
        self
    }

    /// Names the provider, model and token budget of every session of this run
    /// (the run level of the resolution order, A16).
    pub fn with_run_routing(
        mut self,
        provider: Option<String>,
        model: Option<String>,
        max_tokens: Option<u64>,
    ) -> Self {
        self.run_provider = provider.filter(|p| !p.is_empty());
        self.run_model = model.filter(|m| !m.is_empty());
        self.run_max_tokens = max_tokens;
        self
    }

    /// Set the event emitter for WebSocket bridging.
    ///
    /// When set, every RunnerEvent is also emitted as a CrudEvent with
    /// `entity_type: Runner` so WebSocket clients can subscribe with
    /// `?entity_types=runner`.
    pub fn with_event_emitter(mut self, emitter: Arc<dyn EventEmitter>) -> Self {
        self.event_emitter = Some(emitter);
        self
    }

    /// Update a task's status and emit a CrudEvent so the frontend gets real-time updates.
    async fn update_task_status_with_event(&self, task_id: Uuid, status: TaskStatus) -> Result<()> {
        // Serialize status before move
        let status_json = serde_json::to_value(&status).unwrap_or_default();
        self.graph.update_task_status(task_id, status).await?;

        // Emit CrudEvent for WebSocket real-time updates
        if let Some(ref emitter) = self.event_emitter {
            emitter.emit(CrudEvent {
                entity_type: EntityType::Task,
                action: CrudAction::Updated,
                entity_id: task_id.to_string(),
                related: None,
                payload: serde_json::json!({ "status": status_json }),
                timestamp: chrono::Utc::now().to_rfc3339(),
                project_id: self.project.get().map(Uuid::to_string),
            });
        }
        Ok(())
    }

    /// The project of the plan that this runner runs.
    fn goes_with(&self, project: Option<Uuid>) {
        if let Some(project) = project {
            // One runner, one run: it is set once.
            let _ = self.project.set(project);
        }
    }

    /// Emit a RunnerEvent on both the broadcast channel and the CrudEvent bus.
    fn emit_event(&self, event: RunnerEvent) {
        // 1. Broadcast on the dedicated RunnerEvent channel
        let _ = self.event_tx.send(event.clone());

        // 2a. Light `attention_changed` signal (ids only) for the cockpit
        {
            use crate::events::attention::{AttentionReason, AttentionSubject};
            let attention = match &event {
                RunnerEvent::PlanStarted { plan_id, .. } => Some((
                    AttentionSubject::Plan(plan_id.to_string()),
                    AttentionReason::PlanStarted,
                )),
                RunnerEvent::PlanCompleted { plan_id, .. } => Some((
                    AttentionSubject::Plan(plan_id.to_string()),
                    AttentionReason::PlanCompleted,
                )),
                RunnerEvent::BudgetExceeded { plan_id, .. } => Some((
                    AttentionSubject::Plan(plan_id.to_string()),
                    AttentionReason::BudgetExceeded,
                )),
                RunnerEvent::TaskFailed { run_id, .. } => Some((
                    AttentionSubject::PlanRun(run_id.to_string()),
                    AttentionReason::TaskFailed,
                )),
                _ => None,
            };
            if let Some((subject, reason)) = attention {
                crate::events::attention::notify_attention(&self.event_emitter, subject, reason);
            }
        }

        // 2. Bridge to CrudEvent for WebSocket delivery
        if let Some(ref emitter) = self.event_emitter {
            emitter.emit(told(&event, self.project.get().copied()));
        }
    }

    /// The plan is where its run leads it. Those who follow it are told, as when someone changes it: another plan can
    /// wait for the end of this one, and what a run taught is collected then.
    async fn move_plan(&self, plan_id: Uuid, to: PlanStatus) {
        self.tell(move_plan(self.graph.as_ref(), plan_id, to).await);
    }

    fn tell(&self, events: Vec<CrudEvent>) {
        if let Some(emitter) = &self.event_emitter {
            events.into_iter().for_each(|event| emitter.emit(event));
        }
    }

    /// A run that could not go on to its end, for a reason that is no task's.
    async fn give_up(&self, run_id: Uuid, plan_id: Uuid, error: String) {
        self.emit_event(RunnerEvent::RunnerError {
            run_id,
            message: error,
        });
        let ended = {
            let mut global = RUNNER_STATE.write().await;
            let Some(state) = global.as_mut().filter(|state| state.run_id == run_id) else {
                return;
            };
            state.finalize(PlanRunStatus::Failed);
            if let Err(error) = self.graph.update_plan_run(state).await {
                warn!(%run_id, %error, "a run that failed could not be kept as such");
            }
            ended(state, None)
        };
        self.emit_event(ended);
        self.move_plan(plan_id, PlanStatus::Cancelled).await;
    }

    /// Recover interrupted runs from Neo4j at server boot.
    ///
    /// Scans for PlanRun nodes with status=running and resumes AT MOST ONE of them
    /// (the runner state is a single global: resuming two would overwrite one with
    /// the other), the most recent resumable one. Resuming re-computes the waves
    /// and continues from the last incomplete task; already-completed tasks are
    /// skipped by `execute_plan`.
    ///
    /// A run is resumed only in the directory it was started in (`RunnerState::cwd`,
    /// persisted with the run). If that directory is unknown (run written before the
    /// field existed) or no longer exists, the run is marked `interrupted` with the
    /// reason logged; it is NEVER resumed in the server's own directory.
    ///
    /// Each run is handled independently: an error on one is logged and the next run
    /// is still examined (a run left untouched by an error is closed by the
    /// reconciliation sweep that follows the recovery).
    pub async fn recover_interrupted_runs(self: Arc<Self>) -> Result<usize> {
        let active_runs = self.graph.list_active_plan_runs().await?;
        if active_runs.is_empty() {
            info!("No interrupted runs to recover");
            return Ok(0);
        }

        info!("Found {} interrupted run(s) to recover", active_runs.len());

        let mut recovered = 0;
        for saved_state in active_runs {
            let run_id = saved_state.run_id;
            match self.clone().recover_one(saved_state, recovered > 0).await {
                Ok(true) => recovered += 1,
                Ok(false) => {}
                Err(e) => error!(
                    "Recovery of run {} failed, going on with the next: {}",
                    run_id, e
                ),
            }
        }

        Ok(recovered)
    }

    /// Record the absolute working directory of a run in its persisted state.
    /// Best effort: without it the run simply cannot be resumed after a restart.
    async fn persist_run_cwd(&self, run_id: Uuid, cwd: &str) {
        let Ok(abs) = std::fs::canonicalize(cwd) else {
            warn!(%run_id, cwd, "Cannot canonicalize the run cwd: it will not be resumable after a restart");
            return;
        };
        let mut global = RUNNER_STATE.write().await;
        if let Some(ref mut s) = *global {
            if s.run_id == run_id {
                s.cwd = Some(abs.to_string_lossy().into_owned());
                if let Err(e) = self.graph.update_plan_run(s).await {
                    warn!(%run_id, "Failed to persist the run cwd: {}", e);
                }
            }
        }
    }

    /// Mark a run `interrupted` and log why. Never resumes anything.
    async fn interrupt_run(&self, mut state: RunnerState, reason: &str) -> Result<()> {
        warn!(
            run_id = %state.run_id,
            plan_id = %state.plan_id,
            "Run not resumed, marked interrupted: {}",
            reason
        );
        state.finalize(PlanRunStatus::Interrupted);
        self.graph.update_plan_run(&state).await
    }

    /// Recover one run. `Ok(true)` when it was resumed.
    async fn recover_one(
        self: Arc<Self>,
        saved_state: RunnerState,
        another_run_resumed: bool,
    ) -> Result<bool> {
        let run_id = saved_state.run_id;
        // The startup scan may include a new run already driven by this
        // process. Even a missing cwd is normal just after creation. Never
        // write the snapshot back over a live or since-completed run.
        if is_plan_run_live(run_id).await {
            return Ok(false);
        }
        let Some(saved_state) = self.graph.get_plan_run(run_id).await? else {
            return Ok(false);
        };
        if saved_state.status != PlanRunStatus::Running || is_plan_run_live(run_id).await {
            return Ok(false);
        }
        let plan_id = saved_state.plan_id;
        info!(
            "Recovering run {} for plan {} (wave {}, {}/{} tasks done)",
            run_id,
            plan_id,
            saved_state.current_wave,
            saved_state.completed_tasks.len(),
            saved_state.total_tasks
        );

        // The directory the run must resume in.
        let cwd = match saved_state.cwd.clone().filter(|c| !c.trim().is_empty()) {
            None => {
                self.interrupt_run(
                    saved_state,
                    "its working directory was not recorded (run written before cwd was persisted)",
                )
                .await?;
                return Ok(false);
            }
            Some(c) if !std::path::Path::new(&c).is_dir() => {
                let reason = format!("its working directory no longer exists: {c}");
                self.interrupt_run(saved_state, &reason).await?;
                return Ok(false);
            }
            Some(c) => c,
        };

        if another_run_resumed {
            self.interrupt_run(
                saved_state,
                "another run was already resumed (the runner drives one run at a time)",
            )
            .await?;
            return Ok(false);
        }

        // Verify the plan still exists
        let Some(plan) = self.graph.get_plan(plan_id).await? else {
            warn!(
                "Plan {} no longer exists, marking run {} as failed",
                plan_id, run_id
            );
            let mut failed_state = saved_state;
            failed_state.finalize(PlanRunStatus::Failed);
            self.graph.update_plan_run(&failed_state).await?;
            // Plan no longer exists, no status to update
            return Ok(false);
        };
        self.goes_with(plan.project_id);

        // Re-compute waves (task statuses may have changed)
        let waves_result = self.graph.compute_waves(plan_id).await?;

        // An empty recomputation can mean every confirmed task disappeared.
        // Check before treating it as success or handing a run to an agent.
        if let Some(routes) = &saved_state.repositories {
            if let Err(why) = routes
                .check_resumed_scope(self.graph.as_ref(), plan.project_id, &waves_result.waves)
                .await
            {
                self.interrupt_run(saved_state, &why.to_string()).await?;
                return Ok(false);
            }
        }
        if waves_result.waves.is_empty() {
            info!("Plan {} has no remaining tasks, marking complete", plan_id);
            let mut done_state = saved_state;
            done_state.finalize(PlanRunStatus::Completed);
            self.graph.update_plan_run(&done_state).await?;
            self.move_plan(plan_id, PlanStatus::Completed).await;
            return Ok(false);
        }

        // Rehydrate the authenticated owner, never a service-account fallback.
        let mut runner = self.as_ref().clone();
        runner.restore_limits(&saved_state);
        if let Some(routes) = &saved_state.repositories {
            match routes.resume_owner(self.graph.as_ref()).await {
                Ok(owner) => runner.user_claims = Some(owner),
                Err(error) => {
                    self.interrupt_run(saved_state, &error.to_string()).await?;
                    return Ok(false);
                }
            }
        }

        // Restore global state, under the start lock as `start` writes it: a
        // run started meanwhile (a trigger firing during the boot) keeps the
        // globals, and this one is interrupted rather than taking them over.
        let start_guard = RUNNER_START_LOCK.lock().await;
        if let Some(refusal) = active_run_refusal(RUNNER_STATE.read().await.as_ref(), plan_id) {
            drop(start_guard);
            self.interrupt_run(
                saved_state,
                &format!("another run holds the runner: {refusal}"),
            )
            .await?;
            return Ok(false);
        }
        // Proof of life BEFORE the run is spawned, so the reconciliation sweep that
        // follows the recovery sees this run as driven by this process.
        let live = LiveRunGuard::register(run_id);
        {
            let mut global = RUNNER_STATE.write().await;
            runner.install_run(
                &mut global,
                RunnerState {
                    project_id: plan.project_id,
                    ..saved_state.clone()
                },
            );
        }
        self.cancel.store(false, Ordering::SeqCst);
        drop(start_guard);

        // Emit recovery event
        self.emit_event(RunnerEvent::PlanStarted {
            run_id,
            plan_id,
            plan_title: format!("[Recovery] run {}", run_id),
            total_tasks: saved_state.total_tasks,
            total_waves: waves_result.waves.len(),
            prediction: None,
        });

        // Spawn execution in background
        let waves = waves_result.waves;
        tokio::spawn(async move {
            let _live = live;
            if let Err(e) = runner.execute_plan(run_id, plan_id, waves, cwd, None).await {
                error!("Recovery execution failed for run {}: {}", run_id, e);
                let why = format!("Recovery failed: {e}");
                runner.give_up(run_id, plan_id, why).await;
            }
        });

        Ok(true)
    }

    /// Start executing a plan. Returns immediately with the run_id.
    ///
    /// The execution loop runs in a background tokio task.
    /// Returns 409-equivalent error if a run is already active for this plan.
    pub async fn start(
        self: Arc<Self>,
        plan_id: Uuid,
        trigger: TriggerSource,
        cwd: String,
        project_slug: Option<String>,
    ) -> Result<StartResult> {
        self.start_with_scope(plan_id, trigger, cwd, project_slug, None, None)
            .await
    }

    pub(crate) async fn start_with_scope(
        self: Arc<Self>,
        plan_id: Uuid,
        trigger: TriggerSource,
        cwd: String,
        project_slug: Option<String>,
        expected: Option<ExpectedMultiProjectScope>,
        approval: Option<PlanApproval>,
    ) -> Result<StartResult> {
        // 0. One run at a time in this process: held until the new run is in
        //    the globals, so two starts cannot both pass the check.
        let start_guard = RUNNER_START_LOCK.lock().await;
        if let Some(refusal) = active_run_refusal(RUNNER_STATE.read().await.as_ref(), plan_id) {
            return Err(RunRefused::Busy(refusal).into());
        }
        // A budgeted run on a provider without a price has nothing to hold its
        // USD budget against: refused unless it is bounded in tokens (A21).
        if let Some(refusal) = self.unbudgetable_run_refusal().await {
            return Err(RunRefused::Unfit(refusal).into());
        }

        // 1. Check no active run exists for this plan
        let active_runs = self.graph.list_active_plan_runs().await?;
        if let Some(existing) = active_runs.iter().find(|r| r.plan_id == plan_id) {
            return Err(RunRefused::Busy(format!(
                "Plan {} already has an active run: {} (status: {}). Cancel it first.",
                plan_id, existing.run_id, existing.status
            ))
            .into());
        }

        // 2. Compute waves
        let waves_result = self.graph.compute_waves(plan_id).await?;
        if waves_result.waves.is_empty() {
            let why = format!("Plan {plan_id} has no tasks to execute");
            return Err(RunRefused::Unfit(why).into());
        }

        let total_waves = waves_result.waves.len();
        let total_tasks: usize = waves_result.waves.iter().map(|w| w.task_count).sum();

        // 3. Create RunnerState and persist
        let plan = self.graph.get_plan(plan_id).await?;
        let run_id = Uuid::new_v4();
        let mut state = RunnerState::new(run_id, plan_id, total_tasks, trigger.clone());
        state.limits = Some(self.configured_limits());
        state.project_id = plan.as_ref().and_then(|plan| plan.project_id);
        state.repositories = RepositoryRun::prepare(
            self.graph.as_ref(),
            self.user_claims.as_ref(),
            run_id,
            plan_id,
            state.project_id,
            &waves_result.waves,
        )
        .await
        .map_err(|error| RunRefused::Unfit(error.to_string()))?;
        // Compare the actual manifest before persisting a run, changing plan
        // status, creating any worktree or starting the execution loop.
        if let Some(expected) = expected {
            expected
                .require(state.repositories.as_mut())
                .map_err(|error| RunRefused::Unfit(error.to_string()))?;
        }
        if let Some(approval) = approval {
            approval
                .require(
                    self.graph.as_ref(),
                    &mut state,
                    &waves_result.waves,
                    &cwd,
                    project_slug.as_deref(),
                )
                .await
                .map_err(|error| RunRefused::Unfit(error.to_string()))?;
        }
        self.goes_with(state.project_id);

        // Proof of life from before the PlanRun exists in the graph: the
        // reconciliation sweep must never see this run as abandoned.
        // The plan's third-party mark as the run starts: content a third party
        // writes from now on was not there when the run was approved
        // (`claims_for_agent`). Unreadable: every later mark counts as new.
        let mark = match self.graph.plan_third_party_written_at(plan_id).await {
            Ok(mark) => mark,
            Err(e) => {
                warn!(%run_id, "Third-party mark of plan {plan_id} unreadable at start: {e:#}");
                Some(chrono::DateTime::<chrono::Utc>::MIN_UTC)
            }
        };
        *self
            .plan_mark_at_start
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(mark);

        let live = LiveRunGuard::register(run_id);
        self.graph.create_plan_run(&state).await?;

        // 4. Store in global state
        {
            let mut global = RUNNER_STATE.write().await;
            self.install_run(&mut global, state.clone());
        }

        // Reset cancel flag and vector collector
        self.cancel.store(false, Ordering::SeqCst);
        {
            let mut collector = VECTOR_COLLECTOR.write().await;
            *collector = VectorCollector::new();
        }
        drop(start_guard);

        self.move_plan(plan_id, PlanStatus::InProgress).await;

        // Route to lifecycle protocol (if available). Non-fatal — fallback on None.
        match lifecycle::route_lifecycle_protocol(&self.graph, plan_id, total_tasks).await {
            Ok(Some(route_result)) => {
                info!(
                    "Plan {} wrapped by lifecycle protocol {} (run: {}, affinity: {:.2})",
                    plan_id,
                    route_result.protocol_name,
                    route_result.run_id,
                    route_result.affinity_score
                );
                let mut global = RUNNER_STATE.write().await;
                if let Some(ref mut s) = *global {
                    s.lifecycle_run_id = Some(route_result.run_id);
                }
            }
            Ok(None) => {
                debug!(
                    "No lifecycle protocol for plan {} — using default runner flow",
                    plan_id
                );
            }
            Err(e) => {
                warn!(
                    "Lifecycle protocol routing failed for plan {}: {}. Continuing without.",
                    plan_id, e
                );
            }
        }

        let result = StartResult {
            run_id,
            plan_id,
            total_waves,
            total_tasks,
        };

        // 5. Compute prediction from historical runs (with per-agent data when available)
        let prediction = match self.graph.list_plan_runs(plan_id, 50).await {
            Ok(runs) if !runs.is_empty() => {
                let vectors: Vec<_> = runs
                    .iter()
                    .rev()
                    .map(crate::runner::vector::ExecutionVector::from_runner_state)
                    .collect();

                // Try to load per-agent vectors for finer-grained prediction
                let mut agent_vectors = Vec::new();
                for run in runs.iter().rev() {
                    match self.graph.get_agent_executions_for_run(run.run_id).await {
                        Ok(aes) => {
                            let avs: Vec<_> = aes
                                .iter()
                                .filter_map(|ae| {
                                    ae.vector_json.as_ref().and_then(|json| {
                                        serde_json::from_str::<
                                            crate::runner::vector::AgentExecutionVector,
                                        >(json)
                                        .ok()
                                    })
                                })
                                .collect();
                            agent_vectors.push(avs);
                        }
                        Err(_) => agent_vectors.push(Vec::new()),
                    }
                }

                Some(crate::runner::vector::predict_run_per_agent(
                    &vectors,
                    &agent_vectors,
                ))
            }
            _ => None,
        };

        // Emit PlanStarted event with prediction
        self.emit_event(RunnerEvent::PlanStarted {
            run_id,
            plan_id,
            plan_title: plan.map(|plan| plan.title).unwrap_or_default(),
            total_tasks,
            total_waves,
            prediction,
        });

        // 6. Spawn the execution loop in background
        let runner = self.clone();
        let waves = waves_result.waves;
        tokio::spawn(async move {
            let _live = live;
            if let Err(e) = runner
                .execute_plan(run_id, plan_id, waves, cwd, project_slug)
                .await
            {
                error!("PlanRunner execution failed: {}", e);
                runner.give_up(run_id, plan_id, e.to_string()).await;
            }
        });

        Ok(result)
    }

    /// Cancel the currently running plan execution.
    ///
    /// Raises the process flag [`RUNNER_CANCEL`]: the run named is the
    /// process's only run (`active_run_refusal`), and every runner built by
    /// [`Self::new`] — the boot one, the one of each dispatch — reads that flag.
    ///
    /// When a `ChatManager` is provided, all active agent sessions are
    /// forcefully closed (interrupt + SIGKILL) so that Claude Code
    /// subprocesses don't keep running after the cancel is requested.
    pub async fn cancel(run_id: Uuid, chat_manager: Option<Arc<ChatManager>>) -> Result<()> {
        let global = RUNNER_STATE.read().await;
        match &*global {
            Some(state) if state.run_id == run_id && state.status == PlanRunStatus::Running => {
                RUNNER_CANCEL.store(true, Ordering::SeqCst);
                info!("Runner cancel requested for run {}", run_id);

                // Kill all active agent sessions so subprocesses stop immediately
                if let Some(cm) = chat_manager {
                    let session_ids: Vec<Uuid> = state
                        .active_agents
                        .iter()
                        .filter(|a| {
                            matches!(a.status, TaskRunStatus::Running | TaskRunStatus::Spawning)
                        })
                        .filter_map(|a| a.session_id)
                        .collect();
                    drop(global); // release lock before async close calls
                    Self::close_agent_sessions(&cm, &session_ids).await;
                }

                Ok(())
            }
            Some(state) => Err(anyhow!(
                "Run {} is not running (status: {})",
                run_id,
                state.status
            )),
            None => Err(anyhow!("No active run")),
        }
    }

    /// Force-cancel: immediately clears the global runner state and persists
    /// the run as cancelled in Neo4j. Use when graceful cancel is stuck
    /// (e.g. agents blocked in spawning state that never respond to the
    /// cancel flag).
    ///
    /// When a `ChatManager` is provided, all active agent sessions are
    /// forcefully closed so that Claude Code subprocesses stop immediately.
    ///
    /// Answers what is to be told of it: the run that is stopped no longer speaks for itself.
    pub async fn force_cancel(
        run_id: Uuid,
        graph: Arc<dyn GraphStore>,
        chat_manager: Option<Arc<ChatManager>>,
    ) -> Result<Vec<CrudEvent>> {
        let mut global = RUNNER_STATE.write().await;
        match &mut *global {
            Some(state) if state.run_id == run_id => {
                // Only touch the global flags once the run id is confirmed,
                // otherwise a stale/foreign id would cancel an unrelated run.
                RUNNER_CANCEL.store(true, Ordering::SeqCst);
                RUNNER_BUDGET.store(0, std::sync::atomic::Ordering::Relaxed);
                let plan_id = state.plan_id;

                // Collect active session IDs before finalizing
                let session_ids: Vec<Uuid> = state
                    .active_agents
                    .iter()
                    .filter_map(|a| a.session_id)
                    .collect();

                state.finalize(PlanRunStatus::Cancelled);
                if let Err(e) = graph.update_plan_run(state).await {
                    error!("Failed to persist force-cancelled run to Neo4j: {}", e);
                }
                let mut events = vec![told(&ended(state, None), state.project_id)];
                events.extend(move_plan(graph.as_ref(), plan_id, PlanStatus::Cancelled).await);
                info!("Runner force-cancelled run {}", run_id);
                // Clear the global state so a new run can start
                *global = None;
                drop(global); // release lock before async close calls

                // Kill all active agent sessions
                if let Some(cm) = chat_manager {
                    Self::close_agent_sessions(&cm, &session_ids).await;
                }

                Ok(events)
            }
            Some(state) => Err(anyhow!(
                "Run {} does not match active run {}",
                run_id,
                state.run_id
            )),
            None => Err(anyhow!("No active run to force-cancel")),
        }
    }

    /// Close all active agent sessions, killing their Claude Code subprocesses,
    /// and every session that descends from them (a delegated child of an
    /// executor is closed with its parent, B36). Errors are logged but not
    /// propagated (best-effort cleanup).
    async fn close_agent_sessions(chat_manager: &ChatManager, session_ids: &[Uuid]) {
        for sid in session_ids {
            let sid_str = sid.to_string();
            info!("Closing agent session {} on cancel", sid_str);
            if let Err(e) = chat_manager
                .close_session_with_cascade(&sid_str, true)
                .await
            {
                warn!("Failed to close agent session {} on cancel: {}", sid_str, e);
            }
        }
    }

    /// Run id of the active run, provided it belongs to `plan_id`.
    /// Errors with "No active run" when nothing runs, or when the active run
    /// belongs to another plan (the caller must not act on someone else's run).
    /// The last run stays in memory once it is over: it is not active.
    pub async fn active_run_id_for_plan(plan_id: Uuid) -> Result<Uuid> {
        let global = RUNNER_STATE.read().await;
        match &*global {
            Some(state) if state.plan_id == plan_id && state.status == PlanRunStatus::Running => {
                Ok(state.run_id)
            }
            Some(_) => Err(anyhow!("No active run for plan {}", plan_id)),
            None => Err(anyhow!("No active run")),
        }
    }

    /// Get the current run status snapshot.
    pub async fn status() -> RunStatus {
        let global = RUNNER_STATE.read().await;
        match &*global {
            Some(state) => {
                let active_agents: Vec<ActiveAgentSnapshot> =
                    state.active_agents.iter().map(|a| a.snapshot()).collect();
                RunStatus {
                    running: state.status == PlanRunStatus::Running,
                    run_id: Some(state.run_id),
                    plan_id: Some(state.plan_id),
                    status: Some(state.status),
                    current_wave: Some(state.current_wave),
                    current_task_id: state.current_task_id,
                    current_task_title: state.current_task_title.clone(),
                    active_agents,
                    progress_pct: state.progress_pct(),
                    tasks_completed: state.tasks_completed(),
                    tasks_total: state.total_tasks,
                    elapsed_secs: state.elapsed_secs(),
                    cost_usd: state.cost_usd,
                    max_cost_usd: Self::current_budget(),
                    notional_usd: state.notional_usd,
                    tokens_used: state.tokens_used,
                    max_tokens: Self::current_max_tokens(),
                }
            }
            None => RunStatus {
                running: false,
                run_id: None,
                plan_id: None,
                status: None,
                current_wave: None,
                current_task_id: None,
                current_task_title: None,
                active_agents: Vec::new(),
                progress_pct: 0.0,
                tasks_completed: 0,
                tasks_total: 0,
                elapsed_secs: 0.0,
                cost_usd: 0.0,
                max_cost_usd: 0.0,
                notional_usd: 0.0,
                tokens_used: 0,
                max_tokens: None,
            },
        }
    }

    // ========================================================================
    // Internal execution loop
    // ========================================================================

    /// Main execution loop — iterates over waves and tasks.
    async fn execute_plan(
        &self,
        run_id: Uuid,
        plan_id: Uuid,
        waves: Vec<crate::neo4j::plan::Wave>,
        cwd: String,
        project_slug: Option<String>,
    ) -> Result<()> {
        info!(
            "Starting plan execution: run={}, plan={}, waves={}",
            run_id,
            plan_id,
            waves.len()
        );

        // Resolve project_id and root_path from slug (for enricher + cwd validation)
        let (project_id, project_root_path) = if let Some(ref slug) = project_slug {
            match self.graph.get_project_by_slug(slug).await {
                Ok(Some(project)) => {
                    let rp = if project.root_path.is_empty() {
                        None
                    } else {
                        Some(project.root_path.clone())
                    };
                    (Some(project.id), rp)
                }
                Ok(None) => {
                    warn!(
                        "Project slug '{}' not found, enricher will run without project_id",
                        slug
                    );
                    (None, None)
                }
                Err(e) => {
                    warn!("Failed to resolve project slug '{}': {}, enricher will run without project_id", slug, e);
                    (None, None)
                }
            }
        } else {
            (None, None)
        };

        // CWD validation: fallback to root_path if cwd is ".", validate mismatch
        let cwd = {
            let resolution = validate_cwd(
                &cwd,
                project_root_path.as_deref(),
                &self.config.cwd_validation,
            );
            match resolution {
                CwdResolution::FallbackToRoot { resolved_cwd } => {
                    info!(
                        "CWD not specified — using project root_path: {}",
                        resolved_cwd
                    );
                    resolved_cwd
                }
                // `.` with no project root to resolve it against would be the
                // server's own working directory: never a place to run.
                CwdResolution::NoRootPath { resolved_cwd }
                    if resolved_cwd == "." || resolved_cwd.is_empty() =>
                {
                    return Err(anyhow!(
                        "No directory to run in: cwd '{}' and no project root_path to resolve it \
                         (project slug: {}). Pass an absolute cwd or a project with a root_path.",
                        resolved_cwd,
                        project_slug.as_deref().unwrap_or("none")
                    ));
                }
                CwdResolution::Match { resolved_cwd }
                | CwdResolution::NoRootPath { resolved_cwd } => resolved_cwd,
                CwdResolution::Mismatch {
                    resolved_cwd,
                    root_path,
                } => {
                    warn!(
                        "CWD mismatch: cwd='{}' != root_path='{}'. Continuing with provided cwd.",
                        resolved_cwd, root_path
                    );
                    self.emit_event(RunnerEvent::CwdMismatch {
                        run_id,
                        cwd: resolved_cwd.clone(),
                        root_path,
                    });
                    resolved_cwd
                }
                CwdResolution::StrictMismatch { cwd, root_path } => {
                    return Err(anyhow!(
                        "CWD mismatch (strict mode): cwd='{}' != root_path='{}'. \
                         Aborting to prevent execution in wrong directory.",
                        cwd,
                        root_path
                    ));
                }
            }
        };

        let (routes, recovering) = RUNNER_STATE
            .read()
            .await
            .as_ref()
            .filter(|s| s.run_id == run_id)
            .map(|s| (s.repositories.clone().map(Arc::new), s.cwd.is_some()))
            .unwrap_or_default();
        let finalize_cwd = if let Some(routes) = &routes {
            routes
                .open(
                    self.graph.as_ref(),
                    run_id,
                    plan_id,
                    &waves,
                    &cwd,
                    project_slug.as_deref(),
                    recovering,
                )
                .await?;
            self.persist_run_cwd(run_id, &cwd).await;
            let stored = self.graph.get_plan_run(run_id).await?;
            if !stored.is_some_and(|s| {
                s.cwd.is_some() && s.repositories.as_ref() == Some(routes.as_ref())
            }) {
                return Err(anyhow!("run repository manifest not persisted"));
            }
            // Never scan, merge or clean up worktrees from a shared parent.
            None
        } else {
            if self.graph.list_plan_project_slugs(plan_id).await?.len() > 1 {
                return Err(anyhow!("multi-project run has no frozen assignments"));
            }
            for task in waves.iter().flat_map(|wave| &wave.tasks) {
                if task.status != TaskStatus::Completed {
                    self.check_task_execution_place(
                        plan_id,
                        task.id,
                        &cwd,
                        project_slug.as_deref(),
                    )
                    .await?;
                }
            }
            self.persist_run_cwd(run_id, &cwd).await;
            if let Some(branch) = self.create_git_branch(plan_id, run_id, &cwd).await {
                let mut global = RUNNER_STATE.write().await;
                if let Some(ref mut s) = *global {
                    s.git_branch = branch;
                }
            }
            Some(cwd.as_str())
        };

        let mut run_memory = RunMemory::default();

        for (wave_idx, wave) in waves.iter().enumerate() {
            let wave_number = wave_idx + 1;

            // Skip waves where all tasks are already completed (resume optimization)
            let has_pending_tasks = wave.tasks.iter().any(|t| t.status != TaskStatus::Completed);
            if !has_pending_tasks {
                info!(
                    "Skipping wave {} — all {} tasks already completed",
                    wave_number, wave.task_count
                );
                // Still track completed tasks in runner state and persist
                {
                    let mut global = RUNNER_STATE.write().await;
                    if let Some(ref mut s) = *global {
                        for t in &wave.tasks {
                            if !s.completed_tasks.contains(&t.id) {
                                s.completed_tasks.push(t.id);
                            }
                        }
                        s.current_wave = wave_number;
                        if let Err(e) = self.graph.update_plan_run(s).await {
                            warn!("Failed to persist skipped wave state to Neo4j: {}", e);
                        }
                    }
                }
                continue;
            }

            // Check cancel flag
            if self.cancel.load(Ordering::SeqCst) {
                info!("Runner cancelled at wave {}", wave_number);
                self.finalize_run(run_id, PlanRunStatus::Cancelled, finalize_cwd)
                    .await?;
                return Ok(());
            }

            // Update current wave and persist to Neo4j
            {
                let mut global = RUNNER_STATE.write().await;
                if let Some(ref mut s) = *global {
                    s.current_wave = wave_number;
                    if let Err(e) = self.graph.update_plan_run(s).await {
                        warn!("Failed to persist wave transition to Neo4j: {}", e);
                    }
                }
            }

            self.emit_event(RunnerEvent::WaveStarted {
                run_id,
                wave_number,
                task_count: wave.task_count,
            });

            // Execute all tasks in this wave in parallel via JoinSet
            // (the wave's base SHA is captured by execute_wave, which verifies
            // each task's work before the retry loop)
            let continuity_context = run_memory.to_markdown();
            let wave_result = if let Some(routes) = &routes {
                self.execute_repository_wave(run_id, plan_id, wave, routes, &continuity_context)
                    .await?
            } else {
                self.execute_wave(
                    run_id,
                    plan_id,
                    wave,
                    &cwd,
                    project_slug.as_deref(),
                    project_id,
                    &continuity_context,
                )
                .await?
            };

            // If wave was aborted (budget/cancel), finalize accordingly
            if wave_result.aborted {
                // Check which reason caused the abort
                if self.cancel.load(Ordering::SeqCst) {
                    self.finalize_run(run_id, PlanRunStatus::Cancelled, finalize_cwd)
                        .await?;
                } else {
                    // Budget exceeded
                    let (cumulated, limit, tokens) = {
                        let global = RUNNER_STATE.read().await;
                        global
                            .as_ref()
                            .map(|s| (s.cost_usd, self.effective_budget(), s.tokens_used))
                            .unwrap_or((0.0, 0.0, 0))
                    };
                    self.emit_event(RunnerEvent::BudgetExceeded {
                        run_id,
                        plan_id,
                        cumulated_cost_usd: cumulated,
                        limit_usd: limit,
                        cumulated_tokens: self.config.max_tokens.map(|_| tokens),
                        limit_tokens: self.config.max_tokens,
                    });
                    self.finalize_run(run_id, PlanRunStatus::BudgetExceeded, finalize_cwd)
                        .await?;
                }
                return Ok(());
            }

            // Post-wave: collect commits from agent worktrees before verification.
            // Agents may have created worktrees for isolation — their commits need
            // to be cherry-picked back onto the run branch.
            if routes.is_none() {
                let run_branch = git::current_branch(&cwd).await.unwrap_or_default();
                if !run_branch.is_empty() {
                    match git::collect_worktree_commits(&cwd, &run_branch).await {
                        Ok(wt_result) => {
                            if !wt_result.recovered_commits.is_empty()
                                || !wt_result.conflicts.is_empty()
                            {
                                info!(
                                    "Wave {}: recovered {} commits from worktrees, {} conflicts, {} cleaned up",
                                    wave_number,
                                    wt_result.recovered_commits.len(),
                                    wt_result.conflicts.len(),
                                    wt_result.cleaned_up.len(),
                                );
                                self.emit_event(RunnerEvent::WorktreeRecovery {
                                    run_id,
                                    wave_number,
                                    commits_recovered: wt_result.recovered_commits.len(),
                                    conflicts: wt_result.conflicts.len(),
                                    worktrees_cleaned: wt_result.cleaned_up.len(),
                                });
                            }
                            if let Some(what) = &wt_result.unpopped_stash {
                                warn!(
                                    "Wave {}: the uncommitted changes of {} were stashed for the recovery and NOT restored: {}",
                                    wave_number, cwd, what
                                );
                            }
                            for conflict in &wt_result.conflicts {
                                warn!(
                                    "Worktree conflict: {} on branch {} (commit {}): {}",
                                    conflict.worktree_path,
                                    conflict.branch,
                                    conflict.commit_sha,
                                    conflict.error
                                );
                            }
                        }
                        Err(e) => {
                            warn!("Worktree collection failed (non-fatal): {}", e);
                        }
                    }
                }
            }

            let (tc, tf) = {
                let global = RUNNER_STATE.read().await;
                global
                    .as_ref()
                    .map(|s| (s.completed_tasks.len(), s.failed_tasks.len()))
                    .unwrap_or((0, 0))
            };
            self.emit_event(RunnerEvent::WaveCompleted {
                run_id,
                wave_number,
                tasks_completed: tc,
                tasks_failed: tf,
            });

            // Accumulate RunMemory from completed/failed tasks in this wave
            for &task_id in &wave_result.tasks_completed {
                let title = wave
                    .tasks
                    .iter()
                    .find(|t| t.id == task_id)
                    .and_then(|t| t.title.clone())
                    .unwrap_or_else(|| format!("Task {}", task_id));
                // Collect commits for this task from the graph (best effort)
                let (commits, files) = match self.graph.get_task_commits(task_id).await {
                    Ok(commit_nodes) => {
                        let commit_msgs: Vec<String> = commit_nodes
                            .iter()
                            .map(|c| {
                                format!(
                                    "{}: {}",
                                    &c.hash[..c.hash.len().min(8)],
                                    c.message.lines().next().unwrap_or("")
                                )
                            })
                            .collect();
                        let mut all_files: Vec<String> = Vec::new();
                        for c in &commit_nodes {
                            if let Ok(files) = self.graph.get_commit_files(&c.hash).await {
                                all_files.extend(files.into_iter().map(|f| f.path));
                            }
                        }
                        all_files.sort();
                        all_files.dedup();
                        (commit_msgs, all_files)
                    }
                    Err(_) => (vec![], vec![]),
                };
                let title = match &routes {
                    Some(routes) => routes.label(task_id, &title)?,
                    None => title,
                };
                run_memory.record_completed(task_id, title, wave_number, commits, files);
            }
            for (task_id, reason) in &wave_result.tasks_failed {
                let title = wave
                    .tasks
                    .iter()
                    .find(|t| t.id == *task_id)
                    .and_then(|t| t.title.clone())
                    .unwrap_or_else(|| format!("Task {}", task_id));
                let title = match &routes {
                    Some(routes) => routes.label(*task_id, &title)?,
                    None => title,
                };
                run_memory.record_failed(*task_id, title, wave_number, reason);
            }
        }

        // Compute final run status based on task outcomes
        let final_status = {
            let tasks = self.graph.get_plan_tasks(plan_id).await.unwrap_or_default();
            let status = compute_final_status(&tasks);
            if status == PlanRunStatus::CompletedWithErrors {
                info!(
                    "Run {} finishing with errors (some tasks failed/blocked/pending)",
                    run_id
                );
            }
            status
        };

        self.finalize_run(run_id, final_status, finalize_cwd)
            .await?;
        Ok(())
    }

    async fn wave_must_stop(&self, run_id: Uuid) -> Result<bool> {
        let global = RUNNER_STATE.read().await;
        let state = global
            .as_ref()
            .filter(|s| s.run_id == run_id && s.status == PlanRunStatus::Running)
            .ok_or_else(|| anyhow!("run is no longer active"))?;
        Ok(self.cancel.load(Ordering::SeqCst) || state.budget_breach(&self.run_budget()).is_some())
    }

    /// Keep a single global wave barrier, budget and continuity history. Verify
    /// each task against its own checkout before letting another write there.
    async fn execute_repository_wave(
        &self,
        run_id: Uuid,
        plan_id: Uuid,
        wave: &crate::neo4j::plan::Wave,
        routes: &Arc<RepositoryRun>,
        continuity: &str,
    ) -> Result<WaveResult> {
        let mut result = WaveResult {
            tasks_completed: vec![],
            tasks_failed: vec![],
            wave_cost_usd: 0.0,
            aborted: false,
        };
        for task in eligible_wave_tasks(wave) {
            if self.wave_must_stop(run_id).await? {
                result.aborted = true;
                break;
            }
            if !self.graph.get_task_blockers(task.id).await?.is_empty() {
                self.update_task_status_with_event(task.id, TaskStatus::Blocked)
                    .await?;
                result
                    .tasks_failed
                    .push((task.id, "unfinished dependencies".into()));
                continue;
            }
            let project = routes.project(task.id)?;
            let checkout = routes.checkout(project)?;
            let mut worker = self.clone();
            worker.project = Default::default();
            worker.goes_with(Some(project));
            worker.repositories = Some((run_id, Arc::clone(routes)));
            let cwd = checkout.cwd()?;
            worker
                .check_task_execution_place(plan_id, task.id, cwd, Some(&checkout.slug))
                .await?;
            let mut routed = task.clone();
            routed.affected_files = checkout.files(&task.affected_files)?.0;
            let one = crate::neo4j::plan::Wave {
                wave_number: wave.wave_number,
                split_from_conflicts: wave.split_from_conflicts,
                tasks: vec![routed],
                task_count: 1,
            };
            let part = worker
                .execute_wave(
                    run_id,
                    plan_id,
                    &one,
                    cwd,
                    Some(&checkout.slug),
                    Some(project),
                    continuity,
                )
                .await?;
            worker
                .check_task_execution_place(plan_id, task.id, cwd, Some(&checkout.slug))
                .await?;
            result.tasks_completed.extend(part.tasks_completed);
            result.tasks_failed.extend(part.tasks_failed);
            result.wave_cost_usd += part.wave_cost_usd;
            if part.aborted {
                result.aborted = true;
                break;
            }
        }
        Ok(result)
    }

    /// What is left of the run's budget in marginal USD, `None` when the run
    /// has no state or no budget. Only a real spend counts (A21).
    async fn remaining_marginal_budget(&self) -> Option<f64> {
        let budget = self.effective_budget();
        if budget <= 0.0 {
            return None;
        }
        let global = RUNNER_STATE.read().await;
        global
            .as_ref()
            .map(|state| (budget - state.cost_usd).max(0.0))
    }

    /// Close the AgentExecution of one attempt (fire-and-forget).
    ///
    /// Every attempt — first pass and retries — goes through here, so no node
    /// is left `running` once its attempt has returned. `cost_usd` /
    /// `duration_secs` set to `None` keep the open node's cost and fall back to
    /// the wall-clock time since the attempt started.
    /// Opens the session of a task attempt on the provider the resolution picks, with the
    /// two rules of B18:
    ///
    /// - a refusal is explicit: the typed error comes back with its stable code, logged
    ///   and announced ([`RunnerEvent::TaskProviderRefused`]), and nothing is substituted
    ///   (no provider, an unknown or unallowed instance, a provider whose default failed);
    /// - the ONLY substitution: the provider the run named (`run_provider`, with nothing
    ///   more explicit above it) failed its health check at the opening. The task then
    ///   runs on what the project's rules and default pick instead, and the run says so
    ///   (a warning, [`RunnerEvent::TaskProviderFallback`], `routed_by = fallback` and
    ///   `fallback_reason` on the AgentExecution).
    async fn open_task_session(
        &self,
        request: &ChatRequest,
        run_id: Uuid,
        task_id: Uuid,
        task_title: &str,
    ) -> Result<OpenedTaskSession> {
        let first = match self.chat_manager.create_session(request).await {
            Ok(session) => {
                return Ok(OpenedTaskSession {
                    session,
                    fallback: None,
                })
            }
            Err(error) => error,
        };
        if let (Some(from_provider), Some(reason)) =
            (run_level_provider(request), health_failure(&first))
        {
            warn!(
                %run_id, %task_id, provider = from_provider, reason,
                "the provider the run names failed its health check: the task runs on the \
                 project's default instead"
            );
            let mut retry = request.clone();
            retry.run_provider = None;
            retry.run_model = None;
            match self.chat_manager.create_session(&retry).await {
                Ok(session) => {
                    let to_provider = self.session_provider(&session.session_id).await;
                    self.emit_event(RunnerEvent::TaskProviderFallback {
                        run_id,
                        task_id,
                        task_title: task_title.to_string(),
                        from_provider: from_provider.to_string(),
                        to_provider,
                        reason: reason.to_string(),
                    });
                    return Ok(OpenedTaskSession {
                        session,
                        fallback: Some(ProviderFallback {
                            from_provider: from_provider.to_string(),
                            reason: reason.to_string(),
                        }),
                    });
                }
                Err(second) => {
                    return Err(self.refuse_task_provider(second, run_id, task_id, task_title, None))
                }
            }
        }
        Err(self.refuse_task_provider(
            first,
            run_id,
            task_id,
            task_title,
            request.run_provider.as_deref(),
        ))
    }

    /// The provider recorded on a session the runner just opened (`claude-code` for a node
    /// that names none, as the resolver writes it).
    async fn session_provider(&self, session_id: &str) -> String {
        let node = match session_id.parse::<Uuid>() {
            Ok(uuid) => self.graph.get_chat_session(uuid).await.ok().flatten(),
            Err(_) => None,
        };
        node.and_then(|n| n.provider_id)
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| crate::chat::provider::resolver::CLAUDE_CODE.to_string())
    }

    /// Says a refused opening: the stable code of the refusal in the log, in the run's
    /// events and in the error the attempt fails with. The error itself is kept (its
    /// typed cause stays in the chain).
    fn refuse_task_provider(
        &self,
        error: anyhow::Error,
        run_id: Uuid,
        task_id: Uuid,
        task_title: &str,
        provider_hint: Option<&str>,
    ) -> anyhow::Error {
        let failure = crate::chat::provider::errors::classify_open_error(&error, provider_hint);
        let code = failure.as_ref().map_or("open_failed", |f| f.code);
        let provider_id = failure.as_ref().and_then(|f| f.provider_id.clone());
        error!(
            %run_id, %task_id, code, provider = provider_id.as_deref().unwrap_or("-"),
            "no provider can run this task: {error:#}"
        );
        self.emit_event(RunnerEvent::TaskProviderRefused {
            run_id,
            task_id,
            task_title: task_title.to_string(),
            code: code.to_string(),
            provider_id,
        });
        error.context(format!("provider refused ({code})"))
    }

    fn close_attempt(
        &self,
        open: Option<&AgentExecutionNode>,
        status: AgentExecutionStatus,
        cost_usd: Option<f64>,
        duration_secs: Option<f64>,
        report: Option<&TaskExecutionReport>,
    ) {
        let Some(open) = open else {
            return;
        };
        let closed = close_attempt_node(
            open,
            status,
            cost_usd,
            duration_secs,
            report,
            chrono::Utc::now(),
        );
        let graph = self.graph.clone();
        let routing = self.routing.clone();
        tokio::spawn(async move {
            if let Err(e) = graph.update_agent_execution(&closed).await {
                warn!("Failed to update AgentExecution {}: {}", closed.id, e);
            }
            // Close the loop: the arm that was chosen learns how it went.
            if let (Some(routing), Some(decision_id)) = (routing, closed.routing_decision_id) {
                let outcome = crate::runner::routing::outcome_of_attempt(&closed);
                routing.close(graph.as_ref(), decision_id, &outcome).await;
            }
        });
    }

    /// Execute all tasks in a wave in parallel using a JoinSet.
    ///
    /// Each task is spawned as a separate tokio task. Results are collected as
    /// they complete. Budget and cancellation checks happen after each result,
    /// with `join_set.abort_all()` used to stop remaining tasks if needed.
    #[allow(clippy::too_many_arguments)]
    async fn execute_wave(
        &self,
        run_id: Uuid,
        plan_id: Uuid,
        wave: &crate::neo4j::plan::Wave,
        cwd: &str,
        project_slug: Option<&str>,
        project_id: Option<Uuid>,
        continuity_context: &str,
    ) -> Result<WaveResult> {
        use tokio::task::JoinSet;

        let mut wave_result = WaveResult {
            tasks_completed: Vec::new(),
            tasks_failed: Vec::new(),
            wave_cost_usd: 0.0,
            aborted: false,
        };

        // Filter tasks with the shared eligibility rule (runner/eligibility.rs)
        let eligible_tasks = eligible_wave_tasks(wave);

        if eligible_tasks.is_empty() {
            return Ok(wave_result);
        }

        // A restart or a reduced ceiling may leave no budget even before
        // the first attempt of a single-repository wave.
        if self.wave_must_stop(run_id).await? {
            info!("Cancellation or budget breach at wave start — skipping wave");
            wave_result.aborted = true;
            return Ok(wave_result);
        }

        // HEAD before any agent of this wave writes. The last completed task is
        // checked against it, so "the wave produced a commit" survives parallel
        // tasks sharing one branch.
        let wave_base_sha = git::head_sha(cwd).await.unwrap_or_default();

        // Build a map of task_id -> start_time for enricher
        let mut task_start_times: std::collections::HashMap<Uuid, chrono::DateTime<chrono::Utc>> =
            std::collections::HashMap::new();

        let mut join_set: JoinSet<(Uuid, String, Result<TaskExecutionResult>)> = JoinSet::new();

        // Concurrency cap: throttle how many tasks in this wave run their agent
        // session simultaneously. All eligible tasks are still spawned immediately,
        // but each one acquires a permit before doing real work, so at most
        // `max_parallel_tasks` sessions are live at once. `0` = unlimited (legacy).
        let task_semaphore = match self.config.max_parallel_tasks {
            0 => None,
            n => {
                if eligible_tasks.len() > n {
                    info!(
                        "Wave has {} eligible tasks; throttling to {} concurrent (max_parallel_tasks)",
                        eligible_tasks.len(),
                        n
                    );
                }
                Some(std::sync::Arc::new(tokio::sync::Semaphore::new(n)))
            }
        };

        for wave_task in &eligible_tasks {
            let task_id = wave_task.id;
            let task_title = wave_task
                .title
                .clone()
                .unwrap_or_else(|| "untitled".to_string());
            task_start_times.insert(task_id, chrono::Utc::now());

            // Mark the first step of this task as in_progress for live feedback
            if let Ok(steps) = self.graph.get_task_steps(task_id).await {
                if let Some(first_step) = steps
                    .iter()
                    .find(|s| s.status == crate::neo4j::models::StepStatus::Pending)
                {
                    if let Err(e) = self
                        .graph
                        .update_step_status(
                            first_step.id,
                            crate::neo4j::models::StepStatus::InProgress,
                        )
                        .await
                    {
                        warn!(
                            "Failed to mark first step in_progress for task {}: {}",
                            task_id, e
                        );
                    } else {
                        debug!(
                            "Marked step {} as in_progress at task {} launch",
                            first_step.id, task_id
                        );
                        self.emit_step_status_changed(
                            first_step.id,
                            crate::neo4j::models::StepStatus::Pending,
                            crate::neo4j::models::StepStatus::InProgress,
                            task_id,
                            Some(plan_id),
                        );
                    }
                }
            }

            // Pre-validate affected_files before spawning agent (T4)
            if !wave_task.affected_files.is_empty() {
                let (valid, missing) = if self.repositories.is_some() {
                    let missing: Vec<_> = wave_task
                        .affected_files
                        .iter()
                        .filter(|file| !Path::new(cwd).join(file).exists())
                        .cloned()
                        .collect();
                    (missing.len() < wave_task.affected_files.len(), missing)
                } else {
                    validate_affected_files(&wave_task.affected_files, cwd)
                };
                if !valid {
                    warn!(
                        "Task {} ({}) blocked: none of the affected files exist on disk: {:?}",
                        task_id, task_title, missing
                    );
                    self.update_task_status_with_event(task_id, TaskStatus::Blocked)
                        .await?;
                    wave_result.tasks_failed.push((task_id, task_title.clone()));
                    continue;
                }
                if !missing.is_empty() {
                    warn!(
                        "Task {} ({}): some affected files missing (non-fatal): {:?}",
                        task_id, task_title, missing
                    );
                }
            }

            let runner = self.clone();
            let cwd = cwd.to_string();
            let project_slug = project_slug.map(|s| s.to_string());
            let title_clone = task_title.clone();
            let continuity = continuity_context.to_string();
            let task_semaphore = task_semaphore.clone();

            join_set.spawn(async move {
                // Acquire a concurrency permit (held for the whole task) when a cap
                // is configured. Tasks beyond the cap park here until a permit frees.
                let _permit = match task_semaphore {
                    Some(sem) => sem.acquire_owned().await.ok(),
                    None => None,
                };
                let result = runner
                    .execute_task(
                        run_id,
                        plan_id,
                        task_id,
                        &title_clone,
                        &cwd,
                        project_slug.as_deref(),
                        None, // no retry context on first attempt
                        &continuity,
                        1, // first attempt
                    )
                    .await;
                (task_id, title_clone, result)
            });
        }

        // Collect results as they complete
        while let Some(join_result) = join_set.join_next().await {
            let (task_id, task_title, task_result) = match join_result {
                Ok(tuple) => tuple,
                Err(join_error) => {
                    if join_error.is_cancelled() {
                        // Task was aborted via join_set.abort_all() — not a failure
                        info!("A wave task was cancelled via JoinSet abort");
                        continue;
                    }
                    // JoinError from panic — treat as unexpected error
                    error!("A wave task panicked: {}", join_error);
                    continue;
                }
            };

            // Extract session_id from the result (for enricher)
            let task_session_id = task_result.as_ref().ok().and_then(|r| r.session_id());
            let task_start_time = task_start_times
                .get(&task_id)
                .copied()
                .unwrap_or_else(chrono::Utc::now);

            // Extract activated skill IDs and agent execution ID before consuming the result
            let task_activated_skills = task_result
                .as_ref()
                .ok()
                .map(|r| r.activated_skill_ids.clone())
                .unwrap_or_default();

            let task_agent_execution_id = task_result.as_ref().ok().map(|r| r.agent_execution_id);

            // The node opened for this attempt — closed in every branch below.
            let task_agent_execution = task_result
                .as_ref()
                .ok()
                .and_then(|r| r.agent_execution.clone());

            let task_persona_ids = task_result
                .as_ref()
                .ok()
                .map(|r| r.persona_ids.clone())
                .unwrap_or_default();

            // Extract execution report before consuming the result
            let task_report = task_result.as_ref().ok().and_then(|r| r.report.clone());

            match task_result.map(|r| r.result) {
                Ok(TaskResult::Success {
                    duration_secs,
                    cost_usd,
                }) => {
                    self.on_task_completed(
                        run_id,
                        task_id,
                        duration_secs,
                        cost_usd,
                        cost_basis_of(task_agent_execution.as_ref()),
                        Some(cwd),
                    )
                    .await?;
                    wave_result.tasks_completed.push(task_id);
                    wave_result.wave_cost_usd += cost_usd;

                    // Fire-and-forget enrichment (commits, auto-notes, AFFECTS)
                    let enricher = TaskEnricher::new(self.graph.clone());
                    let enrich_plan_id = plan_id;
                    let enrich_project_id = project_id;
                    let enrich_session_id = task_session_id;
                    let enrich_cwd = cwd.to_string();
                    let enrich_start = task_start_time;
                    tokio::spawn(async move {
                        let result = enricher
                            .enrich(
                                task_id,
                                enrich_plan_id,
                                enrich_project_id,
                                enrich_session_id,
                                enrich_start,
                                &enrich_cwd,
                            )
                            .await;
                        info!(
                            "Enricher completed for task {}: {} commits, note={}, {} affects, {} discussed",
                            task_id,
                            result.commits_linked,
                            result.note_created,
                            result.affects_added,
                            result.discussed_added
                        );
                    });

                    // Fire-and-forget: finalize AgentExecution node (success)
                    self.close_attempt(
                        task_agent_execution.as_ref(),
                        AgentExecutionStatus::Completed,
                        Some(cost_usd),
                        Some(duration_secs),
                        task_report.as_ref(),
                    );

                    // Fire-and-forget skill feedback + USED_SKILL relations (success)
                    if !task_activated_skills.is_empty() {
                        let graph = self.graph.clone();
                        let skills = task_activated_skills;
                        let ae_id = task_agent_execution_id;
                        tokio::spawn(async move {
                            record_skill_feedback(
                                graph.clone(),
                                task_id,
                                run_id,
                                skills.clone(),
                                true,
                                cost_usd,
                                duration_secs,
                            )
                            .await;
                            // Create USED_SKILL relations via AgentExecution
                            if let Some(ae_id) = ae_id {
                                for skill_id in &skills {
                                    if let Err(e) = graph
                                        .create_used_skill_relation(ae_id, *skill_id, "success")
                                        .await
                                    {
                                        warn!("Failed to create USED_SKILL relation: {}", e);
                                    }
                                }
                            }
                        });
                    }

                    // Fire-and-forget persona feedback (success)
                    if !task_persona_ids.is_empty() {
                        let graph = self.graph.clone();
                        let pids = task_persona_ids;
                        tokio::spawn(async move {
                            crate::runner::persona::record_persona_feedback(graph, pids, true)
                                .await;
                        });
                    }
                }
                Ok(TaskResult::Failed {
                    reason,
                    attempts: _,
                    cost_usd,
                }) => {
                    // Step coherence check: if all steps are completed despite
                    // a Failed result, auto-complete the task instead of failing it.
                    if let Some(true) = self.check_step_coherence(task_id).await {
                        warn!(
                            "Task {} failed ({}) but all steps are completed — auto-completing",
                            task_id, reason
                        );
                        self.on_task_completed(
                            run_id,
                            task_id,
                            0.0,
                            cost_usd,
                            cost_basis_of(task_agent_execution.as_ref()),
                            Some(cwd),
                        )
                        .await?;
                        wave_result.tasks_completed.push(task_id);
                        wave_result.wave_cost_usd += cost_usd;

                        // The runner counts this attempt as completed: close it so.
                        self.close_attempt(
                            task_agent_execution.as_ref(),
                            AgentExecutionStatus::Completed,
                            Some(cost_usd),
                            None,
                            None,
                        );
                    } else {
                        self.on_task_failed(run_id, plan_id, task_id, &reason, 0.0, cost_usd)
                            .await?;
                        wave_result.tasks_failed.push((task_id, reason));
                        wave_result.wave_cost_usd += cost_usd;

                        // Fire-and-forget: finalize AgentExecution node (failure)
                        self.close_attempt(
                            task_agent_execution.as_ref(),
                            AgentExecutionStatus::Failed,
                            Some(cost_usd),
                            None,
                            None,
                        );

                        // Fire-and-forget skill feedback + USED_SKILL (failure)
                        if !task_activated_skills.is_empty() {
                            let graph = self.graph.clone();
                            let skills = task_activated_skills;
                            let ae_id = task_agent_execution_id;
                            tokio::spawn(async move {
                                record_skill_feedback(
                                    graph.clone(),
                                    task_id,
                                    run_id,
                                    skills.clone(),
                                    false,
                                    cost_usd,
                                    0.0,
                                )
                                .await;
                                if let Some(ae_id) = ae_id {
                                    for skill_id in &skills {
                                        if let Err(e) = graph
                                            .create_used_skill_relation(ae_id, *skill_id, "failure")
                                            .await
                                        {
                                            warn!("Failed to create USED_SKILL relation: {}", e);
                                        }
                                    }
                                }
                            });
                        }

                        // Fire-and-forget persona feedback (failure)
                        if !task_persona_ids.is_empty() {
                            let graph = self.graph.clone();
                            let pids = task_persona_ids;
                            tokio::spawn(async move {
                                crate::runner::persona::record_persona_feedback(graph, pids, false)
                                    .await;
                            });
                        }
                    } // end else (step coherence check)
                }
                Ok(TaskResult::Timeout {
                    duration_secs,
                    cost_usd,
                }) => {
                    // Step coherence check: if all steps completed despite timeout,
                    // auto-complete the task (the agent finished its work but hit the timeout).
                    if let Some(true) = self.check_step_coherence(task_id).await {
                        warn!(
                            "Task {} timed out but all steps are completed — auto-completing",
                            task_id
                        );
                        self.on_task_completed(
                            run_id,
                            task_id,
                            duration_secs,
                            cost_usd,
                            cost_basis_of(task_agent_execution.as_ref()),
                            Some(cwd),
                        )
                        .await?;
                        wave_result.tasks_completed.push(task_id);
                        wave_result.wave_cost_usd += cost_usd;

                        // The runner counts this attempt as completed: close it so.
                        self.close_attempt(
                            task_agent_execution.as_ref(),
                            AgentExecutionStatus::Completed,
                            Some(cost_usd),
                            Some(duration_secs),
                            None,
                        );
                    } else {
                        self.emit_event(RunnerEvent::TaskTimeout {
                            run_id,
                            task_id,
                            task_title: task_title.clone(),
                            duration_secs,
                        });
                        self.on_task_failed(
                            run_id,
                            plan_id,
                            task_id,
                            "Task timeout",
                            duration_secs,
                            cost_usd,
                        )
                        .await?;
                        wave_result
                            .tasks_failed
                            .push((task_id, "Task timeout".to_string()));
                        wave_result.wave_cost_usd += cost_usd;

                        // Fire-and-forget: finalize AgentExecution (timeout)
                        self.close_attempt(
                            task_agent_execution.as_ref(),
                            AgentExecutionStatus::Timeout,
                            Some(cost_usd),
                            Some(duration_secs),
                            None,
                        );

                        // Fire-and-forget skill feedback + USED_SKILL (timeout = failure)
                        if !task_activated_skills.is_empty() {
                            let graph = self.graph.clone();
                            let skills = task_activated_skills;
                            let ae_id = task_agent_execution_id;
                            tokio::spawn(async move {
                                record_skill_feedback(
                                    graph.clone(),
                                    task_id,
                                    run_id,
                                    skills.clone(),
                                    false,
                                    cost_usd,
                                    duration_secs,
                                )
                                .await;
                                if let Some(ae_id) = ae_id {
                                    for skill_id in &skills {
                                        if let Err(e) = graph
                                            .create_used_skill_relation(ae_id, *skill_id, "failure")
                                            .await
                                        {
                                            warn!("Failed to create USED_SKILL relation: {}", e);
                                        }
                                    }
                                }
                            });
                        }

                        // Fire-and-forget persona feedback (timeout = failure)
                        if !task_persona_ids.is_empty() {
                            let graph = self.graph.clone();
                            let pids = task_persona_ids;
                            tokio::spawn(async move {
                                crate::runner::persona::record_persona_feedback(graph, pids, false)
                                    .await;
                            });
                        }
                    } // end else (step coherence check for timeout)
                }
                Ok(TaskResult::BudgetExceeded {
                    cumulated_cost_usd,
                    limit_usd,
                    cumulated_tokens,
                    limit_tokens,
                }) => {
                    self.emit_event(RunnerEvent::BudgetExceeded {
                        run_id,
                        plan_id,
                        cumulated_cost_usd,
                        limit_usd,
                        cumulated_tokens,
                        limit_tokens,
                    });
                    // The agent returned but the run is cut before its work is
                    // judged: neither completed nor failed. The attempt's own
                    // cost is already on the open node.
                    self.close_attempt(
                        task_agent_execution.as_ref(),
                        AgentExecutionStatus::Interrupted,
                        None,
                        None,
                        None,
                    );
                    wave_result.aborted = true;
                    join_set.abort_all();
                    // Drain remaining aborted tasks
                    while join_set.join_next().await.is_some() {}
                    return Ok(wave_result);
                }
                Ok(TaskResult::Blocked { blocked_by }) => {
                    warn!("Task {} blocked by {:?}", task_id, blocked_by);
                    self.close_attempt(
                        task_agent_execution.as_ref(),
                        AgentExecutionStatus::Failed,
                        None,
                        None,
                        None,
                    );

                    // Extract session_id and remove agent from active_agents
                    let agent_session_id = {
                        let mut global = RUNNER_STATE.write().await;
                        let sid = global
                            .as_ref()
                            .and_then(|s| s.get_agent(&task_id))
                            .and_then(|a| a.session_id);
                        if let Some(ref mut s) = *global {
                            s.remove_agent(&task_id);
                        }
                        sid
                    };

                    let _ = self
                        .update_task_status_with_event(task_id, TaskStatus::Blocked)
                        .await;

                    // Close the agent's chat session (fire-and-forget)
                    if let Some(sid) = agent_session_id {
                        let chat_manager = self.chat_manager.clone();
                        tokio::spawn(async move {
                            let sid_str = sid.to_string();
                            if let Err(e) = chat_manager.close_session(&sid_str).await {
                                warn!(
                                    "Failed to close agent session {} after task blocked: {}",
                                    sid_str, e
                                );
                            } else {
                                debug!(
                                    "Closed agent session {} after task {} blocked",
                                    sid_str, task_id
                                );
                            }
                        });
                    }
                }
                Err(e) => {
                    error!("Task {} execution error: {}", task_id, e);
                    self.on_task_failed(run_id, plan_id, task_id, &e.to_string(), 0.0, 0.0)
                        .await?;
                    wave_result.tasks_failed.push((task_id, e.to_string()));
                }
            }

            // Budget check after each agent result
            {
                let global = RUNNER_STATE.read().await;
                if let Some(ref s) = *global {
                    if s.budget_breach(&self.run_budget()).is_some() {
                        wave_result.aborted = true;
                        drop(global);
                        join_set.abort_all();
                        while join_set.join_next().await.is_some() {}
                        return Ok(wave_result);
                    }
                }
            }

            // Cancel check after each agent result
            if self.cancel.load(Ordering::SeqCst) {
                info!("Runner cancelled during wave execution");
                wave_result.aborted = true;
                join_set.abort_all();
                // Also close any active agent sessions so Claude Code subprocesses stop
                {
                    let global = RUNNER_STATE.read().await;
                    if let Some(ref s) = *global {
                        let session_ids: Vec<Uuid> = s
                            .active_agents
                            .iter()
                            .filter(|a| {
                                matches!(a.status, TaskRunStatus::Running | TaskRunStatus::Spawning)
                            })
                            .filter_map(|a| a.session_id)
                            .collect();
                        drop(global);
                        Self::close_agent_sessions(&self.chat_manager, &session_ids).await;
                    }
                }
                while join_set.join_next().await.is_some() {}
                return Ok(wave_result);
            }
        }

        // =====================================================================
        // Verification — before the retry loop, so a failure is retried
        // =====================================================================
        // A task whose agent reported success is not done until its work is
        // checked. Verifying here (and not after the retries, as before) means
        // a failed verification takes the same path as a failed agent run: one
        // retry with the reasons as context, then `Failed`.
        self.verify_wave_tasks(
            run_id,
            plan_id,
            cwd,
            &wave_base_sha,
            &mut wave_result,
            VerifyPass::BeforeRetry,
        )
        .await?;

        // =====================================================================
        // Retry loop — sequentially retry failed tasks with error context
        // =====================================================================
        if !wave_result.tasks_failed.is_empty()
            && self.config.max_retries > 0
            && !wave_result.aborted
        {
            // Build title lookup from wave tasks
            let title_map: std::collections::HashMap<Uuid, String> = wave
                .tasks
                .iter()
                .map(|t| {
                    (
                        t.id,
                        t.title.clone().unwrap_or_else(|| "untitled".to_string()),
                    )
                })
                .collect();

            // Collect retryable tasks (those where on_task_failed returned true / status is Pending)
            let retryable: Vec<(Uuid, String)> = {
                let global = RUNNER_STATE.read().await;
                wave_result
                    .tasks_failed
                    .iter()
                    .filter(|(tid, _)| {
                        // Eligible if retry_count <= max_retries (on_task_failed already incremented)
                        global
                            .as_ref()
                            .map(|s| {
                                let count = s.retry_counts.get(tid).copied().unwrap_or(0);
                                count <= self.config.max_retries
                            })
                            .unwrap_or(false)
                    })
                    .cloned()
                    .collect()
            };

            for (task_id, failure_reason) in &retryable {
                // Check cancellation before each retry
                if self.cancel.load(Ordering::SeqCst) {
                    info!("Runner cancelled, skipping remaining retries");
                    break;
                }

                // Check budget before retry
                {
                    let global = RUNNER_STATE.read().await;
                    if let Some(ref s) = *global {
                        if s.budget_breach(&self.run_budget()).is_some() {
                            info!("Budget exceeded, skipping remaining retries");
                            break;
                        }
                    }
                }

                let task_title = title_map
                    .get(task_id)
                    .cloned()
                    .unwrap_or_else(|| "untitled".to_string());

                let retry_count = {
                    let global = RUNNER_STATE.read().await;
                    global
                        .as_ref()
                        .and_then(|s| s.retry_counts.get(task_id).copied())
                        .unwrap_or(1)
                };

                info!(
                    "Retrying task {} ({}) — attempt {}/{}",
                    task_id, task_title, retry_count, self.config.max_retries
                );

                // Build retry context from failure reason
                let retry_context = format!(
                    "Attempt {attempt} failed with error:\n```\n{reason}\n```\n\
                     Analyze the root cause carefully before retrying. \
                     Do NOT repeat the same approach — adapt your strategy.",
                    attempt = retry_count,
                    reason = failure_reason,
                );

                // Execute the retry
                let retry_result = self
                    .execute_task(
                        run_id,
                        plan_id,
                        *task_id,
                        &task_title,
                        cwd,
                        project_slug,
                        Some(retry_context),
                        continuity_context,
                        retry_count + 1, // attempt 1 was the first pass
                    )
                    .await;

                // Close this attempt's AgentExecution whatever its outcome: a
                // retry opens its own node, which used to stay `running`.
                if let Ok(ref exec) = retry_result {
                    let (status, attempt_cost, attempt_duration) = attempt_outcome(&exec.result);
                    self.close_attempt(
                        exec.agent_execution.as_ref(),
                        status,
                        attempt_cost,
                        attempt_duration,
                        exec.report.as_ref(),
                    );
                }

                match retry_result {
                    Ok(exec_result) => match exec_result.result {
                        TaskResult::Success {
                            duration_secs,
                            cost_usd,
                        } => {
                            info!(
                                "Retry succeeded for task {} ({}) in {:.1}s",
                                task_id, task_title, duration_secs
                            );
                            self.on_task_completed(
                                run_id,
                                *task_id,
                                duration_secs,
                                cost_usd,
                                cost_basis_of(exec_result.agent_execution.as_ref()),
                                Some(cwd),
                            )
                            .await?;
                            // Move from failed to completed
                            wave_result.tasks_failed.retain(|(tid, _)| tid != task_id);
                            wave_result.tasks_completed.push(*task_id);
                            wave_result.wave_cost_usd += cost_usd;

                            // Fire-and-forget enrichment for retry success
                            let enricher = TaskEnricher::new(self.graph.clone());
                            let enrich_plan_id = plan_id;
                            let enrich_project_id = project_id;
                            let enrich_session_id = exec_result.session_id();
                            let enrich_cwd = cwd.to_string();
                            let enrich_start = chrono::Utc::now();
                            let retry_task_id = *task_id;
                            tokio::spawn(async move {
                                let result = enricher
                                    .enrich(
                                        retry_task_id,
                                        enrich_plan_id,
                                        enrich_project_id,
                                        enrich_session_id,
                                        enrich_start,
                                        &enrich_cwd,
                                    )
                                    .await;
                                info!(
                                    "Enricher (retry) completed for task {}: {} commits, note={}, {} affects",
                                    retry_task_id,
                                    result.commits_linked,
                                    result.note_created,
                                    result.affects_added
                                );
                            });
                        }
                        TaskResult::Failed {
                            reason,
                            attempts: _,
                            cost_usd,
                        } => {
                            warn!(
                                "Retry failed again for task {} ({}): {}",
                                task_id, task_title, reason
                            );
                            // Update the failure reason in wave_result
                            if let Some(entry) = wave_result
                                .tasks_failed
                                .iter_mut()
                                .find(|(tid, _)| tid == task_id)
                            {
                                entry.1 = format!("retry failed: {}", reason);
                            }
                            wave_result.wave_cost_usd += cost_usd;
                            // Mark definitively failed
                            self.update_task_status_with_event(*task_id, TaskStatus::Failed)
                                .await?;
                            {
                                let mut global = RUNNER_STATE.write().await;
                                if let Some(ref mut s) = *global {
                                    s.mark_task_failed(*task_id);
                                    self.graph.update_plan_run(s).await?;
                                }
                            }
                            // Create gotcha note for future learning
                            self.create_failure_gotcha(
                                *task_id,
                                &task_title,
                                &reason,
                                retry_count,
                                project_id,
                            )
                            .await;
                        }
                        other => {
                            warn!(
                                "Retry for task {} returned unexpected result: {:?}",
                                task_id, other
                            );
                        }
                    },
                    Err(e) => {
                        error!("Retry execution error for task {}: {}", task_id, e);
                        // Mark definitively failed
                        self.update_task_status_with_event(*task_id, TaskStatus::Failed)
                            .await?;
                        {
                            let mut global = RUNNER_STATE.write().await;
                            if let Some(ref mut s) = *global {
                                s.mark_task_failed(*task_id);
                                self.graph.update_plan_run(s).await?;
                            }
                        }
                        // Create gotcha note for future learning
                        self.create_failure_gotcha(
                            *task_id,
                            &task_title,
                            &e.to_string(),
                            retry_count,
                            project_id,
                        )
                        .await;
                    }
                }
            }
        }

        // =====================================================================
        // Post-wave watchdog: detect orphaned agents and step-complete tasks
        // =====================================================================
        // After all JoinSet results and retries, check for tasks that have all
        // steps completed but were never marked as completed (phantom agents).
        // This catches the edge case where an agent finishes its work but the
        // Result event was lost or the agent panicked after completing steps.
        {
            let orphan_task_ids: Vec<(Uuid, String)> = {
                let global = RUNNER_STATE.read().await;
                global
                    .as_ref()
                    .map(|s| {
                        s.active_agents
                            .iter()
                            .filter(|a| {
                                self.repositories.is_none()
                                    || wave.tasks.iter().any(|t| t.id == a.task_id)
                            })
                            .map(|a| (a.task_id, a.task_title.clone()))
                            .collect()
                    })
                    .unwrap_or_default()
            };

            for (orphan_id, orphan_title) in &orphan_task_ids {
                // Skip tasks already in completed/failed lists
                if wave_result.tasks_completed.contains(orphan_id)
                    || wave_result
                        .tasks_failed
                        .iter()
                        .any(|(id, _)| id == orphan_id)
                {
                    continue;
                }

                if let Some(true) = self.check_step_coherence(*orphan_id).await {
                    warn!(
                        "Post-wave watchdog: task {} ({}) has all steps completed but agent still active — auto-completing",
                        orphan_id, orphan_title
                    );
                    self.on_task_completed(run_id, *orphan_id, 0.0, 0.0, None, Some(cwd))
                        .await?;
                    wave_result.tasks_completed.push(*orphan_id);
                } else {
                    // Agent is truly orphaned (steps not all done) — mark as failed and clean up.
                    // Without this, the task stays in_progress forever after the run completes.
                    warn!(
                        "Post-wave watchdog: task {} ({}) has orphaned agent with incomplete steps — marking failed",
                        orphan_id, orphan_title
                    );
                    self.on_task_failed(
                        run_id,
                        plan_id,
                        *orphan_id,
                        "Post-wave watchdog: agent orphaned with incomplete steps after all retries",
                        0.0,
                        0.0,
                    )
                    .await?;
                    wave_result
                        .tasks_failed
                        .push((*orphan_id, "orphaned agent".to_string()));
                }
            }
        }

        // =====================================================================
        // Verification — after the retries, where a failure is final
        // =====================================================================
        self.verify_wave_tasks(
            run_id,
            plan_id,
            cwd,
            &wave_base_sha,
            &mut wave_result,
            VerifyPass::AfterRetry,
        )
        .await?;

        Ok(wave_result)
    }

    /// The `AgentExecution` of the latest attempt of each task in this run.
    ///
    /// Verification lands on the attempt it judges. The node is created at
    /// launch, but verification runs once the attempt has closed, so it is
    /// looked up rather than carried around.
    async fn latest_attempt_ids(&self, run_id: Uuid) -> std::collections::HashMap<Uuid, Uuid> {
        match self.graph.get_agent_executions_for_run(run_id).await {
            Ok(executions) => {
                let mut latest: std::collections::HashMap<Uuid, (u32, Uuid)> =
                    std::collections::HashMap::new();
                for execution in executions {
                    let entry = latest
                        .entry(execution.task_id)
                        .or_insert((execution.attempt, execution.id));
                    if execution.attempt >= entry.0 {
                        *entry = (execution.attempt, execution.id);
                    }
                }
                latest
                    .into_iter()
                    .map(|(task_id, (_, execution_id))| (task_id, execution_id))
                    .collect()
            }
            Err(e) => {
                warn!(
                    "Could not list the AgentExecutions of run {}: {}",
                    run_id, e
                );
                std::collections::HashMap::new()
            }
        }
    }

    /// Verify the tasks this wave counts as completed, and record every check.
    ///
    /// Runs twice per wave: before the retry loop (`VerifyPass::BeforeRetry`),
    /// so a task that does not verify is retried with the reasons as context,
    /// and once more after it (`VerifyPass::AfterRetry`), so a retry that
    /// "succeeds" without fixing anything is still judged and fails for good.
    ///
    /// The project-wide checks (build, tests, git sanity, "the wave produced a
    /// commit") run once per wave, on the last completed task: they judge the
    /// working tree, not one task. The per-task checks (steps) run for every
    /// task, which is what names the task that failed.
    ///
    /// The per-check result is written into the `verification_json` of the
    /// attempt it judges: the shape `runner::routing::verification_passed`
    /// reads, so a task that failed on one check is readable after the run.
    async fn verify_wave_tasks(
        &self,
        run_id: Uuid,
        plan_id: Uuid,
        cwd: &str,
        wave_base_sha: &str,
        wave_result: &mut WaveResult,
        pass: VerifyPass,
    ) -> Result<()> {
        if wave_result.tasks_completed.is_empty() {
            return Ok(());
        }

        let attempts = self.latest_attempt_ids(run_id).await;
        let completed = wave_result.tasks_completed.clone();
        // The session of each attempt, for the synaptic layer's reward (T8): read
        // only when the layer runs for some project.
        let attempt_sessions: std::collections::HashMap<Uuid, Uuid> =
            if crate::neurons::synaptic_shadow::SynapticLayerFlags::global().any_enabled() {
                self.graph
                    .get_agent_executions_for_run(run_id)
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|ae| Some((ae.id, ae.session_id?)))
                    .collect()
            } else {
                std::collections::HashMap::new()
            };
        let mut failed: Vec<(Uuid, String)> = Vec::new();

        for (position, task_id) in completed.iter().enumerate() {
            let is_last = position + 1 == completed.len();
            let build_check = is_last && self.config.build_check;
            let test_runner = is_last && self.config.test_runner;

            let verifier = if is_last && !wave_base_sha.is_empty() {
                TaskVerifier::with_base_commit(
                    self.graph.clone(),
                    build_check,
                    test_runner,
                    wave_base_sha.to_string(),
                )
            } else {
                TaskVerifier::new(self.graph.clone(), build_check, test_runner)
            };

            let report = verifier.verify_report(*task_id, cwd).await;
            let json = report.to_json();

            match attempts.get(task_id) {
                Some(execution_id) => {
                    if let Err(e) = self
                        .graph
                        .record_agent_execution_verification(*execution_id, &json)
                        .await
                    {
                        warn!(
                            "Failed to record the verification of task {} on execution {}: {}",
                            task_id, execution_id, e
                        );
                    }
                    // The verdict as `verification_json` records it: an unknown
                    // shape is no signal.
                    if let (Some(session_id), Some(passed)) = (
                        attempt_sessions.get(execution_id),
                        crate::runner::routing::verification_passed(Some(&json)),
                    ) {
                        crate::neurons::synaptic_shadow::spawn_verification_reward(
                            self.graph.clone(),
                            *session_id,
                            passed,
                        );
                    }
                }
                None => warn!(
                    "No AgentExecution to record the verification of task {}: {}",
                    task_id, json
                ),
            }

            if report.is_pass() {
                continue;
            }

            let reason = format!("Verification failed:\n- {}", report.failures().join("\n- "));
            warn!(
                "Task {} failed verification ({:?}): {}",
                task_id, pass, reason
            );
            failed.push((*task_id, reason));
        }

        for (task_id, reason) in failed {
            wave_result.tasks_completed.retain(|id| *id != task_id);
            match pass {
                // Same path as a task whose agent failed: retryable while
                // retries remain, `Failed` once they are exhausted.
                VerifyPass::BeforeRetry => {
                    self.on_task_failed(run_id, plan_id, task_id, &reason, 0.0, 0.0)
                        .await?;
                }
                // No retry loop is left: sending the task back to Pending
                // would strand it there while still counting as completed.
                VerifyPass::AfterRetry => {
                    self.fail_task_definitively(run_id, task_id, &reason, 0)
                        .await?;
                }
            }
            wave_result.tasks_failed.push((task_id, reason));
        }

        Ok(())
    }

    /// The files that a task names: as an agent finds them from the directory that it works in, and where the graph has
    /// them. When the graph cannot be asked, as the task names them.
    async fn files_of(&self, names: Vec<String>, plan_id: Uuid) -> (Vec<String>, Vec<String>) {
        let known = &self.context_builder;
        let found = async {
            let projects = known.projects_of(plan_id).await?;
            let files = known.files_named(&names, &projects).await?;
            let directories = directories(&projects);
            let of_the_agent = |file: &NamedFile| {
                crate::plan::models::from_its_directory(&file.path, &directories).to_string()
            };
            let told: Vec<String> = files.iter().map(of_the_agent).collect();
            anyhow::Ok((told, files.into_iter().map(|file| file.path).collect()))
        };
        found.await.unwrap_or_else(|error| {
            warn!("The files of the task are told as it names them: {error:#}");
            (names.clone(), names.clone())
        })
    }

    /// Check assignment, authorization, checkout identity and branch on every attempt.
    async fn check_task_execution_place(
        &self,
        plan_id: Uuid,
        task_id: Uuid,
        cwd: &str,
        project_slug: Option<&str>,
    ) -> Result<()> {
        if let Some((run, routes)) = &self.repositories {
            let repo = routes.checkout(routes.project(task_id)?)?;
            if cwd != repo.cwd()? || project_slug != Some(repo.slug.as_str()) {
                return Err(anyhow!("wrong checkout or project for task {task_id}"));
            }
            return routes
                .check_task(
                    self.graph.as_ref(),
                    *run,
                    plan_id,
                    task_id,
                    self.user_claims.as_ref(),
                )
                .await;
        }
        let explicit = self.graph.get_task_execution_project(task_id).await?;
        let members = self.graph.list_plan_project_slugs(plan_id).await?;
        if explicit.is_none() && members.len() <= 1 {
            return Ok(());
        }
        let project = self
            .graph
            .get_project_for_task(task_id)
            .await?
            .ok_or_else(|| anyhow!("Task {task_id} has no execution project"))?;
        let target = std::fs::canonicalize(&project.root_path);
        let provided = std::fs::canonicalize(cwd);
        let matches = match (target, provided) {
            (Ok(target), Ok(provided)) => target == provided && !project.root_path.is_empty(),
            _ => false,
        };
        if !matches || project_slug.is_some_and(|slug| slug != project.slug) {
            return Err(anyhow!(
                "Task {task_id} targets {}; multi-repository run requires project-aware scheduling",
                project.slug
            ));
        }
        Ok(())
    }

    /// Execute a single task by spawning a Claude Code agent.
    #[allow(clippy::too_many_arguments)]
    async fn execute_task(
        &self,
        run_id: Uuid,
        plan_id: Uuid,
        task_id: Uuid,
        task_title: &str,
        cwd: &str,
        project_slug: Option<&str>,
        retry_context: Option<String>,
        continuity_context: &str,
        attempt: u32,
    ) -> Result<TaskExecutionResult> {
        if retry_context.is_some() {
            info!(
                "Retrying task {}: {} (with error context)",
                task_id, task_title
            );
        } else {
            info!("Executing task {}: {}", task_id, task_title);
        }

        self.check_task_execution_place(plan_id, task_id, cwd, project_slug)
            .await?;

        // Update global state — register active agent and persist to Neo4j
        {
            let mut global = RUNNER_STATE.write().await;
            if let Some(ref mut s) = *global {
                s.add_agent(ActiveAgent::new(task_id, task_title.to_string()));
                if let Err(e) = self.graph.update_plan_run(s).await {
                    warn!("Failed to persist agent spawn to Neo4j: {}", e);
                }
            }
        }

        // Mark task as in_progress (with CrudEvent for WebSocket)
        self.update_task_status_with_event(task_id, TaskStatus::InProgress)
            .await?;
        // A reassignment could have arrived while the task was still pending.
        // Setters reject running tasks, so re-check before opening a provider.
        self.check_task_execution_place(plan_id, task_id, cwd, project_slug)
            .await?;

        // Get current wave number
        let wave_number = {
            let global = RUNNER_STATE.read().await;
            global.as_ref().map(|s| s.current_wave).unwrap_or(0)
        };

        self.emit_event(RunnerEvent::TaskStarted {
            run_id,
            task_id,
            task_title: task_title.to_string(),
            wave_number,
        });

        // --- Step 1: Profile the task ---
        let task_node = self.graph.get_task(task_id).await?;
        let steps = self.graph.get_task_steps(task_id).await.unwrap_or_default();
        let task_profile = task_node
            .as_ref()
            .map(|t| profile_task(t, steps.len()))
            .unwrap_or_else(|| {
                profile_task(
                    &crate::neo4j::models::TaskNode {
                        id: task_id,
                        title: Some(task_title.to_string()),
                        description: String::new(),
                        status: crate::neo4j::models::TaskStatus::InProgress,
                        assigned_to: None,
                        interrupted_at: None,
                        interrupted_reason: None,
                        priority: None,
                        tags: vec![],
                        acceptance_criteria: vec![],
                        affected_files: vec![],
                        estimated_complexity: None,
                        due_date: None,
                        estimated_minutes: None,
                        actual_complexity: None,
                        created_at: chrono::Utc::now(),
                        updated_at: None,
                        started_at: None,
                        completed_at: None,
                        frustration_score: 0.0,
                        execution_context: None,
                        persona: None,
                        prompt_cache: None,
                    },
                    0,
                )
            });
        info!(
            task_id = %task_id,
            complexity = %task_profile.complexity,
            timeout_secs = task_profile.timeout_secs,
            max_cost_usd = task_profile.max_cost_usd,
            "Task profiled"
        );

        // --- Step 2: Resolve project once (reused for skills + scaffolding) ---
        let project_node = if let Some(slug) = &project_slug {
            self.graph.get_project_by_slug(slug).await.ok().flatten()
        } else {
            None
        };
        let project_id_for_skills = project_node.as_ref().map(|p| p.id);

        let skill_activation =
            if let (Some(pid), Some(ref tn)) = (project_id_for_skills, &task_node) {
                activate_skills_for_task(self.graph.as_ref(), pid, tn).await
            } else {
                None
            };

        let activated_skill_ids = skill_activation
            .as_ref()
            .map(|sa| sa.activated_skill_ids.clone())
            .unwrap_or_default();

        let skill_context = skill_activation
            .map(|sa| sa.context_text)
            .filter(|s| !s.is_empty());

        // --- Step 2b: Load PersonaStack ---
        let persona_stack = if let (Some(pid), Some(ref tn)) = (project_id_for_skills, &task_node) {
            crate::runner::persona::load_persona_stack(self.graph.as_ref(), tn, pid, &steps).await
        } else {
            None
        };

        let persona_ids_for_feedback: Vec<Uuid> = persona_stack
            .as_ref()
            .map(|ps| ps.entries().iter().map(|e| e.persona_id).collect())
            .unwrap_or_default();

        let persona_context = persona_stack
            .as_ref()
            .map(|ps| ps.render_for_prompt(ps.max_context_tokens))
            .filter(|s| !s.is_empty());

        // What is known of the task now, and not when somebody prepared it: a constraint or a decision may have come since.
        let context = self.context_builder.build_context(task_id, plan_id).await?;
        let mut prompt = crate::orchestrator::brief::of(&context).build();
        let names = task_node
            .as_ref()
            .map(|t| t.affected_files.clone())
            .unwrap_or_default();
        let (affected_files, in_the_graph) = if let Some((_, routes)) = &self.repositories {
            prompt.push_str("\nWork only in this linked checkout. Commit locally. Do not push, merge, open a pull request, change branches or publish artifacts.\n");
            routes.checkout(routes.project(task_id)?)?.files(&names)?
        } else {
            self.files_of(names, plan_id).await
        };

        // Build dynamic runner constraints with git branch, wave info, skills, and profile
        let git_branch = git::current_branch(cwd).await.unwrap_or_default();
        // HEAD of the working directory when this attempt starts (A22 record).
        let base_sha = git::head_sha(cwd).await.ok();
        let task_tags = task_node
            .as_ref()
            .map(|t| t.tags.clone())
            .unwrap_or_default();
        let frustration_level = task_node
            .as_ref()
            .map(|t| t.frustration_score)
            .unwrap_or(0.0);
        // Resolve scaffolding level from project (best effort, default L0)
        let scaffolding_level = if let Some(ref project) = project_node {
            self.graph
                .compute_scaffolding_level(project.id, project.scaffolding_override)
                .await
                .map(|l| l.level)
                .unwrap_or(0)
        } else {
            0
        };

        // Build RunnerContext — behavioral constraints now go into the SYSTEM PROMPT
        // (via create_session), not the user message. This prevents the generic PO
        // system prompt from conflicting with runner execution instructions.
        let runner_context = crate::chat::types::RunnerContext {
            git_branch,
            task_tags,
            affected_files,
            forbidden_files: vec![], // populated by execute_wave for parallel tasks
            skill_context,
            frustration_level,
            wave_number,
            parallel_agents: 1, // default, overridden by execute_wave
            scaffolding_level,
        };

        // --- Step 2b.4: Inject continuity context from previous waves ---
        // (still in user message — this is task-specific, not behavioral)
        if !continuity_context.is_empty() {
            prompt.push_str(continuity_context);
        }

        // --- Step 2b.5: Pre-read affected files so the agent has immediate context ---
        let file_contents = crate::orchestrator::context::pre_read_affected_files(
            cwd,
            &runner_context.affected_files,
            5,
            200,
        )
        .await;
        if !file_contents.is_empty() {
            prompt.push('\n');
            prompt.push_str(&file_contents);
        }

        // --- Step 2b.6: Inject retry context if this is a retry ---
        if let Some(ref ctx) = retry_context {
            prompt.push_str(&format!(
                "\n## ⚠️ Previous Attempt Failed\n\
                 This is a retry. The previous attempt failed with the following context:\n\n\
                 {}\n\n\
                 **Instructions for retry:**\n\
                 - Analyze the error carefully before starting\n\
                 - Try a DIFFERENT approach than the one that failed\n\
                 - If the error was a compilation issue, check types and imports first\n\
                 - If the error was a test failure, read the test expectations carefully\n",
                ctx
            ));
        }

        // --- Step 2c: Inject persona context ---
        if let Some(ref pc) = persona_context {
            let told = untrusted::wrap_graph(pc, "persona", project_slug);
            prompt.push_str(&format!("\n## Persona Context\n{told}\n"));
        }

        // --- Step 2e: Inject learned reflexes (scars, co-change, episode recall) ---
        if let Some(pid) = project_id_for_skills {
            let ref_ctx = crate::reflex::RefContext {
                affected_files: in_the_graph,
                task_title: Some(task_title.to_string()),
                step_description: None,
                embedding: None,
                project_id: pid,
            };
            let engine = crate::reflex::ReflexEngine::new(self.graph.clone());
            let suggestions = engine.suggest(&ref_ctx).await;
            let reflex_block = crate::reflex::ReflexEngine::format_markdown(&suggestions);
            if !reflex_block.is_empty() {
                let told = untrusted::wrap_graph(&reflex_block, "reflex", project_slug);
                prompt.push_str(&format!("\n## Learned Reflexes\n{told}\n"));
            }
        }

        // --- Step 3: Inject complexity directive ---
        prompt.push_str(&format!(
            "\n## Cognitive Profile: {}\n{}\n",
            task_profile.complexity,
            complexity_directive(task_profile.complexity)
        ));

        // --- Step 3b: Prepend runner behavioral instructions into the user message ---
        // The --system-prompt CLI flag is ignored in interactive mode (--input-format stream-json).
        // To ensure the agent receives the autonomous execution instructions, we prepend them
        // directly into the user message. This is the ONLY reliable way to reach the agent.
        {
            let mut prompt_ctx = runner_context.to_prompt_context();
            prompt_ctx.scaffolding_level = 0; // Force FULL runner prompt — higher levels produce minimal instructions that agents dismiss
            let runner_instructions =
                crate::runner::prompt::build_runner_system_prompt(&prompt_ctx);
            let mut full_prompt =
                String::with_capacity(runner_instructions.len() + prompt.len() + 2);
            full_prompt.push_str(&runner_instructions);
            full_prompt.push_str("\n---\n\n");
            full_prompt.push_str(&prompt);
            prompt = full_prompt;
            // Said once, wherever the first container is.
            let said = prompt.contains(untrusted::UNTRUSTED_PREAMBLE);
            if untrusted::contains_container(&prompt) && !said {
                prompt.push_str(&format!("\n\n{}\n", untrusted::UNTRUSTED_PREAMBLE));
            }
        }

        // Spawn agent: create_session → subscribe → send_message → listen
        let task_context_str = task_node
            .as_ref()
            .map(|t| {
                if t.description.is_empty() {
                    t.title.clone().unwrap_or_default()
                } else {
                    t.description.clone()
                }
            })
            .unwrap_or_default();
        // The model alias set on the task (A16 level "task"); a read that fails
        // is "no alias", never a stop.
        let task_alias = self
            .graph
            .get_llm_setting(&format!("task:{task_id}"), "model_alias")
            .await
            .ok()
            .flatten()
            .filter(|a| !a.is_empty());
        // The preference of the persona the task names (A16 level "persona"). A
        // persona that names no model leaves the choice to the router.
        let persona_alias = match task_node.as_ref().and_then(|t| t.persona.as_deref()) {
            Some(persona) => {
                crate::runner::routing::persona_preference(
                    self.graph.as_ref(),
                    project_id_for_skills,
                    persona,
                )
                .await
            }
            None => None,
        };
        // Cognitive routing (B-R7): decide BEFORE the request is built. The
        // decision only travels as an id; provider and model stay untouched and
        // the resolver turns an applied decision into the project_rule slot.
        let task_class = attempt_task_class(task_profile.complexity, attempt);
        let routing_decision_id = match &self.routing {
            Some(routing) => {
                let hints = ContextHints {
                    budget_remaining_usd: self.remaining_marginal_budget().await,
                    ..ContextHints::default()
                };
                let signature = match task_node.as_ref() {
                    Some(node) => {
                        TaskSignature::from_task(node, steps.len(), attempt, project_slug, hints)
                    }
                    None => TaskSignature::from_delegation(
                        Some(&task_profile.complexity.to_string()),
                        None,
                        attempt,
                        project_slug,
                        hints,
                    ),
                };
                // A choice somebody already made is never substituted.
                let explicit = task_alias.is_some()
                    || self.run_provider.is_some()
                    || self.run_model.is_some()
                    || persona_alias.is_some();
                routing
                    .decide(
                        self.graph.as_ref(),
                        signature,
                        crate::runner::routing::slot_for(explicit),
                        Some(task_id),
                        Some(run_id),
                    )
                    .await
                    .map(|decision| decision.id)
            }
            None => None,
        };
        let request = ChatRequest {
            effort: None,
            file_scope_lifted: false,
            access: None,
            routing_pool: None,
            routing_mode: None,
            attachments: Vec::new(),
            refs: Vec::new(),
            message: prompt, // Send the full prompt directly in create_session — avoids the ghost empty message at seq 1
            session_id: None,
            cwd: cwd.to_string(),
            project_slug: project_slug.map(|s| s.to_string()),
            model: None,
            provider: None,
            task_alias: task_alias.clone(),
            persona_alias: persona_alias.clone(),
            run_provider: self.run_provider.clone(),
            run_model: self.run_model.clone(),
            max_tokens: self.run_max_tokens,
            max_cost_usd: None,
            task_class: Some(task_class.clone()),
            permission_mode: Some(if self.repositories.is_some() {
                "acceptEdits".to_string()
            } else {
                "bypassPermissions".to_string()
            }),
            add_dirs: None,
            workspace_slug: None,
            user_claims: Some(self.claims_for_agent(run_id, plan_id).await),
            spawned_by: Some(
                serde_json::json!({
                    "type": "runner",
                    "run_id": run_id.to_string(),
                    "plan_id": plan_id.to_string(),
                    "task_id": task_id.to_string(),
                    "scaffolding_level": scaffolding_level,
                })
                .to_string(),
            ),
            task_context: Some(task_context_str),
            subagent_type: None,
            route_auto: false,
            scaffolding_override: None,
            runner_context: Some(runner_context),
            routing_decision_id,
            denied_tools: vec![],
        };
        // What the runner asks for (None = provider default). When it named no
        // model, the one the resolver picked (alias, policy, auto) is read back
        // from the session below.
        let named_model = request.model.clone().or_else(|| request.run_model.clone());

        #[cfg(test)]
        self.request_spy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(request.clone());

        if self.repositories.is_some() {
            self.check_task_execution_place(plan_id, task_id, cwd, project_slug)
                .await?;
        }
        let spawning_timeout = Duration::from_secs(self.config.spawning_timeout_secs);
        let opened = match tokio::time::timeout(
            spawning_timeout,
            self.open_task_session(&request, run_id, task_id, task_title),
        )
        .await
        {
            Ok(Ok(opened)) => opened,
            Ok(Err(e)) => {
                // The opening was refused (not a timeout): said explicitly by
                // `open_task_session`, never replaced by another provider here.
                return Err(e);
            }
            Err(_elapsed) => {
                // Spawning timed out — create_session() hung
                warn!(
                    "Task {} — create_session() timed out after {}s",
                    task_id, self.config.spawning_timeout_secs
                );
                self.emit_event(RunnerEvent::TaskSpawningTimeout {
                    run_id,
                    task_id,
                    task_title: task_title.to_string(),
                    timeout_secs: self.config.spawning_timeout_secs,
                });
                // Transition agent status: Spawning → Timeout
                {
                    let mut global = RUNNER_STATE.write().await;
                    if let Some(ref mut s) = *global {
                        s.update_agent_status(&task_id, TaskRunStatus::Timeout);
                    }
                }
                let result = TaskResult::Failed {
                    reason: format!(
                        "Agent spawning timed out after {}s — create_session() did not respond",
                        self.config.spawning_timeout_secs
                    ),
                    attempts: 0,
                    cost_usd: 0.0,
                };
                self.finalize_steps(task_id, &result, cwd).await;
                return Ok(TaskExecutionResult {
                    result,
                    session_id: None,
                    activated_skill_ids: activated_skill_ids.clone(),
                    persona_ids: persona_ids_for_feedback.clone(),
                    agent_execution_id: Uuid::new_v4(),
                    agent_execution: None, // no session, no node to close
                    report: None,
                });
            }
        };
        let OpenedTaskSession { session, fallback } = opened;
        let session_id = session.session_id.clone();
        let session_uuid = session_id.parse::<Uuid>().ok();

        // Transition agent status: Spawning → Running (session is now live)
        {
            let mut global = RUNNER_STATE.write().await;
            if let Some(ref mut s) = *global {
                s.update_agent_status(&task_id, TaskRunStatus::Running);
                s.set_agent_session(&task_id, session_uuid);
                if let Err(e) = self.graph.update_plan_run(s).await {
                    warn!("Failed to persist agent running status to Neo4j: {}", e);
                }
            }
        }

        // Create an AgentExecution ID for this task
        let agent_execution_id = Uuid::new_v4();
        let persona_str = persona_stack
            .as_ref()
            .and_then(|ps| ps.get_primary())
            .map(|p| format!("{}:{}", p.persona_name, task_profile.complexity))
            .unwrap_or_else(|| task_profile.complexity.to_string());

        // What the resolver decided for this session, read back from the session
        // node it persisted: the record says which provider ran and why (A22).
        let routing = match session_uuid {
            Some(uuid) => self.graph.get_chat_session(uuid).await.ok().flatten(),
            None => None,
        };

        let model_requested = named_model.or_else(|| {
            routing
                .as_ref()
                .map(|n| n.model.clone())
                .filter(|m| !m.is_empty())
        });

        // Policy rule and shadow choice recorded by the resolver, if any.
        let routing_note: Option<serde_json::Value> = match session_uuid {
            Some(uuid) => self
                .graph
                .get_llm_setting(&format!("routing:{uuid}"), "note")
                .await
                .ok()
                .flatten()
                .and_then(|raw| serde_json::from_str(&raw).ok()),
            None => None,
        };
        let note_str = |key: &str| {
            routing_note
                .as_ref()
                .and_then(|n| n.get(key))
                .and_then(|v| v.as_str())
                .map(str::to_string)
        };

        // Open the AgentExecution node of this attempt (fire-and-forget create).
        // One node per attempt: the caller closes it through `close_attempt`.
        let ae_open = AgentExecutionNode {
            id: agent_execution_id,
            run_id,
            task_id,
            session_id: session_uuid,
            persona_profile: persona_str.clone(),
            provider_id: routing
                .as_ref()
                .and_then(|n| n.provider_id.clone())
                .unwrap_or_else(|| crate::neo4j::agent_execution::DEFAULT_PROVIDER_ID.to_string()),
            // A fallback the runner took (the run's provider failed its health check) is
            // recorded as such, whatever level then picked the substitute (B18).
            routed_by: match &fallback {
                Some(_) => crate::chat::provider::resolver::RoutedBy::Fallback
                    .as_str()
                    .to_string(),
                None => routing
                    .as_ref()
                    .and_then(|n| n.routed_by.clone())
                    .unwrap_or_else(|| {
                        crate::neo4j::agent_execution::DEFAULT_ROUTED_BY.to_string()
                    }),
            },
            model_alias: task_alias,
            route_rule: note_str("route_rule"),
            fallback_reason: fallback
                .as_ref()
                .map(ProviderFallback::record)
                .or_else(|| note_str("fallback_reason")),
            shadow_provider: note_str("shadow_provider"),
            shadow_model: note_str("shadow_model"),
            model_requested,
            task_class: Some(task_class),
            routing_decision_id,
            attempt,
            base_sha,
            ..Default::default()
        };
        {
            let ae = ae_open.clone();
            let graph = self.graph.clone();
            tokio::spawn(async move {
                if let Err(e) = graph.create_agent_execution(&ae).await {
                    warn!("Failed to create AgentExecution node: {}", e);
                }
            });
        }

        // Subscribe to events BEFORE the background task starts streaming
        // (create_session spawns a tokio task that sends the message — subscribe must happen first)
        let rx = self.chat_manager.subscribe(&session_id).await?;
        // Clone a second receiver for the guard
        let guard_rx = self.chat_manager.subscribe(&session_id).await?;

        let start = std::time::Instant::now();

        // Spawn the AgentGuard in parallel (timeout adapted to task profile)
        let guard_config = GuardConfig {
            idle_timeout: Duration::from_secs(self.config.idle_timeout_secs),
            task_timeout: Duration::from_secs(task_profile.timeout_secs),
            spawning_timeout: Duration::from_secs(self.config.spawning_timeout_secs),
            loop_threshold: 3,
            completion_loop_threshold: self.config.completion_loop_threshold,
            completion_max_chars: self.config.completion_max_chars,
            ..Default::default()
        };
        let hint_sender = Arc::new(ChatManagerHintSender {
            chat_manager: self.chat_manager.clone(),
        });
        let guard = AgentGuard::new(
            session_id.clone(),
            task_title.to_string(),
            task_id,
            guard_config,
            guard_rx,
            Some(hint_sender),
            Some(self.graph.clone()),
            Some(plan_id),
        );
        // Attach events_tx so the guard can emit CompactionRecovery metrics
        let guard = match self.chat_manager.get_events_tx(&session_id).await {
            Ok(tx) => guard.with_events_tx(tx),
            Err(_) => guard, // best-effort: if session not found, skip
        };

        let guard_handle = tokio::spawn(async move { guard.monitor().await });

        // Run listener and guard in parallel with tokio::select!
        // Priority: Result event > Guard completion loop > Guard timeout
        //
        // Previously, listen_for_result was awaited sequentially then guard
        // verdict was checked — causing a race where guard timeout would
        // override a successful Result event.
        let (event_result, event_metrics, guard_verdict) = {
            let listen_fut = self.listen_for_result(rx, run_id, Some(task_id));
            tokio::pin!(listen_fut);
            tokio::pin!(guard_handle);

            tokio::select! {
                // Branch 1: listen_for_result completes (Result event received or channel closed)
                (result, metrics) = &mut listen_fut => {
                    // Got an event result — abort the guard (we don't need it anymore)
                    guard_handle.abort();
                    // Guard was aborted — we don't need its verdict since we have a Result event
                    let verdict = GuardVerdict::Completed;
                    (result, metrics, verdict)
                }
                // Branch 2: guard finishes first (timeout or completion loop detected)
                verdict = &mut guard_handle => {
                    let verdict = match verdict {
                        Ok(v) => v,
                        Err(e) => {
                            warn!("Guard task panicked: {}", e);
                            GuardVerdict::Completed
                        }
                    };
                    match &verdict {
                        GuardVerdict::Timeout { .. } | GuardVerdict::CompletionLoopDetected => {
                            let is_loop = matches!(verdict, GuardVerdict::CompletionLoopDetected);
                            if is_loop {
                                info!("Guard detected completion loop, waiting 5s for Result event...");
                            }
                            // Give listener a grace period to get a pending Result
                            match tokio::time::timeout(
                                std::time::Duration::from_secs(5),
                                &mut listen_fut,
                            ).await {
                                Ok((result, metrics)) => {
                                    // Got a Result within grace period — use it
                                    let effective_verdict = if is_loop {
                                        GuardVerdict::Completed
                                    } else {
                                        verdict
                                    };
                                    (result, metrics, effective_verdict)
                                }
                                Err(_) => {
                                    if is_loop {
                                        // No Result but agent said it's done — treat as success
                                        info!("No Result event but agent signaled completion — treating as success");
                                        (EventListenResult::Completed {
                                            cost: AttemptCost::default(),
                                            is_error: false,
                                            error_text: String::new(),
                                            subtype: "completion_loop".to_string(),
                                        }, EventMetrics::default(), GuardVerdict::Completed)
                                    } else {
                                        // True timeout — no Result within grace period
                                        (EventListenResult::ChannelClosed { cost_usd: 0.0 }, EventMetrics::default(), verdict)
                                    }
                                }
                            }
                        }
                        _ => {
                            // Completed/Cancelled from guard — get listener result
                            let (result, metrics) = listen_fut.await;
                            (result, metrics, verdict.clone())
                        }
                    }
                }
            }
        };

        // Helper to wrap TaskResult with session_id, activated skills/personas and
        // the open AgentExecution node carrying what the provider reported.
        let reported_num_turns = event_metrics.num_turns;
        let cost_reported = event_metrics.cost_reported;
        let effective_model = event_metrics.model.clone();
        let cost_basis = event_metrics.cost_basis.clone();
        let tokens = (
            event_metrics.tokens_in,
            event_metrics.tokens_out,
            event_metrics.tokens_cache_read,
            event_metrics.tokens_cache_write,
        );
        let activated_ids = activated_skill_ids.clone();
        let persona_ids_clone = persona_ids_for_feedback.clone();
        let wrap = move |result: TaskResult| -> TaskExecutionResult {
            let mut ae = ae_open.clone();
            ae.num_turns = reported_num_turns;
            ae.model = effective_model.clone();
            (
                ae.tokens_in,
                ae.tokens_out,
                ae.tokens_cache_read,
                ae.tokens_cache_write,
            ) = tokens;
            // The provider's own basis wins; a cost with no basis is `reported`.
            ae.cost_basis = cost_basis
                .clone()
                .or_else(|| cost_reported.then(|| "reported".to_string()));
            TaskExecutionResult {
                result,
                session_id: session_uuid,
                activated_skill_ids: activated_ids.clone(),
                persona_ids: persona_ids_clone.clone(),
                agent_execution_id,
                agent_execution: Some(ae),
                report: None,
            }
        };

        // Process the event listener result
        let (attempt_cost, is_error, error_text, _subtype, _timed_out) = match event_result {
            EventListenResult::Completed {
                cost,
                is_error,
                error_text,
                subtype,
            } => (cost, is_error, error_text, subtype, false),
            EventListenResult::ChannelClosed { cost_usd } => {
                // Channel closed without Result — check guard verdict
                let result = if let GuardVerdict::Timeout { elapsed_secs } = guard_verdict {
                    TaskResult::Timeout {
                        duration_secs: elapsed_secs,
                        cost_usd,
                    }
                } else {
                    TaskResult::Failed {
                        reason: "Chat event channel closed unexpectedly".to_string(),
                        attempts: 0,
                        cost_usd,
                    }
                };
                self.finalize_steps(task_id, &result, cwd).await;
                return Ok(wrap(result));
            }
            EventListenResult::Cancelled { cost_usd } => {
                let result = TaskResult::Failed {
                    reason: "Cancelled by user".to_string(),
                    attempts: 0,
                    cost_usd,
                };
                self.finalize_steps(task_id, &result, cwd).await;
                return Ok(wrap(result));
            }
        };

        // The figure the `TaskResult` variants carry: 0 when the provider stated
        // no amount (the basis on the node says so; the counters never read it).
        let cost_usd = attempt_cost.usd.unwrap_or(0.0);

        // Only honor guard timeout if we did NOT get a successful Result
        // (the select! already gave priority to Results, but double-check)
        if is_error {
            if let GuardVerdict::Timeout { elapsed_secs } = guard_verdict {
                let result = TaskResult::Timeout {
                    duration_secs: elapsed_secs,
                    cost_usd,
                };
                self.finalize_steps(task_id, &result, cwd).await;
                return Ok(wrap(result));
            }
        }

        let duration_secs = start.elapsed().as_secs_f64();

        // Account this attempt's cost on the counter its basis names, then hold
        // the run against its limits (A21): the marginal counter against the
        // USD budget, the tokens of every attempt against the token budget.
        // Note: agent cost is already updated in listen_for_result for real-time tracking
        {
            let mut global = RUNNER_STATE.write().await;
            // A late result after force-cancel belongs to its own run.
            if let Some(s) = global.as_mut().filter(|s| s.run_id == run_id) {
                s.add_attempt_cost(&attempt_cost);
                let budget = self.run_budget();
                if let Some(breach) = s.budget_breach(&budget) {
                    let result = match breach {
                        BudgetBreach::Usd {
                            cumulated_usd,
                            limit_usd,
                        } => TaskResult::BudgetExceeded {
                            cumulated_cost_usd: cumulated_usd,
                            limit_usd,
                            cumulated_tokens: None,
                            limit_tokens: None,
                        },
                        BudgetBreach::Tokens {
                            cumulated_tokens,
                            limit_tokens,
                        } => TaskResult::BudgetExceeded {
                            cumulated_cost_usd: s.cost_usd,
                            limit_usd: budget.max_cost_usd,
                            cumulated_tokens: Some(cumulated_tokens),
                            limit_tokens: Some(limit_tokens),
                        },
                    };
                    self.finalize_steps(task_id, &result, cwd).await;
                    // BudgetExceeded carries the run total, not this attempt's
                    // cost: keep the latter on the node.
                    let mut exec = wrap(result);
                    if let Some(ae) = exec.agent_execution.as_mut() {
                        ae.cost_usd = cost_usd;
                    }
                    return Ok(exec);
                }
            }
        }

        // Per-task cap (`warn` by default): only a real spend is held against
        // the profile's `max_cost_usd`; a notional or unknown cost never is.
        if let Some(spent) = attempt_cost
            .marginal_usd()
            .filter(|usd| *usd > task_profile.max_cost_usd)
        {
            let enforced = self.config.per_task_cap == PerTaskCap::Enforce;
            warn!(
                task_id = %task_id,
                cost_usd = spent,
                cap_usd = task_profile.max_cost_usd,
                enforced,
                "Task cost above its profile cap"
            );
            self.emit_event(RunnerEvent::TaskCostCapExceeded {
                run_id,
                task_id,
                cost_usd: spent,
                cap_usd: task_profile.max_cost_usd,
                cost_basis: attempt_cost.basis.clone(),
                enforced,
            });
            if enforced {
                let result = TaskResult::Failed {
                    reason: format!(
                        "Task cost {spent:.4} USD above its {:.2} USD cap (per_task_cap: enforce)",
                        task_profile.max_cost_usd
                    ),
                    attempts: 0,
                    cost_usd,
                };
                self.finalize_steps(task_id, &result, cwd).await;
                return Ok(wrap(result));
            }
        }

        if is_error {
            // error_max_turns means the agent hit the CLI turn limit — NOT a real failure.
            // The agent likely finished its work; proceed to verification.
            if _subtype == "error_max_turns" {
                info!(
                    "Task {} hit max_turns — proceeding to verification (code may be complete)",
                    task_id
                );
            } else {
                let result = TaskResult::Failed {
                    reason: if error_text.is_empty() {
                        format!("Agent returned error (subtype: {})", _subtype)
                    } else {
                        error_text
                    },
                    attempts: 0,
                    cost_usd,
                };
                self.finalize_steps(task_id, &result, cwd).await;
                return Ok(wrap(result));
            }
        }

        // Fallback: auto-complete any steps the agent didn't update during execution.
        // This is the success path — finalize_steps marks remaining pending/in_progress as completed.
        {
            // Check for uncommitted changes — agent might have written code but forgot to commit
            let output = tokio::process::Command::new("git")
                .args(["status", "--porcelain"])
                .current_dir(cwd)
                .output()
                .await;
            let has_uncommitted = output
                .map(|o| {
                    o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty()
                })
                .unwrap_or(false);

            if has_uncommitted {
                warn!(
                    "Task {} agent has uncommitted changes — code was written but not committed",
                    task_id
                );
            }

            let success_result = TaskResult::Success {
                cost_usd,
                duration_secs: start.elapsed().as_secs_f64(),
            };
            let breakdown = self.finalize_steps(task_id, &success_result, cwd).await;

            // Step completion guard: if the task has steps but NONE were completed,
            // the agent likely skipped all work — override to Failed.
            if should_step_guard_trigger(&breakdown) {
                warn!(
                    "Task {} — step completion guard triggered: 0/{} steps completed ({} skipped) — overriding to Failed",
                    task_id, breakdown.total, breakdown.skipped
                );
                self.emit_event(RunnerEvent::TaskCompletedWithoutSteps {
                    run_id,
                    task_id,
                    task_title: task_title.to_string(),
                    steps_skipped: breakdown.skipped,
                    steps_total: breakdown.total,
                });
                // Override: return Failed instead of Success
                let failed_result = TaskResult::Failed {
                    reason: format!(
                        "Step completion guard: 0/{} steps completed ({} skipped, {} pending)",
                        breakdown.total, breakdown.skipped, breakdown.pending
                    ),
                    attempts: 0,
                    cost_usd,
                };
                return Ok(wrap(failed_result));
            }
        }

        // Post-execution: persist persona used on the task node (Step 5 — T9)
        {
            let persona_for_persist = persona_str.clone();
            let graph = self.graph.clone();
            let tid = task_id;
            tokio::spawn(async move {
                if let Err(e) = graph
                    .update_task_enrichment(tid, None, Some(&persona_for_persist), None)
                    .await
                {
                    warn!("Failed to persist persona on task {}: {}", tid, e);
                }
            });
        }

        // NOTE: Verification (build check, steps, git sanity) is performed by
        // `execute_wave`, between the JoinSet and the retry loop, then again
        // after the retries — not per-task here. This avoids redundant build
        // checks when multiple tasks run in parallel within the same wave.

        // Build TaskExecutionReport from event metrics + git data
        let git_files = {
            let output = tokio::process::Command::new("git")
                .args(["diff", "--name-only", "HEAD~1..HEAD"])
                .current_dir(cwd)
                .output()
                .await;
            output
                .map(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .filter(|l| !l.is_empty())
                        .map(|l| l.to_string())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        };
        let git_commits = {
            let output = tokio::process::Command::new("git")
                .args(["log", "--oneline", "--format=%H", "-5"])
                .current_dir(cwd)
                .output()
                .await;
            output
                .map(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .filter(|l| !l.is_empty())
                        .map(|l| l.to_string())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        };

        let mut report = TaskExecutionReport {
            tool_use_count: event_metrics.tool_use_count,
            tool_use_breakdown: event_metrics.tool_use_breakdown,
            error_count: event_metrics.error_count,
            last_error: event_metrics.last_error,
            files_modified: git_files,
            commits: git_commits,
            agent_success: !is_error,
            cost_usd,
            duration_secs,
            confidence_score: 0.0,
        };
        report.compute_confidence();

        info!(
            "Task {} report: {} tool_uses, {} errors, {} files, {} commits, confidence={:.2}",
            task_id,
            report.tool_use_count,
            report.error_count,
            report.files_modified.len(),
            report.commits.len(),
            report.confidence_score,
        );

        let mut result = wrap(TaskResult::Success {
            duration_secs,
            cost_usd,
        });
        result.report = Some(report);
        Ok(result)
    }

    // ========================================================================
    // Step coherence check
    // ========================================================================

    /// Check if all steps of a task are completed, indicating the task should
    /// be auto-completed even if the guard didn't detect it (e.g. timeout).
    ///
    /// Returns `Some(true)` if all steps are completed (task should be completed).
    /// Returns `Some(false)` if task is marked completed but no steps were updated (suspicious).
    /// Returns `None` if the check is inconclusive (mixed states or no steps).
    async fn check_step_coherence(&self, task_id: Uuid) -> Option<bool> {
        let steps = self.graph.get_task_steps(task_id).await.ok()?;
        if steps.is_empty() {
            return None;
        }

        let all_completed = steps
            .iter()
            .all(|s| s.status == crate::neo4j::models::StepStatus::Completed);

        if all_completed {
            return Some(true);
        }

        // Check suspicious case: no steps updated at all
        let all_pending_or_skipped = steps.iter().all(|s| {
            s.status == crate::neo4j::models::StepStatus::Pending
                || s.status == crate::neo4j::models::StepStatus::Skipped
        });

        if all_pending_or_skipped {
            return Some(false);
        }

        None
    }

    // ========================================================================
    // Auto-formatting
    // ========================================================================

    /// Run `cargo fmt --all` in the given working directory.
    /// Returns Ok(()) if formatting succeeds, Err if it fails.
    /// This is non-fatal: callers should log a warning on failure.
    async fn run_cargo_fmt(cwd: &str) -> Result<()> {
        let output = tokio::process::Command::new("cargo")
            .args(["fmt", "--all"])
            .current_dir(cwd)
            .output()
            .await?;

        if output.status.success() {
            info!("cargo fmt --all completed successfully in {}", cwd);
            Ok(())
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            Err(anyhow!(
                "cargo fmt --all failed (exit {}): {}",
                output.status,
                stderr.trim()
            ))
        }
    }

    // ========================================================================
    // Task lifecycle callbacks
    // ========================================================================

    async fn on_task_completed(
        &self,
        run_id: Uuid,
        task_id: Uuid,
        duration_secs: f64,
        cost_usd: f64,
        cost_basis: Option<String>,
        cwd: Option<&str>,
    ) -> Result<()> {
        // Extract session_id BEFORE mark_task_completed removes the agent
        let agent_session_id = {
            let global = RUNNER_STATE.read().await;
            global
                .as_ref()
                .and_then(|s| s.get_agent(&task_id))
                .and_then(|a| a.session_id)
        };

        // Run cargo fmt before marking task as completed (non-fatal)
        if let Some(cwd) = cwd {
            if let Err(e) = Self::run_cargo_fmt(cwd).await {
                warn!("cargo fmt failed for task {} (non-fatal): {}", task_id, e);
            }
        }

        // Update task status (with CrudEvent for WebSocket)
        self.update_task_status_with_event(task_id, TaskStatus::Completed)
            .await?;

        // Update global state
        {
            let mut global = RUNNER_STATE.write().await;
            if let Some(ref mut s) = *global {
                s.mark_task_completed(task_id);
                // Persist to Neo4j
                self.graph.update_plan_run(s).await?;
            }
        }

        // Close the agent's chat session (fire-and-forget)
        if let Some(sid) = agent_session_id {
            let chat_manager = self.chat_manager.clone();
            tokio::spawn(async move {
                let sid_str = sid.to_string();
                if let Err(e) = chat_manager.close_session(&sid_str).await {
                    warn!(
                        "Failed to close agent session {} after task completion: {}",
                        sid_str, e
                    );
                } else {
                    debug!(
                        "Closed agent session {} after task {} completed",
                        sid_str, task_id
                    );
                }
            });
        }

        // Record in vector collector
        {
            let mut collector = VECTOR_COLLECTOR.write().await;
            collector.record_task(task_id, duration_secs, cost_usd);
        }

        // Emit event
        self.emit_event(RunnerEvent::TaskCompleted {
            run_id,
            task_id,
            task_title: String::new(), // Title already logged
            cost_usd,
            duration_secs,
            cost_basis,
        });

        info!(
            "Task {} completed (duration: {:.1}s, cost: ${:.4})",
            task_id, duration_secs, cost_usd
        );

        Ok(())
    }

    /// Handle a task failure. Returns `true` if a retry is eligible (retry count
    /// has been incremented and task is marked Pending, not Failed).
    async fn on_task_failed(
        &self,
        run_id: Uuid,
        _plan_id: Uuid,
        task_id: Uuid,
        reason: &str,
        duration_secs: f64,
        cost_usd: f64,
    ) -> Result<bool> {
        // Check retry eligibility
        let (should_retry, retry_count) = {
            let global = RUNNER_STATE.read().await;
            if let Some(ref s) = *global {
                let count = s.retry_counts.get(&task_id).copied().unwrap_or(0);
                (count < self.config.max_retries, count)
            } else {
                (false, 0)
            }
        };

        if should_retry {
            // Remove the failed agent BEFORE retry to prevent phantom duplicates.
            // Without this, execute_task's add_agent() creates a second entry
            // for the same task_id, causing "ghost agents" that block the wave.
            {
                let mut global = RUNNER_STATE.write().await;
                if let Some(ref mut s) = *global {
                    s.remove_agent(&task_id);
                    // A task about to be retried is neither completed nor
                    // failed: verification can fail work that was already
                    // counted as completed.
                    s.unmark_task_completed(task_id);
                    *s.retry_counts.entry(task_id).or_insert(0) += 1;
                    if let Err(e) = self.graph.update_plan_run(s).await {
                        warn!("Failed to persist retry cleanup to Neo4j: {}", e);
                    }
                }
            }

            warn!(
                "Task {} failed ({}), retry {}/{} eligible",
                task_id,
                reason,
                retry_count + 1,
                self.config.max_retries
            );

            // Mark task back to Pending so retry can re-enter InProgress
            self.update_task_status_with_event(task_id, TaskStatus::Pending)
                .await?;

            self.emit_event(RunnerEvent::TaskFailed {
                run_id,
                task_id,
                task_title: String::new(),
                reason: format!(
                    "{} (will retry {}/{})",
                    reason,
                    retry_count + 1,
                    self.config.max_retries
                ),
                attempts: retry_count + 1,
            });

            error!(
                "Task {} failed (retryable): {} (duration: {:.1}s, cost: ${:.4})",
                task_id, reason, duration_secs, cost_usd
            );

            return Ok(true);
        }

        // No retries left — mark as definitively Failed
        self.fail_task_definitively(run_id, task_id, reason, retry_count)
            .await?;

        error!(
            "Task {} failed (final): {} (duration: {:.1}s, cost: ${:.4})",
            task_id, reason, duration_secs, cost_usd
        );

        Ok(false)
    }

    /// Mark a task as definitively Failed (no further retry in this run):
    /// Neo4j status + RunnerState bookkeeping (persisted), close the agent's
    /// chat session if one is still registered, and emit `TaskFailed`.
    ///
    /// Used by `on_task_failed` once retries are exhausted, by the retry loop
    /// when a retry fails, and by the post-retry verification pass, which runs
    /// once the retry loop is over (see [`VerifyPass::AfterRetry`]).
    async fn fail_task_definitively(
        &self,
        run_id: Uuid,
        task_id: Uuid,
        reason: &str,
        attempts: u32,
    ) -> Result<()> {
        // Extract session_id BEFORE mark_task_failed removes the agent
        let agent_session_id = {
            let global = RUNNER_STATE.read().await;
            global
                .as_ref()
                .and_then(|s| s.get_agent(&task_id))
                .and_then(|a| a.session_id)
        };

        self.update_task_status_with_event(task_id, TaskStatus::Failed)
            .await?;

        {
            let mut global = RUNNER_STATE.write().await;
            if let Some(ref mut s) = *global {
                s.mark_task_failed(task_id);
                self.graph.update_plan_run(s).await?;
            }
        }

        if let Some(sid) = agent_session_id {
            self.close_session_in_background(sid, task_id, "task failure");
        }

        self.emit_event(RunnerEvent::TaskFailed {
            run_id,
            task_id,
            task_title: String::new(),
            reason: reason.to_string(),
            attempts,
        });
        Ok(())
    }

    /// Close an agent chat session without blocking the caller. Closing kills
    /// the Claude Code process group (CLI + its tool subprocesses).
    fn close_session_in_background(&self, sid: Uuid, task_id: Uuid, why: &'static str) {
        let chat_manager = self.chat_manager.clone();
        tokio::spawn(async move {
            let sid_str = sid.to_string();
            if let Err(e) = chat_manager.close_session(&sid_str).await {
                warn!(
                    "Failed to close agent session {} after {}: {}",
                    sid_str, why, e
                );
            } else {
                debug!(
                    "Closed agent session {} after {} (task {})",
                    sid_str, why, task_id
                );
            }
        });
    }

    /// Create a gotcha note when a task fails definitively after all retries.
    ///
    /// This captures the failure context as a knowledge artifact so future runs
    /// (and humans) can learn from the failure pattern.
    async fn create_failure_gotcha(
        &self,
        task_id: Uuid,
        task_title: &str,
        reason: &str,
        retry_count: u32,
        project_id: Option<Uuid>,
    ) {
        use crate::notes::models::{Note, NoteImportance, NoteType};

        let content = format!(
            "## Task Failed After {retries} Retry(ies)\n\n\
             **Task**: {title} (`{id}`)\n\n\
             **Final error**:\n```\n{reason}\n```\n\n\
             **Retries attempted**: {retries}/{max}\n\n\
             This task could not be completed autonomously. \
             Manual investigation is recommended.",
            title = task_title,
            id = task_id,
            reason = reason,
            retries = retry_count,
            max = self.config.max_retries,
        );

        let mut note = Note::new(
            project_id,
            NoteType::Gotcha,
            content,
            "runner-retry".to_string(),
        );
        note.importance = NoteImportance::High;
        note.tags = vec![
            "auto-generated".to_string(),
            "task-failure".to_string(),
            "retry-exhausted".to_string(),
            format!("task:{}", task_id),
        ];

        let note_id = note.id;
        if let Err(e) = self.graph.create_note(&note).await {
            warn!(
                "Failed to create failure gotcha note for task {}: {}",
                task_id, e
            );
            return;
        }

        // Link note to the task
        use crate::notes::models::EntityType as NoteEntityType;
        let task_id_str = task_id.to_string();
        if let Err(e) = self
            .graph
            .link_note_to_entity(note_id, &NoteEntityType::Task, &task_id_str, None, None)
            .await
        {
            warn!("Failed to link gotcha note to task {}: {}", task_id, e);
        }

        info!(
            "Created failure gotcha note {} for task {} ({})",
            note_id, task_id, task_title
        );
    }

    /// Opens the pull request of the plan, from where it ran. Answers its address.
    async fn create_auto_pr(&self, plan_id: Uuid, cwd: Option<&str>) -> Result<String> {
        let cwd = cwd.ok_or_else(|| anyhow!("the directory of the run is not known"))?;
        let plan = self.graph.get_plan(plan_id).await?;
        let plan = plan.ok_or_else(|| anyhow!("Plan {plan_id} not found for auto-PR"))?;
        let opened = pull_request::open(self.graph.as_ref(), &plan, Path::new(cwd));
        Ok(opened.await?.pr_url)
    }

    /// Emit a `Step/StatusChanged` for a step the runner wrote itself.
    ///
    /// The runner writes step statuses straight to the store (it does not go
    /// through `PlanManager`), so nothing used to be emitted: a run in progress
    /// was invisible step by step. The event is built here rather than routed
    /// through the manager to avoid re-reading a step we already hold.
    fn emit_step_status_changed(
        &self,
        step_id: Uuid,
        old_status: crate::neo4j::models::StepStatus,
        new_status: crate::neo4j::models::StepStatus,
        task_id: Uuid,
        plan_id: Option<Uuid>,
    ) {
        let Some(ref emitter) = self.event_emitter else {
            return;
        };
        let mut payload = serde_json::json!({
            "old_status": old_status,
            "new_status": new_status,
            "task_id": task_id.to_string(),
        });
        if let Some(plan_id) = plan_id {
            payload["plan_id"] = serde_json::json!(plan_id.to_string());
        }
        emitter.emit(
            CrudEvent::new(
                EntityType::Step,
                CrudAction::StatusChanged,
                step_id.to_string(),
            )
            .with_payload(payload),
        );
    }

    /// Finalize steps for a task on ALL exit paths (success, timeout, error, cancelled).
    ///
    /// - `Success`: pending/in_progress → completed
    /// - `Timeout` with commits: in_progress → completed; the rest stays to do
    /// - `Timeout` without commits, `Error`/`Cancelled`/`BudgetExceeded`:
    ///   in_progress → pending (no agent works on it any more, and a dashboard
    ///   counts in-progress steps as running); pending stays pending. A run that
    ///   stopped before a step was done leaves it to do. Closing it as `skipped`
    ///   told the next run of the task not to do the work (issue #1189: the store
    ///   has no way to tell that from a step skipped on purpose).
    async fn finalize_steps(
        &self,
        task_id: Uuid,
        outcome: &TaskResult,
        cwd: &str,
    ) -> StepBreakdown {
        // Check if agent made any commits (proof of work)
        let has_commits = match outcome {
            TaskResult::Timeout { .. } => {
                let output = tokio::process::Command::new("git")
                    .args(["log", "--oneline", "-1", "--since=1 hour ago"])
                    .current_dir(cwd)
                    .output()
                    .await;
                output
                    .map(|o| {
                        o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty()
                    })
                    .unwrap_or(false)
            }
            _ => false,
        };

        let steps = match self.graph.get_task_steps(task_id).await {
            Ok(s) => s,
            Err(e) => {
                warn!(
                    "finalize_steps: failed to get steps for task {}: {}",
                    task_id, e
                );
                return StepBreakdown::default();
            }
        };

        // Count step statuses BEFORE finalization (reflects what the agent actually did)
        let mut breakdown = StepBreakdown {
            completed: steps
                .iter()
                .filter(|s| s.status == crate::neo4j::models::StepStatus::Completed)
                .count(),
            skipped: steps
                .iter()
                .filter(|s| s.status == crate::neo4j::models::StepStatus::Skipped)
                .count(),
            pending: steps
                .iter()
                .filter(|s| {
                    s.status == crate::neo4j::models::StepStatus::Pending
                        || s.status == crate::neo4j::models::StepStatus::InProgress
                })
                .count(),
            total: steps.len(),
        };

        let remaining: Vec<_> = steps
            .iter()
            .filter(|s| {
                s.status == crate::neo4j::models::StepStatus::Pending
                    || s.status == crate::neo4j::models::StepStatus::InProgress
            })
            .collect();

        if remaining.is_empty() {
            return breakdown;
        }

        // Warn if agent didn't update ANY step (all still pending = agent ignored MCP step updates)
        let all_pending = remaining
            .iter()
            .all(|s| s.status == crate::neo4j::models::StepStatus::Pending);
        if all_pending && remaining.len() == steps.len() {
            warn!(
                "Task {} — agent updated 0/{} steps during execution (all still pending)",
                task_id,
                steps.len()
            );
        }

        let plan_id = self
            .graph
            .get_plan_id_for_task(task_id)
            .await
            .ok()
            .flatten();

        for step in &remaining {
            let new_status = match outcome {
                TaskResult::Success { .. } => crate::neo4j::models::StepStatus::Completed,
                TaskResult::Timeout { .. }
                    if has_commits
                        && step.status == crate::neo4j::models::StepStatus::InProgress =>
                {
                    crate::neo4j::models::StepStatus::Completed
                }
                // A run that stopped leaves no agent on the step: back to to-do.
                _ if step.status == crate::neo4j::models::StepStatus::InProgress => {
                    crate::neo4j::models::StepStatus::Pending
                }
                // Not reached by a run that stopped: still to do, for the next run.
                _ => continue,
            };

            // Update breakdown to reflect finalized statuses
            match new_status {
                crate::neo4j::models::StepStatus::Completed => {
                    breakdown.completed += 1;
                    breakdown.pending -= 1;
                }
                crate::neo4j::models::StepStatus::Skipped => {
                    breakdown.skipped += 1;
                    breakdown.pending -= 1;
                }
                _ => {}
            }

            match self
                .graph
                .update_step_status(step.id, new_status.clone())
                .await
            {
                Ok(()) => self.emit_step_status_changed(
                    step.id,
                    step.status.clone(),
                    new_status,
                    task_id,
                    plan_id,
                ),
                Err(e) => {
                    warn!("finalize_steps: failed to update step {}: {}", step.id, e);
                }
            }
        }

        info!(
            "Task {} — finalized {} remaining steps (outcome: {}, breakdown: {}/{}/{} completed/skipped/pending)",
            task_id,
            remaining.len(),
            match outcome {
                TaskResult::Success { .. } => "success",
                TaskResult::Timeout { .. } =>
                    if has_commits {
                        "timeout+commits"
                    } else {
                        "timeout"
                    },
                TaskResult::Failed { .. } => "failed",
                TaskResult::BudgetExceeded { .. } => "budget_exceeded",
                TaskResult::Blocked { .. } => "blocked",
            },
            breakdown.completed,
            breakdown.skipped,
            breakdown.pending,
        );

        breakdown
    }

    /// Finalize the run — update state, persist, emit event, cleanup worktrees.
    ///
    /// `cwd` is optional: when provided, remaining agent worktrees are cleaned up.
    async fn finalize_run(
        &self,
        run_id: Uuid,
        status: PlanRunStatus,
        cwd: Option<&str>,
    ) -> Result<()> {
        // Cleanup any remaining agent worktrees before finalizing
        if let Some(cwd) = cwd {
            match git::WorktreeCollector::cleanup_worktrees(cwd).await {
                Ok(count) if count > 0 => {
                    info!("Cleaned up {} worktrees during finalize_run", count);
                }
                Err(e) => {
                    warn!("Worktree cleanup failed (non-fatal): {}", e);
                }
                _ => {}
            }
        }

        // ============================================================
        // Phase 1: Acquire write lock, finalize state, extract all
        // needed data, then DROP the lock before any async work.
        // This prevents deadlocks (create_failure_note, fire_lifecycle_transition
        // etc. may also acquire RUNNER_STATE).
        // ============================================================
        let snap = {
            let mut global = RUNNER_STATE.write().await;
            // A run that was taken away by force is over already, and another may have started since.
            let Some(state) = global.as_mut().filter(|state| state.run_id == run_id) else {
                return Ok(());
            };
            RUNNER_BUDGET.store(0, std::sync::atomic::Ordering::Relaxed);
            state.finalize(status);
            self.graph.update_plan_run(state).await?;

            // Finalize the execution vector from the collector
            let collector = VECTOR_COLLECTOR.read().await;
            let vector = collector.finalize(state);
            info!(
                "Run {} vector: efficiency={:.2}, velocity={:.3}, stability={:.2}",
                run_id,
                vector.efficiency(),
                vector.velocity(),
                vector.stability()
            );
            state.clone()
        };
        // ============================================================
        // Write lock is now RELEASED — safe to call async methods
        // ============================================================

        let plan_id = snap.plan_id;
        let lifecycle_run_id = snap.lifecycle_run_id;
        let (tc, tf) = (snap.completed_tasks.len(), snap.failed_tasks.len());

        // Transition plan status to match the run's terminal state. It is told once the run has nothing left to do: a
        // plan that waits for this one starts then, in the same repository most often.
        let plan_status = match status {
            PlanRunStatus::Completed => Some(PlanStatus::Completed),
            PlanRunStatus::CompletedWithErrors => Some(PlanStatus::InProgress),
            PlanRunStatus::Failed | PlanRunStatus::BudgetExceeded | PlanRunStatus::Cancelled => {
                Some(PlanStatus::Cancelled)
            }
            _ => None,
        };
        let plan_events = match plan_status.filter(|_| plan_id != Uuid::nil()) {
            Some(to) => move_plan(self.graph.as_ref(), plan_id, to).await,
            None => Vec::new(),
        };
        let mut pr_url = None;

        match status {
            PlanRunStatus::Completed => {
                // ============================================================
                // Lifecycle FSM: child_completed → post_run
                // ============================================================
                if let Some(lc_run_id) = lifecycle_run_id {
                    self.fire_lifecycle_transition(run_id, lc_run_id, "child_completed")
                        .await;
                }

                // Post-run enricher sweep: catch commits missed by per-task enrichment
                // (e.g., mega-commit at end instead of atomic per-task commits)
                if let Some(cwd) = cwd {
                    let enricher = TaskEnricher::new(self.graph.clone());
                    let sweep_linked = enricher
                        .post_run_sweep(
                            snap.plan_id,
                            &snap.completed_tasks,
                            snap.started_at,
                            snap.project_id,
                            cwd,
                        )
                        .await;
                    if sweep_linked > 0 {
                        info!(
                            "Post-run sweep linked {} commit→task relations",
                            sweep_linked
                        );
                    }
                }

                // ============================================================
                // Lifecycle FSM: commits_linked → pr_decision
                // ============================================================
                if let Some(lc_run_id) = lifecycle_run_id {
                    self.fire_lifecycle_transition(run_id, lc_run_id, "commits_linked")
                        .await;
                }

                // ============================================================
                // PR decision: evaluate guard and create PR or skip
                // ============================================================
                pr_url = if snap.repositories.is_some() {
                    // Local branches remain available for independent human review.
                    if let Some(lc_run_id) = lifecycle_run_id {
                        self.fire_lifecycle_transition(run_id, lc_run_id, "skip_pr")
                            .await;
                    }
                    None
                } else if let Some(lc_run_id) = lifecycle_run_id {
                    // Evaluate guard: has_commits && is_implementation
                    let should_pr = self.evaluate_pr_guard(plan_id).await;
                    if should_pr {
                        // Try to create PR, then fire pr_created
                        let url = match self.create_auto_pr(plan_id, cwd).await {
                            Ok(url) => {
                                info!("Auto-PR created: {}", url);
                                Some(url)
                            }
                            Err(e) => {
                                warn!("Auto-PR failed (non-fatal): {}", e);
                                None
                            }
                        };
                        self.fire_lifecycle_transition(run_id, lc_run_id, "pr_created")
                            .await;
                        url
                    } else {
                        info!("PR guard not met — skipping PR creation");
                        self.fire_lifecycle_transition(run_id, lc_run_id, "skip_pr")
                            .await;
                        None
                    }
                } else if self.config.auto_pr {
                    // Fallback: no lifecycle protocol, use config flag
                    match self.create_auto_pr(plan_id, cwd).await {
                        Ok(url) => {
                            info!("Auto-PR created: {}", url);
                            Some(url)
                        }
                        Err(e) => {
                            warn!("Auto-PR failed (non-fatal): {}", e);
                            None
                        }
                    }
                } else {
                    None
                };

                info!("Plan run {} completed successfully", run_id);
            }
            PlanRunStatus::CompletedWithErrors => {
                // Lifecycle FSM: child_completed (partial success is still completion)
                if let Some(lc_run_id) = lifecycle_run_id {
                    self.fire_lifecycle_transition(run_id, lc_run_id, "child_completed")
                        .await;
                }

                // Post-run enricher sweep (same as Completed — partial work still has commits)
                if let Some(cwd) = cwd {
                    let enricher = TaskEnricher::new(self.graph.clone());
                    let sweep_linked = enricher
                        .post_run_sweep(
                            snap.plan_id,
                            &snap.completed_tasks,
                            snap.started_at,
                            snap.project_id,
                            cwd,
                        )
                        .await;
                    if sweep_linked > 0 {
                        info!(
                            "Post-run sweep linked {} commit→task relations",
                            sweep_linked
                        );
                    }
                }

                warn!(
                    "Plan run {} completed with errors ({} completed, {} failed)",
                    run_id, tc, tf
                );

                // Create a gotcha note with error context
                if plan_id != Uuid::nil() {
                    self.create_failure_note(plan_id, run_id, &snap.failed_tasks, snap.project_id)
                        .await;
                }
            }
            PlanRunStatus::Failed => {
                error!("Plan run {} failed", run_id);

                // Lifecycle FSM: fire execution_failed → failed terminal state
                if let Some(lc_run_id) = lifecycle_run_id {
                    self.fire_lifecycle_transition(run_id, lc_run_id, "execution_failed")
                        .await;
                }

                // Create a gotcha note with error context for failed runs
                if plan_id != Uuid::nil() {
                    self.create_failure_note(plan_id, run_id, &snap.failed_tasks, snap.project_id)
                        .await;
                }
            }
            PlanRunStatus::Cancelled => {
                info!("Plan run {} cancelled", run_id);

                // Lifecycle FSM: fire execution_failed for cancelled runs too
                if let Some(lc_run_id) = lifecycle_run_id {
                    self.fire_lifecycle_transition(run_id, lc_run_id, "execution_failed")
                        .await;
                }
            }
            PlanRunStatus::BudgetExceeded => {
                warn!("Plan run {} aborted: budget exceeded", run_id);

                // Lifecycle FSM: fire execution_failed for budget exceeded
                if let Some(lc_run_id) = lifecycle_run_id {
                    self.fire_lifecycle_transition(run_id, lc_run_id, "execution_failed")
                        .await;
                }
            }
            _ => {}
        }

        self.emit_event(ended(&snap, pr_url));
        self.tell(plan_events);
        Ok(())
    }

    /// Fire a lifecycle protocol transition and emit a WebSocket event.
    ///
    /// Non-fatal: logs warnings on failure but never propagates errors.
    /// This ensures the runner completes even if the lifecycle protocol
    /// has issues (graceful degradation).
    async fn fire_lifecycle_transition(&self, run_id: Uuid, lifecycle_run_id: Uuid, trigger: &str) {
        // Capture current state name before transition
        let from_state = match self.graph.get_protocol_run(lifecycle_run_id).await {
            Ok(Some(run)) => run
                .states_visited
                .last()
                .map(|v| v.state_name.clone())
                .unwrap_or_else(|| "unknown".to_string()),
            _ => "unknown".to_string(),
        };

        match crate::protocol::engine::fire_transition(
            self.graph.as_ref(),
            lifecycle_run_id,
            trigger,
        )
        .await
        {
            Ok(result) if result.success => {
                info!(
                    "Lifecycle transition: {} → {} (trigger: {})",
                    from_state, result.current_state_name, trigger
                );
                self.emit_event(RunnerEvent::LifecycleTransition {
                    run_id,
                    lifecycle_run_id,
                    from_state,
                    to_state: result.current_state_name,
                    trigger: trigger.to_string(),
                });
            }
            Ok(result) => {
                warn!(
                    "Lifecycle transition failed (non-fatal): trigger='{}', error={:?}",
                    trigger, result.error
                );
            }
            Err(e) => {
                warn!(
                    "Lifecycle transition error (non-fatal): trigger='{}', error={}",
                    trigger, e
                );
            }
        }
    }

    /// Evaluate the PR guard for the lifecycle protocol's pr_decision state.
    ///
    /// Returns true if:
    /// 1. The plan has commits linked (has_commits > 0)
    /// 2. AND is an implementation plan:
    ///    - Task tags contain feat/fix/refactor, OR
    ///    - Tasks have non-empty affected_files
    async fn evaluate_pr_guard(&self, plan_id: Uuid) -> bool {
        // Check has_commits
        let has_commits = match self.graph.get_plan_commits(plan_id).await {
            Ok(commits) => !commits.is_empty(),
            Err(e) => {
                warn!("Failed to get plan commits for PR guard: {}", e);
                false
            }
        };

        if !has_commits {
            return false;
        }

        // Check is_implementation: task tags contain feat/fix/refactor OR affected_files non-empty
        let is_implementation = match self.graph.get_plan_tasks(plan_id).await {
            Ok(tasks) => {
                let implementation_tags = ["feat", "fix", "refactor"];
                tasks.iter().any(|t| {
                    // Check tags
                    let has_impl_tag = t.tags.iter().any(|tag| {
                        implementation_tags
                            .iter()
                            .any(|it| tag.to_lowercase().contains(it))
                    });
                    // Check affected_files
                    let has_files = !t.affected_files.is_empty();
                    has_impl_tag || has_files
                })
            }
            Err(e) => {
                warn!("Failed to get plan tasks for PR guard: {}", e);
                false
            }
        };

        is_implementation
    }

    /// Create a gotcha note when a plan run fails.
    ///
    /// Captures error context (failed tasks, run_id) for debugging.
    async fn create_failure_note(
        &self,
        plan_id: Uuid,
        run_id: Uuid,
        failed_tasks: &[Uuid],
        project_id: Option<Uuid>,
    ) {
        let failed_summary: Vec<String> = failed_tasks
            .iter()
            .map(|id| format!("- Task {}", id))
            .collect();

        let content = format!(
            "## Plan run failed\n\n\
             **Run ID**: {}\n\
             **Plan ID**: {}\n\n\
             ### Failed tasks\n{}\n",
            run_id,
            plan_id,
            if failed_summary.is_empty() {
                "No task-level failures recorded (runner-level error).".to_string()
            } else {
                failed_summary.join("\n")
            }
        );

        let mut note = crate::notes::models::Note::new(
            project_id,
            crate::notes::models::NoteType::Gotcha,
            content,
            "runner".to_string(),
        );
        note.importance = crate::notes::models::NoteImportance::High;
        note.tags = vec!["runner-failure".to_string(), "auto-generated".to_string()];

        if let Err(e) = self.graph.create_note(&note).await {
            warn!("Failed to create failure note (non-fatal): {}", e);
        } else {
            info!("Created gotcha note {} for failed run {}", note.id, run_id);
        }
    }

    /// Create a dedicated git branch for this plan run.
    ///
    /// Branch format: `runner/<plan-slug>-<short-run-id>`.
    /// Falls back gracefully if git commands fail (e.g., dirty worktree).
    async fn create_git_branch(&self, plan_id: Uuid, run_id: Uuid, cwd: &str) -> Option<String> {
        // Get plan title for branch naming
        let plan_title = match self.graph.get_plan(plan_id).await {
            Ok(Some(plan)) => plan.title,
            _ => format!("plan-{}", &plan_id.to_string()[..8]),
        };

        // Slugify: lowercase, replace non-alphanum with hyphens, trim
        let slug: String = plan_title
            .to_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '-'
                }
            })
            .collect::<String>()
            .trim_matches('-')
            .to_string();

        // Truncate slug and add short run id
        let slug = if slug.len() > 50 { &slug[..50] } else { &slug };
        let short_run = &run_id.to_string()[..8];
        let branch_name = format!("runner/{}-{}", slug, short_run);

        // Create and checkout the branch
        let output = tokio::process::Command::new("git")
            .args(["checkout", "-b", &branch_name])
            .current_dir(cwd)
            .output()
            .await;

        match output {
            Ok(o) if o.status.success() => {
                info!("Created git branch: {}", branch_name);
                Some(branch_name)
            }
            Ok(o) => {
                let stderr = String::from_utf8_lossy(&o.stderr);
                warn!(
                    "Failed to create git branch '{}': {}. Running on current branch.",
                    branch_name, stderr
                );
                None
            }
            Err(e) => {
                warn!("Git command failed: {}. Running on current branch.", e);
                None
            }
        }
    }

    /// Listen for chat events until a Result event is received.
    ///
    /// Extracted from execute_task to allow the guard to run in parallel.
    async fn listen_for_result(
        &self,
        mut rx: broadcast::Receiver<ChatEvent>,
        _run_id: Uuid,
        task_id: Option<Uuid>,
    ) -> (EventListenResult, EventMetrics) {
        let start = std::time::Instant::now();
        // Use a generous timeout here — the guard handles the actual task_timeout
        // with soft hints before hard stop. This is just a safety net.
        let safety_timeout = std::time::Duration::from_secs(self.config.task_timeout_secs + 60);
        // A turn that ends without a `Result` event stated no cost.
        let cost_usd = 0.0_f64;
        let mut metrics = EventMetrics::default();

        loop {
            let remaining = safety_timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return (
                    EventListenResult::Completed {
                        cost: AttemptCost::default(),
                        is_error: true,
                        error_text: "Safety timeout exceeded".to_string(),
                        subtype: "timeout".to_string(),
                    },
                    metrics,
                );
            }

            // Check cancel flag
            if self.cancel.load(Ordering::SeqCst) {
                return (EventListenResult::Cancelled { cost_usd }, metrics);
            }

            match tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv()).await {
                Ok(Ok(event)) => {
                    match &event {
                        ChatEvent::ToolUse { tool, .. } => {
                            metrics.tool_use_count += 1;
                            *metrics.tool_use_breakdown.entry(tool.clone()).or_insert(0) += 1;
                        }
                        ChatEvent::ToolResult {
                            is_error, result, ..
                        } if *is_error => {
                            metrics.error_count += 1;
                            // Extract error text from the result value
                            let err_text = result
                                .as_str()
                                .map(|s| s.to_string())
                                .or_else(|| {
                                    result
                                        .get("error")
                                        .and_then(|e| e.as_str())
                                        .map(|s| s.to_string())
                                })
                                .unwrap_or_else(|| result.to_string());
                            // Keep last 500 chars to avoid bloat
                            metrics.last_error = Some(if err_text.len() > 500 {
                                // Keep the tail, cut on a char boundary (notes/errors are often
                                // non-ASCII — byte slicing panicked the task).
                                let cut = err_text.len() - 500;
                                let cut = (cut..=err_text.len())
                                    .find(|&i| err_text.is_char_boundary(i))
                                    .unwrap_or(err_text.len());
                                err_text[cut..].to_string()
                            } else {
                                err_text
                            });
                        }
                        ChatEvent::Result {
                            cost_usd: event_cost,
                            subtype,
                            is_error,
                            num_turns,
                            result_text,
                            cost,
                            usage,
                            model,
                            ..
                        } => {
                            metrics.num_turns = (*num_turns).and_then(|n| u32::try_from(n).ok());
                            metrics.model = model.clone();
                            metrics.cost_basis = cost
                                .as_ref()
                                .and_then(|c| c.get("basis"))
                                .and_then(|b| b.as_str())
                                .map(str::to_string);
                            let token = |k: &str| {
                                usage
                                    .as_ref()
                                    .and_then(|u| u.get(k))
                                    .and_then(|v| v.as_u64())
                            };
                            metrics.tokens_in = token("input_tokens");
                            metrics.tokens_out = token("output_tokens");
                            metrics.tokens_cache_read = token("cache_read_tokens");
                            metrics.tokens_cache_write = token("cache_creation_tokens");
                            if let Some(c) = event_cost {
                                metrics.cost_reported = true;
                                // Update agent cost in real-time for run_status
                                if let Some(tid) = task_id {
                                    let mut global = RUNNER_STATE.write().await;
                                    if let Some(ref mut s) = *global {
                                        s.add_agent_cost(&tid, *c);
                                    }
                                }
                            }
                            let cost = AttemptCost {
                                usd: *event_cost,
                                basis: metrics.cost_basis.clone(),
                                tokens: metrics.turn_tokens(),
                            };
                            return (
                                EventListenResult::Completed {
                                    cost,
                                    is_error: *is_error,
                                    error_text: result_text.clone().unwrap_or_default(),
                                    subtype: subtype.clone(),
                                },
                                metrics,
                            );
                        }
                        _ => {}
                    }
                }
                Ok(Err(broadcast::error::RecvError::Lagged(n))) => {
                    warn!("Runner event receiver lagged by {} events", n);
                }
                Ok(Err(broadcast::error::RecvError::Closed)) => {
                    return (EventListenResult::ChannelClosed { cost_usd }, metrics);
                }
                Err(_) => {
                    // 5s poll timeout — just loop again (check cancel flag)
                }
            }
        }
    }
}

/// The cost basis the provider stated on an attempt, read from its open node.
fn cost_basis_of(ae: Option<&AgentExecutionNode>) -> Option<String> {
    ae.and_then(|ae| ae.cost_basis.clone())
}

/// The refusal a run budgeted at `max_cost_usd` gets for a provider whose
/// `cost_source` states no price (`unknown`, `none`, or anything this version
/// does not know); `None` for a `reported`, `priced`, `free` or `subscription`
/// one, whose basis is known even when it never spends (A21).
fn budget_refusal_for_cost_source(
    provider: &str,
    cost_source: &str,
    max_cost_usd: f64,
) -> Option<String> {
    if matches!(cost_source, "reported" | "priced" | "free" | "subscription") {
        return None;
    }
    Some(format!(
        "Run refused: provider '{provider}' states no price (cost_source: '{cost_source}'), \
         so the {max_cost_usd:.2} USD budget could never be held against it. Set a token \
         budget (`runner.max_tokens` in the configuration, or `max_tokens` on the run) \
         or start the run without a USD budget."
    ))
}

// ============================================================================
// EventListenResult — internal result type for listen_for_result
// ============================================================================

/// Internal result of the event listening loop.
enum EventListenResult {
    /// A Result event was received from the agent.
    Completed {
        /// What the provider stated for the turn: amount (`None` without a
        /// price), basis and tokens.
        cost: AttemptCost,
        is_error: bool,
        error_text: String,
        subtype: String,
    },
    /// The broadcast channel was closed unexpectedly.
    ChannelClosed { cost_usd: f64 },
    /// The run was cancelled by the user.
    Cancelled { cost_usd: f64 },
}

/// Metrics collected from ChatEvents during task execution.
///
/// Populated by `listen_for_result` while waiting for the final Result event.
/// Used to build [`TaskExecutionReport`] after task completion.
#[derive(Debug, Default)]
struct EventMetrics {
    /// Total tool_use events
    tool_use_count: u32,
    /// Per-tool breakdown
    tool_use_breakdown: std::collections::HashMap<String, u32>,
    /// Number of tool_result events that indicate errors
    error_count: u32,
    /// Last error text from a tool_result
    last_error: Option<String>,
    /// Number of turns reported by the Result event, when it carried one
    num_turns: Option<u32>,
    /// Whether the Result event carried a cost (vs. the 0.0 default)
    cost_reported: bool,
    /// Model that actually answered, when the provider said.
    model: Option<String>,
    /// Basis of the cost (`reported`, `priced`, `free`, `subscription`, `unknown`).
    cost_basis: Option<String>,
    tokens_in: Option<u64>,
    tokens_out: Option<u64>,
    tokens_cache_read: Option<u64>,
    tokens_cache_write: Option<u64>,
}

impl EventMetrics {
    /// Input + output tokens of the turn, `None` when the provider reported neither.
    fn turn_tokens(&self) -> Option<u64> {
        match (self.tokens_in, self.tokens_out) {
            (None, None) => None,
            (input, output) => Some(input.unwrap_or(0).saturating_add(output.unwrap_or(0))),
        }
    }
}

// ============================================================================
// AgentExecution closing — one node per attempt
// ============================================================================

/// Status, cost and duration an attempt's [`TaskResult`] gives its
/// AgentExecution. `None` means "not carried by this result".
fn attempt_outcome(result: &TaskResult) -> (AgentExecutionStatus, Option<f64>, Option<f64>) {
    match result {
        TaskResult::Success {
            cost_usd,
            duration_secs,
        } => (
            AgentExecutionStatus::Completed,
            Some(*cost_usd),
            Some(*duration_secs),
        ),
        TaskResult::Failed { cost_usd, .. } => {
            (AgentExecutionStatus::Failed, Some(*cost_usd), None)
        }
        TaskResult::Timeout {
            duration_secs,
            cost_usd,
        } => (
            AgentExecutionStatus::Timeout,
            Some(*cost_usd),
            Some(*duration_secs),
        ),
        TaskResult::Blocked { .. } => (AgentExecutionStatus::Failed, None, None),
        // The run is cut before the attempt is judged: neither completed nor failed.
        TaskResult::BudgetExceeded { .. } => (AgentExecutionStatus::Interrupted, None, None),
    }
}

/// The class recorded on an attempt's AgentExecution: the complexity of the
/// task, except that any attempt after the first is `retry`, so the model
/// policy's `runner.retry` rule and the retry arm family can see it.
fn attempt_task_class(complexity: Complexity, attempt: u32) -> String {
    if attempt > 1 {
        "retry".to_string()
    } else {
        complexity.to_string()
    }
}

/// Build the closed version of an attempt's AgentExecution node.
///
/// Keeps everything recorded at launch (provider, routing, attempt, base_sha…)
/// and sets the final status, `completed_at`, cost, duration and, when a report
/// exists, tools / files / commits / report JSON.
fn close_attempt_node(
    open: &AgentExecutionNode,
    status: AgentExecutionStatus,
    cost_usd: Option<f64>,
    duration_secs: Option<f64>,
    report: Option<&TaskExecutionReport>,
    completed_at: chrono::DateTime<chrono::Utc>,
) -> AgentExecutionNode {
    let mut ae = open.clone();
    ae.status = status;
    ae.completed_at = Some(completed_at);
    if let Some(cost) = cost_usd {
        ae.cost_usd = cost;
    }
    ae.duration_secs = duration_secs.unwrap_or_else(|| {
        (completed_at - open.started_at).num_milliseconds().max(0) as f64 / 1000.0
    });
    if let Some(r) = report {
        ae.tools_used =
            serde_json::to_string(&r.tool_use_breakdown).unwrap_or_else(|_| "{}".to_string());
        ae.files_modified = r.files_modified.clone();
        ae.commits = r.commits.clone();
        ae.report_json = serde_json::to_string(r).ok();
    }
    ae
}

// ============================================================================
// Trait impls
// ============================================================================

impl Clone for PlanRunner {
    fn clone(&self) -> Self {
        Self {
            chat_manager: self.chat_manager.clone(),
            graph: self.graph.clone(),
            context_builder: self.context_builder.clone(),
            config: self.config.clone(),
            event_tx: self.event_tx.clone(),
            event_emitter: self.event_emitter.clone(),
            user_claims: self.user_claims.clone(),
            repositories: self.repositories.clone(),
            run_provider: self.run_provider.clone(),
            run_model: self.run_model.clone(),
            run_max_tokens: self.run_max_tokens,
            routing: self.routing.clone(),
            plan_mark_at_start: self.plan_mark_at_start.clone(),
            project: self.project.clone(),
            cancel: self.cancel.clone(),
            #[cfg(test)]
            request_spy: self.request_spy.clone(),
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::runner::models::TriggerSource;

    /// Mutex to serialize tests that touch global RUNNER_STATE / RUNNER_CANCEL
    /// (shared with the handler tests, see `RUNNER_GLOBALS_TEST_LOCK`).
    use super::RUNNER_GLOBALS_TEST_LOCK as TEST_MUTEX;

    /// Reset global state to a clean baseline.
    async fn reset_globals() {
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
        RUNNER_CANCEL.store(false, Ordering::SeqCst);
        RUNNER_BUDGET.store(0, std::sync::atomic::Ordering::Relaxed);
        RUNNER_MAX_TOKENS.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[tokio::test]
    async fn run_limits_follow_the_checkpoint_and_keep_session_tokens_separate() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (mut original, graph) = test_plan_runner_with_graph();
        original.config.max_cost_usd = 1.0;
        original.config.max_tokens = Some(48);
        original.run_max_tokens = Some(44);
        let mut state = RunnerState::new(Uuid::new_v4(), Uuid::new_v4(), 4, TriggerSource::Manual);
        state.cost_usd = 0.5;
        state.tokens_used = 22;
        state.limits = Some(original.configured_limits());
        graph.create_plan_run(&state).await.unwrap();
        original.install_run(&mut *RUNNER_STATE.write().await, state.clone());
        assert!(
            PlanRunner::update_budget(graph.as_ref(), Uuid::new_v4(), 4.0)
                .await
                .is_err()
        );
        for invalid in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            assert!(
                PlanRunner::update_budget(graph.as_ref(), state.run_id, invalid)
                    .await
                    .is_err()
            );
        }
        assert_eq!(original.effective_budget(), 1.0);
        PlanRunner::update_budget(graph.as_ref(), state.run_id, 0.75)
            .await
            .unwrap();
        let saved = graph.get_plan_run(state.run_id).await.unwrap().unwrap();
        let saved: RunnerState =
            serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
        reset_globals().await;
        let (mut restarted, _) = test_plan_runner_with_graph();
        restarted.config.max_cost_usd = 8.0;
        restarted.config.max_tokens = Some(96);
        restarted.restore_limits(&saved);
        restarted.install_run(&mut *RUNNER_STATE.write().await, saved);
        let status = PlanRunner::status().await;
        assert_eq!((status.max_cost_usd, status.max_tokens), (0.75, Some(48)));
        assert_eq!((status.cost_usd, status.tokens_used), (0.5, 22));
        assert_eq!(restarted.run_max_tokens, Some(44));
        assert_eq!(restarted.run_budget().max_tokens, Some(48));
        assert_eq!(restarted.remaining_marginal_budget().await, Some(0.25));

        // A pre-upgrade record lacks the entire field. Installation must
        // discard the previous run's override, including its token limit.
        let mut legacy = serde_json::to_value(state).unwrap();
        legacy.as_object_mut().unwrap().remove("limits");
        let legacy: RunnerState = serde_json::from_value(legacy).unwrap();
        let (mut fallback, _) = test_plan_runner_with_graph();
        fallback.config.max_cost_usd = 0.0;
        fallback.config.max_tokens = None;
        fallback.restore_limits(&legacy);
        fallback.install_run(&mut *RUNNER_STATE.write().await, legacy);
        assert_eq!(fallback.remaining_marginal_budget().await, None);
        assert_eq!(PlanRunner::current_max_tokens(), None);
        assert_eq!(PlanRunner::current_budget(), 0.0);
        reset_globals().await;
    }

    #[cfg(feature = "obrain-backend")]
    #[tokio::test]
    async fn run_limits_failed_checkpoint_does_not_change_live_budget() {
        use crate::obrain::{Creation, ObrainGraphStore};
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (mut runner, _) = test_plan_runner_with_graph();
        runner.config.max_cost_usd = 1.0;
        let dir = tempfile::tempdir().unwrap();
        let empty = ObrainGraphStore::open(dir.path().join("base"), Creation::Permise).unwrap();
        let id = Uuid::new_v4();
        runner.install_run(
            &mut *RUNNER_STATE.write().await,
            RunnerState::new(id, Uuid::new_v4(), 4, TriggerSource::Manual),
        );
        assert!(PlanRunner::update_budget(&empty, id, 2.0).await.is_err());
        assert_eq!(runner.effective_budget(), 1.0);
        assert_eq!(
            RUNNER_STATE.read().await.as_ref().unwrap().limits,
            Some(runner.configured_limits())
        );
        empty.close().await.unwrap();
        reset_globals().await;
    }

    #[tokio::test]
    async fn test_active_run_id_for_plan_rejects_other_plan() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (plan_a, plan_b, run_id) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(RunnerState::new(run_id, plan_b, 1, TriggerSource::Manual));
        }
        assert!(PlanRunner::active_run_id_for_plan(plan_a).await.is_err());
        assert_eq!(
            PlanRunner::active_run_id_for_plan(plan_b).await.unwrap(),
            run_id
        );
        reset_globals().await;
    }

    #[tokio::test]
    async fn test_force_cancel_wrong_run_leaves_flags_untouched() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (_runner, graph) = test_plan_runner_with_graph();
        let graph: Arc<dyn GraphStore> = graph;
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(RunnerState::new(
                Uuid::new_v4(),
                Uuid::new_v4(),
                1,
                TriggerSource::Manual,
            ));
        }
        let bits = 5.0f64.to_bits();
        RUNNER_BUDGET.store(bits, std::sync::atomic::Ordering::Relaxed);

        let res = PlanRunner::force_cancel(Uuid::new_v4(), graph, None).await;

        assert!(res.is_err());
        assert!(!RUNNER_CANCEL.load(Ordering::SeqCst), "cancel flag leaked");
        assert_eq!(
            RUNNER_BUDGET.load(std::sync::atomic::Ordering::Relaxed),
            bits,
            "budget override cleared"
        );
        reset_globals().await;
    }

    #[test]
    fn test_default_max_parallel_tasks_is_bounded() {
        // The runner must NOT default to unbounded wave fan-out. A finite cap is the
        // prerequisite for coordinated multi-scale execution and for safely hosting
        // intra-task Dynamic Workflows (which themselves fan out up to 16 sub-agents).
        let cfg = RunnerConfig::default();
        assert_eq!(cfg.max_parallel_tasks, 4);
        assert_ne!(
            cfg.max_parallel_tasks, 0,
            "0 means unlimited; must not be the default"
        );
    }

    /// Pins the throttle invariant used by `execute_wave`: with a semaphore of N
    /// permits, no more than N spawned tasks run their critical section concurrently,
    /// while all of them still eventually complete. This mirrors the exact
    /// `Arc<Semaphore>` + `acquire_owned()` pattern guarding agent-session spawns.
    #[tokio::test]
    async fn test_wave_semaphore_caps_concurrency() {
        use std::sync::atomic::{AtomicUsize, Ordering as AOrd};
        use tokio::task::JoinSet;

        const CAP: usize = 4;
        const TASKS: usize = 20;

        let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(CAP));
        let live = std::sync::Arc::new(AtomicUsize::new(0));
        let peak = std::sync::Arc::new(AtomicUsize::new(0));
        let done = std::sync::Arc::new(AtomicUsize::new(0));

        let mut join_set: JoinSet<()> = JoinSet::new();
        for _ in 0..TASKS {
            let sem = sem.clone();
            let live = live.clone();
            let peak = peak.clone();
            let done = done.clone();
            join_set.spawn(async move {
                let _permit = sem.acquire_owned().await.ok();
                let now = live.fetch_add(1, AOrd::SeqCst) + 1;
                peak.fetch_max(now, AOrd::SeqCst);
                // Hold the permit across an await point, like a real task session.
                tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                live.fetch_sub(1, AOrd::SeqCst);
                done.fetch_add(1, AOrd::SeqCst);
            });
        }
        while join_set.join_next().await.is_some() {}

        assert_eq!(done.load(AOrd::SeqCst), TASKS, "every task must complete");
        assert!(
            peak.load(AOrd::SeqCst) <= CAP,
            "peak concurrency {} exceeded cap {CAP}",
            peak.load(AOrd::SeqCst)
        );
        assert!(
            peak.load(AOrd::SeqCst) >= 2,
            "with {TASKS} tasks and cap {CAP}, some real parallelism should occur"
        );
    }

    #[tokio::test]
    async fn test_status_when_no_run() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let status = PlanRunner::status().await;
        assert!(!status.running);
        assert!(status.run_id.is_none());
        assert_eq!(status.progress_pct, 0.0);
    }

    #[tokio::test]
    async fn test_status_when_running() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        let state = RunnerState::new(run_id, plan_id, 5, TriggerSource::Manual);
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(state);
        }
        let status = PlanRunner::status().await;
        assert!(status.running);
        assert_eq!(status.run_id, Some(run_id));
        assert_eq!(status.plan_id, Some(plan_id));
        assert_eq!(status.tasks_total, 5);
        assert_eq!(status.tasks_completed, 0);
        reset_globals().await;
    }

    #[tokio::test]
    async fn test_cancel_no_active_run() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let result = PlanRunner::cancel(Uuid::new_v4(), None).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("No active run"));
    }

    #[tokio::test]
    async fn test_cancel_sets_flag() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        let state = RunnerState::new(run_id, plan_id, 3, TriggerSource::Manual);
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(state);
        }

        let result = PlanRunner::cancel(run_id, None).await;
        assert!(result.is_ok());
        assert!(RUNNER_CANCEL.load(Ordering::SeqCst));
        reset_globals().await;
    }

    /// B36 — cancelling a run closes the delegated children of its executors,
    /// not just the executors themselves (the cascade reaches the leaves).
    #[tokio::test]
    async fn cancelling_a_run_closes_the_executors_delegated_children() {
        use crate::neo4j::GraphStore;

        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();

        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let dyn_graph: Arc<dyn GraphStore> = mock.clone();
        let manager = Arc::new(crate::chat::manager::ChatManager::new_without_memory(
            dyn_graph,
            crate::test_helpers::mock_app_state().meili,
            crate::chat::config::ChatConfig::default(),
        ));

        let executor = crate::test_helpers::test_chat_session(None);
        let mut child = crate::test_helpers::test_chat_session(None);
        child.spawned_by = Some(
            serde_json::json!({"type": "delegation", "parent_session_id": executor.id.to_string()})
                .to_string(),
        );
        for node in [&executor, &child] {
            manager.graph.create_chat_session(node).await.unwrap();
        }
        crate::chat::manager::test_support::insert_live_session_without_cli(
            &manager,
            &executor.id.to_string(),
        )
        .await;
        crate::chat::manager::test_support::insert_live_session_without_cli(
            &manager,
            &child.id.to_string(),
        )
        .await;

        let task_id = Uuid::new_v4();
        let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
        let mut agent = ActiveAgent::new(task_id, "executor".to_string());
        agent.session_id = Some(executor.id);
        agent.status = TaskRunStatus::Running;
        state.add_agent(agent);
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(state);
        }

        PlanRunner::cancel(run_id, Some(manager.clone()))
            .await
            .unwrap();

        assert!(
            !manager.is_session_active(&executor.id.to_string()).await,
            "the executor is closed"
        );
        assert!(
            !manager.is_session_active(&child.id.to_string()).await,
            "the delegated child is closed by the cascade"
        );
        reset_globals().await;
    }

    #[tokio::test]
    async fn test_cancel_wrong_run_id() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        let state = RunnerState::new(run_id, plan_id, 3, TriggerSource::Manual);
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(state);
        }

        let result = PlanRunner::cancel(Uuid::new_v4(), None).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("not running"));
        reset_globals().await;
    }

    #[test]
    fn test_runner_constraints_in_prompt() {
        let ctx = RunnerPromptContext::single_agent(String::new());
        let constraints = build_runner_constraints(&ctx);
        assert!(constraints.contains("## Runner Execution Mode"));
        assert!(constraints.contains("autonomous code execution agent"));
        assert!(constraints.contains("DO NOT"));
        assert!(constraints.contains("task(action: \"update\", status"));
        assert!(constraints.contains(".env"));
        assert!(constraints.contains("cargo check"));
    }

    // ---------------------------------------------------------------
    // RunMemory / TaskSummary unit tests
    // ---------------------------------------------------------------

    #[test]
    fn test_run_memory_to_markdown_empty() {
        let mem = RunMemory::default();
        assert_eq!(mem.to_markdown(), "");
    }

    #[test]
    fn test_run_memory_to_markdown_single_completed() {
        let mut mem = RunMemory::default();
        mem.record_completed(
            Uuid::new_v4(),
            "Setup CI".into(),
            1,
            vec!["abc1234".into()],
            vec!["ci.yml".into()],
        );
        let md = mem.to_markdown();
        assert!(md.contains("## Previous Tasks (Continuity Context)"));
        assert!(md.contains("### Wave 1 — Setup CI (completed)"));
        assert!(md.contains("**Commits:**"));
        assert!(md.contains("- `abc1234`"));
        assert!(md.contains("**Files modified:**"));
        assert!(md.contains("- `ci.yml`"));
    }

    #[test]
    fn test_run_memory_to_markdown_multiple_waves() {
        let mut mem = RunMemory::default();
        mem.record_completed(Uuid::new_v4(), "Task A".into(), 1, vec![], vec![]);
        mem.record_completed(
            Uuid::new_v4(),
            "Task B".into(),
            2,
            vec!["def5678".into()],
            vec!["src/main.rs".into(), "Cargo.toml".into()],
        );
        let md = mem.to_markdown();
        assert!(md.contains("### Wave 1 — Task A (completed)"));
        assert!(md.contains("### Wave 2 — Task B (completed)"));
        // Task A has no commits/files — sections should be absent for it
        // but present for Task B
        assert!(md.contains("- `def5678`"));
        assert!(md.contains("- `src/main.rs`"));
        assert!(md.contains("- `Cargo.toml`"));
    }

    #[test]
    fn test_run_memory_to_markdown_failed_task() {
        let mut mem = RunMemory::default();
        mem.record_failed(Uuid::new_v4(), "Broken task".into(), 1, "compilation error");
        let md = mem.to_markdown();
        assert!(md.contains("### Wave 1 — Broken task (failed: compilation error)"));
        // Failed tasks should NOT have commits/files sections
        assert!(!md.contains("**Commits:**"));
        assert!(!md.contains("**Files modified:**"));
    }

    #[test]
    fn test_run_memory_to_markdown_omits_empty_commits_and_files() {
        let mut mem = RunMemory::default();
        mem.record_completed(Uuid::new_v4(), "No artifacts".into(), 1, vec![], vec![]);
        let md = mem.to_markdown();
        assert!(md.contains("### Wave 1 — No artifacts (completed)"));
        assert!(!md.contains("**Commits:**"));
        assert!(!md.contains("**Files modified:**"));
    }

    #[test]
    fn test_run_memory_record_completed_stores_fields() {
        let task_id = Uuid::new_v4();
        let mut mem = RunMemory::default();
        mem.record_completed(
            task_id,
            "My task".into(),
            3,
            vec!["c1".into(), "c2".into()],
            vec!["f1.rs".into()],
        );
        assert_eq!(mem.summaries.len(), 1);
        let s = &mem.summaries[0];
        assert_eq!(s.task_id, task_id);
        assert_eq!(s.title, "My task");
        assert_eq!(s.wave_number, 3);
        assert_eq!(s.status, "completed");
        assert_eq!(s.commits, vec!["c1", "c2"]);
        assert_eq!(s.files_modified, vec!["f1.rs"]);
    }

    #[test]
    fn test_run_memory_record_failed_truncates_reason() {
        let mut mem = RunMemory::default();
        let long_reason = "x".repeat(300);
        mem.record_failed(Uuid::new_v4(), "Fail".into(), 1, &long_reason);
        let s = &mem.summaries[0];
        // status = "failed: " (8 chars) + truncated reason (200 chars) = 208 chars
        assert_eq!(s.status.len(), 208);
        assert!(s.status.starts_with("failed: "));
        assert!(s.status.ends_with("xxxx"));
    }

    #[test]
    fn test_run_memory_record_failed_short_reason_not_truncated() {
        let mut mem = RunMemory::default();
        mem.record_failed(Uuid::new_v4(), "Fail".into(), 1, "short reason");
        let s = &mem.summaries[0];
        assert_eq!(s.status, "failed: short reason");
    }

    #[test]
    fn test_run_status_default() {
        let status = RunStatus {
            running: false,
            run_id: None,
            plan_id: None,
            status: None,
            current_wave: None,
            current_task_id: None,
            current_task_title: None,
            active_agents: Vec::new(),
            progress_pct: 0.0,
            tasks_completed: 0,
            tasks_total: 0,
            elapsed_secs: 0.0,
            cost_usd: 0.0,
            max_cost_usd: 0.0,
            notional_usd: 0.0,
            tokens_used: 0,
            max_tokens: None,
        };
        let json = serde_json::to_string(&status).unwrap();
        assert!(json.contains("\"running\":false"));
        assert!(json.contains("\"active_agents\":[]"));
    }

    // ---------------------------------------------------------------
    // Helper: build a PlanRunner with mock stores
    // ---------------------------------------------------------------

    fn test_plan_runner() -> PlanRunner {
        use crate::chat::config::ChatConfig;
        use crate::chat::manager::ChatManager;
        use crate::meilisearch::mock::MockSearchStore;
        use crate::meilisearch::traits::SearchStore;
        use crate::neo4j::mock::MockGraphStore;
        use crate::notes::manager::NoteManager;
        use crate::orchestrator::context::ContextBuilder;
        use crate::plan::manager::PlanManager;

        let graph: Arc<dyn GraphStore> = Arc::new(MockGraphStore::new());
        let search: Arc<dyn SearchStore> = Arc::new(MockSearchStore::new());
        let chat_config = ChatConfig {
            provider_path: crate::chat::config::ProviderPath::Legacy,
            mcp_server_path: std::path::PathBuf::from("/dev/null"),
            nexus_tools_path: None,
            nexus_browser_path: None,
            obscura_path: None,
            default_model: "test".into(),
            max_sessions: 1,
            session_timeout: std::time::Duration::from_secs(10),
            person_wait_cap: crate::chat::manager::PERSON_WAIT_CAP,
            neo4j_uri: "bolt://mock:7687".into(),
            neo4j_user: "neo4j".into(),
            neo4j_password: "test".into(),
            meilisearch_url: "http://mock:7700".into(),
            meilisearch_key: "test".into(),
            nats_url: None,
            max_turns: 5,
            permission: Default::default(),
            auto_continue: false,
            auto_review: Default::default(),
            retry: Default::default(),
            process_path: None,
            claude_cli_path: None,
            auto_update_cli: false,
            auto_update_app: false,
            jwt_secret: None,
            server_port: 0,
            session_token_expiry_secs: 3600,
            read_only_mcp_tools: Vec::new(),
            lasting_rules_dir: None,
            native_turn_timeout_secs: None,
            native_session_max_tokens: None,
        };
        let chat_manager = Arc::new(ChatManager::new_without_memory(
            graph.clone(),
            search.clone(),
            chat_config,
        ));
        let plan_manager = Arc::new(PlanManager::new(graph.clone(), search.clone()));
        let note_manager = Arc::new(NoteManager::new(graph.clone(), search.clone()));
        let context_builder = Arc::new(ContextBuilder::new(
            graph.clone(),
            search.clone(),
            plan_manager,
            note_manager,
        ));
        let (event_tx, _) = broadcast::channel(16);
        PlanRunner::new(
            chat_manager,
            graph,
            context_builder,
            RunnerConfig::default(),
            event_tx,
        )
        .with_own_cancel_flag()
    }

    // ---------------------------------------------------------------
    // EventMetrics tests
    // ---------------------------------------------------------------

    #[test]
    fn test_event_metrics_default() {
        let m = EventMetrics::default();
        assert_eq!(m.tool_use_count, 0);
        assert!(m.tool_use_breakdown.is_empty());
        assert_eq!(m.error_count, 0);
        assert!(m.last_error.is_none());
    }

    #[test]
    fn test_event_metrics_mutation() {
        let mut breakdown = std::collections::HashMap::new();
        breakdown.insert("Edit".to_string(), 3u32);
        breakdown.insert("Bash".to_string(), 2u32);
        let m = EventMetrics {
            tool_use_count: 5,
            tool_use_breakdown: breakdown,
            error_count: 1,
            last_error: Some("something broke".into()),
            ..Default::default()
        };

        assert_eq!(m.tool_use_count, 5);
        assert_eq!(m.tool_use_breakdown.len(), 2);
        assert_eq!(m.tool_use_breakdown["Edit"], 3);
        assert_eq!(m.tool_use_breakdown["Bash"], 2);
        assert_eq!(m.error_count, 1);
        assert_eq!(m.last_error.as_deref(), Some("something broke"));
    }

    // ---------------------------------------------------------------
    // listen_for_result tests
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn test_listen_for_result_completed() {
        let runner = test_plan_runner();
        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        let run_id = Uuid::new_v4();

        // Send a ToolUse, then a Result
        tx.send(ChatEvent::ToolUse {
            id: "tu1".into(),
            tool: "Edit".into(),
            input: serde_json::json!({}),
            parent_tool_use_id: None,
            category: None,
            canonical: None,
        })
        .unwrap();

        tx.send(ChatEvent::ToolUse {
            id: "tu2".into(),
            tool: "Bash".into(),
            input: serde_json::json!({}),
            parent_tool_use_id: None,
            category: None,
            canonical: None,
        })
        .unwrap();

        tx.send(ChatEvent::ToolUse {
            id: "tu3".into(),
            tool: "Edit".into(),
            input: serde_json::json!({}),
            parent_tool_use_id: None,
            category: None,
            canonical: None,
        })
        .unwrap();

        tx.send(ChatEvent::Result {
            session_id: "s1".into(),
            duration_ms: 1000,
            cost_usd: Some(0.05),
            subtype: "success".into(),
            is_error: false,
            num_turns: Some(3),
            result_text: None,
            cost: None,
            usage: None,
            model: None,
            stop_reason: None,
            error_code: None,
            error_message: None,
        })
        .unwrap();

        let (result, metrics) = runner.listen_for_result(rx, run_id, None).await;

        assert_eq!(metrics.tool_use_count, 3);
        assert_eq!(metrics.tool_use_breakdown["Edit"], 2);
        assert_eq!(metrics.tool_use_breakdown["Bash"], 1);
        assert_eq!(metrics.error_count, 0);
        assert!(metrics.last_error.is_none());

        match result {
            EventListenResult::Completed {
                cost,
                is_error,
                subtype,
                ..
            } => {
                assert_eq!(cost.usd, Some(0.05));
                assert!(!is_error);
                assert_eq!(subtype, "success");
            }
            _ => panic!("Expected Completed variant"),
        }
    }

    #[tokio::test]
    async fn test_listen_for_result_tracks_errors() {
        let runner = test_plan_runner();
        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        let run_id = Uuid::new_v4();

        tx.send(ChatEvent::ToolResult {
            id: "tr1".into(),
            result: serde_json::json!("first error message"),
            is_error: true,
            parent_tool_use_id: None,
        })
        .unwrap();

        tx.send(ChatEvent::ToolResult {
            id: "tr2".into(),
            result: serde_json::json!({"error": "second error"}),
            is_error: true,
            parent_tool_use_id: None,
        })
        .unwrap();

        tx.send(ChatEvent::Result {
            session_id: "s1".into(),
            duration_ms: 500,
            cost_usd: Some(0.01),
            subtype: "success".into(),
            is_error: false,
            num_turns: None,
            result_text: None,
            cost: None,
            usage: None,
            model: None,
            stop_reason: None,
            error_code: None,
            error_message: None,
        })
        .unwrap();

        let (_result, metrics) = runner.listen_for_result(rx, run_id, None).await;

        assert_eq!(metrics.error_count, 2);
        // last_error should be from the second error event
        assert_eq!(metrics.last_error.as_deref(), Some("second error"));
    }

    #[tokio::test]
    async fn test_listen_for_result_error_truncation() {
        let runner = test_plan_runner();
        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        let run_id = Uuid::new_v4();

        let long_error = "x".repeat(1000);
        tx.send(ChatEvent::ToolResult {
            id: "tr1".into(),
            result: serde_json::json!(long_error),
            is_error: true,
            parent_tool_use_id: None,
        })
        .unwrap();

        tx.send(ChatEvent::Result {
            session_id: "s1".into(),
            duration_ms: 100,
            cost_usd: None,
            subtype: "success".into(),
            is_error: false,
            num_turns: None,
            result_text: None,
            cost: None,
            usage: None,
            model: None,
            stop_reason: None,
            error_code: None,
            error_message: None,
        })
        .unwrap();

        let (_result, metrics) = runner.listen_for_result(rx, run_id, None).await;

        assert_eq!(metrics.error_count, 1);
        // Error text should be truncated to 500 chars
        assert_eq!(metrics.last_error.as_ref().unwrap().len(), 500);
    }

    #[tokio::test]
    async fn test_listen_for_result_channel_closed() {
        let runner = test_plan_runner();
        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        let run_id = Uuid::new_v4();

        // Drop sender to close channel
        drop(tx);

        let (result, metrics) = runner.listen_for_result(rx, run_id, None).await;

        assert_eq!(metrics.tool_use_count, 0);
        match result {
            EventListenResult::ChannelClosed { cost_usd } => {
                assert!((cost_usd - 0.0).abs() < f64::EPSILON);
            }
            _ => panic!("Expected ChannelClosed variant"),
        }
    }

    #[tokio::test]
    async fn test_listen_for_result_cancelled() {
        let runner = test_plan_runner();
        let (_tx, rx) = broadcast::channel::<ChatEvent>(16);
        let run_id = Uuid::new_v4();

        // This runner's run is cancelled BEFORE it listens.
        runner.cancel.store(true, Ordering::SeqCst);
        let (result, _metrics) = runner.listen_for_result(rx, run_id, None).await;

        match result {
            EventListenResult::Cancelled { cost_usd } => {
                assert!((cost_usd - 0.0).abs() < f64::EPSILON);
            }
            _ => panic!("Expected Cancelled variant"),
        }
    }

    // ---------------------------------------------------------------
    // create_failure_gotcha tests
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn test_create_failure_gotcha_creates_note() {
        let runner = test_plan_runner();
        let task_id = Uuid::new_v4();
        let project_id = Uuid::new_v4();

        runner
            .create_failure_gotcha(
                task_id,
                "Build CI pipeline",
                "compilation failed",
                2,
                Some(project_id),
            )
            .await;

        // The mock graph store should have received the create_note call.
        // Use list_notes to retrieve notes from the mock store.
        let (notes, count) = runner
            .graph
            .list_notes(
                Some(project_id),
                None,
                &crate::notes::NoteFilters::default(),
            )
            .await
            .unwrap();

        assert_eq!(count, 1);
        assert_eq!(notes.len(), 1);
        let note = &notes[0];
        assert!(note.content.contains("Build CI pipeline"));
        assert!(note.content.contains("compilation failed"));
        assert!(note.content.contains("2 Retry(ies)"));
        assert_eq!(note.note_type, crate::notes::NoteType::Gotcha);
        assert_eq!(note.importance, crate::notes::NoteImportance::High);
        assert!(note.tags.contains(&"auto-generated".to_string()));
        assert!(note.tags.contains(&"task-failure".to_string()));
        assert!(note.tags.contains(&"retry-exhausted".to_string()));
        assert!(note.tags.contains(&format!("task:{}", task_id)));
    }

    #[tokio::test]
    async fn test_create_failure_gotcha_without_project() {
        let runner = test_plan_runner();
        let task_id = Uuid::new_v4();

        // Should not panic even with project_id = None
        runner
            .create_failure_gotcha(task_id, "Task title", "some error", 1, None)
            .await;
    }

    // ---------------------------------------------------------------
    // on_task_failed tests
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn test_on_task_failed_should_retry() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let runner = test_plan_runner();
        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        let task_id = Uuid::new_v4();

        // Set up RUNNER_STATE with a state that has 0 retries for this task
        {
            let state = RunnerState::new(run_id, plan_id, 3, TriggerSource::Manual);
            let mut global = RUNNER_STATE.write().await;
            *global = Some(state);
        }

        // RunnerConfig default max_retries = 1, so retry_count 0 < 1 → should retry
        let result = runner
            .on_task_failed(run_id, plan_id, task_id, "test error", 5.0, 0.01)
            .await
            .unwrap();

        assert!(result, "Should return true when retries are available");

        // Verify retry count was incremented
        {
            let global = RUNNER_STATE.read().await;
            let s = global.as_ref().unwrap();
            assert_eq!(s.retry_counts.get(&task_id).copied(), Some(1));
        }
        reset_globals().await;
    }

    #[tokio::test]
    async fn test_on_task_failed_no_retry_when_exhausted() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let runner = test_plan_runner();
        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        let task_id = Uuid::new_v4();

        // Set up RUNNER_STATE with retry_count already at max_retries (1)
        {
            let mut state = RunnerState::new(run_id, plan_id, 3, TriggerSource::Manual);
            state.retry_counts.insert(task_id, 1); // already at max
            let mut global = RUNNER_STATE.write().await;
            *global = Some(state);
        }

        // retry_count 1 >= max_retries 1 → should NOT retry
        let result = runner
            .on_task_failed(run_id, plan_id, task_id, "final failure", 10.0, 0.05)
            .await
            .unwrap();

        assert!(!result, "Should return false when retries exhausted");
        reset_globals().await;
    }

    #[tokio::test]
    async fn test_on_task_failed_no_retry_without_state() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let runner = test_plan_runner();
        let result = runner
            .on_task_failed(
                Uuid::new_v4(),
                Uuid::new_v4(),
                Uuid::new_v4(),
                "err",
                1.0,
                0.0,
            )
            .await
            .unwrap();

        assert!(!result, "Should return false when no runner state");
        reset_globals().await;
    }

    // ---------------------------------------------------------------
    // WaveResult tests
    // ---------------------------------------------------------------

    #[test]
    fn test_wave_result_empty() {
        let wr = WaveResult {
            tasks_completed: vec![],
            tasks_failed: vec![],
            wave_cost_usd: 0.0,
            aborted: false,
        };
        assert!(wr.tasks_completed.is_empty());
        assert!(wr.tasks_failed.is_empty());
        assert!(!wr.aborted);
        assert!((wr.wave_cost_usd - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_wave_result_with_completed_and_failed() {
        let id1 = Uuid::new_v4();
        let id2 = Uuid::new_v4();
        let id3 = Uuid::new_v4();
        let wr = WaveResult {
            tasks_completed: vec![id1, id2],
            tasks_failed: vec![(id3, "timeout".to_string())],
            wave_cost_usd: 1.23,
            aborted: false,
        };
        assert_eq!(wr.tasks_completed.len(), 2);
        assert_eq!(wr.tasks_failed.len(), 1);
        assert_eq!(wr.tasks_failed[0].0, id3);
        assert_eq!(wr.tasks_failed[0].1, "timeout");
        assert!((wr.wave_cost_usd - 1.23).abs() < f64::EPSILON);
    }

    #[test]
    fn test_wave_result_aborted() {
        let wr = WaveResult {
            tasks_completed: vec![Uuid::new_v4()],
            tasks_failed: vec![],
            wave_cost_usd: 5.0,
            aborted: true,
        };
        assert!(wr.aborted);
    }

    // ---------------------------------------------------------------
    // TaskExecutionResult tests
    // ---------------------------------------------------------------

    #[test]
    fn test_task_execution_result_session_id() {
        use crate::runner::models::TaskResult;

        let session = Uuid::new_v4();
        let exec_id = Uuid::new_v4();
        let ter = TaskExecutionResult {
            result: TaskResult::Success {
                cost_usd: 0.05,
                duration_secs: 30.0,
            },
            session_id: Some(session),
            activated_skill_ids: vec![],
            persona_ids: vec![],
            agent_execution_id: exec_id,
            agent_execution: None,
            report: None,
        };
        assert_eq!(ter.session_id(), Some(session));
    }

    #[test]
    fn test_task_execution_result_no_session() {
        use crate::runner::models::TaskResult;

        let ter = TaskExecutionResult {
            result: TaskResult::Failed {
                reason: "test failure".into(),
                attempts: 2,
                cost_usd: 0.1,
            },
            session_id: None,
            activated_skill_ids: vec![Uuid::new_v4()],
            persona_ids: vec![Uuid::new_v4()],
            agent_execution_id: Uuid::new_v4(),
            agent_execution: None,
            report: None,
        };
        assert_eq!(ter.session_id(), None);
    }

    #[test]
    fn test_task_execution_result_with_report() {
        use crate::runner::models::{TaskExecutionReport, TaskResult};

        let report = TaskExecutionReport {
            tool_use_count: 10,
            tool_use_breakdown: {
                let mut m = std::collections::HashMap::new();
                m.insert("Edit".into(), 7);
                m.insert("Bash".into(), 3);
                m
            },
            error_count: 1,
            last_error: Some("compile error".into()),
            files_modified: vec!["src/main.rs".into()],
            commits: vec!["abc1234".into()],
            agent_success: true,
            cost_usd: 0.05,
            duration_secs: 45.0,
            confidence_score: 0.85,
        };

        let ter = TaskExecutionResult {
            result: TaskResult::Success {
                cost_usd: 0.05,
                duration_secs: 45.0,
            },
            session_id: Some(Uuid::new_v4()),
            activated_skill_ids: vec![],
            persona_ids: vec![],
            agent_execution_id: Uuid::new_v4(),
            agent_execution: None,
            report: Some(report),
        };

        assert!(ter.report.is_some());
        let r = ter.report.as_ref().unwrap();
        assert_eq!(r.tool_use_count, 10);
        assert_eq!(r.error_count, 1);
        assert!(r.agent_success);
        assert!((r.confidence_score - 0.85).abs() < f64::EPSILON);
    }

    // ---------------------------------------------------------------
    // finalize_steps tests
    // ---------------------------------------------------------------

    /// Helper: build a PlanRunner that shares a MockGraphStore we can seed
    fn test_plan_runner_with_graph() -> (PlanRunner, Arc<crate::neo4j::mock::MockGraphStore>) {
        use crate::chat::config::ChatConfig;
        use crate::chat::manager::ChatManager;
        use crate::meilisearch::mock::MockSearchStore;
        use crate::meilisearch::traits::SearchStore;
        use crate::neo4j::mock::MockGraphStore;
        use crate::notes::manager::NoteManager;
        use crate::orchestrator::context::ContextBuilder;
        use crate::plan::manager::PlanManager;

        let mock_graph = Arc::new(MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock_graph.clone();
        let search: Arc<dyn SearchStore> = Arc::new(MockSearchStore::new());
        let chat_config = ChatConfig {
            provider_path: crate::chat::config::ProviderPath::Legacy,
            mcp_server_path: std::path::PathBuf::from("/dev/null"),
            nexus_tools_path: None,
            nexus_browser_path: None,
            obscura_path: None,
            default_model: "test".into(),
            max_sessions: 1,
            session_timeout: std::time::Duration::from_secs(10),
            person_wait_cap: crate::chat::manager::PERSON_WAIT_CAP,
            neo4j_uri: "bolt://mock:7687".into(),
            neo4j_user: "neo4j".into(),
            neo4j_password: "test".into(),
            meilisearch_url: "http://mock:7700".into(),
            meilisearch_key: "test".into(),
            nats_url: None,
            max_turns: 5,
            permission: Default::default(),
            auto_continue: false,
            auto_review: Default::default(),
            retry: Default::default(),
            process_path: None,
            claude_cli_path: None,
            auto_update_cli: false,
            auto_update_app: false,
            jwt_secret: None,
            server_port: 0,
            session_token_expiry_secs: 3600,
            read_only_mcp_tools: Vec::new(),
            lasting_rules_dir: None,
            native_turn_timeout_secs: None,
            native_session_max_tokens: None,
        };
        let chat_manager = Arc::new(ChatManager::new_without_memory(
            graph.clone(),
            search.clone(),
            chat_config,
        ));
        let plan_manager = Arc::new(PlanManager::new(graph.clone(), search.clone()));
        let note_manager = Arc::new(NoteManager::new(graph.clone(), search.clone()));
        let context_builder = Arc::new(ContextBuilder::new(
            graph.clone(),
            search.clone(),
            plan_manager,
            note_manager,
        ));
        let (event_tx, _) = broadcast::channel(16);
        let runner = PlanRunner::new(
            chat_manager,
            graph,
            context_builder,
            RunnerConfig::default(),
            event_tx,
        )
        .with_own_cancel_flag();
        (runner, mock_graph)
    }

    #[tokio::test]
    async fn test_finalize_steps_on_success() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // 2 pending steps + 1 already completed
        let mut step1 = test_step(1, "Write code");
        step1.status = StepStatus::Pending;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Run tests");
        step2.status = StepStatus::InProgress;
        graph.create_step(task_id, &step2).await.unwrap();

        let mut step3 = test_step(3, "Already done");
        step3.status = StepStatus::Completed;
        graph.create_step(task_id, &step3).await.unwrap();

        // finalize_steps with Success outcome
        let result = TaskResult::Success {
            cost_usd: 0.1,
            duration_secs: 30.0,
        };
        let breakdown = runner.finalize_steps(task_id, &result, "/tmp").await;

        // Verify breakdown
        assert_eq!(breakdown.total, 3);
        assert_eq!(breakdown.completed, 3); // 1 already + 2 finalized
        assert_eq!(breakdown.skipped, 0);
        assert_eq!(breakdown.pending, 0);

        // Verify: pending and in_progress → completed, already completed stays
        let steps = graph.get_task_steps(task_id).await.unwrap();
        for step in &steps {
            assert_eq!(
                step.status,
                StepStatus::Completed,
                "Step '{}' should be Completed, got {:?}",
                step.description,
                step.status
            );
        }
    }

    /// No agent works on a step once the run stopped: an `in_progress` step goes
    /// back to `pending` on every outcome that stops the run (a dashboard counts
    /// in-progress steps as running), and a pending one is left alone.
    #[tokio::test]
    async fn an_in_progress_step_goes_back_to_pending_when_the_run_stops() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let outcomes = [
            TaskResult::Failed {
                reason: "Agent crashed".to_string(),
                attempts: 1,
                cost_usd: 0.05,
            },
            // /tmp holds no recent commit: a timeout without proof of work.
            TaskResult::Timeout {
                duration_secs: 60.0,
                cost_usd: 0.05,
            },
            TaskResult::BudgetExceeded {
                cumulated_cost_usd: 2.0,
                limit_usd: 1.0,
                cumulated_tokens: None,
                limit_tokens: None,
            },
        ];
        for outcome in outcomes {
            let (runner, graph) = test_plan_runner_with_graph();
            let plan = test_plan();
            graph.create_plan(&plan).await.unwrap();
            let mut task = test_task();
            task.status = TaskStatus::InProgress;
            graph.create_task(plan.id, &task).await.unwrap();
            let mut running = test_step(0, "Running");
            running.status = StepStatus::InProgress;
            graph.create_step(task.id, &running).await.unwrap();
            graph
                .create_step(task.id, &test_step(1, "Waiting"))
                .await
                .unwrap();

            runner.finalize_steps(task.id, &outcome, "/tmp").await;

            let steps = graph.get_task_steps(task.id).await.unwrap();
            for step in &steps {
                assert_eq!(
                    step.status,
                    StepStatus::Pending,
                    "{outcome:?}: '{}' should be pending",
                    step.description
                );
            }
        }
    }

    /// Tasks that failed BEFORE the runner stopped closing steps as skipped have
    /// those steps `skipped` in the database. Retried now, the prompt must not
    /// forbid them: the legend leaves the decision to the acceptance criteria.
    #[tokio::test]
    async fn a_retried_task_with_steps_already_skipped_in_the_store_is_not_forbidden_them() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::orchestrator::brief::SKIPPED_STEPS_LEGEND;
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();
        let plan = test_plan();
        graph.create_plan(&plan).await.unwrap();
        let mut task = test_task();
        task.status = TaskStatus::Failed;
        graph.create_task(plan.id, &task).await.unwrap();
        for (order, name) in [(0, "Write code"), (1, "Run tests"), (2, "Update docs")] {
            let mut step = test_step(order, name);
            step.status = StepStatus::Skipped;
            graph.create_step(task.id, &step).await.unwrap();
        }

        crate::modules::plan_runs::to_do_again(graph.as_ref(), plan.id, task.id)
            .await
            .expect("a failed task with no active run is retried");

        let context = runner
            .context_builder
            .build_context(task.id, plan.id)
            .await
            .unwrap();
        let alone = crate::orchestrator::brief::alone(&context).build();
        let told = crate::orchestrator::brief::of(&context).build();
        for prompt in [&alone, &told] {
            for name in ["Write code", "Run tests", "Update docs"] {
                assert!(prompt.contains(name), "{prompt}");
            }
            assert_eq!(
                prompt.matches(SKIPPED_STEPS_LEGEND.trim_end()).count(),
                1,
                "{prompt}"
            );
            assert!(!prompt.to_lowercase().contains("do not do"), "{prompt}");
            assert!(
                !prompt.to_lowercase().contains("ruled out, do not"),
                "{prompt}"
            );
        }
    }

    /// An agent finds the files of its task from the directory that it works in, which may be a copy of the project's; the
    /// graph has them by their whole path.
    #[tokio::test]
    async fn the_files_of_a_task_are_named_for_the_agent_and_for_the_graph() {
        use crate::test_helpers::{test_plan, test_project};

        let (runner, graph) = test_plan_runner_with_graph();
        let mut project = test_project();
        project.root_path = "/code/app".into();
        graph.create_project(&project).await.unwrap();
        let mut plan = test_plan();
        plan.project_id = None;
        graph.create_plan(&plan).await.unwrap();
        let of_it = graph.link_plan_to_project(plan.id, project.id);
        of_it.await.unwrap();
        for name in ["lib", "main"] {
            let file = crate::neo4j::models::FileNode {
                path: format!("/code/app/src/{name}.rs"),
                language: "rust".into(),
                hash: "h".into(),
                last_parsed: chrono::Utc::now(),
                project_id: Some(project.id),
            };
            graph.upsert_file(&file).await.unwrap();
        }
        let names = ["src/lib.rs", "/code/app/src/main.rs", "src/new.rs"];
        let names = names.map(String::from).to_vec();
        let (told, known) = runner.files_of(names, plan.id).await;
        assert_eq!(told, ["src/lib.rs", "src/main.rs", "src/new.rs"]);
        let there = ["/code/app/src/lib.rs", "/code/app/src/main.rs"];
        assert_eq!(known, [there[0], there[1], "src/new.rs"]);
    }

    /// A failed run leaves its unreached steps to do, and the retry of the task
    /// goes through `to_do_again` (the path that `POST /run/tasks/{task_id}/retry` takes): the
    /// prompt of the retried task lists them as to-do, with no order to skip them.
    #[tokio::test]
    async fn a_retried_task_is_told_its_unreached_steps_are_still_to_do() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();
        let plan = test_plan();
        graph.create_plan(&plan).await.unwrap();
        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        graph.create_task(plan.id, &task).await.unwrap();
        graph
            .create_step(task.id, &test_step(0, "Write code"))
            .await
            .unwrap();
        graph
            .create_step(task.id, &test_step(1, "Run tests"))
            .await
            .unwrap();

        // The run fails: the task is failed, its steps are not finalized as skipped.
        let failed = TaskResult::Failed {
            reason: "Agent crashed".to_string(),
            attempts: 1,
            cost_usd: 0.05,
        };
        runner.finalize_steps(task.id, &failed, "/tmp").await;
        graph
            .update_task_status(task.id, TaskStatus::Failed)
            .await
            .unwrap();
        for step in graph.get_task_steps(task.id).await.unwrap() {
            assert_eq!(step.status, StepStatus::Pending, "{}", step.description);
        }

        // The retry: the same path as `POST /run/tasks/{task_id}/retry`.
        crate::modules::plan_runs::to_do_again(graph.as_ref(), plan.id, task.id)
            .await
            .expect("a failed task with no active run is retried");
        assert_eq!(
            graph.get_task(task.id).await.unwrap().unwrap().status,
            TaskStatus::Pending
        );

        let context = runner
            .context_builder
            .build_context(task.id, plan.id)
            .await
            .unwrap();
        let alone = crate::orchestrator::brief::alone(&context).build();
        let told = crate::orchestrator::brief::of(&context).build();
        for prompt in [&alone, &told] {
            assert!(prompt.contains("[ ] 1. Write code"), "{prompt}");
            assert!(prompt.contains("[ ] 2. Run tests"), "{prompt}");
            assert!(!prompt.contains("[-]"), "{prompt}");
            assert!(!prompt.to_lowercase().contains("do not do"), "{prompt}");
        }
    }

    #[tokio::test]
    async fn test_finalize_steps_on_error_leaves_unreached_steps_to_do() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let step1 = test_step(1, "Write code");
        graph.create_step(task_id, &step1).await.unwrap();

        let step2 = test_step(2, "Run tests");
        graph.create_step(task_id, &step2).await.unwrap();

        // finalize_steps with Failed outcome
        let result = TaskResult::Failed {
            reason: "Agent crashed".to_string(),
            attempts: 1,
            cost_usd: 0.05,
        };
        runner.finalize_steps(task_id, &result, "/tmp").await;

        // Verify: a run that stopped leaves the unreached steps to do (issue #1189)
        let steps = graph.get_task_steps(task_id).await.unwrap();
        for step in &steps {
            assert_eq!(
                step.status,
                StepStatus::Pending,
                "Step '{}' should stay Pending (to do) when the run stops, got {:?}",
                step.description,
                step.status
            );
        }
    }

    #[tokio::test]
    async fn test_finalize_steps_on_budget_exceeded_leaves_unreached_steps_to_do() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let step1 = test_step(1, "Pending step");
        graph.create_step(task_id, &step1).await.unwrap();

        let result = TaskResult::BudgetExceeded {
            cumulated_cost_usd: 10.0,
            limit_usd: 5.0,
            cumulated_tokens: None,
            limit_tokens: None,
        };
        runner.finalize_steps(task_id, &result, "/tmp").await;

        let steps = graph.get_task_steps(task_id).await.unwrap();
        assert_eq!(steps[0].status, StepStatus::Pending);
    }

    #[tokio::test]
    async fn test_finalize_steps_noop_when_all_completed() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let mut step1 = test_step(1, "Already done");
        step1.status = StepStatus::Completed;
        graph.create_step(task_id, &step1).await.unwrap();

        // finalize_steps should be a no-op (all already completed)
        let result = TaskResult::Success {
            cost_usd: 0.1,
            duration_secs: 10.0,
        };
        let breakdown = runner.finalize_steps(task_id, &result, "/tmp").await;

        assert_eq!(breakdown.total, 1);
        assert_eq!(breakdown.completed, 1);
        assert_eq!(breakdown.skipped, 0);
        assert_eq!(breakdown.pending, 0);

        let steps = graph.get_task_steps(task_id).await.unwrap();
        assert_eq!(steps[0].status, StepStatus::Completed);
    }

    // === Step Completion Guard Tests ===

    #[tokio::test]
    async fn test_step_guard_some_completed_returns_ok() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // 1 completed + 1 skipped + 1 pending
        let mut step1 = test_step(1, "Completed step");
        step1.status = StepStatus::Completed;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Skipped step");
        step2.status = StepStatus::Skipped;
        graph.create_step(task_id, &step2).await.unwrap();

        let step3 = test_step(3, "Pending step");
        graph.create_step(task_id, &step3).await.unwrap();

        let result = TaskResult::Success {
            cost_usd: 0.1,
            duration_secs: 30.0,
        };
        let breakdown = runner.finalize_steps(task_id, &result, "/tmp").await;

        // Guard should NOT trigger: 1 completed before + 1 finalized = 2 completed
        assert_eq!(breakdown.total, 3);
        assert!(
            breakdown.completed >= 1,
            "At least 1 step should be completed"
        );
        // This means the guard (total > 0 && completed == 0) would be false → task stays Success
    }

    #[tokio::test]
    async fn test_step_guard_all_skipped_triggers() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // All steps already skipped (agent skipped them all)
        let mut step1 = test_step(1, "Skipped step 1");
        step1.status = StepStatus::Skipped;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Skipped step 2");
        step2.status = StepStatus::Skipped;
        graph.create_step(task_id, &step2).await.unwrap();

        let result = TaskResult::Success {
            cost_usd: 0.1,
            duration_secs: 30.0,
        };
        let breakdown = runner.finalize_steps(task_id, &result, "/tmp").await;

        // Guard SHOULD trigger: total=2, completed=0, skipped=2
        assert_eq!(breakdown.total, 2);
        assert_eq!(breakdown.completed, 0);
        assert_eq!(breakdown.skipped, 2);
        // In execute_task, this would override Success → Failed
    }

    #[tokio::test]
    async fn test_step_guard_no_steps_returns_ok() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // No steps at all
        let result = TaskResult::Success {
            cost_usd: 0.1,
            duration_secs: 30.0,
        };
        let breakdown = runner.finalize_steps(task_id, &result, "/tmp").await;

        // Guard should NOT trigger: total=0, so condition (total > 0 && completed == 0) is false
        assert_eq!(breakdown.total, 0);
        assert_eq!(breakdown.completed, 0);
        // No steps = task with no defined steps → Success is valid
    }

    // === Step coherence tests ===

    #[tokio::test]
    async fn test_check_step_coherence_all_completed_returns_true() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // All steps completed
        let mut step1 = test_step(1, "Write code");
        step1.status = StepStatus::Completed;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Run tests");
        step2.status = StepStatus::Completed;
        graph.create_step(task_id, &step2).await.unwrap();

        // All steps completed → should return Some(true)
        let result = runner.check_step_coherence(task_id).await;
        assert_eq!(result, Some(true));
    }

    #[tokio::test]
    async fn test_check_step_coherence_all_pending_returns_false() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // All steps still pending (agent did nothing)
        let step1 = test_step(1, "Write code");
        graph.create_step(task_id, &step1).await.unwrap();

        let step2 = test_step(2, "Run tests");
        graph.create_step(task_id, &step2).await.unwrap();

        // All pending → should return Some(false) (suspicious)
        let result = runner.check_step_coherence(task_id).await;
        assert_eq!(result, Some(false));
    }

    #[tokio::test]
    async fn test_check_step_coherence_mixed_returns_none() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // Mixed: 1 completed, 1 pending
        let mut step1 = test_step(1, "Write code");
        step1.status = StepStatus::Completed;
        graph.create_step(task_id, &step1).await.unwrap();

        let step2 = test_step(2, "Run tests");
        graph.create_step(task_id, &step2).await.unwrap();

        // Mixed → should return None (inconclusive)
        let result = runner.check_step_coherence(task_id).await;
        assert_eq!(result, None);
    }

    #[tokio::test]
    async fn test_check_step_coherence_no_steps_returns_none() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // No steps → should return None
        let result = runner.check_step_coherence(task_id).await;
        assert_eq!(result, None);
    }

    // === Pure function tests: validate_cwd ===

    #[test]
    fn test_validate_cwd_no_root_path() {
        let result = validate_cwd("/some/path", None, &CwdValidation::Warn);
        assert_eq!(
            result,
            CwdResolution::NoRootPath {
                resolved_cwd: "/some/path".to_string()
            }
        );
    }

    #[test]
    fn test_validate_cwd_empty_root_path() {
        let result = validate_cwd("/some/path", Some(""), &CwdValidation::Warn);
        assert_eq!(
            result,
            CwdResolution::NoRootPath {
                resolved_cwd: "/some/path".to_string()
            }
        );
    }

    #[test]
    fn test_validate_cwd_dot_fallback_to_root() {
        let result = validate_cwd(".", Some("/tmp"), &CwdValidation::Warn);
        assert!(matches!(result, CwdResolution::FallbackToRoot { .. }));
        if let CwdResolution::FallbackToRoot { resolved_cwd } = result {
            assert_eq!(resolved_cwd, "/tmp");
        }
    }

    #[test]
    fn test_validate_cwd_empty_fallback_to_root() {
        let result = validate_cwd("", Some("/tmp"), &CwdValidation::Warn);
        assert!(matches!(result, CwdResolution::FallbackToRoot { .. }));
    }

    #[test]
    fn test_validate_cwd_matching_paths() {
        // Use /tmp which exists and canonicalizes to itself
        let result = validate_cwd("/tmp", Some("/tmp"), &CwdValidation::Warn);
        assert!(
            matches!(result, CwdResolution::Match { .. }),
            "Expected Match, got {:?}",
            result
        );
    }

    #[test]
    fn test_validate_cwd_mismatch_warn_mode() {
        let result = validate_cwd("/tmp", Some("/var"), &CwdValidation::Warn);
        assert!(
            matches!(result, CwdResolution::Mismatch { .. }),
            "Expected Mismatch, got {:?}",
            result
        );
        if let CwdResolution::Mismatch {
            resolved_cwd,
            root_path,
        } = result
        {
            assert_eq!(resolved_cwd, "/tmp");
            // root_path is the expanded/original value
            assert!(!root_path.is_empty());
        }
    }

    #[test]
    fn test_validate_cwd_mismatch_strict_mode() {
        let result = validate_cwd("/tmp", Some("/var"), &CwdValidation::Strict);
        assert!(
            matches!(result, CwdResolution::StrictMismatch { .. }),
            "Expected StrictMismatch, got {:?}",
            result
        );
        if let CwdResolution::StrictMismatch { cwd, root_path } = result {
            assert_eq!(cwd, "/tmp");
            assert!(!root_path.is_empty());
        }
    }

    #[test]
    fn test_validate_cwd_tilde_expansion() {
        // The ~ should be expanded using $HOME
        let home = std::env::var("HOME").unwrap_or_default();
        if !home.is_empty() {
            let result = validate_cwd(".", Some("~/nonexistent"), &CwdValidation::Warn);
            if let CwdResolution::FallbackToRoot { resolved_cwd } = result {
                assert!(
                    resolved_cwd.starts_with(&home),
                    "Expected path to start with HOME={}, got {}",
                    home,
                    resolved_cwd
                );
                assert!(!resolved_cwd.contains('~'));
            }
        }
    }

    #[test]
    fn test_validate_cwd_nonexistent_paths_still_compare() {
        // Even if paths don't exist, canonicalize falls back to raw comparison
        let result = validate_cwd(
            "/nonexistent/path/a",
            Some("/nonexistent/path/b"),
            &CwdValidation::Warn,
        );
        assert!(
            matches!(result, CwdResolution::Mismatch { .. }),
            "Expected Mismatch for non-existent different paths, got {:?}",
            result
        );
    }

    // === Pure function tests: validate_affected_files ===

    #[test]
    fn test_validate_affected_files_empty_list_is_valid() {
        let (valid, missing) = validate_affected_files(&[], "/tmp");
        assert!(valid);
        assert!(missing.is_empty());
    }

    #[test]
    fn test_validate_affected_files_all_missing() {
        let files = vec![
            "nonexistent/foo.rs".to_string(),
            "nonexistent/bar.rs".to_string(),
        ];
        let (valid, missing) = validate_affected_files(&files, "/tmp");
        assert!(!valid);
        assert_eq!(missing.len(), 2);
    }

    #[test]
    fn test_validate_affected_files_at_least_one_exists() {
        // Use a file that always exists on any system
        let files = vec!["nonexistent/foo.rs".to_string()];
        // /tmp should exist, but none of the relative files do
        let (valid, _) = validate_affected_files(&files, "/tmp");
        assert!(!valid);

        // Now test with an absolute path that exists
        let files_with_existing = vec![
            "/tmp".to_string(), // exists (it's a dir, but Path::exists returns true)
            "nonexistent/bar.rs".to_string(),
        ];
        let (valid2, missing2) = validate_affected_files(&files_with_existing, "/");
        assert!(valid2);
        assert_eq!(missing2.len(), 1);
        assert_eq!(missing2[0], "nonexistent/bar.rs");
    }

    #[test]
    fn test_validate_affected_files_resolves_from_workspace_root() {
        // Multi-repo plan: run started in <root>/frontend, paths written as
        // "backend/..." relative to <root>.
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("backend/src")).unwrap();
        std::fs::create_dir_all(root.path().join("frontend")).unwrap();
        std::fs::write(root.path().join("backend/src/lib.rs"), "").unwrap();
        let cwd = root.path().join("frontend");
        let files = vec![
            "backend/src/lib.rs".to_string(),
            "backend/ghost.rs".to_string(),
        ];
        let (valid, missing) = validate_affected_files(&files, cwd.to_str().unwrap());
        assert!(valid, "workspace-root-relative path must count as existing");
        assert_eq!(missing, vec!["backend/ghost.rs".to_string()]);
    }

    // === Pure function tests: should_step_guard_trigger ===

    #[test]
    fn test_step_guard_trigger_all_skipped() {
        let breakdown = StepBreakdown {
            completed: 0,
            skipped: 3,
            pending: 0,
            total: 3,
        };
        assert!(should_step_guard_trigger(&breakdown));
    }

    #[test]
    fn test_step_guard_trigger_some_completed() {
        let breakdown = StepBreakdown {
            completed: 1,
            skipped: 2,
            pending: 0,
            total: 3,
        };
        assert!(!should_step_guard_trigger(&breakdown));
    }

    #[test]
    fn test_step_guard_trigger_no_steps() {
        let breakdown = StepBreakdown {
            completed: 0,
            skipped: 0,
            pending: 0,
            total: 0,
        };
        assert!(!should_step_guard_trigger(&breakdown));
    }

    #[test]
    fn test_step_guard_trigger_all_pending() {
        let breakdown = StepBreakdown {
            completed: 0,
            skipped: 0,
            pending: 5,
            total: 5,
        };
        assert!(should_step_guard_trigger(&breakdown));
    }

    #[test]
    fn test_step_guard_trigger_default_breakdown() {
        let breakdown = StepBreakdown::default();
        assert!(!should_step_guard_trigger(&breakdown));
    }

    // === emit_event tests for new variants ===

    #[test]
    fn test_emit_event_new_variants_broadcast() {
        let (event_tx, mut rx) = broadcast::channel(16);
        // We just test that new event variants can be sent through the channel
        let run_id = Uuid::new_v4();
        let task_id = Uuid::new_v4();

        let events = vec![
            RunnerEvent::TaskSpawningTimeout {
                run_id,
                task_id,
                task_title: "test task".to_string(),
                timeout_secs: 120,
            },
            RunnerEvent::CwdMismatch {
                run_id,
                cwd: "/wrong/path".to_string(),
                root_path: "/correct/path".to_string(),
            },
            RunnerEvent::TaskCompletedWithoutSteps {
                run_id,
                task_id,
                task_title: "test task".to_string(),
                steps_skipped: 3,
                steps_total: 3,
            },
        ];

        for event in &events {
            event_tx.send(event.clone()).unwrap();
        }

        // Verify all 3 events received
        for _ in 0..3 {
            let received = rx.try_recv();
            assert!(received.is_ok(), "Expected event, got {:?}", received);
        }
    }

    #[test]
    fn test_event_serialization_new_variants() {
        // RunnerEvent uses #[serde(tag = "event", rename_all = "snake_case")]
        let run_id = Uuid::new_v4();
        let task_id = Uuid::new_v4();

        // TaskSpawningTimeout → "event": "task_spawning_timeout"
        let event = RunnerEvent::TaskSpawningTimeout {
            run_id,
            task_id,
            task_title: "my task".to_string(),
            timeout_secs: 120,
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(
            json.contains("task_spawning_timeout"),
            "Expected 'task_spawning_timeout' in: {}",
            json
        );
        assert!(json.contains("120"));
        // Roundtrip
        let _: RunnerEvent = serde_json::from_str(&json).unwrap();

        // CwdMismatch → "event": "cwd_mismatch"
        let event = RunnerEvent::CwdMismatch {
            run_id,
            cwd: "/a".to_string(),
            root_path: "/b".to_string(),
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(
            json.contains("cwd_mismatch"),
            "Expected 'cwd_mismatch' in: {}",
            json
        );
        let _: RunnerEvent = serde_json::from_str(&json).unwrap();

        // TaskCompletedWithoutSteps → "event": "task_completed_without_steps"
        let event = RunnerEvent::TaskCompletedWithoutSteps {
            run_id,
            task_id,
            task_title: "task".to_string(),
            steps_skipped: 5,
            steps_total: 5,
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(
            json.contains("task_completed_without_steps"),
            "Expected 'task_completed_without_steps' in: {}",
            json
        );
        assert!(json.contains("steps_skipped"));
        let _: RunnerEvent = serde_json::from_str(&json).unwrap();
    }

    // === T7 skipped step: test session cleanup after on_task_completed ===

    #[tokio::test]
    async fn test_on_task_completed_removes_agent_from_active_agents() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // Set up RUNNER_STATE with an active agent for this task
        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test task".to_string()));
            *global = Some(state);
        }

        // Verify agent is present before
        {
            let global = RUNNER_STATE.read().await;
            let state = global
                .as_ref()
                .expect("RUNNER_STATE should be set by this test");
            assert!(
                state.get_agent(&task_id).is_some(),
                "Agent should be present before on_task_completed"
            );
        }

        // Call on_task_completed
        runner
            .on_task_completed(run_id, task_id, 10.0, 0.5, None, None)
            .await
            .unwrap();

        // Verify agent is removed after
        {
            let global = RUNNER_STATE.read().await;
            if let Some(ref state) = *global {
                assert!(
                    state.get_agent(&task_id).is_none(),
                    "Agent should be removed after on_task_completed"
                );
            }
            // If state is None, mark_task_completed already cleaned up — agent is gone
        }

        // Verify task status is completed
        let updated_task = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(updated_task.status, TaskStatus::Completed);

        // Cleanup (idempotent)
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === T3 skipped step: test run_cargo_fmt ===

    #[tokio::test]
    #[ignore] // Integration test: runs real cargo fmt, too slow for CI unit tests
    async fn test_run_cargo_fmt_success_in_valid_project() {
        // Use the project-orchestrator itself as a valid Cargo project
        let cwd = env!("CARGO_MANIFEST_DIR");
        let result = PlanRunner::run_cargo_fmt(cwd).await;
        assert!(
            result.is_ok(),
            "cargo fmt should succeed on this project: {:?}",
            result.err()
        );
    }

    #[tokio::test]
    async fn test_run_cargo_fmt_fails_in_non_cargo_dir() {
        let result = PlanRunner::run_cargo_fmt("/tmp").await;
        assert!(
            result.is_err(),
            "cargo fmt should fail in a non-Cargo directory"
        );
    }

    // === T5 skipped step: test step lifecycle (in_progress → completed on success, → failed on failure) ===

    #[tokio::test]
    async fn test_finalize_steps_on_failure_leaves_remaining_steps_to_do() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // Step 1: in_progress (simulates step started by runner at launch)
        let mut step1 = test_step(1, "Write code");
        step1.status = StepStatus::InProgress;
        graph.create_step(task_id, &step1).await.unwrap();

        // Step 2: pending (not started yet)
        let mut step2 = test_step(2, "Run tests");
        step2.status = StepStatus::Pending;
        graph.create_step(task_id, &step2).await.unwrap();

        // Step 3: completed (already done before failure)
        let mut step3 = test_step(3, "Setup");
        step3.status = StepStatus::Completed;
        graph.create_step(task_id, &step3).await.unwrap();

        // finalize_steps with Failed outcome — remaining steps stay Pending
        let result = TaskResult::Failed {
            reason: "compilation error".to_string(),
            attempts: 1,
            cost_usd: 0.3,
        };
        let breakdown = runner.finalize_steps(task_id, &result, "/tmp").await;

        // Verify breakdown
        assert_eq!(breakdown.total, 3);
        assert_eq!(breakdown.completed, 1); // step3 was already completed
        assert_eq!(breakdown.pending, 2); // step1 (in_progress) + step2 (pending) stays to do

        // Verify step statuses:
        let steps = graph.get_task_steps(task_id).await.unwrap();
        let step1_updated = steps
            .iter()
            .find(|s| s.description == "Write code")
            .unwrap();
        let step2_updated = steps.iter().find(|s| s.description == "Run tests").unwrap();
        let step3_updated = steps.iter().find(|s| s.description == "Setup").unwrap();

        // in_progress stays to do (a run that fails leaves them to do)
        assert_eq!(
            step1_updated.status,
            StepStatus::Pending,
            "in_progress step goes back to pending when the run fails: no agent works on it"
        );
        // pending stays to do
        assert_eq!(
            step2_updated.status,
            StepStatus::Pending,
            "pending step should stay to do when the run fails"
        );
        // completed stays completed
        assert_eq!(
            step3_updated.status,
            StepStatus::Completed,
            "already completed step should stay completed"
        );
    }

    #[tokio::test]
    async fn test_step_marked_in_progress_at_task_launch_then_completed() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::Pending;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // Create 3 pending steps
        let mut step1 = test_step(1, "First step");
        step1.status = StepStatus::Pending;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Second step");
        step2.status = StepStatus::Pending;
        graph.create_step(task_id, &step2).await.unwrap();

        let mut step3 = test_step(3, "Third step");
        step3.status = StepStatus::Pending;
        graph.create_step(task_id, &step3).await.unwrap();

        // Simulate what execute_wave does: mark first pending step as in_progress
        let steps = graph.get_task_steps(task_id).await.unwrap();
        let first_pending = steps
            .iter()
            .find(|s| s.status == StepStatus::Pending)
            .unwrap();
        graph
            .update_step_status(first_pending.id, StepStatus::InProgress)
            .await
            .unwrap();

        // Verify first step is now in_progress
        let steps_after = graph.get_task_steps(task_id).await.unwrap();
        let first = steps_after
            .iter()
            .find(|s| s.description == "First step")
            .unwrap();
        assert_eq!(first.status, StepStatus::InProgress);

        // Now simulate task success: finalize_steps should mark all as completed
        let result = TaskResult::Success {
            cost_usd: 0.1,
            duration_secs: 30.0,
        };
        let breakdown = runner.finalize_steps(task_id, &result, "/tmp").await;

        assert_eq!(breakdown.total, 3);
        assert_eq!(breakdown.completed, 3);

        // All steps should be completed
        let final_steps = graph.get_task_steps(task_id).await.unwrap();
        for step in &final_steps {
            assert_eq!(
                step.status,
                StepStatus::Completed,
                "Step '{}' should be completed after task success, got {:?}",
                step.description,
                step.status
            );
        }
    }

    // === Coverage tests: on_task_completed with cwd (cargo fmt path) ===

    #[tokio::test]
    #[ignore] // Integration test: runs real cargo fmt, too slow for CI unit tests
    async fn test_on_task_completed_with_cwd_runs_cargo_fmt() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            *global = Some(state);
        }

        // Call with cwd = this project (cargo fmt will run and succeed)
        let cwd = env!("CARGO_MANIFEST_DIR");
        runner
            .on_task_completed(run_id, task_id, 10.0, 0.5, None, Some(cwd))
            .await
            .unwrap();

        let updated = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(updated.status, TaskStatus::Completed);

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage tests: on_task_failed (definitive, with session close) ===

    #[tokio::test]
    async fn test_on_task_failed_definitive_marks_failed_and_removes_agent() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            *global = Some(state);
        }
        // Override config to 0 retries
        let runner = {
            let (event_tx, _) = broadcast::channel(16);
            let config = RunnerConfig {
                max_retries: 0,
                ..Default::default()
            };
            PlanRunner::new(
                runner.chat_manager.clone(),
                runner.graph.clone(),
                runner.context_builder.clone(),
                config,
                event_tx,
            )
        };

        let should_retry = runner
            .on_task_failed(run_id, plan_id, task_id, "test error", 10.0, 0.5)
            .await
            .unwrap();

        assert!(!should_retry, "Should NOT retry with max_retries=0");

        let updated = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(updated.status, TaskStatus::Failed);

        // Agent should be removed
        {
            let global = RUNNER_STATE.read().await;
            if let Some(ref state) = *global {
                assert!(state.get_agent(&task_id).is_none());
            }
        }

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    #[tokio::test]
    async fn test_on_task_failed_retryable_marks_pending() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            *global = Some(state);
        }

        // Default config has max_retries = 1, retry_count starts at 0 → should retry
        let should_retry = runner
            .on_task_failed(run_id, plan_id, task_id, "transient error", 5.0, 0.2)
            .await
            .unwrap();

        assert!(
            should_retry,
            "Should retry with max_retries=1 and 0 attempts"
        );

        let updated = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(
            updated.status,
            TaskStatus::Pending,
            "Task should be back to Pending for retry"
        );

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage tests: finalize_run with CompletedWithErrors ===

    #[tokio::test]
    async fn test_finalize_run_completed_with_errors() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::Failed;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            *global = Some(state);
        }

        runner
            .finalize_run(run_id, PlanRunStatus::CompletedWithErrors, None)
            .await
            .unwrap();

        // Verify the run state was finalized
        {
            let global = RUNNER_STATE.read().await;
            if let Some(ref state) = *global {
                assert_eq!(state.status, PlanRunStatus::CompletedWithErrors);
            }
        }

        // Plan status should be InProgress (not Completed, not Cancelled)
        let updated_plan = graph.get_plan(plan_id).await.unwrap().unwrap();
        assert_eq!(
            updated_plan.status,
            crate::neo4j::models::PlanStatus::InProgress,
            "CompletedWithErrors should map to PlanStatus::InProgress"
        );

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    #[tokio::test]
    async fn test_finalize_run_completed_success() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::test_helpers::test_plan;

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let state = RunnerState::new(run_id, plan_id, 0, TriggerSource::Manual);
            *global = Some(state);
        }

        runner
            .finalize_run(run_id, PlanRunStatus::Completed, None)
            .await
            .unwrap();

        let updated_plan = graph.get_plan(plan_id).await.unwrap().unwrap();
        assert_eq!(
            updated_plan.status,
            crate::neo4j::models::PlanStatus::Completed,
            "Completed should map to PlanStatus::Completed"
        );

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage tests: compute_final_status (extracted pure function) ===

    #[test]
    fn test_compute_final_status_all_completed() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::test_task;

        let mut t1 = test_task();
        t1.status = TaskStatus::Completed;
        t1.id = Uuid::new_v4();
        let mut t2 = test_task();
        t2.status = TaskStatus::Completed;
        t2.id = Uuid::new_v4();

        let result = compute_final_status(&[t1, t2]);
        assert_eq!(result, PlanRunStatus::Completed);
    }

    #[test]
    fn test_compute_final_status_with_failed_task() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::test_task;

        let mut t1 = test_task();
        t1.status = TaskStatus::Completed;
        let mut t2 = test_task();
        t2.status = TaskStatus::Failed;
        t2.id = Uuid::new_v4();

        let result = compute_final_status(&[t1, t2]);
        assert_eq!(result, PlanRunStatus::CompletedWithErrors);
    }

    #[test]
    fn test_compute_final_status_with_blocked_task() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::test_task;

        let mut t1 = test_task();
        t1.status = TaskStatus::Completed;
        let mut t2 = test_task();
        t2.status = TaskStatus::Blocked;
        t2.id = Uuid::new_v4();

        let result = compute_final_status(&[t1, t2]);
        assert_eq!(result, PlanRunStatus::CompletedWithErrors);
    }

    #[test]
    fn test_compute_final_status_with_pending_task() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::test_task;

        let mut t1 = test_task();
        t1.status = TaskStatus::Completed;
        let mut t2 = test_task();
        t2.status = TaskStatus::Pending;
        t2.id = Uuid::new_v4();

        let result = compute_final_status(&[t1, t2]);
        assert_eq!(result, PlanRunStatus::CompletedWithErrors);
    }

    #[test]
    fn test_compute_final_status_empty_tasks() {
        let result = compute_final_status(&[]);
        assert_eq!(result, PlanRunStatus::Completed);
    }

    // === Coverage: PlanRunStatus::CompletedWithErrors Display ===

    #[test]
    fn test_plan_run_status_completed_with_errors_display() {
        assert_eq!(
            PlanRunStatus::CompletedWithErrors.to_string(),
            "completed_with_errors"
        );
    }

    // === Coverage: validate_affected_files ===

    #[test]
    fn test_validate_affected_files_absolute_existing_path() {
        let files = vec!["/tmp".to_string()];
        let (valid, missing) = validate_affected_files(&files, "/nonexistent");
        assert!(valid, "/tmp exists so validation should pass");
        assert!(missing.is_empty());
    }

    #[test]
    fn test_validate_affected_files_mixed_existing_and_missing() {
        let files = vec![
            "/tmp".to_string(),
            "/nonexistent_file_xyz_12345".to_string(),
        ];
        let (valid, missing) = validate_affected_files(&files, "/");
        assert!(valid, "At least /tmp exists");
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0], "/nonexistent_file_xyz_12345");
    }

    #[test]
    fn test_validate_affected_files_relative_paths() {
        // Use Cargo.toml which exists in the project root
        let cwd = env!("CARGO_MANIFEST_DIR");
        let files = vec!["Cargo.toml".to_string()];
        let (valid, missing) = validate_affected_files(&files, cwd);
        assert!(valid);
        assert!(missing.is_empty());
    }

    // === Coverage: finalize_run with Failed status ===

    #[tokio::test]
    async fn test_finalize_run_failed_creates_note() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::test_helpers::test_plan;

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            let failed_task_id = Uuid::new_v4();
            state.failed_tasks.push(failed_task_id);
            *global = Some(state);
        }

        runner
            .finalize_run(run_id, PlanRunStatus::Failed, None)
            .await
            .unwrap();

        // Plan should be cancelled
        let updated = graph.get_plan(plan_id).await.unwrap().unwrap();
        assert_eq!(
            updated.status,
            crate::neo4j::models::PlanStatus::Cancelled,
            "Failed run should map to PlanStatus::Cancelled"
        );

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: finalize_run with Cancelled status ===

    #[tokio::test]
    async fn test_finalize_run_cancelled() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::test_helpers::test_plan;

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let state = RunnerState::new(run_id, plan_id, 0, TriggerSource::Manual);
            *global = Some(state);
        }

        runner
            .finalize_run(run_id, PlanRunStatus::Cancelled, None)
            .await
            .unwrap();

        let updated = graph.get_plan(plan_id).await.unwrap().unwrap();
        assert_eq!(
            updated.status,
            crate::neo4j::models::PlanStatus::Cancelled,
            "Cancelled run should map to PlanStatus::Cancelled"
        );

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: finalize_run with BudgetExceeded status ===

    #[tokio::test]
    async fn test_finalize_run_budget_exceeded() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::test_helpers::test_plan;

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let state = RunnerState::new(run_id, plan_id, 2, TriggerSource::Manual);
            *global = Some(state);
        }

        runner
            .finalize_run(run_id, PlanRunStatus::BudgetExceeded, None)
            .await
            .unwrap();

        let updated = graph.get_plan(plan_id).await.unwrap().unwrap();
        assert_eq!(
            updated.status,
            crate::neo4j::models::PlanStatus::Cancelled,
            "BudgetExceeded should map to PlanStatus::Cancelled"
        );

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: create_failure_note ===

    #[tokio::test]
    async fn test_create_failure_note_creates_gotcha() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::test_helpers::test_plan;

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let run_id = Uuid::new_v4();
        let failed_task = Uuid::new_v4();
        let failed_tasks = vec![failed_task];

        runner
            .create_failure_note(plan_id, run_id, &failed_tasks, None)
            .await;

        // Verify note was created (the mock stores notes)
        let (notes, _count) = graph
            .list_notes(None, None, &crate::notes::models::NoteFilters::default())
            .await
            .unwrap();
        assert!(
            !notes.is_empty(),
            "create_failure_note should create a note"
        );
        let note = &notes[0];
        assert!(note.content.contains("Plan run failed"));
        assert!(note.content.contains(&failed_task.to_string()));

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: create_failure_gotcha ===

    #[tokio::test]
    async fn test_create_failure_gotcha_creates_note_and_links() {
        let (runner, graph) = test_plan_runner_with_graph();

        let task_id = Uuid::new_v4();
        let project_id = Some(Uuid::new_v4());

        runner
            .create_failure_gotcha(
                task_id,
                "My failing task",
                "connection timeout",
                2,
                project_id,
            )
            .await;

        // Verify note was created
        let (notes, _count) = graph
            .list_notes(None, None, &crate::notes::models::NoteFilters::default())
            .await
            .unwrap();
        assert!(
            !notes.is_empty(),
            "create_failure_gotcha should create a note"
        );
        let note = &notes[0];
        assert!(note.content.contains("Task Failed After 2 Retry(ies)"));
        assert!(note.content.contains("connection timeout"));
        assert!(note.content.contains("My failing task"));
        assert!(note.tags.contains(&"retry-exhausted".to_string()));
        assert!(note.tags.contains(&"auto-generated".to_string()));
    }

    // === Coverage: finalize_steps with BudgetExceeded (all → skipped) ===

    #[tokio::test]
    async fn test_finalize_steps_budget_exceeded_leaves_unreached_steps_to_do() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // Create steps: one pending, one in_progress
        let mut step1 = test_step(1, "Step 1");
        step1.status = StepStatus::Pending;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Step 2");
        step2.id = Uuid::new_v4();
        step2.status = StepStatus::InProgress;
        graph.create_step(task_id, &step2).await.unwrap();

        let outcome = TaskResult::BudgetExceeded {
            cumulated_cost_usd: 100.0,
            limit_usd: 50.0,
            cumulated_tokens: None,
            limit_tokens: None,
        };
        let cwd = env!("CARGO_MANIFEST_DIR");
        let breakdown = runner.finalize_steps(task_id, &outcome, cwd).await;

        assert_eq!(breakdown.pending, 2, "Both steps should stay to do");
        assert_eq!(breakdown.completed, 0);
        assert_eq!(breakdown.total, 2);
    }

    // === Coverage: finalize_steps with Failed outcome ===

    #[tokio::test]
    async fn test_finalize_steps_failed_leaves_unreached_steps_to_do() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let mut step1 = test_step(1, "Step 1");
        step1.status = StepStatus::Completed;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Step 2");
        step2.id = Uuid::new_v4();
        step2.status = StepStatus::Pending;
        graph.create_step(task_id, &step2).await.unwrap();

        let mut step3 = test_step(3, "Step 3");
        step3.id = Uuid::new_v4();
        step3.status = StepStatus::Pending;
        graph.create_step(task_id, &step3).await.unwrap();

        let outcome = TaskResult::Failed {
            reason: "agent crashed".to_string(),
            attempts: 1,
            cost_usd: 0.5,
        };
        let cwd = env!("CARGO_MANIFEST_DIR");
        let breakdown = runner.finalize_steps(task_id, &outcome, cwd).await;

        // 1 already completed + 2 pending stays to do
        assert_eq!(breakdown.completed, 1);
        assert_eq!(breakdown.pending, 2);
        assert_eq!(breakdown.total, 3);
    }

    // === Coverage: finalize_steps with Timeout (no commits) ===

    #[tokio::test]
    async fn test_finalize_steps_timeout_no_commits_leaves_steps_to_do() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let mut step1 = test_step(1, "Step 1");
        step1.status = StepStatus::InProgress;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Step 2");
        step2.id = Uuid::new_v4();
        step2.status = StepStatus::Pending;
        graph.create_step(task_id, &step2).await.unwrap();

        let outcome = TaskResult::Timeout {
            duration_secs: 600.0,
            cost_usd: 5.0,
        };
        // Use a temp dir (no git repo) so has_commits = false
        let tmp = std::env::temp_dir();
        let cwd = tmp.to_str().unwrap();
        let breakdown = runner.finalize_steps(task_id, &outcome, cwd).await;

        // Without commits, timeout leaves everything to do (issue #1189)
        assert_eq!(breakdown.pending, 2);
        assert_eq!(breakdown.completed, 0);
        assert_eq!(breakdown.total, 2);
    }

    // === Coverage: finalize_steps all-pending warning path ===

    #[tokio::test]
    async fn test_finalize_steps_all_pending_warning() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        // All steps pending = agent updated 0 steps
        let mut step1 = test_step(1, "Step 1");
        step1.status = StepStatus::Pending;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Step 2");
        step2.id = Uuid::new_v4();
        step2.status = StepStatus::Pending;
        graph.create_step(task_id, &step2).await.unwrap();

        let outcome = TaskResult::Success {
            duration_secs: 30.0,
            cost_usd: 0.5,
        };
        let cwd = env!("CARGO_MANIFEST_DIR");
        let breakdown = runner.finalize_steps(task_id, &outcome, cwd).await;

        // On success, pending steps are auto-completed
        assert_eq!(breakdown.completed, 2);
        assert_eq!(breakdown.pending, 0);
        assert_eq!(breakdown.total, 2);
    }

    // === Coverage: finalize_steps no remaining steps (early return) ===

    #[tokio::test]
    async fn test_finalize_steps_all_already_completed_early_return() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::Completed;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let mut step1 = test_step(1, "Step 1");
        step1.status = StepStatus::Completed;
        graph.create_step(task_id, &step1).await.unwrap();

        let outcome = TaskResult::Success {
            duration_secs: 10.0,
            cost_usd: 0.2,
        };
        let cwd = env!("CARGO_MANIFEST_DIR");
        let breakdown = runner.finalize_steps(task_id, &outcome, cwd).await;

        assert_eq!(breakdown.completed, 1);
        assert_eq!(breakdown.pending, 0);
        assert_eq!(breakdown.skipped, 0);
        assert_eq!(breakdown.total, 1);
    }

    // === Coverage: check_step_coherence with all_pending_or_skipped ===

    #[tokio::test]
    async fn test_check_step_coherence_all_skipped_returns_false() {
        use crate::neo4j::models::{StepStatus, TaskStatus};
        use crate::test_helpers::{test_plan, test_step, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let mut step1 = test_step(1, "Step 1");
        step1.status = StepStatus::Skipped;
        graph.create_step(task_id, &step1).await.unwrap();

        let mut step2 = test_step(2, "Step 2");
        step2.id = Uuid::new_v4();
        step2.status = StepStatus::Skipped;
        graph.create_step(task_id, &step2).await.unwrap();

        let result = runner.check_step_coherence(task_id).await;
        assert_eq!(result, Some(false), "All skipped should return Some(false)");
    }

    // === Coverage: on_task_completed with cwd=None (no cargo fmt) ===

    #[tokio::test]
    async fn test_on_task_completed_without_cwd_skips_fmt() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            *global = Some(state);
        }

        // Call with cwd=None — should skip cargo fmt and still succeed
        runner
            .on_task_completed(run_id, task_id, 5.0, 0.3, None, None)
            .await
            .unwrap();

        let updated = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(updated.status, TaskStatus::Completed);

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: on_task_failed with RUNNER_STATE=None ===

    #[tokio::test]
    async fn test_on_task_failed_no_global_state() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        // Don't set RUNNER_STATE — tests the (false, 0) fallback branch
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }

        let should_retry = runner
            .on_task_failed(run_id, plan_id, task_id, "no state error", 1.0, 0.1)
            .await
            .unwrap();

        assert!(
            !should_retry,
            "No global state should mean no retry (false, 0)"
        );

        let updated = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(updated.status, TaskStatus::Failed);
    }

    // === Coverage: should_step_guard_trigger edge cases ===

    #[test]
    fn test_should_step_guard_trigger_with_completed() {
        let breakdown = StepBreakdown {
            completed: 2,
            skipped: 0,
            pending: 0,
            total: 2,
        };
        assert!(!should_step_guard_trigger(&breakdown));
    }

    #[test]
    fn test_should_step_guard_trigger_zero_completed_with_total() {
        let breakdown = StepBreakdown {
            completed: 0,
            skipped: 3,
            pending: 0,
            total: 3,
        };
        assert!(should_step_guard_trigger(&breakdown));
    }

    // === Coverage: PlanRunStatus from neo4j deserialization ===

    #[test]
    fn test_plan_run_status_all_variants_display() {
        assert_eq!(PlanRunStatus::Running.to_string(), "running");
        assert_eq!(PlanRunStatus::Completed.to_string(), "completed");
        assert_eq!(
            PlanRunStatus::CompletedWithErrors.to_string(),
            "completed_with_errors"
        );
        assert_eq!(PlanRunStatus::Failed.to_string(), "failed");
        assert_eq!(PlanRunStatus::Cancelled.to_string(), "cancelled");
        assert_eq!(PlanRunStatus::BudgetExceeded.to_string(), "budget_exceeded");
    }

    // === Coverage: finalize_run with cwd for worktree cleanup ===

    #[tokio::test]
    async fn test_finalize_run_with_cwd_attempts_worktree_cleanup() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::test_helpers::test_plan;

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let state = RunnerState::new(run_id, plan_id, 0, TriggerSource::Manual);
            *global = Some(state);
        }

        let cwd = env!("CARGO_MANIFEST_DIR");
        // Should not fail even if there are no worktrees to clean
        runner
            .finalize_run(run_id, PlanRunStatus::Completed, Some(cwd))
            .await
            .unwrap();

        let updated_plan = graph.get_plan(plan_id).await.unwrap().unwrap();
        assert_eq!(
            updated_plan.status,
            crate::neo4j::models::PlanStatus::Completed
        );

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: finalize_run CompletedWithErrors creates failure note ===

    #[tokio::test]
    async fn test_finalize_run_completed_with_errors_creates_failure_note() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::Failed;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.failed_tasks.push(task.id);
            *global = Some(state);
        }

        runner
            .finalize_run(run_id, PlanRunStatus::CompletedWithErrors, None)
            .await
            .unwrap();

        // Verify failure note was created
        let (notes, _count) = graph
            .list_notes(None, None, &crate::notes::models::NoteFilters::default())
            .await
            .unwrap();
        assert!(
            !notes.is_empty(),
            "CompletedWithErrors should create a failure note"
        );
        assert!(notes[0].content.contains("Plan run failed"));

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: RunnerState methods used in production code ===

    #[test]
    fn test_runner_state_elapsed_secs() {
        let state = RunnerState::new(Uuid::new_v4(), Uuid::new_v4(), 3, TriggerSource::Manual);
        // elapsed should be very small (just created)
        assert!(state.elapsed_secs() < 1.0);
    }

    #[test]
    fn test_runner_state_progress_pct_partial() {
        let mut state = RunnerState::new(Uuid::new_v4(), Uuid::new_v4(), 4, TriggerSource::Manual);
        state.completed_tasks.push(Uuid::new_v4());
        state.completed_tasks.push(Uuid::new_v4());
        assert!((state.progress_pct() - 50.0).abs() < 0.01);
    }

    // === Coverage: on_task_completed with session_id (close_session branch) ===

    #[tokio::test]
    async fn test_on_task_completed_with_session_id_closes_session() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        let fake_session_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            // Set a session_id so the close_session branch is exercised
            state.set_agent_session(&task_id, Some(fake_session_id));
            *global = Some(state);
        }

        // Pass None for cwd — this test verifies session close, not cargo fmt
        runner
            .on_task_completed(run_id, task_id, 10.0, 0.5, None, None)
            .await
            .unwrap();

        let updated = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(updated.status, TaskStatus::Completed);

        // Agent should be removed from active state
        {
            let global = RUNNER_STATE.read().await;
            if let Some(ref state) = *global {
                assert!(
                    state.get_agent(&task_id).is_none(),
                    "Agent should be removed after completion"
                );
            }
        }

        // Give tokio::spawn a moment to run the fire-and-forget close_session
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: on_task_failed definitive with session_id (close_session branch) ===

    #[tokio::test]
    async fn test_on_task_failed_definitive_with_session_id_closes_session() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        let fake_session_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            state.set_agent_session(&task_id, Some(fake_session_id));
            *global = Some(state);
        }

        // Override config to 0 retries for definitive failure path
        let runner = {
            let (event_tx, _) = broadcast::channel(16);
            let config = RunnerConfig {
                max_retries: 0,
                ..Default::default()
            };
            PlanRunner::new(
                runner.chat_manager.clone(),
                runner.graph.clone(),
                runner.context_builder.clone(),
                config,
                event_tx,
            )
        };

        let should_retry = runner
            .on_task_failed(run_id, plan_id, task_id, "fatal error", 10.0, 0.5)
            .await
            .unwrap();

        assert!(!should_retry, "Should NOT retry with max_retries=0");

        let updated = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(updated.status, TaskStatus::Failed);

        // Agent should be removed
        {
            let global = RUNNER_STATE.read().await;
            if let Some(ref state) = *global {
                assert!(state.get_agent(&task_id).is_none());
            }
        }

        // Give tokio::spawn a moment to run the fire-and-forget close_session
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: on_task_completed exercises vector collector record_task ===

    #[tokio::test]
    async fn test_on_task_completed_records_vector_collector() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            *global = Some(state);
        }

        runner
            .on_task_completed(run_id, task_id, 42.0, 1.23, None, None)
            .await
            .unwrap();

        // Verify vector collector recorded the task
        {
            let collector = VECTOR_COLLECTOR.read().await;
            // per_task_durations and per_task_costs should have at least 1 entry
            assert!(
                !collector.per_task_durations.is_empty(),
                "Vector collector should have recorded at least 1 task duration"
            );
            assert!(
                !collector.per_task_costs.is_empty(),
                "Vector collector should have recorded at least 1 task cost"
            );
            // The last entry should match our task
            let (last_tid, last_dur) = collector.per_task_durations.last().unwrap();
            assert_eq!(*last_tid, task_id);
            assert!((last_dur - 42.0).abs() < 0.001);
            let (last_tid, last_cost) = collector.per_task_costs.last().unwrap();
            assert_eq!(*last_tid, task_id);
            assert!((last_cost - 1.23).abs() < 0.001);
        }

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: add_agent_cost via RUNNER_STATE (real-time cost path) ===

    #[tokio::test]
    async fn test_add_agent_cost_via_runner_state() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        let task_id = Uuid::new_v4();
        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();

        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "cost-test".to_string()));
            *global = Some(state);
        }

        // Simulate what listen_for_result does: update agent cost in real-time
        {
            let mut global = RUNNER_STATE.write().await;
            if let Some(ref mut s) = *global {
                s.add_agent_cost(&task_id, 0.75);
            }
        }
        {
            let mut global = RUNNER_STATE.write().await;
            if let Some(ref mut s) = *global {
                s.add_agent_cost(&task_id, 1.25);
            }
        }

        // Verify cumulative cost
        {
            let global = RUNNER_STATE.read().await;
            let state = global.as_ref().unwrap();
            let agent = state.get_agent(&task_id).unwrap();
            assert!(
                (agent.cost_usd - 2.0).abs() < 0.001,
                "Agent cost should be 2.0, got {}",
                agent.cost_usd
            );
        }

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: compute_final_status called from execute_wave context ===

    #[test]
    fn test_compute_final_status_mixed_failed_and_pending() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::test_task;

        let mut t1 = test_task();
        t1.status = TaskStatus::Completed;
        t1.id = Uuid::new_v4();
        let mut t2 = test_task();
        t2.status = TaskStatus::Failed;
        t2.id = Uuid::new_v4();
        let mut t3 = test_task();
        t3.status = TaskStatus::Pending;
        t3.id = Uuid::new_v4();

        let result = compute_final_status(&[t1, t2, t3]);
        assert_eq!(result, PlanRunStatus::CompletedWithErrors);
    }

    #[test]
    fn test_compute_final_status_single_completed() {
        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::test_task;

        let mut t1 = test_task();
        t1.status = TaskStatus::Completed;

        let result = compute_final_status(&[t1]);
        assert_eq!(result, PlanRunStatus::Completed);
    }

    // === Coverage: validate_affected_files edge case — all absolute missing ===

    #[test]
    fn test_validate_affected_files_all_absolute_missing() {
        let files = vec![
            "/nonexistent_a_xyz".to_string(),
            "/nonexistent_b_xyz".to_string(),
        ];
        let (valid, missing) = validate_affected_files(&files, "/tmp");
        assert!(!valid, "No files exist so validation should fail");
        assert_eq!(missing.len(), 2);
    }

    // === Coverage: on_task_completed emits RunnerEvent::TaskCompleted ===

    #[tokio::test]
    async fn test_on_task_completed_emits_event() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (event_tx, _) = broadcast::channel(16);
        let mut event_rx = event_tx.subscribe();

        let (runner_base, graph) = test_plan_runner_with_graph();
        let runner = PlanRunner::new(
            runner_base.chat_manager.clone(),
            runner_base.graph.clone(),
            runner_base.context_builder.clone(),
            RunnerConfig::default(),
            event_tx,
        );

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            *global = Some(state);
        }

        runner
            .on_task_completed(run_id, task_id, 5.0, 0.3, None, None)
            .await
            .unwrap();

        // Verify event was emitted
        let event = event_rx.try_recv();
        assert!(event.is_ok(), "Should have received a TaskCompleted event");
        match event.unwrap() {
            RunnerEvent::TaskCompleted {
                run_id: r,
                task_id: t,
                cost_usd,
                duration_secs,
                ..
            } => {
                assert_eq!(r, run_id);
                assert_eq!(t, task_id);
                assert!((cost_usd - 0.3).abs() < 0.001);
                assert!((duration_secs - 5.0).abs() < 0.001);
            }
            other => panic!("Expected TaskCompleted, got {:?}", other),
        }

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // === Coverage: on_task_failed emits RunnerEvent::TaskFailed ===

    #[tokio::test]
    async fn test_on_task_failed_definitive_emits_event() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        use crate::neo4j::models::TaskStatus;
        use crate::test_helpers::{test_plan, test_task};

        let (event_tx, _) = broadcast::channel(16);
        let mut event_rx = event_tx.subscribe();

        let (runner_base, graph) = test_plan_runner_with_graph();
        let config = RunnerConfig {
            max_retries: 0,
            ..Default::default()
        };
        let runner = PlanRunner::new(
            runner_base.chat_manager.clone(),
            runner_base.graph.clone(),
            runner_base.context_builder.clone(),
            config,
            event_tx,
        );

        let plan = test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();

        let mut task = test_task();
        task.status = TaskStatus::InProgress;
        let task_id = task.id;
        graph.create_task(plan_id, &task).await.unwrap();

        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.add_agent(ActiveAgent::new(task_id, "test".to_string()));
            *global = Some(state);
        }

        let should_retry = runner
            .on_task_failed(run_id, plan_id, task_id, "crash", 8.0, 0.4)
            .await
            .unwrap();

        assert!(!should_retry);

        // Verify event was emitted
        let event = event_rx.try_recv();
        assert!(event.is_ok(), "Should have received a TaskFailed event");
        match event.unwrap() {
            RunnerEvent::TaskFailed {
                run_id: r,
                task_id: t,
                reason,
                ..
            } => {
                assert_eq!(r, run_id);
                assert_eq!(t, task_id);
                assert_eq!(reason, "crash");
            }
            other => panic!("Expected TaskFailed, got {:?}", other),
        }

        // Cleanup
        {
            let mut global = RUNNER_STATE.write().await;
            *global = None;
        }
    }

    // ---------------------------------------------------------------
    // Runner hardening regression tests
    // ---------------------------------------------------------------

    #[test]
    fn test_run_memory_record_failed_multibyte_reason_does_not_panic() {
        // 199 ASCII bytes followed by a 2-byte char straddling the 200-byte cut.
        let reason = format!("{}é suite", "a".repeat(199));
        let mut mem = RunMemory::default();
        mem.record_failed(Uuid::new_v4(), "T".into(), 1, &reason);
        assert!(mem.summaries[0].status.starts_with("failed: "));
    }

    #[tokio::test]
    async fn test_listen_for_result_multibyte_error_truncation_does_not_panic() {
        let runner = test_plan_runner();
        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        // 601 bytes: the "last 500 bytes" cut (byte 101) lands inside a 2-byte 'é'.
        let long_error = format!("{}x", "é".repeat(300));
        tx.send(ChatEvent::ToolResult {
            id: "tr1".into(),
            result: serde_json::json!(long_error),
            is_error: true,
            parent_tool_use_id: None,
        })
        .unwrap();
        tx.send(ChatEvent::Result {
            session_id: "s1".into(),
            duration_ms: 1,
            cost_usd: None,
            subtype: "success".into(),
            is_error: false,
            num_turns: None,
            result_text: None,
            cost: None,
            usage: None,
            model: None,
            stop_reason: None,
            error_code: None,
            error_message: None,
        })
        .unwrap();
        let (_r, metrics) = runner.listen_for_result(rx, Uuid::new_v4(), None).await;
        assert!(metrics.last_error.unwrap().len() <= 500);
    }

    // ========================================================================
    // Reconciliation of stale `running` states
    // ========================================================================

    use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus, ExecutionType};
    use crate::neo4j::mock::MockGraphStore;

    fn running_agent(run_id: Uuid) -> AgentExecutionNode {
        AgentExecutionNode {
            id: Uuid::new_v4(),
            run_id,
            task_id: Uuid::new_v4(),
            session_id: None,
            started_at: chrono::Utc::now() - chrono::Duration::hours(30),
            completed_at: None,
            cost_usd: 0.0,
            duration_secs: 0.0,
            status: AgentExecutionStatus::Running,
            tools_used: String::new(),
            files_modified: vec![],
            commits: vec![],
            persona_profile: String::new(),
            vector_json: None,
            report_json: None,
            execution_type: ExecutionType::TaskAgent,
            ..Default::default()
        }
    }

    fn stale_run(status: PlanRunStatus, ended_hours_ago: Option<i64>) -> RunnerState {
        let mut s = RunnerState::new(Uuid::new_v4(), Uuid::new_v4(), 3, TriggerSource::Manual);
        s.started_at = chrono::Utc::now() - chrono::Duration::hours(40);
        s.status = status;
        s.completed_at = ended_hours_ago.map(|h| chrono::Utc::now() - chrono::Duration::hours(h));
        s
    }

    async fn agent_status(g: &MockGraphStore, id: Uuid) -> AgentExecutionNode {
        g.agent_executions.read().await.get(&id).cloned().unwrap()
    }

    // ========================================================================
    // One AgentExecution per attempt, each one closed (A22 / B4 + B6)
    // ========================================================================

    fn open_attempt(run_id: Uuid, task_id: Uuid, attempt: u32) -> AgentExecutionNode {
        AgentExecutionNode {
            attempt,
            task_class: Some("simple".to_string()),
            base_sha: Some("0123abcd".to_string()),
            persona_profile: "simple".to_string(),
            ..AgentExecutionNode::new(run_id, task_id)
        }
    }

    #[test]
    fn attempt_outcome_maps_every_task_result() {
        let (status, cost, duration) = attempt_outcome(&TaskResult::Success {
            cost_usd: 0.4,
            duration_secs: 12.0,
        });
        assert_eq!(status, AgentExecutionStatus::Completed);
        assert_eq!(cost, Some(0.4));
        assert_eq!(duration, Some(12.0));

        let (status, cost, duration) = attempt_outcome(&TaskResult::Failed {
            reason: "boom".into(),
            attempts: 0,
            cost_usd: 0.1,
        });
        assert_eq!(status, AgentExecutionStatus::Failed);
        assert_eq!(cost, Some(0.1));
        assert_eq!(duration, None);

        let (status, cost, duration) = attempt_outcome(&TaskResult::Timeout {
            duration_secs: 600.0,
            cost_usd: 0.3,
        });
        assert_eq!(status, AgentExecutionStatus::Timeout);
        assert_eq!(cost, Some(0.3));
        assert_eq!(duration, Some(600.0));

        let (status, cost, _) = attempt_outcome(&TaskResult::BudgetExceeded {
            cumulated_cost_usd: 60.0,
            limit_usd: 50.0,
            cumulated_tokens: None,
            limit_tokens: None,
        });
        assert_eq!(status, AgentExecutionStatus::Interrupted);
        assert_eq!(cost, None, "the run total is not this attempt's cost");

        let (status, _, _) = attempt_outcome(&TaskResult::Blocked { blocked_by: vec![] });
        assert_eq!(status, AgentExecutionStatus::Failed);
    }

    #[test]
    fn close_attempt_node_keeps_the_launch_record_and_fills_the_outcome() {
        let mut open = open_attempt(Uuid::new_v4(), Uuid::new_v4(), 2);
        open.started_at = chrono::Utc::now() - chrono::Duration::seconds(30);
        open.num_turns = Some(5);
        open.cost_basis = Some("reported".to_string());
        open.cost_usd = 0.7;

        let report = TaskExecutionReport {
            tool_use_count: 2,
            tool_use_breakdown: std::collections::HashMap::from([("Edit".to_string(), 2u32)]),
            error_count: 0,
            last_error: None,
            files_modified: vec!["src/lib.rs".to_string()],
            commits: vec!["deadbeef".to_string()],
            agent_success: true,
            cost_usd: 0.25,
            duration_secs: 9.5,
            confidence_score: 0.0,
        };
        let now = chrono::Utc::now();
        let closed = close_attempt_node(
            &open,
            AgentExecutionStatus::Completed,
            Some(0.25),
            Some(9.5),
            Some(&report),
            now,
        );
        assert_eq!(closed.id, open.id);
        assert_eq!(closed.status, AgentExecutionStatus::Completed);
        assert_eq!(closed.completed_at, Some(now));
        assert_eq!(closed.cost_usd, 0.25);
        assert_eq!(closed.duration_secs, 9.5);
        assert_eq!(closed.files_modified, vec!["src/lib.rs".to_string()]);
        assert_eq!(closed.commits, vec!["deadbeef".to_string()]);
        assert!(closed.tools_used.contains("Edit"));
        assert!(closed.report_json.is_some());
        // Launch record untouched.
        assert_eq!(closed.attempt, 2);
        assert_eq!(closed.provider_id, "claude-code");
        assert_eq!(closed.routed_by, "default");
        assert_eq!(closed.task_class.as_deref(), Some("simple"));
        assert_eq!(closed.base_sha.as_deref(), Some("0123abcd"));
        assert_eq!(closed.num_turns, Some(5));
        assert_eq!(closed.cost_basis.as_deref(), Some("reported"));

        // No cost / duration in the result: keep the node's cost, use wall-clock.
        let cut = close_attempt_node(
            &open,
            AgentExecutionStatus::Interrupted,
            None,
            None,
            None,
            now,
        );
        assert_eq!(cut.cost_usd, 0.7);
        assert!(cut.duration_secs >= 29.0, "got {}", cut.duration_secs);
        assert!(cut.report_json.is_none());
    }

    #[tokio::test]
    async fn two_attempts_give_two_closed_agent_executions_and_no_running_one() {
        let g = MockGraphStore::new();
        let (run_id, task_id) = (Uuid::new_v4(), Uuid::new_v4());

        // Attempt 1 (first pass) fails.
        let first = open_attempt(run_id, task_id, 1);
        g.create_agent_execution(&first).await.unwrap();
        let (status, cost, duration) = attempt_outcome(&TaskResult::Failed {
            reason: "boom".into(),
            attempts: 0,
            cost_usd: 0.2,
        });
        g.update_agent_execution(&close_attempt_node(
            &first,
            status,
            cost,
            duration,
            None,
            chrono::Utc::now(),
        ))
        .await
        .unwrap();

        // Attempt 2 (retry) opens its own node and is closed the same way.
        let second = open_attempt(run_id, task_id, 2);
        g.create_agent_execution(&second).await.unwrap();
        assert_eq!(g.list_running_agent_executions().await.unwrap().len(), 1);
        let (status, cost, duration) = attempt_outcome(&TaskResult::Success {
            cost_usd: 0.3,
            duration_secs: 20.0,
        });
        g.update_agent_execution(&close_attempt_node(
            &second,
            status,
            cost,
            duration,
            None,
            chrono::Utc::now(),
        ))
        .await
        .unwrap();

        let all = g.get_agent_executions_for_run(run_id).await.unwrap();
        assert_eq!(all.len(), 2);
        assert!(all.iter().all(|ae| ae.completed_at.is_some()));
        assert!(all
            .iter()
            .all(|ae| ae.status != AgentExecutionStatus::Running));
        assert!(g.list_running_agent_executions().await.unwrap().is_empty());

        let after_first = agent_status(&g, first.id).await;
        assert_eq!(after_first.attempt, 1);
        assert_eq!(after_first.status, AgentExecutionStatus::Failed);
        assert_eq!(after_first.cost_usd, 0.2);
        let after_second = agent_status(&g, second.id).await;
        assert_eq!(after_second.attempt, 2);
        assert_eq!(after_second.status, AgentExecutionStatus::Completed);
        assert_eq!(after_second.cost_usd, 0.3);
        assert_eq!(after_second.duration_secs, 20.0);
    }

    /// VERIFIER (runner level, not only `counts_toward_budget`): a task whose cost
    /// is covered by a subscription must not consume the run budget, even when its
    /// notional amount is far above the limit. Drives `execute_task` through the
    /// real `ChatManager` agent path against the fake provider.
    #[tokio::test]
    async fn verifier_a_subscription_cost_does_not_count_toward_the_run_budget() {
        use crate::chat::config::{ChatConfig, ProviderPath};
        use crate::chat::manager::ChatManager;
        use crate::meilisearch::mock::MockSearchStore;
        use crate::meilisearch::traits::SearchStore;
        use crate::neo4j::mock::MockGraphStore;
        use crate::notes::manager::NoteManager;
        use crate::orchestrator::context::ContextBuilder;
        use crate::plan::manager::PlanManager;
        use nexus_claude::agent::{AgentEvent, Cost, CostBasis, StopReason};

        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;

        let graph: Arc<dyn GraphStore> = Arc::new(MockGraphStore::new());
        let search: Arc<dyn SearchStore> = Arc::new(MockSearchStore::new());
        let chat_config = ChatConfig {
            provider_path: ProviderPath::Agent,
            mcp_server_path: std::path::PathBuf::from("/dev/null"),
            nexus_tools_path: None,
            nexus_browser_path: None,
            obscura_path: None,
            default_model: "test".into(),
            max_sessions: 4,
            session_timeout: std::time::Duration::from_secs(30),
            person_wait_cap: crate::chat::manager::PERSON_WAIT_CAP,
            neo4j_uri: "bolt://mock:7687".into(),
            neo4j_user: "neo4j".into(),
            neo4j_password: "test".into(),
            meilisearch_url: "http://mock:7700".into(),
            meilisearch_key: "test".into(),
            nats_url: None,
            max_turns: 5,
            permission: Default::default(),
            auto_continue: false,
            auto_review: Default::default(),
            retry: Default::default(),
            process_path: None,
            claude_cli_path: None,
            auto_update_cli: false,
            auto_update_app: false,
            jwt_secret: None,
            server_port: 0,
            session_token_expiry_secs: 3600,
            read_only_mcp_tools: Vec::new(),
            lasting_rules_dir: None,
            native_turn_timeout_secs: None,
            native_session_max_tokens: None,
        };
        let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
        let chat_manager = Arc::new(
            ChatManager::new_without_memory(graph.clone(), search.clone(), chat_config)
                .with_provider_source(Arc::new(fake.clone())),
        );
        let plan_manager = Arc::new(PlanManager::new(graph.clone(), search.clone()));
        let note_manager = Arc::new(NoteManager::new(graph.clone(), search.clone()));
        let context_builder = Arc::new(ContextBuilder::new(
            graph.clone(),
            search.clone(),
            plan_manager,
            note_manager,
        ));
        let (event_tx, _) = broadcast::channel(16);
        let config = RunnerConfig {
            max_cost_usd: 1.0,
            ..RunnerConfig::default()
        };
        let runner = PlanRunner::new(
            chat_manager,
            graph.clone(),
            context_builder,
            config,
            event_tx,
        );

        let plan = crate::test_helpers::test_plan();
        graph.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        graph.create_task(plan.id, &task).await.unwrap();
        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(RunnerState::new(run_id, plan.id, 1, TriggerSource::Manual));
        }

        // The provider ends the turn with a 5 USD NOTIONAL cost covered by a subscription.
        let pusher = fake.clone();
        tokio::spawn(async move {
            while pusher.state.turns_started.lock().unwrap().is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            // let the runner subscribe to the session's events
            tokio::time::sleep(std::time::Duration::from_millis(700)).await;
            pusher.state.push(AgentEvent::Done {
                stop_reason: StopReason::Completed,
                subtype: Some("success".into()),
                is_error: false,
                result_text: Some("done".into()),
                usage: Default::default(),
                cost: Cost {
                    usd: Some(5.0),
                    basis: CostBasis::Subscription,
                },
                duration_ms: 5,
                duration_api_ms: None,
                num_turns: 1,
                model: Some("m".into()),
                provider_session_id: Some("p-1".into()),
                structured_output: None,
                error: None,
            });
        });

        let tmp = tempfile::TempDir::new().unwrap();
        let out = runner
            .execute_task(
                run_id,
                plan.id,
                task.id,
                "verifier task",
                tmp.path().to_str().unwrap(),
                None,
                None,
                "",
                1,
            )
            .await
            .expect("the task executes");

        let spent = RUNNER_STATE
            .read()
            .await
            .as_ref()
            .map(|s| s.cost_usd)
            .unwrap_or(-1.0);
        reset_globals().await;
        assert_eq!(
            spent, 0.0,
            "a subscription cost must not be charged to the budget"
        );
        assert!(
            !matches!(out.result, TaskResult::BudgetExceeded { .. }),
            "a subscription cost must not exhaust a 1 USD budget: {:?}",
            out.result
        );
    }

    // ---- Cognitive routing (B-R7) -----------------------------------------

    use crate::chat::provider::cognitive::store::RoutingArmStore as _;

    #[test]
    fn a_retry_attempt_records_the_retry_class() {
        assert_eq!(attempt_task_class(Complexity::Simple, 1), "simple");
        assert_eq!(attempt_task_class(Complexity::Creative, 1), "creative");
        assert_eq!(attempt_task_class(Complexity::Simple, 2), "retry");
        assert_eq!(attempt_task_class(Complexity::Complex, 3), "retry");
    }

    /// A runner on the fake provider, optionally routed.
    async fn routed_runner(
        routing: Option<Arc<crate::runner::routing::RoutingHandle>>,
    ) -> (
        PlanRunner,
        Arc<dyn GraphStore>,
        crate::chat::agent_runtime::fake::FakeProvider,
    ) {
        let config = RunnerConfig {
            max_cost_usd: 10.0,
            ..RunnerConfig::default()
        };
        let (runner, graph, fake, _rx) = fake_runner(config, routing).await;
        (runner, graph, fake)
    }

    /// A runner on the fake provider with `config`, with a receiver of its
    /// RunnerEvents.
    async fn fake_runner(
        config: RunnerConfig,
        routing: Option<Arc<crate::runner::routing::RoutingHandle>>,
    ) -> (
        PlanRunner,
        Arc<dyn GraphStore>,
        crate::chat::agent_runtime::fake::FakeProvider,
        broadcast::Receiver<RunnerEvent>,
    ) {
        use crate::chat::config::{ChatConfig, ProviderPath};
        use crate::chat::manager::ChatManager;
        use crate::meilisearch::mock::MockSearchStore;
        use crate::meilisearch::traits::SearchStore;
        use crate::neo4j::mock::MockGraphStore;
        use crate::notes::manager::NoteManager;
        use crate::orchestrator::context::ContextBuilder;
        use crate::plan::manager::PlanManager;

        let graph: Arc<dyn GraphStore> = Arc::new(MockGraphStore::new());
        let search: Arc<dyn SearchStore> = Arc::new(MockSearchStore::new());
        let chat_config = ChatConfig {
            provider_path: ProviderPath::Agent,
            mcp_server_path: std::path::PathBuf::from("/dev/null"),
            nexus_tools_path: None,
            nexus_browser_path: None,
            obscura_path: None,
            default_model: "test".into(),
            max_sessions: 4,
            session_timeout: std::time::Duration::from_secs(30),
            person_wait_cap: crate::chat::manager::PERSON_WAIT_CAP,
            neo4j_uri: "bolt://mock:7687".into(),
            neo4j_user: "neo4j".into(),
            neo4j_password: "test".into(),
            meilisearch_url: "http://mock:7700".into(),
            meilisearch_key: "test".into(),
            nats_url: None,
            max_turns: 5,
            permission: Default::default(),
            auto_continue: false,
            auto_review: Default::default(),
            retry: Default::default(),
            process_path: None,
            claude_cli_path: None,
            auto_update_cli: false,
            auto_update_app: false,
            jwt_secret: None,
            server_port: 0,
            session_token_expiry_secs: 3600,
            read_only_mcp_tools: Vec::new(),
            lasting_rules_dir: None,
            native_turn_timeout_secs: None,
            native_session_max_tokens: None,
        };
        let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
        let chat_manager = Arc::new(
            ChatManager::new_without_memory(graph.clone(), search.clone(), chat_config)
                .with_provider_source(Arc::new(fake.clone())),
        );
        let plan_manager = Arc::new(PlanManager::new(graph.clone(), search.clone()));
        let note_manager = Arc::new(NoteManager::new(graph.clone(), search.clone()));
        let context_builder = Arc::new(ContextBuilder::new(
            graph.clone(),
            search.clone(),
            plan_manager,
            note_manager,
        ));
        let (event_tx, rx) = broadcast::channel(64);
        let runner = PlanRunner::new(
            chat_manager,
            graph.clone(),
            context_builder,
            config,
            event_tx,
        )
        .with_routing(routing);
        (runner, graph, fake, rx)
    }

    /// Runs one attempt of `task` to its `Done` event (cost basis `basis`).
    async fn run_attempt(
        runner: &PlanRunner,
        fake: &crate::chat::agent_runtime::fake::FakeProvider,
        plan_id: Uuid,
        run_id: Uuid,
        task: &crate::neo4j::models::TaskNode,
        attempt: u32,
        basis: nexus_claude::agent::CostBasis,
    ) -> TaskExecutionResult {
        let cost = nexus_claude::agent::Cost {
            usd: Some(0.25),
            basis,
        };
        run_attempt_with(runner, fake, plan_id, run_id, task, attempt, cost, None).await
    }

    /// Runs one attempt of `task` to a `Done` event stating `cost` and `usage`.
    #[allow(clippy::too_many_arguments)]
    async fn run_attempt_with(
        runner: &PlanRunner,
        fake: &crate::chat::agent_runtime::fake::FakeProvider,
        plan_id: Uuid,
        run_id: Uuid,
        task: &crate::neo4j::models::TaskNode,
        attempt: u32,
        cost: nexus_claude::agent::Cost,
        usage: Option<nexus_claude::agent::Usage>,
    ) -> TaskExecutionResult {
        use nexus_claude::agent::{AgentEvent, StopReason};
        let already = fake.state.turns_started.lock().unwrap().len();
        let pusher = fake.clone();
        tokio::spawn(async move {
            while pusher.state.turns_started.lock().unwrap().len() <= already {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            tokio::time::sleep(std::time::Duration::from_millis(700)).await;
            pusher.state.push(AgentEvent::Done {
                stop_reason: StopReason::Completed,
                subtype: Some("success".into()),
                is_error: false,
                result_text: Some("done".into()),
                usage: usage.unwrap_or_default(),
                cost,
                duration_ms: 5,
                duration_api_ms: None,
                num_turns: 1,
                model: Some("m".into()),
                provider_session_id: Some("p-1".into()),
                structured_output: None,
                error: None,
            });
        });
        let tmp = tempfile::TempDir::new().unwrap();
        runner
            .execute_task(
                run_id,
                plan_id,
                task.id,
                "routed task",
                tmp.path().to_str().unwrap(),
                None,
                None,
                "",
                attempt,
            )
            .await
            .expect("the task executes")
    }

    async fn seed_run(graph: &Arc<dyn GraphStore>) -> (Uuid, Uuid) {
        let plan = crate::test_helpers::test_plan();
        graph.create_plan(&plan).await.unwrap();
        let run_id = Uuid::new_v4();
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(RunnerState::new(run_id, plan.id, 1, TriggerSource::Manual));
        }
        (plan.id, run_id)
    }

    /// The RunnerEvents a receiver holds right now.
    fn drain_events(rx: &mut broadcast::Receiver<RunnerEvent>) -> Vec<RunnerEvent> {
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        events
    }

    fn usage(input: u64, output: u64) -> nexus_claude::agent::Usage {
        nexus_claude::agent::Usage {
            input_tokens: Some(input),
            output_tokens: Some(output),
            ..Default::default()
        }
    }

    async fn counters() -> (f64, f64, u64, u32) {
        let global = RUNNER_STATE.read().await;
        let s = global.as_ref().expect("a run");
        (
            s.marginal_usd(),
            s.notional_usd,
            s.tokens_used,
            s.unknown_cost_attempts,
        )
    }

    // ---- Budget by basis, in tokens, per task (B16 / A21) ----------------

    /// (B16-1) A provider that states no price: the USD budget never moves, the
    /// run is cut on its tokens. The cut says so (tokens, not dollars) and the
    /// attempt's node keeps the `unknown` basis.
    #[tokio::test]
    async fn a_run_on_a_provider_without_a_price_is_cut_on_its_token_budget() {
        use nexus_claude::agent::{Cost, CostBasis};
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let config = RunnerConfig {
            max_cost_usd: 10.0,
            max_tokens: Some(100),
            ..RunnerConfig::default()
        };
        let (runner, graph, fake, _rx) = fake_runner(config, None).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();

        let out = run_attempt_with(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            Cost {
                usd: None,
                basis: CostBasis::Unknown,
            },
            Some(usage(80, 40)),
        )
        .await;
        let (marginal, notional, tokens, unknown) = counters().await;
        reset_globals().await;

        assert!(
            matches!(
                out.result,
                TaskResult::BudgetExceeded {
                    cumulated_tokens: Some(120),
                    limit_tokens: Some(100),
                    ..
                }
            ),
            "cut on tokens, not on dollars: {:?}",
            out.result
        );
        assert_eq!((marginal, notional, tokens, unknown), (0.0, 0.0, 120, 1));
        assert_eq!(
            out.agent_execution
                .as_ref()
                .and_then(|ae| ae.cost_basis.as_deref()),
            Some("unknown")
        );
    }

    /// (B16-9) A cost the provider cannot price is `None`: no counter moves,
    /// the attempt is counted apart, and the run goes on when nothing bounds
    /// its tokens.
    #[tokio::test]
    async fn a_cost_without_a_price_is_none_and_counted_apart() {
        use nexus_claude::agent::{Cost, CostBasis};
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, graph, fake) = routed_runner(None).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();

        let out = run_attempt_with(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            Cost {
                usd: None,
                basis: CostBasis::Unknown,
            },
            Some(usage(30, 5)),
        )
        .await;
        let (marginal, notional, tokens, unknown) = counters().await;
        reset_globals().await;

        assert!(
            matches!(out.result, TaskResult::Success { .. }),
            "{:?}",
            out.result
        );
        assert_eq!((marginal, notional, tokens, unknown), (0.0, 0.0, 35, 1));
    }

    /// (B16-8) A fictitious amount on a free endpoint: the marginal counter
    /// does not move, the notional one does, a 1 USD budget is not exhausted,
    /// and the attempt's node carries the basis.
    #[tokio::test]
    async fn a_free_cost_moves_the_notional_counter_only() {
        use nexus_claude::agent::{Cost, CostBasis};
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let config = RunnerConfig {
            max_cost_usd: 1.0,
            ..RunnerConfig::default()
        };
        let (runner, graph, fake, _rx) = fake_runner(config, None).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();

        let out = run_attempt_with(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            Cost {
                usd: Some(5.0),
                basis: CostBasis::Free,
            },
            Some(usage(10, 10)),
        )
        .await;
        let (marginal, notional, tokens, unknown) = counters().await;
        reset_globals().await;

        assert!(
            matches!(out.result, TaskResult::Success { .. }),
            "{:?}",
            out.result
        );
        assert_eq!((marginal, notional, tokens, unknown), (0.0, 5.0, 20, 0));
        assert_eq!(
            out.agent_execution
                .as_ref()
                .and_then(|ae| ae.cost_basis.as_deref()),
            Some("free")
        );
    }

    /// (B16-10) A task that costs more than its profile's cap (0.5 USD for a
    /// simple task) is reported — event and log — and NOT stopped under the
    /// default `warn`; `enforce` fails the attempt.
    #[tokio::test]
    async fn a_task_above_its_profile_cap_warns_by_default_and_fails_only_when_enforced() {
        use nexus_claude::agent::{Cost, CostBasis};
        let _lock = TEST_MUTEX.lock().await;
        for (mode, enforced) in [(PerTaskCap::Warn, false), (PerTaskCap::Enforce, true)] {
            reset_globals().await;
            let config = RunnerConfig {
                max_cost_usd: 10.0,
                per_task_cap: mode,
                ..RunnerConfig::default()
            };
            let (runner, graph, fake, mut rx) = fake_runner(config, None).await;
            let (plan_id, run_id) = seed_run(&graph).await;
            let task = crate::test_helpers::test_task();
            graph.create_task(plan_id, &task).await.unwrap();

            let out = run_attempt_with(
                &runner,
                &fake,
                plan_id,
                run_id,
                &task,
                1,
                Cost {
                    usd: Some(5.0),
                    basis: CostBasis::Reported,
                },
                None,
            )
            .await;
            let (marginal, ..) = counters().await;
            let events = drain_events(&mut rx);
            reset_globals().await;

            let cap_event = events
                .iter()
                .find(|e| matches!(e, RunnerEvent::TaskCostCapExceeded { .. }))
                .unwrap_or_else(|| panic!("{mode:?}: no cap event in {events:?}"));
            match cap_event {
                RunnerEvent::TaskCostCapExceeded {
                    cost_usd,
                    cap_usd,
                    cost_basis,
                    enforced: said,
                    ..
                } => {
                    assert_eq!((*cost_usd, *cap_usd, *said), (5.0, 0.5, enforced));
                    assert_eq!(cost_basis.as_deref(), Some("reported"));
                }
                _ => unreachable!(),
            }
            assert_eq!(marginal, 5.0, "{mode:?}: the spend is counted either way");
            match (mode, &out.result) {
                (PerTaskCap::Warn, TaskResult::Success { .. }) => {}
                (PerTaskCap::Enforce, TaskResult::Failed { reason, .. }) => {
                    assert!(reason.contains("cap"), "{reason}")
                }
                other => panic!("unexpected outcome for {mode:?}: {other:?}"),
            }
        }
    }

    /// (B16-10 bis) A notional amount above the cap is not a spend: no cap event.
    #[tokio::test]
    async fn a_notional_amount_above_the_task_cap_raises_nothing() {
        use nexus_claude::agent::{Cost, CostBasis};
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let config = RunnerConfig {
            max_cost_usd: 10.0,
            per_task_cap: PerTaskCap::Enforce,
            ..RunnerConfig::default()
        };
        let (runner, graph, fake, mut rx) = fake_runner(config, None).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();
        let out = run_attempt_with(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            Cost {
                usd: Some(5.0),
                basis: CostBasis::Subscription,
            },
            None,
        )
        .await;
        let events = drain_events(&mut rx);
        reset_globals().await;
        assert!(
            matches!(out.result, TaskResult::Success { .. }),
            "{:?}",
            out.result
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, RunnerEvent::TaskCostCapExceeded { .. })),
            "{events:?}"
        );
    }

    /// (B16-4) The completion event of a task carries the basis of its cost.
    #[tokio::test]
    async fn a_task_completed_event_carries_the_cost_basis() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, graph, _fake, mut rx) = fake_runner(RunnerConfig::default(), None).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();
        runner
            .on_task_completed(
                run_id,
                task.id,
                3.0,
                0.4,
                Some("subscription".to_string()),
                None,
            )
            .await
            .unwrap();
        let events = drain_events(&mut rx);
        reset_globals().await;
        assert!(
            events.iter().any(|e| matches!(
                e,
                RunnerEvent::TaskCompleted { cost_basis: Some(b), cost_usd, .. }
                    if b == "subscription" && *cost_usd == 0.4
            )),
            "{events:?}"
        );
    }

    /// (B16-2) A run budgeted in USD on a provider that states no price, with
    /// nothing to bound it in tokens, is refused at start with a message that
    /// names the way out. A token budget (configuration or run), a priced,
    /// free or subscription provider, or no provider named: the run starts.
    #[tokio::test]
    async fn a_budgeted_run_on_an_unpriced_provider_without_a_token_budget_is_refused_at_start() {
        use crate::chat::provider::settings::{InstanceRecord, GLOBAL, INSTANCE_PREFIX};
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, graph, _fake, _rx) = fake_runner(RunnerConfig::default(), None).await;
        for (id, cost_source) in [
            ("unpriced", "unknown"),
            ("gratis", "free"),
            ("metered", "reported"),
        ] {
            let record = InstanceRecord {
                id: id.into(),
                kind: "openai_compatible".into(),
                label: id.into(),
                base_url: "http://127.0.0.1:1".into(),
                origin: "http://127.0.0.1:1".into(),
                cost_source: cost_source.into(),
                credential_ref: "none".into(),
                ..Default::default()
            };
            graph
                .put_llm_setting(
                    GLOBAL,
                    &format!("{INSTANCE_PREFIX}{id}"),
                    &serde_json::to_string(&record).unwrap(),
                )
                .await
                .unwrap();
        }

        let plan = crate::test_helpers::test_plan();
        graph.create_plan(&plan).await.unwrap();
        let runner = Arc::new(runner.with_run_routing(Some("unpriced".into()), None, None));
        let err = runner
            .clone()
            .start(plan.id, TriggerSource::Manual, "/tmp".into(), None)
            .await
            .expect_err("refused")
            .to_string();
        assert!(err.contains("unpriced") && err.contains("unknown"), "{err}");
        assert!(err.contains("max_tokens"), "names the way out: {err}");
        assert!(
            RUNNER_STATE.read().await.is_none(),
            "nothing was registered for a refused run"
        );
        assert!(
            graph.list_active_plan_runs().await.unwrap().is_empty(),
            "no PlanRun was created"
        );

        // The ways out.
        let runner = Arc::try_unwrap(runner).ok().expect("sole owner");
        let runner = runner.with_run_routing(Some("unpriced".into()), None, Some(4_000));
        assert_eq!(
            runner.unbudgetable_run_refusal().await,
            None,
            "a per-session token budget bounds the run"
        );
        let mut runner = runner.with_run_routing(Some("unpriced".into()), None, None);
        runner.config.max_tokens = Some(100_000);
        assert_eq!(runner.unbudgetable_run_refusal().await, None);
        runner.config.max_tokens = None;
        runner.config.max_cost_usd = 0.0;
        assert_eq!(
            runner.unbudgetable_run_refusal().await,
            None,
            "no USD budget, nothing to hold"
        );
        runner.config.max_cost_usd = 50.0;
        let runner = runner.with_run_routing(Some("gratis".into()), None, None);
        assert_eq!(
            runner.unbudgetable_run_refusal().await,
            None,
            "free is a known basis"
        );
        let runner = runner.with_run_routing(Some("metered".into()), None, None);
        assert_eq!(runner.unbudgetable_run_refusal().await, None);
        let runner = runner.with_run_routing(Some("claude-code".into()), None, None);
        assert_eq!(runner.unbudgetable_run_refusal().await, None);
        let runner = runner.with_run_routing(None, None, None);
        assert_eq!(
            runner.unbudgetable_run_refusal().await,
            None,
            "the rules decide per task: nothing to judge at start"
        );
        let runner = runner.with_run_routing(Some("missing".into()), None, None);
        assert_eq!(
            runner.unbudgetable_run_refusal().await,
            None,
            "an unknown instance is refused elsewhere, not here"
        );
        reset_globals().await;
    }

    #[test]
    fn the_budget_refusal_names_only_a_provider_without_a_price() {
        for known in ["reported", "priced", "free", "subscription"] {
            assert_eq!(budget_refusal_for_cost_source("p", known, 50.0), None);
        }
        for unpriced in ["unknown", "none", "", "whatever"] {
            let msg = budget_refusal_for_cost_source("p", unpriced, 50.0).expect(unpriced);
            assert!(
                msg.contains("50.00 USD") && msg.contains("max_tokens"),
                "{msg}"
            );
        }
    }

    // ---- Provider selection by the runner (B18) -------------------------------

    /// The fake providers under the ids the tests name: the built-in `claude-code` and one
    /// other instance (`other.0`), each a [`FakeProvider`] of its own.
    struct TwoFakes {
        claude: crate::chat::agent_runtime::fake::FakeProvider,
        other: (String, crate::chat::agent_runtime::fake::FakeProvider),
    }

    impl crate::chat::agent_runtime::ProviderSource for TwoFakes {
        fn get(&self, provider_id: &str) -> Option<Arc<dyn nexus_claude::agent::AgentProvider>> {
            if provider_id == "claude-code" {
                Some(Arc::new(self.claude.clone()))
            } else if provider_id == self.other.0 {
                Some(Arc::new(self.other.1.clone()))
            } else {
                None
            }
        }
    }

    /// A runner on `source`, signed (`jwt_secret`) so that a provider other than Claude
    /// Code passes the security gate, with the run's events kept for the test.
    async fn runner_on(
        source: Arc<dyn crate::chat::agent_runtime::ProviderSource>,
        max_cost_usd: f64,
    ) -> (
        PlanRunner,
        Arc<dyn GraphStore>,
        broadcast::Receiver<RunnerEvent>,
    ) {
        use crate::chat::config::{ChatConfig, ProviderPath};
        use crate::chat::manager::ChatManager;
        use crate::meilisearch::mock::MockSearchStore;
        use crate::meilisearch::traits::SearchStore;
        use crate::neo4j::mock::MockGraphStore;
        use crate::notes::manager::NoteManager;
        use crate::orchestrator::context::ContextBuilder;
        use crate::plan::manager::PlanManager;

        let graph: Arc<dyn GraphStore> = Arc::new(MockGraphStore::new());
        let search: Arc<dyn SearchStore> = Arc::new(MockSearchStore::new());
        let chat_config = ChatConfig {
            provider_path: ProviderPath::Agent,
            mcp_server_path: std::path::PathBuf::from("/dev/null"),
            nexus_tools_path: None,
            nexus_browser_path: None,
            obscura_path: None,
            default_model: "test".into(),
            max_sessions: 4,
            session_timeout: std::time::Duration::from_secs(30),
            person_wait_cap: crate::chat::manager::PERSON_WAIT_CAP,
            neo4j_uri: "bolt://mock:7687".into(),
            neo4j_user: "neo4j".into(),
            neo4j_password: "test".into(),
            meilisearch_url: "http://mock:7700".into(),
            meilisearch_key: "test".into(),
            nats_url: None,
            max_turns: 5,
            permission: Default::default(),
            auto_continue: false,
            auto_review: Default::default(),
            retry: Default::default(),
            process_path: None,
            claude_cli_path: None,
            auto_update_cli: false,
            auto_update_app: false,
            jwt_secret: Some("a-signing-secret-for-the-tests".into()),
            server_port: 0,
            session_token_expiry_secs: 3600,
            read_only_mcp_tools: Vec::new(),
            lasting_rules_dir: None,
            native_turn_timeout_secs: None,
            native_session_max_tokens: None,
        };
        let chat_manager = Arc::new(
            ChatManager::new_without_memory(graph.clone(), search.clone(), chat_config)
                .with_provider_source(source),
        );
        let plan_manager = Arc::new(PlanManager::new(graph.clone(), search.clone()));
        let note_manager = Arc::new(NoteManager::new(graph.clone(), search.clone()));
        let context_builder = Arc::new(ContextBuilder::new(
            graph.clone(),
            search.clone(),
            plan_manager,
            note_manager,
        ));
        let (event_tx, event_rx) = broadcast::channel(64);
        let config = RunnerConfig {
            max_cost_usd,
            ..RunnerConfig::default()
        };
        let runner = PlanRunner::new(
            chat_manager,
            graph.clone(),
            context_builder,
            config,
            event_tx,
        );
        (runner, graph, event_rx)
    }

    /// Stores an instance record and, outside any project (the scope of the runs these
    /// tests start, B3), the consent that lets sessions open on it.
    async fn stored_and_consented(
        graph: &Arc<dyn GraphStore>,
        record: &crate::chat::provider::settings::InstanceRecord,
    ) {
        use crate::chat::provider::settings::{
            ConsentRecord, CONSENT_PREFIX, GLOBAL, INSTANCE_PREFIX, NO_PROJECT_SCOPE,
        };
        graph
            .put_llm_setting(
                GLOBAL,
                &format!("{INSTANCE_PREFIX}{}", record.id),
                &serde_json::to_string(record).unwrap(),
            )
            .await
            .unwrap();
        let consent = ConsentRecord {
            provider_id: record.id.clone(),
            origin: record.origin.clone(),
            consented_by: "me@example.com".into(),
            consented_at: chrono::Utc::now().to_rfc3339(),
            credential_ref: Some(record.credential_ref.clone()),
            ..Default::default()
        };
        graph
            .put_llm_setting(
                NO_PROJECT_SCOPE,
                &format!("{CONSENT_PREFIX}{}", record.id),
                &serde_json::to_string(&consent).unwrap(),
            )
            .await
            .unwrap();
    }

    /// A Claude Code on another machine, `allow_trust` as given.
    fn remote_record(allow_trust: bool) -> crate::chat::provider::settings::InstanceRecord {
        crate::chat::provider::settings::InstanceRecord {
            id: "claude-code@n1".into(),
            kind: crate::chat::provider::settings::KIND_CLAUDE_CODE_REMOTE.into(),
            label: "n1".into(),
            base_url: String::new(),
            origin: "ssh://n1.example.net".into(),
            credential_ref: "none".into(),
            default_model: Some("sonnet".into()),
            host: Some("n1.example.net".into()),
            remote_cwd: Some("/work/repo".into()),
            allow_trust,
            ..Default::default()
        }
    }

    /// The next event of `kind` on the run's channel, within a second.
    async fn next_event(
        rx: &mut broadcast::Receiver<RunnerEvent>,
        pick: impl Fn(&RunnerEvent) -> bool,
    ) -> Option<RunnerEvent> {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            match tokio::time::timeout_at(deadline, rx.recv()).await {
                Ok(Ok(event)) if pick(&event) => return Some(event),
                Ok(Ok(_)) => continue,
                Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
                _ => return None,
            }
        }
    }

    /// Acceptance 1: a plan of two tasks on the scripted provider, each attempt costing
    /// a real 0.6 USD against a 1 USD budget. The first succeeds, the second ends the run
    /// on `BudgetExceeded`, and both AgentExecutions are closed carrying the provider
    /// that ran them and the model it reported.
    #[tokio::test]
    async fn two_tasks_on_a_scripted_provider_exceed_the_budget_on_the_second_and_both_executions_are_closed(
    ) {
        use nexus_claude::agent::CostBasis;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
        let (mut runner, graph, mut events) = runner_on(Arc::new(fake.clone()), 1.0).await;
        runner.config.max_cost_usd = 1.0;
        let (plan_id, run_id) = seed_run(&graph).await;
        let tasks: Vec<_> = (0..2).map(|_| crate::test_helpers::test_task()).collect();
        for task in &tasks {
            graph.create_task(plan_id, task).await.unwrap();
        }

        let mut outcomes = Vec::new();
        for task in &tasks {
            let exec = run_attempt_costing(
                &runner,
                &fake,
                plan_id,
                run_id,
                task,
                0.6,
                CostBasis::Reported,
            )
            .await;
            let (status, cost, duration) = attempt_outcome(&exec.result);
            runner.close_attempt(
                exec.agent_execution.as_ref(),
                status,
                cost,
                duration,
                exec.report.as_ref(),
            );
            outcomes.push(exec.result);
        }
        assert!(
            matches!(outcomes[0], TaskResult::Success { .. }),
            "first attempt: {:?}",
            outcomes[0]
        );
        assert!(
            matches!(
                outcomes[1],
                TaskResult::BudgetExceeded { cumulated_cost_usd, limit_usd, .. }
                    if cumulated_cost_usd > 1.0 && limit_usd == 1.0
            ),
            "second attempt: {:?}",
            outcomes[1]
        );
        // The nodes are closed by a spawned write: give it a moment.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let nodes = graph.get_agent_executions_for_run(run_id).await.unwrap();
        reset_globals().await;
        assert_eq!(nodes.len(), 2, "one AgentExecution per attempt");
        for node in &nodes {
            assert!(node.completed_at.is_some(), "closed: {node:?}");
            assert_eq!(node.provider_id, "claude-code");
            assert_eq!(
                node.model.as_deref(),
                Some("m"),
                "the model the provider reported"
            );
            assert_eq!(
                node.routed_by, "claude_code",
                "nothing configured: the built-in instance"
            );
        }
        let statuses: Vec<_> = nodes.iter().map(|n| n.status).collect();
        assert!(
            statuses.contains(&AgentExecutionStatus::Completed)
                && statuses.contains(&AgentExecutionStatus::Interrupted),
            "one completed, one cut by the budget: {statuses:?}"
        );
        assert!(
            next_event(&mut events, |e| matches!(
                e,
                RunnerEvent::TaskProviderRefused { .. } | RunnerEvent::TaskProviderFallback { .. }
            ))
            .await
            .is_none(),
            "nothing was refused or substituted"
        );
    }

    /// [`run_attempt`] with the cost the provider reports chosen by the test.
    async fn run_attempt_costing(
        runner: &PlanRunner,
        fake: &crate::chat::agent_runtime::fake::FakeProvider,
        plan_id: Uuid,
        run_id: Uuid,
        task: &crate::neo4j::models::TaskNode,
        usd: f64,
        basis: nexus_claude::agent::CostBasis,
    ) -> TaskExecutionResult {
        use nexus_claude::agent::{AgentEvent, Cost, StopReason};
        let already = fake.state.turns_started.lock().unwrap().len();
        let pusher = fake.clone();
        tokio::spawn(async move {
            while pusher.state.turns_started.lock().unwrap().len() <= already {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            tokio::time::sleep(std::time::Duration::from_millis(700)).await;
            pusher.state.push(AgentEvent::Done {
                stop_reason: StopReason::Completed,
                subtype: Some("success".into()),
                is_error: false,
                result_text: Some("done".into()),
                usage: Default::default(),
                cost: Cost {
                    usd: Some(usd),
                    basis,
                },
                duration_ms: 5,
                duration_api_ms: None,
                num_turns: 1,
                model: Some("m".into()),
                provider_session_id: Some("p-1".into()),
                structured_output: None,
                error: None,
            });
        });
        let tmp = tempfile::TempDir::new().unwrap();
        runner
            .execute_task(
                run_id,
                plan_id,
                task.id,
                "costed task",
                tmp.path().to_str().unwrap(),
                None,
                None,
                "",
                1,
            )
            .await
            .expect("the task executes")
    }

    /// Acceptance 2: a task asks for trust (`bypassPermissions`) on a Claude Code on
    /// another machine. Without the machine's explicit agreement (`allow_trust`), the
    /// session opens under `ask` — never in trust; with it, in trust.
    #[tokio::test]
    async fn a_trust_task_on_a_remote_machine_runs_in_trust_only_with_its_explicit_agreement() {
        use nexus_claude::agent::{CostBasis, PolicyMode};
        let _lock = TEST_MUTEX.lock().await;
        for (allow_trust, expected) in [(false, PolicyMode::Ask), (true, PolicyMode::Trust)] {
            reset_globals().await;
            let claude = crate::chat::agent_runtime::fake::FakeProvider::new();
            let remote = crate::chat::agent_runtime::fake::FakeProvider::new();
            let source = Arc::new(TwoFakes {
                claude: claude.clone(),
                other: ("claude-code@n1".into(), remote.clone()),
            });
            let (runner, graph, _events) = runner_on(source, 10.0).await;
            let runner = runner.with_run_routing(Some("claude-code@n1".into()), None, None);
            stored_and_consented(&graph, &remote_record(allow_trust)).await;
            let (plan_id, run_id) = seed_run(&graph).await;
            let task = crate::test_helpers::test_task();
            graph.create_task(plan_id, &task).await.unwrap();

            let exec = run_attempt_costing(
                &runner,
                &remote,
                plan_id,
                run_id,
                &task,
                0.1,
                CostBasis::Reported,
            )
            .await;
            assert!(
                matches!(exec.result, TaskResult::Success { .. }),
                "allow_trust={allow_trust}: {:?}",
                exec.result
            );
            let specs = remote.state.opened_specs.lock().unwrap();
            assert_eq!(
                specs.len(),
                1,
                "allow_trust={allow_trust}: opened on the machine"
            );
            assert_eq!(
                specs[0].policy.mode, expected,
                "allow_trust={allow_trust}: the mode the session opened with"
            );
            assert!(
                claude.state.opened_specs.lock().unwrap().is_empty(),
                "allow_trust={allow_trust}: the local Claude Code was never opened"
            );
            assert_eq!(
                exec.agent_execution
                    .as_ref()
                    .map(|ae| ae.provider_id.as_str()),
                Some("claude-code@n1")
            );
        }
        reset_globals().await;
    }

    /// Acceptance 5a: the run names an instance nobody registered. No candidate can run
    /// the task: the attempt fails with the typed refusal and its stable code, the run
    /// announces it, and nothing was opened instead.
    #[tokio::test]
    async fn a_run_provider_nobody_registered_is_an_explicit_refusal_never_a_substitute() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let claude = crate::chat::agent_runtime::fake::FakeProvider::new();
        let (runner, graph, mut events) = runner_on(Arc::new(claude.clone()), 10.0).await;
        let runner = runner.with_run_routing(Some("ghost".into()), None, None);
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();

        let tmp = tempfile::TempDir::new().unwrap();
        let err = runner
            .execute_task(
                run_id,
                plan_id,
                task.id,
                "orphan task",
                tmp.path().to_str().unwrap(),
                None,
                None,
                "",
                1,
            )
            .await
            .expect_err("no candidate: the attempt fails");
        reset_globals().await;
        assert!(
            err.to_string()
                .contains("provider refused (provider_unknown)"),
            "{err:#}"
        );
        let typed = err
            .chain()
            .find_map(|c| c.downcast_ref::<crate::chat::provider::resolver::ResolveError>())
            .expect("the typed refusal stays in the chain");
        assert_eq!(typed.code(), "provider_unknown");
        assert!(
            claude.state.opened_specs.lock().unwrap().is_empty(),
            "nothing was opened instead"
        );
        let event = next_event(&mut events, |e| {
            matches!(e, RunnerEvent::TaskProviderRefused { .. })
        })
        .await
        .expect("the run announces the refusal");
        assert!(matches!(
            event,
            RunnerEvent::TaskProviderRefused { ref code, ref provider_id, task_id, .. }
                if code == "provider_unknown" && provider_id.as_deref() == Some("ghost") && task_id == task.id
        ));
    }

    /// Acceptance 5b: the run names an instance that is registered and allowed, but whose
    /// health check fails when the session opens. The task runs on the project's default
    /// instead (the built-in Claude Code here), and the fallback is recorded three ways:
    /// the run's event, `routed_by = fallback` and `fallback_reason` on the AgentExecution.
    #[tokio::test]
    async fn a_run_provider_that_fails_its_health_check_falls_back_to_the_default_and_says_so() {
        use nexus_claude::agent::{CostBasis, ProviderError, ProviderHealth};
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let claude = crate::chat::agent_runtime::fake::FakeProvider::new();
        let acp = crate::chat::agent_runtime::fake::FakeProvider::new();
        *acp.health.lock().unwrap() = Some(ProviderHealth::unavailable(
            ProviderError::EndpointUnreachable {
                detail: "connection refused".into(),
            },
        ));
        let source = Arc::new(TwoFakes {
            claude: claude.clone(),
            other: ("acp".into(), acp.clone()),
        });
        let (runner, graph, mut events) = runner_on(source, 10.0).await;
        let runner = runner.with_run_routing(Some("acp".into()), Some("acp-default".into()), None);
        stored_and_consented(
            &graph,
            &crate::chat::provider::settings::InstanceRecord {
                id: "acp".into(),
                kind: "acp".into(),
                label: "acp".into(),
                base_url: String::new(),
                origin: "acp:openclaw".into(),
                credential_ref: "none".into(),
                default_model: Some("acp-default".into()),
                ..Default::default()
            },
        )
        .await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();

        let exec = run_attempt_costing(
            &runner,
            &claude,
            plan_id,
            run_id,
            &task,
            0.1,
            CostBasis::Reported,
        )
        .await;
        reset_globals().await;
        assert!(
            matches!(exec.result, TaskResult::Success { .. }),
            "{:?}",
            exec.result
        );
        assert!(
            acp.state.opened_specs.lock().unwrap().is_empty(),
            "the unhealthy instance was never opened"
        );
        assert_eq!(claude.state.opened_specs.lock().unwrap().len(), 1);
        let requests = runner.request_spy.lock().unwrap().clone();
        assert_eq!(requests.len(), 1, "one request built by the attempt");
        assert_eq!(
            requests[0].run_provider.as_deref(),
            Some("acp"),
            "the run's provider was asked for first"
        );
        let ae = exec.agent_execution.expect("the attempt's node");
        assert_eq!(ae.provider_id, "claude-code");
        assert_eq!(ae.routed_by, "fallback");
        assert_eq!(
            ae.fallback_reason.as_deref(),
            Some("endpoint_unreachable on acp")
        );
        let event = next_event(&mut events, |e| {
            matches!(e, RunnerEvent::TaskProviderFallback { .. })
        })
        .await
        .expect("the run announces the fallback");
        assert!(matches!(
            event,
            RunnerEvent::TaskProviderFallback { ref from_provider, ref to_provider, ref reason, .. }
                if from_provider == "acp" && to_provider == "claude-code" && reason == "endpoint_unreachable"
        ));
    }

    /// The two predicates of the fallback: only the run's provider is ever substituted,
    /// and only for a failure of its health.
    #[test]
    fn only_the_runs_provider_falls_back_and_only_on_a_health_failure() {
        use nexus_claude::agent::ProviderError;
        let mut request = crate::chat::types::ChatRequest {
            effort: None,
            file_scope_lifted: false,
            access: None,
            routing_pool: None,
            routing_mode: None,
            attachments: Vec::new(),
            refs: Vec::new(),
            message: String::new(),
            session_id: None,
            cwd: "/w".into(),
            project_slug: None,
            model: None,
            provider: None,
            task_alias: None,
            persona_alias: None,
            run_provider: Some("deepseek".into()),
            run_model: None,
            max_tokens: None,
            max_cost_usd: None,
            task_class: None,
            permission_mode: None,
            add_dirs: None,
            workspace_slug: None,
            user_claims: None,
            spawned_by: None,
            task_context: None,
            subagent_type: None,
            route_auto: false,
            scaffolding_override: None,
            runner_context: None,
            routing_decision_id: None,
            denied_tools: vec![],
        };
        assert_eq!(run_level_provider(&request), Some("deepseek"));
        request.task_alias = Some("fast".into());
        assert_eq!(
            run_level_provider(&request),
            None,
            "a task alias stands above the run: never substituted"
        );
        request.task_alias = None;
        request.persona_alias = Some("reviewer".into());
        assert_eq!(run_level_provider(&request), None);
        request.persona_alias = None;
        request.provider = Some("x".into());
        assert_eq!(run_level_provider(&request), None);
        request.provider = None;
        request.run_provider = Some(String::new());
        assert_eq!(run_level_provider(&request), None);

        let health = |e: ProviderError| health_failure(&anyhow::Error::new(e));
        assert_eq!(
            health(ProviderError::EndpointUnreachable { detail: "x".into() }),
            Some("endpoint_unreachable")
        );
        assert_eq!(
            health(ProviderError::AuthRequired { login_hint: None }),
            Some("auth_required")
        );
        assert_eq!(
            health(ProviderError::Timeout { after_ms: 1 }),
            Some("timeout")
        );
        assert_eq!(
            health(ProviderError::ModelNoTools { model: "m".into() }),
            None,
            "a model refusal is not a health failure"
        );
        assert_eq!(
            health(ProviderError::unsupported("sandbox")),
            None,
            "a capability refusal is not a health failure"
        );
        assert_eq!(
            health_failure(&anyhow::Error::new(
                crate::chat::provider::resolver::ResolveError::NoProvider
            )),
            None,
            "a resolution refusal is not a health failure"
        );
        // Wrapped in context, the typed cause is still found.
        let wrapped = anyhow::Error::new(ProviderError::CredentialsLocked).context("opening");
        assert_eq!(health_failure(&wrapped), Some("credentials_locked"));
    }

    /// (Round 3, finding 1) A person's run starts at full privilege; a
    /// third-party session then rewrites the plan's content. Every agent the
    /// run launches after that is restricted: the mark is read again before
    /// each launch. A mark already there when the run started (approved by
    /// whoever started it) restricts nothing.
    #[tokio::test]
    async fn a_third_party_edit_during_a_full_run_restricts_the_remaining_tasks() {
        use crate::auth::jwt::agent_session_binding;
        use nexus_claude::agent::CostBasis;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, graph, fake) = routed_runner(None).await;
        let person = crate::runner::dispatch::tests::person_claims();
        let runner = runner.with_user_claims(person.clone());
        let (plan_id, run_id) = seed_run(&graph).await;
        let tasks: Vec<_> = (0..3).map(|_| crate::test_helpers::test_task()).collect();
        for task in &tasks {
            graph.create_task(plan_id, task).await.unwrap();
        }
        let lineage = |i: usize| {
            let request = runner.request_spy.lock().unwrap()[i].clone();
            let claims = request.user_claims.expect("claims");
            assert_eq!(claims.sub, person.sub, "still the person's run");
            agent_session_binding(&claims).is_some_and(|b| b.third_party)
        };

        // A mark from before the run (the person started it on that plan).
        graph
            .mark_third_party_write(crate::runner::PlanContent::Plan(plan_id))
            .await
            .unwrap();
        let at_start = graph.plan_third_party_written_at(plan_id).await.unwrap();
        *runner.plan_mark_at_start.lock().unwrap() = Some(at_start);

        run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &tasks[0],
            1,
            CostBasis::Reported,
        )
        .await;
        assert!(!lineage(0), "the first task runs as the person, full");

        // A third-party session rewrites a task that has not run yet.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        graph
            .mark_third_party_write(crate::runner::PlanContent::Task(tasks[2].id))
            .await
            .unwrap();
        run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &tasks[1],
            1,
            CostBasis::Reported,
        )
        .await;
        run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &tasks[2],
            1,
            CostBasis::Reported,
        )
        .await;
        assert!(lineage(1), "the next agent is restricted");
        assert!(lineage(2), "and every one after it");
        reset_globals().await;
    }

    #[tokio::test]
    async fn executors_only_two_tasks_of_different_classes_give_two_decisions_carried_on_request_and_record(
    ) {
        use crate::runner::routing::test_support::FakeDecider;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (decider, handle) = FakeDecider::handle(true);
        let (runner, graph, fake) = routed_runner(Some(handle)).await;
        graph
            .put_llm_setting(
                crate::chat::provider::settings::GLOBAL,
                crate::chat::provider::cognitive::ROUTING_KEY,
                r#"{"mode":"executors_only","stage":"auto"}"#,
            )
            .await
            .unwrap();
        let (plan_id, run_id) = seed_run(&graph).await;
        let simple = crate::test_helpers::test_task();
        let mut creative = crate::test_helpers::test_task();
        creative.tags = vec!["design".into()];
        graph.create_task(plan_id, &simple).await.unwrap();
        graph.create_task(plan_id, &creative).await.unwrap();

        use nexus_claude::agent::CostBasis;
        let first = run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &simple,
            1,
            CostBasis::Reported,
        )
        .await;
        let second = run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &creative,
            1,
            CostBasis::Reported,
        )
        .await;
        reset_globals().await;

        let seen = decider.requests();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].signature.class.key(), "simple");
        assert_eq!(seen[1].signature.class.key(), "creative");
        assert_eq!(
            seen[0].slot,
            crate::chat::provider::cognitive::candidates::Slot::Automatic
        );
        assert!(seen[0].signature.budget_remaining_usd.is_some());
        assert_eq!(
            seen[0].settings.mode,
            crate::chat::provider::cognitive::ProviderRoutingMode::ExecutorsOnly
        );

        let spied = runner.request_spy.lock().unwrap().clone();
        let ids: Vec<_> = spied.iter().map(|r| r.routing_decision_id).collect();
        let first_ae = first.agent_execution.expect("first node");
        let second_ae = second.agent_execution.expect("second node");
        assert!(ids[0].is_some() && ids[1].is_some() && ids[0] != ids[1]);
        assert_eq!(first_ae.routing_decision_id, ids[0]);
        assert_eq!(second_ae.routing_decision_id, ids[1]);
        for id in ids.into_iter().flatten() {
            let decision = decider
                .store
                .decision(id)
                .await
                .unwrap()
                .expect("persisted");
            assert!(decision.applied);
        }
    }

    #[tokio::test]
    async fn an_unapplied_decision_changes_nothing_on_the_request_but_its_id() {
        use crate::runner::routing::test_support::FakeDecider;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (_decider, handle) = FakeDecider::handle(false);
        let (routed, graph, fake) = routed_runner(Some(handle)).await;
        let (plain, plain_graph, plain_fake) = routed_runner(None).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();
        let mut plain_plan = crate::test_helpers::test_plan();
        plain_plan.id = plan_id;
        plain_graph.create_plan(&plain_plan).await.unwrap();
        plain_graph.create_task(plan_id, &task).await.unwrap();

        use nexus_claude::agent::CostBasis;
        let with = run_attempt(
            &routed,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            CostBasis::Reported,
        )
        .await;
        let without = run_attempt(
            &plain,
            &plain_fake,
            plan_id,
            run_id,
            &task,
            1,
            CostBasis::Reported,
        )
        .await;
        reset_globals().await;

        let mut a = routed.request_spy.lock().unwrap()[0].clone();
        let b = plain.request_spy.lock().unwrap()[0].clone();
        assert!(a.routing_decision_id.is_some());
        assert!(b.routing_decision_id.is_none());
        a.routing_decision_id = None;
        let normalize = |mut r: ChatRequest| {
            r.user_claims = None;
            r.cwd = String::new(); // a fresh temp dir per run
            format!("{r:?}")
        };
        assert_eq!(
            normalize(a),
            normalize(b),
            "provider, model and the rest are untouched"
        );
        // Without a handle the execution is recorded exactly as before.
        assert!(without
            .agent_execution
            .unwrap()
            .routing_decision_id
            .is_none());
        assert!(with.agent_execution.unwrap().routing_decision_id.is_some());
    }

    #[tokio::test]
    async fn a_retry_attempt_records_task_class_retry_and_is_decided_as_a_retry() {
        use crate::runner::routing::test_support::FakeDecider;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (decider, handle) = FakeDecider::handle(true);
        let (runner, graph, fake) = routed_runner(Some(handle)).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();

        use nexus_claude::agent::CostBasis;
        let first = run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            CostBasis::Reported,
        )
        .await;
        let retry = run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            2,
            CostBasis::Reported,
        )
        .await;
        reset_globals().await;

        assert_eq!(
            first.agent_execution.unwrap().task_class.as_deref(),
            Some("simple")
        );
        let retry_ae = retry.agent_execution.unwrap();
        assert_eq!(retry_ae.task_class.as_deref(), Some("retry"));
        assert_eq!(retry_ae.attempt, 2);
        let seen = decider.requests();
        assert_eq!(seen[1].signature.class.key(), "retry");
        assert_eq!(seen[1].signature.attempt, 2);
        assert_eq!(
            runner.request_spy.lock().unwrap()[1].task_class.as_deref(),
            Some("retry")
        );
    }

    #[tokio::test]
    async fn a_persona_that_names_no_model_leaves_the_slot_automatic() {
        use crate::chat::provider::cognitive::candidates::Slot;
        use crate::runner::routing::test_support::FakeDecider;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (decider, handle) = FakeDecider::handle(true);
        let (runner, graph, fake) = routed_runner(Some(handle)).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        graph
            .create_persona(&crate::test_helpers::test_persona("generalist", None))
            .await
            .unwrap();
        let mut task = crate::test_helpers::test_task();
        task.persona = Some("generalist".into());
        graph.create_task(plan_id, &task).await.unwrap();

        use nexus_claude::agent::CostBasis;
        run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            CostBasis::Reported,
        )
        .await;
        reset_globals().await;

        assert_eq!(decider.requests()[0].slot, Slot::Automatic);
        assert_eq!(runner.request_spy.lock().unwrap()[0].persona_alias, None);
    }

    #[tokio::test]
    async fn a_persona_that_names_a_model_keeps_the_slot_explicit_and_feeds_the_resolver() {
        use crate::chat::provider::cognitive::candidates::Slot;
        use crate::runner::routing::test_support::FakeDecider;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (decider, handle) = FakeDecider::handle(true);
        let (runner, graph, fake) = routed_runner(Some(handle)).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        graph
            .create_persona(&crate::test_helpers::test_persona(
                "rust-expert",
                Some("opus"),
            ))
            .await
            .unwrap();
        let mut task = crate::test_helpers::test_task();
        task.persona = Some("rust-expert".into());
        graph.create_task(plan_id, &task).await.unwrap();

        use nexus_claude::agent::CostBasis;
        run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            CostBasis::Reported,
        )
        .await;
        reset_globals().await;

        assert_eq!(decider.requests()[0].slot, Slot::Explicit);
        assert_eq!(
            runner.request_spy.lock().unwrap()[0]
                .persona_alias
                .as_deref(),
            Some("opus")
        );
    }

    #[tokio::test]
    async fn an_explicit_alias_makes_the_slot_explicit_and_model_requested_follows_the_resolver() {
        use crate::runner::routing::test_support::FakeDecider;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (decider, handle) = FakeDecider::handle(true);
        let (runner, graph, fake) = routed_runner(Some(handle)).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();
        graph
            .put_llm_setting(&format!("task:{}", task.id), "model_alias", "cheap")
            .await
            .unwrap();

        use nexus_claude::agent::CostBasis;
        let out = run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            CostBasis::Reported,
        )
        .await;
        reset_globals().await;

        assert_eq!(
            decider.requests()[0].slot,
            crate::chat::provider::cognitive::candidates::Slot::Explicit
        );
        let ae = out.agent_execution.unwrap();
        assert_eq!(ae.model_alias.as_deref(), Some("cheap"));
        // The request named no model: the record carries the one the resolver
        // chose (the session's), never nothing.
        let session = graph
            .get_chat_session(ae.session_id.unwrap())
            .await
            .unwrap()
            .unwrap();
        assert!(!session.model.is_empty());
        assert_eq!(ae.model_requested.as_deref(), Some(session.model.as_str()));
    }

    #[tokio::test]
    async fn closing_an_attempt_feeds_the_chosen_arm_once_with_the_marginal_cost_only() {
        use crate::chat::provider::cognitive::store::ArmKey;
        use crate::runner::routing::test_support::FakeDecider;
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (decider, handle) = FakeDecider::handle(true);
        let (runner, graph, fake) = routed_runner(Some(handle)).await;
        let (plan_id, run_id) = seed_run(&graph).await;
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();

        // A subscription cost is notional: the arm learns the success, not a cost.
        let out = run_attempt(
            &runner,
            &fake,
            plan_id,
            run_id,
            &task,
            1,
            nexus_claude::agent::CostBasis::Subscription,
        )
        .await;
        reset_globals().await;
        let ae = out.agent_execution.expect("node");
        runner.close_attempt(
            Some(&ae),
            AgentExecutionStatus::Completed,
            Some(5.0),
            Some(2.0),
            None,
        );

        let key = ArmKey::new("simple", "claude-code", "fake-model");
        let arm = loop {
            if let Some(arm) = decider.store.arm(&key).await.unwrap() {
                break arm;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };
        // The reward is fractional (feedback.rs): a first-try success scores 0.7, so the arm
        // gains 0.7 of alpha and 0.3 of beta, and exactly one observation.
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(
            close(arm.alpha, 1.7) && close(arm.beta, 1.3) && arm.n == 1,
            "alpha={} beta={} n={}",
            arm.alpha,
            arm.beta,
            arm.n
        );
        assert_eq!(
            arm.cost_n, 0,
            "an unknown or non-marginal cost stays unknown"
        );
        assert_eq!(arm.mean_cost_usd(), None);
        assert_eq!(arm.latency_n, 1);
        let decision = decider
            .store
            .decision(ae.routing_decision_id.unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(decision.outcome.unwrap().success, Some(true));

        // Closing again does not count twice.
        runner.close_attempt(Some(&ae), AgentExecutionStatus::Completed, None, None, None);
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(decider.store.arm(&key).await.unwrap().unwrap().n, 1);
    }

    #[tokio::test]
    async fn listen_for_result_reports_turns_and_whether_a_cost_was_reported() {
        let runner = test_plan_runner();

        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        tx.send(ChatEvent::Result {
            session_id: "s1".into(),
            duration_ms: 1,
            cost_usd: Some(0.05),
            subtype: "success".into(),
            is_error: false,
            num_turns: Some(3),
            result_text: None,
            cost: None,
            usage: None,
            model: None,
            stop_reason: None,
            error_code: None,
            error_message: None,
        })
        .unwrap();
        let (_r, metrics) = runner.listen_for_result(rx, Uuid::new_v4(), None).await;
        assert_eq!(metrics.num_turns, Some(3));
        assert!(metrics.cost_reported);

        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        tx.send(ChatEvent::Result {
            session_id: "s2".into(),
            duration_ms: 1,
            cost_usd: None,
            subtype: "success".into(),
            is_error: false,
            num_turns: None,
            result_text: None,
            cost: None,
            usage: None,
            model: None,
            stop_reason: None,
            error_code: None,
            error_message: None,
        })
        .unwrap();
        let (_r, metrics) = runner.listen_for_result(rx, Uuid::new_v4(), None).await;
        assert_eq!(metrics.num_turns, None);
        assert!(!metrics.cost_reported);
    }

    /// The process flag raised by another run — or left raised by another test —
    /// does not end this runner's listen: a runner reads its own flag. Red before
    /// the per-runner flag: `num_turns` came back `None` (CI on #820, PR #822).
    #[tokio::test]
    async fn listen_for_result_reads_the_runners_own_flag_not_the_process_one() {
        let _lock = TEST_MUTEX.lock().await;
        reset_globals().await;
        RUNNER_CANCEL.store(true, Ordering::SeqCst);
        let runner = test_plan_runner();

        let (tx, rx) = broadcast::channel::<ChatEvent>(16);
        tx.send(ChatEvent::Result {
            session_id: "s1".into(),
            duration_ms: 1,
            cost_usd: Some(0.05),
            subtype: "success".into(),
            is_error: false,
            num_turns: Some(3),
            result_text: None,
            cost: None,
            usage: None,
            model: None,
            stop_reason: None,
            error_code: None,
            error_message: None,
        })
        .unwrap();
        let (result, metrics) = runner.listen_for_result(rx, Uuid::new_v4(), None).await;

        assert!(
            matches!(result, EventListenResult::Completed { .. }),
            "the process flag is not this runner's: the listen ended before the Result event"
        );
        assert_eq!(metrics.num_turns, Some(3));
        assert!(
            RUNNER_CANCEL.load(Ordering::SeqCst),
            "the process flag was left as it was"
        );
        reset_globals().await;
    }

    /// One run per process (`active_run_refusal`): a runner built for production
    /// — the boot one, the one of each dispatch — and its clones all drive the
    /// process flag that `cancel`/`force_cancel` raise. Only a test runner holds
    /// a flag of its own.
    #[tokio::test]
    async fn a_production_runner_shares_the_process_cancel_flag() {
        let test_runner = test_plan_runner();
        let production = PlanRunner::new(
            test_runner.chat_manager.clone(),
            test_runner.graph.clone(),
            test_runner.context_builder.clone(),
            test_runner.config.clone(),
            test_runner.event_tx.clone(),
        );

        assert!(Arc::ptr_eq(&production.cancel, &RUNNER_CANCEL));
        assert!(Arc::ptr_eq(&production.clone().cancel, &RUNNER_CANCEL));
        assert!(
            !Arc::ptr_eq(&test_runner.cancel, &RUNNER_CANCEL),
            "a test runner has its own flag"
        );
    }

    #[tokio::test]
    async fn reconcile_closes_running_agents_of_a_terminal_run_at_the_run_end_date() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();
        let run = stale_run(PlanRunStatus::Completed, Some(20));
        g.create_plan_run(&run).await.unwrap();
        let ae = running_agent(run.run_id);
        g.create_agent_execution(&ae).await.unwrap();
        let mut done = running_agent(run.run_id);
        done.status = AgentExecutionStatus::Completed;
        done.completed_at = Some(chrono::Utc::now());
        g.create_agent_execution(&done).await.unwrap();

        let report = reconcile_stale_runs(&g, 0).await;

        assert_eq!(report.agent_executions_interrupted, 1);
        let after = agent_status(&g, ae.id).await;
        assert_eq!(after.status, AgentExecutionStatus::Interrupted);
        assert_eq!(after.completed_at, run.completed_at);
        // a finished execution is not touched
        assert_eq!(
            agent_status(&g, done.id).await.status,
            AgentExecutionStatus::Completed
        );
    }

    #[tokio::test]
    async fn reconcile_closes_running_agents_whose_run_is_absent() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();
        let ae = running_agent(Uuid::new_v4());
        g.create_agent_execution(&ae).await.unwrap();

        let before = chrono::Utc::now();
        let report = reconcile_stale_runs(&g, 0).await;

        assert_eq!(report.agent_executions_interrupted, 1);
        let after = agent_status(&g, ae.id).await;
        assert_eq!(after.status, AgentExecutionStatus::Interrupted);
        assert!(after.completed_at.unwrap() >= before);
    }

    #[tokio::test]
    async fn reconcile_interrupts_a_running_run_nobody_drives_and_its_agents() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();
        let run = stale_run(PlanRunStatus::Running, None);
        g.create_plan_run(&run).await.unwrap();
        let ae = running_agent(run.run_id);
        g.create_agent_execution(&ae).await.unwrap();

        let report = reconcile_stale_runs(&g, 0).await;

        assert_eq!(report.plan_runs_interrupted, 1);
        assert_eq!(report.agent_executions_interrupted, 1);
        let r = g.get_plan_run(run.run_id).await.unwrap().unwrap();
        assert_eq!(r.status, PlanRunStatus::Interrupted);
        assert!(r.completed_at.is_some());
        let after = agent_status(&g, ae.id).await;
        assert_eq!(after.status, AgentExecutionStatus::Interrupted);
        assert_eq!(after.completed_at, r.completed_at);
    }

    #[tokio::test]
    async fn reconcile_never_touches_a_live_run_nor_its_agents() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();

        // Live through its registry guard...
        let guarded = stale_run(PlanRunStatus::Running, None);
        g.create_plan_run(&guarded).await.unwrap();
        let guarded_ae = running_agent(guarded.run_id);
        g.create_agent_execution(&guarded_ae).await.unwrap();
        let _live = LiveRunGuard::register(guarded.run_id);

        // ...and live because it is the run held in RUNNER_STATE.
        let held = stale_run(PlanRunStatus::Running, None);
        g.create_plan_run(&held).await.unwrap();
        let held_ae = running_agent(held.run_id);
        g.create_agent_execution(&held_ae).await.unwrap();
        {
            let mut global = RUNNER_STATE.write().await;
            *global = Some(held.clone());
        }

        let report = reconcile_stale_runs(&g, 0).await;

        assert_eq!(report, ReconcileReport::default());
        for run_id in [guarded.run_id, held.run_id] {
            let r = g.get_plan_run(run_id).await.unwrap().unwrap();
            assert_eq!(r.status, PlanRunStatus::Running);
            assert!(r.completed_at.is_none());
        }
        for id in [guarded_ae.id, held_ae.id] {
            assert_eq!(
                agent_status(&g, id).await.status,
                AgentExecutionStatus::Running
            );
        }
        reset_globals().await;
    }

    #[tokio::test]
    async fn reconcile_is_idempotent() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();
        let run = stale_run(PlanRunStatus::Running, None);
        g.create_plan_run(&run).await.unwrap();
        g.create_agent_execution(&running_agent(run.run_id))
            .await
            .unwrap();

        let first = reconcile_stale_runs(&g, 0).await;
        let r1 = g.get_plan_run(run.run_id).await.unwrap().unwrap();
        let second = reconcile_stale_runs(&g, 0).await;
        let r2 = g.get_plan_run(run.run_id).await.unwrap().unwrap();

        assert_eq!(first.plan_runs_interrupted, 1);
        assert_eq!(second, ReconcileReport::default());
        assert_eq!(r1.completed_at, r2.completed_at);
    }

    #[tokio::test]
    async fn reconcile_isolates_a_failing_item_from_the_rest() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();
        let bad = stale_run(PlanRunStatus::Running, None);
        let good = stale_run(PlanRunStatus::Running, None);
        g.create_plan_run(&bad).await.unwrap();
        g.create_plan_run(&good).await.unwrap();
        g.fail_plan_run_updates.lock().unwrap().insert(bad.run_id);
        let bad_ae = running_agent(Uuid::new_v4());
        let good_ae = running_agent(Uuid::new_v4());
        g.create_agent_execution(&bad_ae).await.unwrap();
        g.create_agent_execution(&good_ae).await.unwrap();
        g.fail_agent_execution_updates
            .lock()
            .unwrap()
            .insert(bad_ae.id);

        let report = reconcile_stale_runs(&g, 0).await;

        assert_eq!(
            g.get_plan_run(good.run_id).await.unwrap().unwrap().status,
            PlanRunStatus::Interrupted
        );
        assert_eq!(
            agent_status(&g, good_ae.id).await.status,
            AgentExecutionStatus::Interrupted
        );
        assert!(report.errors >= 2, "failures must be counted: {report:?}");
    }

    #[tokio::test]
    async fn reconcile_grace_spares_a_run_that_just_ended_but_not_an_old_one() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();
        let mut fresh = stale_run(PlanRunStatus::Completed, None);
        fresh.completed_at = Some(chrono::Utc::now() - chrono::Duration::seconds(10));
        let old = stale_run(PlanRunStatus::Completed, Some(5));
        g.create_plan_run(&fresh).await.unwrap();
        g.create_plan_run(&old).await.unwrap();
        let fresh_ae = running_agent(fresh.run_id);
        let old_ae = running_agent(old.run_id);
        g.create_agent_execution(&fresh_ae).await.unwrap();
        g.create_agent_execution(&old_ae).await.unwrap();

        // A detached finalizer may still be writing the fresh one's agents.
        reconcile_stale_runs(&g, 120).await;

        assert_eq!(
            agent_status(&g, fresh_ae.id).await.status,
            AgentExecutionStatus::Running
        );
        assert_eq!(
            agent_status(&g, old_ae.id).await.status,
            AgentExecutionStatus::Interrupted
        );
    }

    // ========================================================================
    // Resuming runs after a restart
    // ========================================================================

    async fn resumable_candidate(
        g: &MockGraphStore,
        cwd: Option<String>,
        age_hours: i64,
    ) -> RunnerState {
        use crate::test_helpers::{test_plan, test_task};
        let plan = test_plan();
        g.create_plan(&plan).await.unwrap();
        g.create_task(plan.id, &test_task()).await.unwrap();
        let mut s = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
        s.started_at = chrono::Utc::now() - chrono::Duration::hours(age_hours);
        s.cwd = cwd;
        g.create_plan_run(&s).await.unwrap();
        s
    }

    #[tokio::test]
    async fn recovery_ignores_stale_snapshots_of_live_and_finished_runs() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, g) = test_plan_runner_with_graph();
        let runner = Arc::new(runner);
        let state = resumable_candidate(&g, None, 1).await;
        let id = state.run_id;
        *g.frozen_active_plan_runs.lock().unwrap() = Some(vec![state.clone()]);
        runner.install_run(&mut *RUNNER_STATE.write().await, state);
        PlanRunner::update_budget(g.as_ref(), id, 0.75)
            .await
            .unwrap();
        assert_eq!(runner.clone().recover_interrupted_runs().await.unwrap(), 0);
        let mut current = g.get_plan_run(id).await.unwrap().unwrap();
        assert_eq!(current.status, PlanRunStatus::Running);
        assert_eq!(current.limits.unwrap().budget.max_cost_usd, 0.75);
        current.finalize(PlanRunStatus::Completed);
        g.update_plan_run(&current).await.unwrap();
        reset_globals().await;
        assert_eq!(runner.recover_interrupted_runs().await.unwrap(), 0);
        let ended = g.get_plan_run(id).await.unwrap().unwrap();
        assert_eq!(ended.status, PlanRunStatus::Completed);
        assert_eq!(ended.limits, current.limits);
    }

    #[tokio::test]
    async fn run_limits_stop_before_the_first_agent_after_recovery() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (mut runner, g) = test_plan_runner_with_graph();
        let mut state = resumable_candidate(&g, None, 1).await;
        let id = state.run_id;
        state.cost_usd = 0.75;
        state.tokens_used = 20;
        runner.config.max_cost_usd = 1.0;
        runner.config.max_tokens = Some(21);
        runner.install_run(&mut *RUNNER_STATE.write().await, state.clone());
        assert!(!runner.wave_must_stop(id).await.unwrap());
        assert!(runner.wave_must_stop(Uuid::new_v4()).await.is_err());
        PlanRunner::update_budget(g.as_ref(), id, 0.5)
            .await
            .unwrap();
        let saved = g.get_plan_run(id).await.unwrap().unwrap();
        reset_globals().await;
        let (mut restarted, _) = test_plan_runner_with_graph();
        restarted.restore_limits(&saved);
        restarted.install_run(&mut *RUNNER_STATE.write().await, saved);
        assert!(restarted.wave_must_stop(id).await.unwrap());
        let waves = g.compute_waves(state.plan_id).await.unwrap();
        let wave = &waves.waves[0];
        let dir = tempfile::tempdir().unwrap();
        let result = restarted
            .execute_wave(
                id,
                state.plan_id,
                wave,
                dir.path().to_str().unwrap(),
                None,
                None,
                "",
            )
            .await
            .unwrap();
        assert!(result.aborted);
        assert!(result.tasks_completed.is_empty() && result.tasks_failed.is_empty());
        assert_eq!(result.wave_cost_usd, 0.0);
        runner.config.max_tokens = Some(19);
        runner.install_run(&mut *RUNNER_STATE.write().await, state);
        assert!(runner.wave_must_stop(id).await.unwrap());
        reset_globals().await;
    }

    #[tokio::test]
    async fn recovery_never_resumes_a_run_whose_cwd_is_unknown() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, g) = test_plan_runner_with_graph();
        let run = resumable_candidate(&g, None, 1).await;

        let recovered = Arc::new(runner).recover_interrupted_runs().await.unwrap();

        assert_eq!(recovered, 0, "must not resume in the server directory");
        let after = g.get_plan_run(run.run_id).await.unwrap().unwrap();
        assert_eq!(after.status, PlanRunStatus::Interrupted);
        assert!(RUNNER_STATE.read().await.is_none());
        reset_globals().await;
    }

    #[tokio::test]
    async fn recovery_never_resumes_a_run_whose_cwd_no_longer_exists() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, g) = test_plan_runner_with_graph();
        let run = resumable_candidate(
            &g,
            Some("/nonexistent/po-test/removed-checkout".to_string()),
            1,
        )
        .await;

        let recovered = Arc::new(runner).recover_interrupted_runs().await.unwrap();

        assert_eq!(recovered, 0);
        let after = g.get_plan_run(run.run_id).await.unwrap().unwrap();
        assert_eq!(after.status, PlanRunStatus::Interrupted);
        reset_globals().await;
    }

    #[tokio::test]
    async fn recovery_goes_on_with_the_next_run_when_one_run_errors() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, g) = test_plan_runner_with_graph();
        let here = std::env::temp_dir().to_string_lossy().into_owned();
        // Newest first (the store lists by started_at DESC): `broken` is hit first
        // and its plan cannot be read.
        let broken = resumable_candidate(&g, Some(here.clone()), 1).await;
        g.fail_get_plan.lock().unwrap().insert(broken.plan_id);
        // `next` points to a plan that does not exist: it must be closed as failed.
        let mut next = RunnerState::new(Uuid::new_v4(), Uuid::new_v4(), 1, TriggerSource::Manual);
        next.started_at = chrono::Utc::now() - chrono::Duration::hours(2);
        next.cwd = Some(here);
        g.create_plan_run(&next).await.unwrap();

        let result = Arc::new(runner).recover_interrupted_runs().await;

        assert!(result.is_ok(), "one bad run must not abort the recovery");
        let after = g.get_plan_run(next.run_id).await.unwrap().unwrap();
        assert_eq!(
            after.status,
            PlanRunStatus::Failed,
            "the run after the failing one was never examined"
        );
        reset_globals().await;
    }

    #[tokio::test]
    async fn reconcile_does_not_overwrite_a_run_that_ended_after_the_listing() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let g = MockGraphStore::new();
        // The snapshot says `running`; by the time reconciliation writes, the run
        // has completed (and its guard is gone).
        let snapshot = stale_run(PlanRunStatus::Running, None);
        let mut ended = snapshot.clone();
        ended.finalize(PlanRunStatus::Completed);
        ended.completed_tasks = vec![Uuid::new_v4()];
        g.create_plan_run(&ended).await.unwrap();
        *g.frozen_active_plan_runs.lock().unwrap() = Some(vec![snapshot]);

        let report = reconcile_stale_runs(&g, 0).await;

        let after = g.get_plan_run(ended.run_id).await.unwrap().unwrap();
        assert_eq!(
            after.status,
            PlanRunStatus::Completed,
            "completed run clobbered"
        );
        assert_eq!(after.completed_tasks, ended.completed_tasks);
        assert_eq!(report.plan_runs_interrupted, 0);
    }

    #[tokio::test]
    async fn recovery_resumes_a_run_with_a_valid_cwd_and_interrupts_the_second_one() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, g) = test_plan_runner_with_graph();
        let here = std::env::temp_dir().to_string_lossy().into_owned();
        let first = resumable_candidate(&g, Some(here.clone()), 1).await;
        let second = resumable_candidate(&g, Some(here), 2).await;

        let recovered = Arc::new(runner).recover_interrupted_runs().await.unwrap();

        assert_eq!(recovered, 1, "exactly one run is resumed");
        // The newest is the one resumed; the other is closed with a reason.
        let second_after = g.get_plan_run(second.run_id).await.unwrap().unwrap();
        assert_eq!(second_after.status, PlanRunStatus::Interrupted);
        let first_after = g.get_plan_run(first.run_id).await.unwrap().unwrap();
        assert_ne!(first_after.status, PlanRunStatus::Interrupted);
        reset_globals().await;
    }

    /// (F) A run started while the recovery was examining the saved runs (a
    /// trigger firing during the boot) keeps the globals: the recovered run is
    /// interrupted, never written over it.
    #[tokio::test]
    async fn recovery_does_not_take_over_a_run_started_meanwhile() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        let (runner, g) = test_plan_runner_with_graph();
        let here = std::env::temp_dir().to_string_lossy().into_owned();
        let saved = resumable_candidate(&g, Some(here), 1).await;
        let (run_b, plan_b) = (Uuid::new_v4(), Uuid::new_v4());
        {
            *RUNNER_STATE.write().await =
                Some(RunnerState::new(run_b, plan_b, 1, TriggerSource::Manual));
        }
        RUNNER_CANCEL.store(true, Ordering::SeqCst);

        let resumed = Arc::new(runner)
            .recover_one(saved.clone(), false)
            .await
            .unwrap();

        assert!(!resumed);
        let global = RUNNER_STATE.read().await;
        let state = global.as_ref().expect("B's state is still there");
        assert_eq!((state.run_id, state.plan_id), (run_b, plan_b));
        drop(global);
        assert!(RUNNER_CANCEL.load(Ordering::SeqCst), "B's cancel flag kept");
        let after = g.get_plan_run(saved.run_id).await.unwrap().unwrap();
        assert_eq!(after.status, PlanRunStatus::Interrupted);
        reset_globals().await;
    }

    /// A run of plan A holds the globals: starting plan B is refused and A's
    /// state, cancel flag and budget are left as they were.
    #[tokio::test]
    async fn start_refuses_while_another_plans_run_is_active() {
        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;
        use crate::test_helpers::{test_plan, test_task};

        let (runner, graph) = test_plan_runner_with_graph();
        let runner = Arc::new(runner);
        let plan_b = test_plan();
        graph.create_plan(&plan_b).await.unwrap();
        graph.create_task(plan_b.id, &test_task()).await.unwrap();

        let (run_a, plan_a) = (Uuid::new_v4(), Uuid::new_v4());
        {
            *RUNNER_STATE.write().await =
                Some(RunnerState::new(run_a, plan_a, 3, TriggerSource::Manual));
        }
        // A is being cancelled, with a budget override.
        RUNNER_CANCEL.store(true, Ordering::SeqCst);
        RUNNER_BUDGET.store(7.5f64.to_bits(), Ordering::Relaxed);

        let err = runner
            .clone()
            .start(plan_b.id, TriggerSource::Manual, "/tmp".to_string(), None)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("another plan run is active"),
            "{err}"
        );

        let global = RUNNER_STATE.read().await;
        let state = global.as_ref().expect("A's state is still there");
        assert_eq!((state.run_id, state.plan_id), (run_a, plan_a));
        drop(global);
        assert!(RUNNER_CANCEL.load(Ordering::SeqCst), "A's cancel flag kept");
        assert_eq!(f64::from_bits(RUNNER_BUDGET.load(Ordering::Relaxed)), 7.5);
        assert!(graph
            .list_plan_runs(plan_b.id, 10)
            .await
            .unwrap()
            .is_empty());
        reset_globals().await;
    }

    #[test]
    fn active_run_refusal_only_for_a_running_state() {
        let plan = Uuid::new_v4();
        assert!(active_run_refusal(None, plan).is_none());
        let mut state = RunnerState::new(Uuid::new_v4(), Uuid::new_v4(), 1, TriggerSource::Manual);
        assert!(active_run_refusal(Some(&state), plan)
            .unwrap()
            .contains("another plan run is active"));
        state.finalize(PlanRunStatus::Completed);
        assert!(active_run_refusal(Some(&state), plan).is_none());
        let own = RunnerState::new(Uuid::new_v4(), plan, 1, TriggerSource::Manual);
        assert!(active_run_refusal(Some(&own), plan)
            .unwrap()
            .contains("already has an active run"));
    }

    /// `.` with no project root to resolve it (no slug, an unknown slug, or a
    /// slug that could not be read) is refused, never the server's directory.
    #[tokio::test]
    async fn execute_plan_refuses_dot_without_a_project_root() {
        let (runner, _graph) = test_plan_runner_with_graph();
        for slug in [None, Some("no-such-project".to_string())] {
            let err = runner
                .execute_plan(
                    Uuid::new_v4(),
                    Uuid::new_v4(),
                    vec![],
                    ".".to_string(),
                    slug,
                )
                .await
                .unwrap_err();
            assert!(err.to_string().contains("No directory to run in"), "{err}");
        }
    }

    #[tokio::test]
    async fn task_execution_place_refuses_wrong_repository_before_provider() {
        use crate::test_helpers::{test_plan_for_project, test_project_named, test_task};

        let (runner, graph) = test_plan_runner_with_graph();
        let roots = tempfile::tempdir().unwrap();
        let mut a = test_project_named("this");
        let mut b = test_project_named("obrain");
        a.root_path = roots.path().join("this").to_string_lossy().into_owned();
        b.root_path = roots.path().join("obrain").to_string_lossy().into_owned();
        std::fs::create_dir(&a.root_path).unwrap();
        std::fs::create_dir(&b.root_path).unwrap();
        graph.create_project(&a).await.unwrap();
        graph.create_project(&b).await.unwrap();
        let plan = test_plan_for_project(a.id);
        graph.create_plan(&plan).await.unwrap();
        graph.link_plan_to_project(plan.id, b.id).await.unwrap();
        let task = test_task();
        graph.create_task(plan.id, &task).await.unwrap();
        graph
            .set_task_execution_project(task.id, Some(a.id))
            .await
            .unwrap();
        let place = runner
            .check_task_execution_place(plan.id, task.id, &a.root_path, Some(&a.slug))
            .await;
        assert!(place.is_ok());
        let place = runner
            .check_task_execution_place(plan.id, task.id, &b.root_path, Some(&b.slug))
            .await;
        assert!(place.is_err());
        let place = runner
            .check_task_execution_place(plan.id, task.id, &a.root_path, Some(&b.slug))
            .await;
        assert!(place.is_err());
        // A task without explicit assignment follows the plan's current primary.
        graph
            .set_task_execution_project(task.id, None)
            .await
            .unwrap();
        let place = runner
            .check_task_execution_place(plan.id, task.id, &b.root_path, None)
            .await;
        assert!(place.is_ok());
        let place = runner
            .check_task_execution_place(plan.id, task.id, &a.root_path, None)
            .await;
        assert!(place.is_err());
    }

    // ---------------------------------------------------------------
    // Verification before the retry loop (B5)
    // ---------------------------------------------------------------

    /// A task whose agent claims success but whose work does not verify is
    /// retried once, then `Failed`. Before B5 the verification ran after the
    /// retry loop, so its failure was final and no retry ever saw the reasons.
    #[tokio::test]
    async fn a_task_that_does_not_verify_is_retried_once_then_failed() {
        use crate::neo4j::agent_execution::AgentExecutionNode;
        use crate::neo4j::StepNode;

        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        let (mut runner, mock_graph) = test_plan_runner_with_graph();
        // Only the step check runs: this test is about the wiring, not cargo.
        runner.config.build_check = false;
        runner.config.test_runner = false;
        assert_eq!(runner.config.max_retries, 1, "one retry, as the plan says");

        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        let task_id = Uuid::new_v4();

        // A step still pending: the agent reported success, the work is not done.
        mock_graph
            .create_step(
                task_id,
                &StepNode {
                    id: Uuid::new_v4(),
                    order: 0,
                    description: "Still pending step".to_string(),
                    status: crate::neo4j::models::StepStatus::Pending,
                    verification: None,
                    created_at: chrono::Utc::now(),
                    updated_at: None,
                    completed_at: None,
                    execution_context: None,
                    persona: None,
                },
            )
            .await
            .unwrap();

        // The attempt the verification is recorded on.
        let execution = AgentExecutionNode::new(run_id, task_id);
        let execution_id = execution.id;
        mock_graph.create_agent_execution(&execution).await.unwrap();

        // What on_task_completed left behind: the task is counted as completed.
        {
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.mark_task_completed(task_id);
            *RUNNER_STATE.write().await = Some(state);
        }

        let tmp = tempfile::tempdir().unwrap();
        let cwd = tmp.path().to_str().unwrap();
        let mut wave_result = WaveResult {
            tasks_completed: vec![task_id],
            tasks_failed: Vec::new(),
            wave_cost_usd: 0.0,
            aborted: false,
        };

        // Pass 1 — between the JoinSet and the retry loop.
        runner
            .verify_wave_tasks(
                run_id,
                plan_id,
                cwd,
                "", // no wave base sha: the commit check is skipped
                &mut wave_result,
                VerifyPass::BeforeRetry,
            )
            .await
            .unwrap();

        assert!(
            wave_result.tasks_completed.is_empty(),
            "a task that does not verify is no longer completed"
        );
        assert_eq!(wave_result.tasks_failed.len(), 1);
        assert!(
            wave_result.tasks_failed[0].1.contains("Still pending step"),
            "the failure names the task's own missing work: {:?}",
            wave_result.tasks_failed[0].1
        );
        {
            let global = RUNNER_STATE.read().await;
            let state = global.as_ref().unwrap();
            assert_eq!(
                state.retry_counts.get(&task_id).copied(),
                Some(1),
                "the failure reached the retry machinery"
            );
            assert!(
                !state.completed_tasks.contains(&task_id),
                "not counted as completed while a retry is coming"
            );
            assert!(
                !state.failed_tasks.contains(&task_id),
                "not failed yet: the retry is still owed"
            );
        }

        // The per-check result landed on the attempt it judges.
        let stored = mock_graph
            .agent_executions
            .read()
            .await
            .get(&execution_id)
            .expect("attempt node")
            .verification_json
            .clone()
            .expect("verification recorded on the closed attempt");
        let json: serde_json::Value = serde_json::from_str(&stored).unwrap();
        assert_eq!(json["passed"], serde_json::json!(false));
        assert_eq!(json["checks"]["steps"]["status"], serde_json::json!("fail"));
        assert_eq!(
            json["checks"]["build"]["status"],
            serde_json::json!("skipped"),
            "checks that did not run say so: {}",
            json
        );

        // The retry runs and "succeeds" without fixing anything: the retry loop
        // moves it back to completed, and the post-retry pass is final.
        wave_result.tasks_completed.push(task_id);
        wave_result.tasks_failed.clear();
        runner
            .verify_wave_tasks(
                run_id,
                plan_id,
                cwd,
                "",
                &mut wave_result,
                VerifyPass::AfterRetry,
            )
            .await
            .unwrap();

        assert!(wave_result.tasks_completed.is_empty());
        assert_eq!(wave_result.tasks_failed.len(), 1);
        {
            let global = RUNNER_STATE.read().await;
            let state = global.as_ref().unwrap();
            assert!(
                state.failed_tasks.contains(&task_id),
                "Failed after its single retry"
            );
            assert_eq!(
                state.retry_counts.get(&task_id).copied(),
                Some(1),
                "the post-retry pass grants no second retry"
            );
        }

        reset_globals().await;
    }

    /// The checks that did run are recorded, and a task whose work verifies
    /// stays completed: the new pass must not fail work that is fine.
    #[tokio::test]
    async fn a_task_that_verifies_stays_completed_and_records_every_check() {
        use crate::neo4j::agent_execution::AgentExecutionNode;
        use crate::neo4j::StepNode;

        let _guard = TEST_MUTEX.lock().await;
        reset_globals().await;

        let (mut runner, mock_graph) = test_plan_runner_with_graph();
        runner.config.build_check = false;
        runner.config.test_runner = false;

        let run_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        let task_id = Uuid::new_v4();

        mock_graph
            .create_step(
                task_id,
                &StepNode {
                    id: Uuid::new_v4(),
                    order: 0,
                    description: "Done step".to_string(),
                    status: crate::neo4j::models::StepStatus::Completed,
                    verification: None,
                    created_at: chrono::Utc::now(),
                    updated_at: None,
                    completed_at: None,
                    execution_context: None,
                    persona: None,
                },
            )
            .await
            .unwrap();

        let execution = AgentExecutionNode::new(run_id, task_id);
        let execution_id = execution.id;
        mock_graph.create_agent_execution(&execution).await.unwrap();

        {
            let mut state = RunnerState::new(run_id, plan_id, 1, TriggerSource::Manual);
            state.mark_task_completed(task_id);
            *RUNNER_STATE.write().await = Some(state);
        }

        let tmp = tempfile::tempdir().unwrap();
        let cwd = tmp.path().to_str().unwrap();
        let mut wave_result = WaveResult {
            tasks_completed: vec![task_id],
            tasks_failed: Vec::new(),
            wave_cost_usd: 0.0,
            aborted: false,
        };

        runner
            .verify_wave_tasks(
                run_id,
                plan_id,
                cwd,
                "",
                &mut wave_result,
                VerifyPass::BeforeRetry,
            )
            .await
            .unwrap();

        assert_eq!(wave_result.tasks_completed, vec![task_id]);
        assert!(
            wave_result.tasks_failed.is_empty(),
            "a passing verification must not fail the task: {:?}",
            wave_result.tasks_failed
        );
        {
            let global = RUNNER_STATE.read().await;
            let state = global.as_ref().unwrap();
            assert!(state.completed_tasks.contains(&task_id));
            assert_eq!(state.retry_counts.get(&task_id).copied(), None);
        }

        let stored = mock_graph
            .agent_executions
            .read()
            .await
            .get(&execution_id)
            .expect("attempt node")
            .verification_json
            .clone()
            .expect("verification recorded");
        let json: serde_json::Value = serde_json::from_str(&stored).unwrap();
        assert_eq!(json["passed"], serde_json::json!(true));
        assert_eq!(json["checks"]["steps"]["status"], serde_json::json!("pass"));
        assert_eq!(
            json["checks"]["tests"]["status"],
            serde_json::json!("skipped")
        );

        reset_globals().await;
    }

    /// The runner writes step statuses straight to the store, so this helper is
    /// the ONLY thing that tells a client a step was crossed. It must carry both
    /// sides of the transition plus the ids that let a dashboard pulse the right
    /// plan node — an event with only the new status cannot drive an animation.
    #[tokio::test]
    async fn emit_step_status_changed_carries_the_transition_and_its_parents() {
        use crate::events::{EventBus, HybridEmitter};

        let hybrid = Arc::new(HybridEmitter::new(Arc::new(EventBus::default())));
        let mut rx = hybrid.subscribe();
        let mut runner = test_plan_runner();
        runner.event_emitter = Some(hybrid);

        let step_id = Uuid::new_v4();
        let task_id = Uuid::new_v4();
        let plan_id = Uuid::new_v4();
        runner.emit_step_status_changed(
            step_id,
            crate::neo4j::models::StepStatus::Pending,
            crate::neo4j::models::StepStatus::Completed,
            task_id,
            Some(plan_id),
        );

        let event = rx.try_recv().expect("one step event");
        assert_eq!(event.entity_type, EntityType::Step);
        assert_eq!(event.action, CrudAction::StatusChanged);
        assert_eq!(event.entity_id, step_id.to_string());
        assert_eq!(event.payload["old_status"], "pending");
        assert_eq!(event.payload["new_status"], "completed");
        assert_eq!(event.payload["task_id"], task_id.to_string());
        assert_eq!(event.payload["plan_id"], plan_id.to_string());
        // A parentless step still reports its transition; the field is omitted
        // rather than invented.
        runner.emit_step_status_changed(
            step_id,
            crate::neo4j::models::StepStatus::Pending,
            crate::neo4j::models::StepStatus::Skipped,
            task_id,
            None,
        );
        let second = rx.try_recv().expect("a second step event");
        assert!(second.payload.get("plan_id").is_none());
    }
}
