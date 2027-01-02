//! How a delegation ended: what it cost and to which run, what its execution keeps of it, and the session that delegated,
//! which is told.

use std::sync::Arc;

use nexus_claude::agent::StopReason;
use uuid::Uuid;

use crate::chat::ChatManager;
use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;

/// The run a delegation is spent on: the run whose executor runs
/// `parent_session_id` when the delegation starts (B36). `None` for a manual
/// delegation or one spawned by a session no run owns.
pub(super) async fn run_of_session(parent_session_id: Option<Uuid>) -> Option<Uuid> {
    let parent = parent_session_id?;
    let global = crate::runner::RUNNER_STATE.read().await;
    global
        .as_ref()
        .filter(|state| state.runs_session(parent))
        .map(|state| state.run_id)
}

/// Who a delegation's spend belongs to (B36).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct DelegationOwner {
    /// The run whose executor delegated, read when the delegation started.
    pub(super) run_id: Option<Uuid>,
    /// The session that delegated.
    pub(super) parent_session_id: Option<Uuid>,
}

/// The session to wake when a delegation ends: the one that delegated, unless a plan run
/// owns the delegation. `None` for a delegation nobody launched from a session.
pub(super) fn waking_parent(owner: &DelegationOwner) -> Option<Uuid> {
    let parent = owner.parent_session_id?;
    owner.run_id.is_none().then_some(parent)
}

/// Wakes the session that launched a delegation when that delegation ends
/// (DELEG-WAKE).
///
/// Without it the parent was left idle: an agent that delegated a task and said it would
/// carry on when it was done had nothing to wake it, so a human had to type again. It is
/// the delegation-side twin of the out-of-turn wake (`chat::oob_listener::
/// background_wake_lines`): the same rule, the same turn kind.
///
/// Absent for a delegation owned by a plan run — the run's executor reads the task and
/// drives the plan itself, and a turn injected there would be a second driver.
pub(super) struct DelegationWake {
    pub(super) manager: Arc<ChatManager>,
    pub(super) parent_session_id: Uuid,
    pub(super) task_id: Uuid,
    pub(super) task_title: String,
}

/// Who to wake when a delegation ends, built once at its launch: the session that
/// delegated, with the manager that will reach it. `None` for a delegation a plan run
/// owns (its executor reads the task and drives the plan — a turn injected there would
/// be a second driver), and for one nobody launched from a session.
pub(super) fn delegation_wake(
    owner: &DelegationOwner,
    manager: &Arc<ChatManager>,
    task_id: Uuid,
    task_title: &str,
) -> Option<DelegationWake> {
    waking_parent(owner).map(|parent| DelegationWake {
        manager: Arc::clone(manager),
        parent_session_id: parent,
        task_id,
        task_title: task_title.to_string(),
    })
}

/// The notification the session that delegated reads (DELEG-WAKE): what ended, how, and
/// where the answer is. Built from the same `DelegationEnd` that closes the execution, so
/// the two can never disagree.
pub(super) fn delegation_notification(
    task_id: Uuid,
    task_title: &str,
    end: &DelegationEnd,
) -> String {
    let status = if end.is_error { "failed" } else { "completed" };
    let verb = if end.is_error {
        "stopped without finishing"
    } else {
        "ended"
    };
    let mut detail = String::new();
    if let Some(secs) = end.duration_secs {
        detail.push_str(&format!(" in {secs:.0}s"));
    }
    if let Some(cost) = end.cost_usd {
        detail.push_str(&format!(", ${cost:.4}"));
    }
    if let Some(stop) = &end.stop {
        detail.push_str(&format!(
            ", stopped ({})",
            crate::chat::provider::event_map::stop_reason_name(*stop)
        ));
    }
    // `completed` means the child is idle with nothing left to do (#1188): what it answered is
    // on the task. `failed` means it stopped without finishing — the parent must not read that
    // as done, so the two say different things.
    let tail = if end.is_error {
        " The work is NOT finished as far as the task and its AgentExecution show: read them \
         with task(action: \"get\") and decide — delegate it again, or do it yourself."
    } else {
        " Its answer is on the task and its AgentExecution: read them with task(action: \
         \"get\"), then carry on with what it was needed for."
    };
    format!(
        "<task-notification task_id=\"{task_id}\" status=\"{status}\">Delegated task \
         «{task_title}» {verb}{detail}.{tail}\
         </task-notification>"
    )
}

impl DelegationWake {
    /// Tells the parent, once (the execution is closed exactly once). A parent that is
    /// gone — closed, or never alive on this instance — is not an error: the delegation
    /// still ended and its result is on the task.
    pub(super) async fn notify(&self, end: &DelegationEnd) {
        let content = delegation_notification(self.task_id, &self.task_title, end);
        if let Err(error) = self
            .manager
            .wake_with_notification(&self.parent_session_id.to_string(), &content)
            .await
        {
            tracing::debug!(
                parent = %self.parent_session_id,
                task_id = %self.task_id,
                %error,
                "the session that delegated could not be woken"
            );
        }
    }
}

/// How a delegation ended, as its session's `Result` event reported it — or
/// without one (`DelegationEnd::failed`).
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct DelegationEnd {
    pub(super) is_error: bool,
    /// Amount the provider stated; `None` when it stated none (never 0).
    pub(super) cost_usd: Option<f64>,
    /// `reported`, `priced`, `free`, `subscription` or `unknown`.
    pub(super) cost_basis: String,
    pub(super) tokens_in: Option<u64>,
    pub(super) tokens_out: Option<u64>,
    pub(super) tokens_cache_read: Option<u64>,
    pub(super) tokens_cache_write: Option<u64>,
    pub(super) model: Option<String>,
    pub(super) num_turns: Option<u32>,
    /// `None`: measured from the execution's start when it is closed.
    pub(super) duration_secs: Option<f64>,
    /// Why a delegation was STOPPED by its own limits (PYSR-3), explicit: `BudgetExceeded`
    /// (the spend cap or the token cap) or `Interrupted` (the delay). `None`: it ended on its own.
    pub(super) stop: Option<StopReason>,
}

impl DelegationEnd {
    /// The end a `Result` event reports. The basis is the provider's; a cost
    /// with no basis is `reported` (as the runner reads it), no cost at all is
    /// `unknown` — never a `reported` 0.
    pub(super) fn of_result(
        is_error: bool,
        cost_usd: Option<f64>,
        cost: Option<&serde_json::Value>,
        usage: Option<&serde_json::Value>,
        model: Option<String>,
        num_turns: Option<i32>,
        duration_secs: f64,
    ) -> Self {
        let basis = cost
            .and_then(|c| c.get("basis"))
            .and_then(|b| b.as_str())
            .map(str::to_string);
        let token = |k: &str| usage.and_then(|u| u.get(k)).and_then(|v| v.as_u64());
        Self {
            is_error,
            cost_usd,
            cost_basis: basis.unwrap_or_else(|| {
                if cost_usd.is_some() {
                    "reported"
                } else {
                    "unknown"
                }
                .to_string()
            }),
            tokens_in: token("input_tokens"),
            tokens_out: token("output_tokens"),
            tokens_cache_read: token("cache_read_tokens"),
            tokens_cache_write: token("cache_creation_tokens"),
            model,
            num_turns: num_turns.and_then(|n| u32::try_from(n).ok()),
            duration_secs: Some(duration_secs),
            stop: None,
        }
    }

    /// A delegation that ended without a `Result` (prompt not sent, channel
    /// closed, 1h safety net): failed, at a cost nobody knows.
    pub(super) fn failed() -> Self {
        Self {
            is_error: true,
            cost_basis: "unknown".to_string(),
            ..Default::default()
        }
    }

    /// Input + output tokens, `None` when the provider reported neither.
    pub(super) fn tokens(&self) -> Option<u64> {
        match (self.tokens_in, self.tokens_out) {
            (None, None) => None,
            (i, o) => Some(i.unwrap_or(0).saturating_add(o.unwrap_or(0))),
        }
    }

    /// What it costs the run, in the runner's own attempt shape.
    pub(super) fn attempt_cost(&self) -> crate::runner::state::AttemptCost {
        crate::runner::state::AttemptCost {
            usd: self.cost_usd,
            basis: Some(self.cost_basis.clone()),
            tokens: self.tokens(),
        }
    }

    /// The execution `open` closed with this end.
    pub(super) fn close(&self, open: &AgentExecutionNode) -> AgentExecutionNode {
        let now = chrono::Utc::now();
        let mut closed = open.clone();
        closed.status = if self.stop == Some(StopReason::Interrupted) {
            AgentExecutionStatus::Timeout
        } else if self.is_error {
            AgentExecutionStatus::Failed
        } else {
            AgentExecutionStatus::Completed
        };
        closed.completed_at = Some(now);
        // An unknown cost stays 0 on the node, but under `unknown`: the
        // aggregates count it apart, never as a real spend.
        closed.cost_usd = self.cost_usd.unwrap_or(0.0);
        closed.cost_basis = Some(self.cost_basis.clone());
        closed.duration_secs = self
            .duration_secs
            .unwrap_or_else(|| (now - open.started_at).num_milliseconds().max(0) as f64 / 1000.0);
        closed.tokens_in = self.tokens_in;
        closed.tokens_out = self.tokens_out;
        closed.tokens_cache_read = self.tokens_cache_read;
        closed.tokens_cache_write = self.tokens_cache_write;
        if self.model.is_some() {
            closed.model = self.model.clone();
        }
        if self.num_turns.is_some() {
            closed.num_turns = self.num_turns;
        }
        closed
    }
}

/// A delegation's AgentExecution, closed exactly once (B36): by `close`, on every end the
/// delegation reaches — what its `Result` reported, its delay, its child's death, a channel
/// closed with no `Result`, a prompt that could not be sent (`conclude_delegation`) — or,
/// when its own task is cut short (a panic, the runtime shutting down), `failed` with an
/// `unknown` cost when it drops. No execution is left `running`.
pub(super) struct DelegationExecution {
    pub(super) open: Option<AgentExecutionNode>,
    pub(super) graph: Arc<dyn GraphStore>,
    /// The fire-and-forget write of the open node: the close waits for it, so
    /// it never lands on a node not yet written.
    pub(super) created: Option<tokio::task::JoinHandle<()>>,
    /// Who to tell that the delegation is over (`None`: nobody asked to be woken —
    /// a manual delegation from the API, or one a plan run owns).
    pub(super) wake: Option<DelegationWake>,
}

impl DelegationExecution {
    pub(super) fn new(
        open: AgentExecutionNode,
        graph: Arc<dyn GraphStore>,
        created: Option<tokio::task::JoinHandle<()>>,
        wake: Option<DelegationWake>,
    ) -> Self {
        Self {
            open: Some(open),
            graph,
            created,
            wake,
        }
    }

    /// Close the execution with `end`, then wake the session that delegated. A write
    /// that fails is logged, never fatal; the wake follows the close so the parent never
    /// reads an execution that is still `running`.
    pub(super) async fn close(mut self, end: &DelegationEnd) {
        if let Some(open) = self.open.take() {
            write_closed_execution(self.graph.as_ref(), self.created.take(), &end.close(&open))
                .await;
        }
        if let Some(wake) = self.wake.take() {
            wake.notify(end).await;
        }
    }
}

impl Drop for DelegationExecution {
    fn drop(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        // No wake here: a drop is the delegation's own task being cut short (a panic, the
        // runtime shutting down), not an end of the delegation. Every end — a closed channel
        // and a prompt that could not be sent included — goes through
        // `DelegationClosure::finish`, which does wake the session that delegated (#1272).
        self.wake.take();
        let closed = DelegationEnd::failed().close(&open);
        let graph = self.graph.clone();
        let created = self.created.take();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move {
                    write_closed_execution(graph.as_ref(), created, &closed).await
                });
            }
            Err(_) => tracing::warn!(
                execution_id = %open.id,
                "Delegation: no runtime to close its AgentExecution"
            ),
        }
    }
}

pub(super) async fn write_closed_execution(
    graph: &dyn GraphStore,
    created: Option<tokio::task::JoinHandle<()>>,
    closed: &AgentExecutionNode,
) {
    if let Some(created) = created {
        // A creation that panicked or was cancelled: the close is still tried.
        let _ = created.await;
    }
    if let Err(e) = graph.update_agent_execution(closed).await {
        tracing::warn!(error = %e, "Delegation: failed to close its AgentExecution");
    }
}
