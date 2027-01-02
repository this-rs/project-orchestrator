//! What a delegated session does, heard until it has nothing left to do; or until its own delay or its budget stops it.

use std::sync::Arc;
use std::time::Duration;

use nexus_claude::agent::StopReason;
use tokio::sync::broadcast::{error::RecvError, Receiver};
use uuid::Uuid;

use super::end::{DelegationEnd, DelegationExecution, DelegationOwner};
use super::DelegationClose;
use crate::chat::types::ChatEvent;
use crate::chat::ChatManager;
use crate::events::HybridEmitter;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::runner::DelegationLimits;

/// Brings a delegation to its end: listens to it (`rx`), or — when nobody can listen, `rx`
/// being `None` because its prompt was refused or its channel could not be subscribed —
/// closes it at once. Both ends go through `DelegationClosure::finish` (#1272): the
/// execution is closed, the session that delegated is woken, and clients get the
/// `delegation_failed` that pairs with the `delegation_started` already emitted. A
/// delegation closed unheard recovers no commit: `cwd` is only used when it is listened to.
#[allow(clippy::too_many_arguments)]
pub(super) async fn conclude_delegation(
    rx: Option<Receiver<ChatEvent>>,
    task_id: Uuid,
    task_title: &str,
    event_bus: Arc<HybridEmitter>,
    cwd: Option<String>,
    close: Option<DelegationClose>,
    execution: DelegationExecution,
    owner: DelegationOwner,
    limits: DelegationLimits,
    halt: Option<Arc<dyn DelegationHalt>>,
) -> Option<StopReason> {
    match rx {
        Some(rx) => {
            listen_delegation_result(
                rx, task_id, task_title, event_bus, cwd, close, execution, owner, limits, halt,
            )
            .await
        }
        None => {
            // The child never took its prompt: it produced nothing to recover. The agent
            // worktrees of the repository are therefore NOT swept (`cwd: None`): that sweep
            // removes the ones with no new commit, and a sibling still at work may own one.
            DelegationClosure {
                task_id,
                task_title,
                event_bus,
                cwd: None,
                close,
                owner,
                limits,
                halt,
                close_child: false,
            }
            .finish(DelegationEnd::failed(), None, execution)
            .await
        }
    }
}

/// Listen for a delegated sub-agent's Result event and emit a RunnerEvent-compatible
/// CrudEvent so the frontend is notified via WebSocket.
/// Also collects commits from agent worktrees after completion (prevents ghost completions).
#[allow(clippy::too_many_arguments)]
pub(super) async fn listen_delegation_result(
    mut rx: Receiver<ChatEvent>,
    task_id: Uuid,
    task_title: &str,
    event_bus: Arc<HybridEmitter>,
    cwd: Option<String>,
    close: Option<DelegationClose>,
    execution: DelegationExecution,
    owner: DelegationOwner,
    limits: DelegationLimits,
    halt: Option<Arc<dyn DelegationHalt>>,
) -> Option<StopReason> {
    // Tokio's clock, so a paused test clock reaches the delay. The delay is the delegation's
    // OWN (PYSR-3: it used to be a hidden 1h constant that only stopped LISTENING — the child
    // went on running, unbounded); `0` = unlimited.
    let start = tokio::time::Instant::now();
    let timeout = if limits.timeout_secs == 0 {
        Duration::from_secs(u64::MAX / 4)
    } else {
        Duration::from_secs(limits.timeout_secs)
    };

    let mut closure = DelegationClosure {
        task_id,
        task_title,
        event_bus,
        cwd,
        close,
        owner,
        limits,
        halt,
        close_child: false,
    };

    // A `Result` closes a TURN, not a session (#1188). A delegated child that ends its turn
    // while it waits on something — a `run_in_background` command it started, a turn still
    // open — is woken again and goes on working. Closing the delegation
    // on its FIRST `Result` told the parent « completed » while the child kept running; the
    // parent re-delegated the same task, and two agents worked one task in one worktree. The
    // delegation ends when the child has nothing left to do, on the LAST `Result` it gave —
    // the spend it states is cumulative, so the later one is also the true total.
    //
    // Every end — a `Result` with nothing left behind it, the child's death, the delay, a
    // channel closed with nothing to close on — goes through ONE closure
    // (`DelegationClosure::finish`, PYSR-3b), which closes the execution AND wakes the parent
    // (#1272). The loop never falls through: only a `return` leaves it.
    let mut ended_turn: Option<(DelegationEnd, Option<serde_json::Value>)> = None;
    // Whether a NEW turn began since `ended_turn` (#1239). Decided on the ORDER of the events
    // of this one channel — `StreamingStatus { true }` (emitted when a turn starts) comes
    // before the `SessionError` of a CLI that dies in that turn — and not on a state read
    // after the fact (`is_turn_running`): the runtime resets its streaming flag with no
    // synchronisation with the emission of the death, so a late read could see « no turn ».
    let mut new_turn_since_end = false;
    // A turn cut by an in-place provider switch of the child (#1301): its `Result` is held
    // aside, not read as the delegation's end, until the switch is followed (the child goes
    // on; the held turn is dropped) or turns out not to reach this channel (closed on it).
    let mut cut_turn: Option<(DelegationEnd, Option<serde_json::Value>)> = None;
    // When the listener followed the child onto a new channel and has heard nothing on it
    // yet (#1301): a `Result` sent before the subscription is lost for good — unlike a
    // `Lagged`, nothing follows a `Result` — so a child found idle and silent for
    // `SWITCH_SILENCE_GRACE` after the switch has ended unseen.
    let mut unheard_switch: Option<tokio::time::Instant> = None;
    loop {
        let remaining = timeout.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            tracing::warn!(task_id = %task_id, timeout_secs = limits.timeout_secs, "Delegation past its delay: the child is stopped");
            // Whether a turn runs NOW, asked before the interrupt (which ends it). A finished
            // turn (`ended_turn`) is the last one only if no later turn began since: the child
            // woken by its background work runs a new turn whose `Result` is the one to read.
            let turn_running = new_turn_since_end || delegation_turn_running(&closure.halt).await;
            // Stop the CHILD, not only the listening: its running turn is interrupted, and
            // what it spent up to there is read from the `Result` that interrupted turn gives
            // (bounded wait). The session is closed by the closure, its descendants with it.
            if let Some(halt) = &closure.halt {
                halt.interrupt().await;
            }
            // A turn already ended and the child only waited on its background work: no turn
            // is running, so the interrupt gives no `Result` to wait for. The delegation closes
            // on that finished turn — its answer and its spend — and the background work the
            // interrupt stopped does not make it a failure. The child is closed all the same
            // (PYSR-3b), with what it spawned, although the status stays `completed`.
            if !turn_running {
                if let Some((end, cost_detail)) = ended_turn.take() {
                    closure.close_child = true;
                    return closure.finish(end, cost_detail, execution).await;
                }
            }
            let ended = result_after_interrupt(&mut rx).await;
            let duration_secs = start.elapsed().as_secs_f64();
            let (end, cost_detail) = match ended {
                Some(result) => {
                    let (end, cost_detail) = end_of_result(result, &limits, duration_secs);
                    (
                        DelegationEnd {
                            is_error: true,
                            ..end
                        },
                        cost_detail,
                    )
                }
                None => (
                    DelegationEnd {
                        duration_secs: Some(duration_secs),
                        ..DelegationEnd::failed()
                    },
                    None,
                ),
            };
            // The delay is why it ended, whatever the interrupted turn said.
            let end = DelegationEnd {
                stop: Some(StopReason::Interrupted),
                ..end
            };
            return closure.finish(end, cost_detail, execution).await;
        }

        // Once a turn has ended but the child may still be working, look again soon enough
        // that a delegation which really ended is not held back by a finished task's last
        // bookkeeping. The rest of the time, the 10 s tick is enough.
        let tick = if ended_turn.is_some() || cut_turn.is_some() || unheard_switch.is_some() {
            DELEGATION_SETTLE_TICK
        } else {
            DELEGATION_LISTEN_TICK
        };
        match tokio::time::timeout(tick, rx.recv()).await {
            Ok(Ok(result @ ChatEvent::Result { .. })) => {
                unheard_switch = None;
                let interrupted = matches!(
                    &result,
                    ChatEvent::Result { stop_reason: Some(r), .. } if r == "interrupted"
                );
                let (end, cost_detail) =
                    end_of_result(result, &limits, start.elapsed().as_secs_f64());
                // This `Result` is the newest turn's end: no turn began since it.
                new_turn_since_end = false;
                // The listener never interrupts through this arm (the delay's interrupt reads
                // its `Result` in `result_after_interrupt`): an interrupted turn here was cut
                // by someone else — by an in-place provider switch when one is under way
                // (#1301). That turn is not the child's end: the child goes on, on the new
                // provider, with the same message relayed. Hold it until the switch is
                // followed, or until it is clear the switch did not reach this channel.
                if interrupted && delegation_switching(&closure.halt).await {
                    tracing::info!(task_id = %task_id, "Delegation: the child's turn was cut by a provider switch; waiting for the switch");
                    cut_turn = Some((end, cost_detail));
                    continue;
                }
                if delegation_child_has_work(&closure.halt).await {
                    ended_turn = Some((end, cost_detail));
                    continue;
                }
                return closure.finish(end, cost_detail, execution).await;
            }
            Ok(Ok(ChatEvent::SessionError {
                reason, message, ..
            })) => {
                // The child's session is gone for good (`SessionError`: every later message on
                // it is a silent no-op), so no turn will ever end and the delegation used to
                // wait for its delay while the parent believed the work was going on (#1188
                // §3). Its death is reported as a FAILED delegation — unless a turn had already
                // ended AND no later turn was running when it died (that turn's death is not a
                // success): the work it did stands, and the delegation closes on it.
                let turn_running =
                    new_turn_since_end || delegation_turn_running(&closure.halt).await;
                if let Some((end, cost_detail)) = ended_turn.take().filter(|_| !turn_running) {
                    tracing::warn!(
                        task_id = %task_id,
                        reason = %reason,
                        "Delegation: the child's session ended ({message}) after a finished turn; closing on that turn"
                    );
                    return closure.finish(end, cost_detail, execution).await;
                }
                tracing::warn!(
                    task_id = %task_id,
                    reason = %reason,
                    "Delegation: the child's session ended ({message}); closing it failed"
                );
                let end = DelegationEnd {
                    duration_secs: Some(start.elapsed().as_secs_f64()),
                    ..DelegationEnd::failed()
                };
                // The session is dead: closing it frees what it spawned, and changes no status.
                closure.close_child = true;
                return closure.finish(end, None, execution).await;
            }
            Ok(Ok(ChatEvent::StreamingStatus { is_streaming })) => {
                unheard_switch = None;
                // A turn began (`true`) after the finished one, or this turn ended (`false`).
                new_turn_since_end = is_streaming && ended_turn.is_some();
            }
            Ok(Ok(ChatEvent::ProviderSwitched { to_provider, .. })) => {
                // The child's provider was switched IN PLACE (#1301): its event channel was
                // replaced, and this one — on which this event is the last word — stays open
                // and mute, so the child's `Result` would never be heard and the delegation
                // would only end at its delay, stopping a child that finished long ago. Follow
                // the session onto its new channel. Events sent between the switch and this
                // subscription are lost, like a `Lagged`: take the same prudent path.
                if let Some(next) = match &closure.halt {
                    Some(halt) => halt.resubscribe().await,
                    None => None,
                } {
                    // A switch that kept the channel needs no move, and a move would drop
                    // what is already queued on this receiver, a `Result` among it.
                    if !rx.same_channel(&next) {
                        tracing::info!(task_id = %task_id, %to_provider, "Delegation: the child's provider changed in place; following it on its new channel");
                        rx = next;
                        new_turn_since_end = true;
                        // The turn the switch cut is not the end: the child goes on.
                        cut_turn = None;
                        unheard_switch = Some(tokio::time::Instant::now());
                    }
                } else {
                    tracing::warn!(task_id = %task_id, %to_provider, "Delegation: the child's provider changed in place and its new channel could not be followed; the delegation can only end at its delay");
                }
            }
            Ok(Ok(_)) => {
                // Other event types — keep listening. Anything heard on a channel just
                // followed says the child is there.
                unheard_switch = None;
            }
            Ok(Err(RecvError::Lagged(n))) => {
                tracing::warn!("Delegation listener lagged by {} events", n);
                // Events were missed, among them perhaps the start of a turn: take the
                // prudent path (a death or the delay is then not read as the end of T1).
                new_turn_since_end = true;
            }
            Ok(Err(RecvError::Closed)) => {
                // The child left with nothing more to say: close on its last finished turn,
                // otherwise `failed`. Both go through the closure, so the parent is woken
                // (#1272): a bare `break` dropped the execution, and a drop closes it without
                // notifying the session that delegated.
                if let Some((end, cost_detail)) = ended_turn.take() {
                    return closure.finish(end, cost_detail, execution).await;
                }
                tracing::warn!(task_id = %task_id, "Delegation channel closed");
                let end = DelegationEnd {
                    duration_secs: Some(start.elapsed().as_secs_f64()),
                    ..DelegationEnd::failed()
                };
                return closure.finish(end, None, execution).await;
            }
            Err(_) => {
                // A turn cut by a switch that did not reach this channel after all — the reopen
                // failed and the old provider was restored, or the switch is over and the
                // child sits idle: the cut turn is the end, as it was before the switch was
                // known (#1301).
                if cut_turn.is_some()
                    && !delegation_switching(&closure.halt).await
                    && !delegation_child_has_work(&closure.halt).await
                {
                    if let Some((end, cost_detail)) = cut_turn.take() {
                        tracing::warn!(task_id = %task_id, "Delegation: the switch that cut the child's turn did not reach this channel; closing on the cut turn");
                        return closure.finish(end, cost_detail, execution).await;
                    }
                }
                // Followed the child onto its new channel, heard nothing on it, and the child
                // has neither a turn nor work for the grace: its end went out before the
                // subscription and will never come. Close `failed` now — the work it did
                // stands, the parent decides — rather than at the delay, which would
                // interrupt a child that finished long ago (#1301).
                if let Some(since) = unheard_switch {
                    if since.elapsed() >= SWITCH_SILENCE_GRACE
                        && !delegation_child_has_work(&closure.halt).await
                        && !delegation_turn_running(&closure.halt).await
                    {
                        tracing::warn!(task_id = %task_id, "Delegation: nothing heard from the child since its provider switch and it has no work: its end was missed; closing failed");
                        let end = DelegationEnd {
                            duration_secs: Some(start.elapsed().as_secs_f64()),
                            ..DelegationEnd::failed()
                        };
                        return closure.finish(end, None, execution).await;
                    }
                }
                // The tick: close on the finished turn once the child has nothing left to do
                // (the background task it waited on is over), else keep waiting for its wake.
                if let Some((end, cost_detail)) = ended_turn.take() {
                    if delegation_child_has_work(&closure.halt).await {
                        ended_turn = Some((end, cost_detail));
                    } else {
                        return closure.finish(end, cost_detail, execution).await;
                    }
                }
            }
        }
    }
}

/// How often the listener polls its channel while the child works and says nothing.
pub(super) const DELEGATION_LISTEN_TICK: Duration = Duration::from_secs(10);

/// How often the listener looks again once a turn ended but the child may still be working
/// (a background task it waits on, a queued message): short, so a delegation that really
/// ended is closed at once instead of on the next [`DELEGATION_LISTEN_TICK`].
pub(super) const DELEGATION_SETTLE_TICK: Duration = Duration::from_secs(1);

/// Whether the child of a delegation still has work: a turn running, or a background task its
/// provider still reports ([`ChatManager::is_session_working`]). A `Result` that arrives while
/// it does closes a turn, not the delegation (#1188).
pub(super) async fn delegation_child_has_work(halt: &Option<Arc<dyn DelegationHalt>>) -> bool {
    match halt {
        Some(halt) => halt.is_working().await,
        // No handle on the child (a delegation nobody opened from a session): the `Result` is
        // the end, as it was before.
        None => false,
    }
}

/// Whether a turn of the child runs right now ([`ChatManager::is_session_streaming`]): a
/// background task alone is not a turn. Without a handle on the child, none.
pub(super) async fn delegation_turn_running(halt: &Option<Arc<dyn DelegationHalt>>) -> bool {
    match halt {
        Some(halt) => halt.is_turn_running().await,
        None => false,
    }
}

/// Whether an in-place provider switch of the child is under way
/// ([`ChatManager::is_switching`], #1301). Without a handle on the child, none.
pub(super) async fn delegation_switching(halt: &Option<Arc<dyn DelegationHalt>>) -> bool {
    match halt {
        Some(halt) => halt.is_switching().await,
        None => false,
    }
}

/// How long, after following the child onto the channel an in-place provider switch gave it,
/// the listener waits for a first sign of it before concluding that the child's end went out
/// before the subscription (#1301). The reopened provider sets its turn as running before any
/// event is emitted, so a child that is starting is never idle for this long.
pub(super) const SWITCH_SILENCE_GRACE: Duration = Duration::from_secs(10);

/// How long the listener waits, once it interrupted a delegation past its delay, for the
/// `Result` of the interrupted turn — what tells what the child spent. Past it the end is
/// closed with an `unknown` cost.
pub(super) const INTERRUPT_RESULT_GRACE: Duration = Duration::from_secs(30);

/// The `Result` an interrupted delegation gives for its cut turn, within
/// [`INTERRUPT_RESULT_GRACE`]. `None`: none came (the channel closed, or the turn never
/// answered).
pub(super) async fn result_after_interrupt(rx: &mut Receiver<ChatEvent>) -> Option<ChatEvent> {
    tokio::time::timeout(INTERRUPT_RESULT_GRACE, async {
        loop {
            match rx.recv().await {
                Ok(result @ ChatEvent::Result { .. }) => return Some(result),
                Ok(_) | Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => return None,
            }
        }
    })
    .await
    .ok()
    .flatten()
}

/// The end a delegation's `Result` reports, with the cost detail its routing decision is
/// closed on. The engine enforces the limits we gave it (`ChatRequest::max_cost_usd` /
/// `max_tokens`) and says so; a cost over the cap with no such word is a budget stop all the
/// same (an engine that cannot enforce live). Any other event: [`DelegationEnd::failed`].
pub(super) fn end_of_result(
    result: ChatEvent,
    limits: &DelegationLimits,
    duration_secs: f64,
) -> (DelegationEnd, Option<serde_json::Value>) {
    let ChatEvent::Result {
        cost_usd,
        is_error,
        cost: cost_detail,
        usage,
        model,
        num_turns,
        subtype,
        stop_reason,
        ..
    } = result
    else {
        return (DelegationEnd::failed(), None);
    };
    let tokens = usage.as_ref().map(|u| {
        ["input_tokens", "output_tokens"]
            .iter()
            .map(|k| u.get(*k).and_then(|v| v.as_u64()).unwrap_or(0))
            .sum::<u64>()
    });
    let stop = budget_stop_of(limits, stop_reason.as_deref(), &subtype, cost_usd, tokens);
    let end = DelegationEnd::of_result(
        is_error || stop.is_some(),
        cost_usd,
        cost_detail.as_ref(),
        usage.as_ref(),
        model,
        num_turns,
        duration_secs,
    );
    (DelegationEnd { stop, ..end }, cost_detail)
}

/// What every end of a delegation goes through (PYSR-3b): a `Result` of its own, a stop on
/// its budget, the delay. Before it, a delegation stopped by its delay skipped most of it
/// (no event, no cost for the run, no commits recovered, its task left as it was, and only
/// the child itself closed).
pub(super) struct DelegationClosure<'a> {
    pub(super) task_id: Uuid,
    pub(super) task_title: &'a str,
    pub(super) event_bus: Arc<HybridEmitter>,
    /// Where to recover the commits of agent worktrees from (`None`: an ephemeral worktree).
    pub(super) cwd: Option<String>,
    pub(super) close: Option<DelegationClose>,
    pub(super) owner: DelegationOwner,
    pub(super) limits: DelegationLimits,
    pub(super) halt: Option<Arc<dyn DelegationHalt>>,
    /// Close the child (cascade) even when no stop is recorded: the delay found it with a
    /// finished turn and only background work left — `completed`, yet not left open.
    pub(super) close_child: bool,
}

impl DelegationClosure<'_> {
    /// Closes the delegation that ended on `end`, in this order: its routing decision learns
    /// how it went, its spend goes to its run (B36), its task is marked with WHY it was
    /// stopped (a stop only), its AgentExecution is closed (which wakes the session that
    /// delegated), clients get a `delegation_completed` / `delegation_failed` event, the
    /// commits of agent worktrees are recovered, and — when its own limits stopped it — its
    /// session is closed with every session it spawned (cascade). Returns the stop.
    pub(super) async fn finish(
        self,
        end: DelegationEnd,
        cost_detail: Option<serde_json::Value>,
        execution: DelegationExecution,
    ) -> Option<StopReason> {
        use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
        let task_id = self.task_id;
        let duration_secs = end.duration_secs.unwrap_or(0.0);
        // Close the loop: the arm that was chosen learns how it went.
        if let Some(close) = &self.close {
            let outcome = crate::runner::routing::outcome_of_result(
                end.is_error,
                (duration_secs * 1000.0) as u64,
                cost_detail.as_ref(),
            );
            close
                .routing
                .close(close.graph.as_ref(), close.decision_id, &outcome)
                .await;
        }

        // The delegation's spend is its run's spend (B36), and only when an executor of that
        // run delegated: only a real spend (`reported`/`priced`) moves the marginal counter
        // that can cut the run, exactly as the run's own attempts do.
        {
            let mut global = crate::runner::RUNNER_STATE.write().await;
            if let Some(ref mut state) = *global {
                if state.owns_delegation(self.owner.run_id, self.owner.parent_session_id) {
                    state.add_attempt_cost(&end.attempt_cost());
                }
            }
        }

        // A delegation its own limits stopped leaves its task saying so, before the session
        // that delegated is woken (it reads the task). Finished work is left alone.
        if let Some(stop) = end.stop {
            let reason = delegation_stop_reason(stop, &self.limits);
            match execution.graph.interrupt_task(task_id, &reason).await {
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(task_id = %task_id, error = %e, "Delegation: its task could not be marked stopped")
                }
            }
        }

        // Close the delegation's AgentExecution with its cost, basis, tokens and model: no
        // execution is left `running` (B36).
        execution.close(&end).await;

        let cost = end.cost_usd.unwrap_or(0.0);
        self.event_bus.emit(CrudEvent {
            entity_type: EntityType::Task,
            action: CrudAction::Updated,
            entity_id: task_id.to_string(),
            related: None,
            payload: serde_json::json!({
                "event": if end.is_error { "delegation_failed" } else { "delegation_completed" },
                "task_id": task_id,
                "task_title": self.task_title,
                "cost_usd": cost,
                "duration_secs": duration_secs,
                "is_error": end.is_error,
                "stop_reason": end.stop,
            }),
            timestamp: chrono::Utc::now().to_rfc3339(),
            project_id: None,
        });

        tracing::info!(
            task_id = %task_id,
            cost_usd = cost,
            duration_secs = duration_secs,
            is_error = end.is_error,
            stop = ?end.stop,
            "Delegation completed"
        );

        // Collect commits from agent worktrees (prevents ghost completions)
        if let Some(ref cwd) = self.cwd {
            if let Ok(run_branch) = crate::runner::git::current_branch(cwd).await {
                if !run_branch.is_empty() {
                    match crate::runner::git::collect_worktree_commits(cwd, &run_branch).await {
                        Ok(wt_result) => {
                            if !wt_result.recovered_commits.is_empty() {
                                tracing::info!(
                                    task_id = %task_id,
                                    commits = wt_result.recovered_commits.len(),
                                    "Delegation: recovered commits from agent worktrees"
                                );
                            }
                            if let Some(what) = &wt_result.unpopped_stash {
                                tracing::warn!(
                                    task_id = %task_id,
                                    "Delegation: the uncommitted changes of {cwd} were stashed for the recovery and NOT restored: {what}"
                                );
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                task_id = %task_id,
                                "Delegation worktree collection failed (non-fatal): {}", e
                            );
                        }
                    }
                }
            }
        }

        // Stopped by its own limits (or by the delay after a finished turn): the child does not
        // stay open, nor anything it spawned.
        if end.stop.is_some() || self.close_child {
            if let Some(halt) = &self.halt {
                halt.close().await;
            }
        }
        end.stop
    }
}

/// The reason a delegation stopped by its own limits leaves on its task (PYSR-3b): the
/// `StopReason`'s wire name first (`interrupted`, `budget_exceeded`), then what was hit.
pub(super) fn delegation_stop_reason(stop: StopReason, limits: &DelegationLimits) -> String {
    let name = crate::chat::provider::event_map::stop_reason_name(stop);
    let what = match stop {
        StopReason::Interrupted => {
            format!("past its delay of {}s", limits.timeout_secs)
        }
        StopReason::BudgetExceeded => match limits.request_caps() {
            (Some(tokens), Some(usd)) => format!("over its budget (${usd} or {tokens} tokens)"),
            (None, Some(usd)) => format!("over its budget (${usd})"),
            (Some(tokens), None) => format!("over its budget ({tokens} tokens)"),
            (None, None) => "over its budget".to_string(),
        },
        _ => "stopped".to_string(),
    };
    format!("{name}: the delegation was stopped {what}")
}

/// Stops the child of a delegation that went past its own limits. A seam, so the listener is
/// driven without a manager.
#[async_trait::async_trait]
pub(crate) trait DelegationHalt: Send + Sync {
    /// The running turn is interrupted (the session stays, so its last `Result` comes).
    async fn interrupt(&self);
    /// Whether the child still has work: a turn running, or a background task its provider
    /// still reports. A `Result` that arrives while it does closes a TURN, not the
    /// delegation (#1188).
    async fn is_working(&self) -> bool;
    /// Whether a turn runs right now (not a background task alone): a `Result` already seen
    /// is then not the last one.
    async fn is_turn_running(&self) -> bool;
    /// The session is closed with every session it spawned (cascade): a sub-agent of the
    /// child does not outlive the stop.
    async fn close(&self);
    /// A fresh subscription to the child's CURRENT event channel (#1301). An in-place provider
    /// switch replaces the session's channel: the one the listener holds then stays open and
    /// mute, and the child's `Result` goes out on the new one. `None` = no way to follow it
    /// (the default): the listener keeps the channel it has, bounded by the delegation's delay.
    async fn resubscribe(&self) -> Option<Receiver<ChatEvent>> {
        None
    }
    /// Whether an in-place provider switch of the child is under way (#1301). The switch cuts
    /// a running turn FIRST, and that turn's `Result { stop_reason: "interrupted" }` reaches
    /// the listener before `provider_switched` does: read as the delegation's end, it told the
    /// parent `completed` while the child went on working on the new provider. `false` (the
    /// default): no switch is known, and an interrupted turn ends the delegation as before.
    async fn is_switching(&self) -> bool {
        false
    }
}

/// [`DelegationHalt`] on a chat session.
pub(super) struct HaltSession {
    pub(super) manager: Arc<ChatManager>,
    pub(super) session_id: String,
}

#[async_trait::async_trait]
impl DelegationHalt for HaltSession {
    async fn resubscribe(&self) -> Option<Receiver<ChatEvent>> {
        match self.manager.subscribe(&self.session_id).await {
            Ok(rx) => Some(rx),
            Err(e) => {
                tracing::warn!(session_id = %self.session_id, "following the child through a provider switch: {e}");
                None
            }
        }
    }

    async fn is_switching(&self) -> bool {
        self.manager.is_switching(&self.session_id)
    }

    async fn is_working(&self) -> bool {
        self.manager.is_session_working(&self.session_id).await
    }

    async fn is_turn_running(&self) -> bool {
        self.manager.is_session_streaming(&self.session_id).await
    }

    async fn interrupt(&self) {
        if let Err(e) = self.manager.interrupt(&self.session_id).await {
            tracing::debug!(session_id = %self.session_id, "interrupting the delegation past its limit: {e}");
        }
    }

    async fn close(&self) {
        if let Err(e) = self
            .manager
            .close_session_with_cascade(&self.session_id, true)
            .await
        {
            tracing::debug!(session_id = %self.session_id, "closing the delegation past its limit: {e}");
        }
    }
}

/// `BudgetExceeded` when a delegation's `Result` shows its OWN budget was spent: the engine said
/// so (`stop_reason` / an `error_max_budget*` subtype / `max_tokens`), or the reported spend /
/// tokens are past the cap (an engine that cannot enforce a limit live). `None` otherwise.
pub(super) fn budget_stop_of(
    limits: &DelegationLimits,
    stop_reason: Option<&str>,
    subtype: &str,
    cost_usd: Option<f64>,
    tokens: Option<u64>,
) -> Option<StopReason> {
    let said = stop_reason == Some("budget_exceeded")
        || subtype.starts_with("error_max_budget")
        || (limits.max_tokens.is_some() && stop_reason == Some("max_tokens"));
    let over_cost = limits.max_cost_usd > 0.0 && cost_usd.is_some_and(|c| c > limits.max_cost_usd);
    let over_tokens = limits
        .max_tokens
        .zip(tokens)
        .is_some_and(|(cap, used)| used > cap);
    (said || over_cost || over_tokens).then_some(StopReason::BudgetExceeded)
}
