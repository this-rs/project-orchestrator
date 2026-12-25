//! SystemExecutor — does what the states of a system protocol ask for, without a model.
//!
//! An action names one tool call, or several:
//! - `"admin(update_staleness_scores)"`
//! - `"admin(persist_health_report) + admin(decay_synapses)"`
//! - `"admin(action: 'decay_synapses', decay_amount: 0.03)"`, as an agent would write the call
//!
//! What the `admin` tool does, a [`Keeper`] does. An action that fails, or that nobody knows, makes the state fail.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::{ExecutionResult, Executor, Keeper, FAILED};
use crate::neo4j::traits::GraphStore;
#[allow(unused_imports)]
use crate::protocol::{Protocol, ProtocolRun, ProtocolState};
use anyhow::{Context, Result};
use async_trait::async_trait;
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Has the actions of the states done.
pub struct SystemExecutor(Arc<dyn Keeper>);

impl SystemExecutor {
    pub fn new(keeper: Arc<dyn Keeper>) -> Self {
        Self(keeper)
    }
}

/// A parsed MCP-style action call.
#[derive(Debug, Clone)]
struct ActionCall {
    tool: String,
    method: String,
    args: Vec<String>,
}

/// Parse an action string into a list of action calls.
fn parse_actions(action: &str) -> Result<Vec<ActionCall>> {
    let action = action.trim();
    if action.is_empty() {
        return Ok(vec![]);
    }

    let parts: Vec<&str> = action.split('+').collect();
    let mut calls = Vec::new();

    for part in parts {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }

        let open_paren = part.find('(');
        let close_paren = part.rfind(')');

        match (open_paren, close_paren) {
            (Some(op), Some(cp)) if cp > op => {
                let tool = part[..op].trim().to_string();
                let inner = part[op + 1..cp].trim();
                let inner_parts: Vec<&str> = inner.splitn(2, ',').collect();
                let method = inner_parts[0].trim();
                let method = method.strip_prefix("action:").unwrap_or(method).trim();
                let method = method.trim_matches(['\'', '"']).to_string();
                let args = if inner_parts.len() > 1 {
                    inner_parts[1]
                        .split(',')
                        .map(|a| a.trim().to_string())
                        .filter(|a| !a.is_empty())
                        .collect()
                } else {
                    vec![]
                };
                calls.push(ActionCall { tool, method, args });
            }
            _ => {
                calls.push(ActionCall {
                    tool: "admin".to_string(),
                    method: part.to_string(),
                    args: vec![],
                });
            }
        }
    }

    Ok(calls)
}

/// Determine the trigger to fire based on outgoing transitions.
async fn determine_trigger(
    store: &dyn GraphStore,
    state: &ProtocolState,
    run: &ProtocolRun,
) -> Result<String> {
    let transitions = store.get_protocol_transitions(run.protocol_id).await?;
    let outgoing = open_outgoing(store, state, run, &transitions).await?;

    match outgoing.len() {
        0 => Ok("done".to_string()),
        1 => Ok(outgoing[0].trigger.clone()),
        _ => {
            if let Some(t) = outgoing.iter().find(|t| t.trigger == "done") {
                Ok(t.trigger.clone())
            } else if let Some(t) = outgoing.iter().find(|t| t.trigger == "success") {
                Ok(t.trigger.clone())
            } else {
                Ok(outgoing[0].trigger.clone())
            }
        }
    }
}

/// The outgoing transitions of `state` that may fire now: unguarded ones, and those whose typed
/// guard (G1) holds. If the state has guarded transitions and NONE of them may fire (and there is
/// no unguarded one), that is an error naming the reasons, never a silent pick of the first edge.
pub(super) async fn open_outgoing<'a>(
    store: &dyn GraphStore,
    state: &ProtocolState,
    run: &ProtocolRun,
    transitions: &'a [crate::protocol::ProtocolTransition],
) -> Result<Vec<&'a crate::protocol::ProtocolTransition>> {
    let mut open = Vec::new();
    let mut refusals = Vec::new();
    let mut guarded = 0usize;
    for t in transitions.iter().filter(|t| t.from_state == state.id) {
        match &t.guard_expr {
            None => open.push(t),
            Some(guard) => {
                guarded += 1;
                let verdict = guard.evaluate(store, run).await?;
                if verdict.is_pass() {
                    open.push(t);
                } else {
                    refusals.push(format!("'{}': {}", t.trigger, verdict.reason()));
                }
            }
        }
    }
    if open.is_empty() && guarded > 0 {
        anyhow::bail!(
            "state '{}': no outgoing transition may fire, every guard failed — {}",
            state.name,
            refusals.join(" | ")
        );
    }
    Ok(open)
}

/// Like [`determine_trigger`] but tries a preferred trigger first, then falls back.
async fn determine_trigger_with_fallback(
    store: &dyn GraphStore,
    state: &ProtocolState,
    run: &ProtocolRun,
    preferred: &str,
    fallback: &str,
) -> Result<String> {
    let transitions = store.get_protocol_transitions(run.protocol_id).await?;
    let outgoing = open_outgoing(store, state, run, &transitions).await?;

    if let Some(t) = outgoing.iter().find(|t| t.trigger == preferred) {
        return Ok(t.trigger.clone());
    }
    if let Some(t) = outgoing.iter().find(|t| t.trigger == fallback) {
        return Ok(t.trigger.clone());
    }
    match outgoing.len() {
        0 => Ok(fallback.to_string()),
        1 => Ok(outgoing[0].trigger.clone()),
        _ => Ok(outgoing[0].trigger.clone()),
    }
}

#[async_trait]
impl Executor for SystemExecutor {
    async fn execute_state(
        &self,
        state: &ProtocolState,
        run: &ProtocolRun,
        protocol: &Protocol,
        store: &dyn GraphStore,
    ) -> Result<ExecutionResult> {
        let action_str = match &state.action {
            Some(a) if !a.is_empty() => a.clone(),
            _ => {
                debug!(state_name = %state.name, run_id = %run.id, "No action — auto-advancing");
                return Ok(ExecutionResult {
                    trigger: determine_trigger(store, state, run).await?,
                    notes: vec!["No action — auto-advanced".to_string()],
                    should_retry: false,
                });
            }
        };

        info!(state_name = %state.name, action = %action_str, run_id = %run.id, "SystemExecutor: executing");

        let calls = parse_actions(&action_str)
            .with_context(|| format!("Failed to parse action: {action_str}"))?;
        let project = run.project_id.or(protocol.project_id);

        let mut notes = Vec::new();
        let mut any_failed = false;

        for call in &calls {
            let result = match call.tool.as_str() {
                "admin" => self.0.keep(&call.method, &call.args, project).await,
                "note" | "code" | "project" => {
                    debug!(tool = %call.tool, method = %call.method, "Skipping read-only tool call");
                    Ok(format!(
                        "Skipped read-only call: {}({})",
                        call.tool, call.method
                    ))
                }
                other => Err(anyhow::anyhow!("no tool '{other}' here")),
            };

            match result {
                Ok(msg) => {
                    info!(tool = %call.tool, method = %call.method, "Action executed successfully");
                    notes.push(msg);
                }
                Err(e) => {
                    warn!(tool = %call.tool, method = %call.method, error = %e, "Action failed");
                    notes.push(format!("{FAILED}{}({}) — {e:#}", call.tool, call.method));
                    any_failed = true;
                }
            }
        }

        let trigger = if any_failed {
            determine_trigger_with_fallback(store, state, run, "fail", "done").await?
        } else {
            determine_trigger(store, state, run).await?
        };

        Ok(ExecutionResult {
            trigger,
            notes,
            should_retry: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::protocol::executor::test_keeper::Asked;
    use crate::protocol::ProtocolTransition;
    use uuid::Uuid;

    #[test]
    fn test_parse_single_action() {
        let calls = parse_actions("admin(update_staleness_scores)").unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool, "admin");
        assert_eq!(calls[0].method, "update_staleness_scores");
        assert!(calls[0].args.is_empty());
    }

    #[test]
    fn test_parse_action_with_args() {
        let calls = parse_actions("admin(decay_synapses, 0.05, 0.01)").unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, "decay_synapses");
        assert_eq!(calls[0].args, vec!["0.05", "0.01"]);
    }

    #[test]
    fn an_action_is_read_as_an_agent_writes_the_call() {
        let calls = parse_actions("admin(action: 'decay_synapses', decay_amount: 0.03)").unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, "decay_synapses");
        assert_eq!(calls[0].args, vec!["decay_amount: 0.03"]);
    }

    #[test]
    fn test_parse_chained_actions() {
        let calls = parse_actions("admin(persist_health_report) + admin(decay_synapses)").unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].method, "persist_health_report");
        assert_eq!(calls[1].method, "decay_synapses");
    }

    #[test]
    fn test_parse_empty_action() {
        let calls = parse_actions("").unwrap();
        assert!(calls.is_empty());
    }

    #[test]
    fn test_parse_plain_method() {
        let calls = parse_actions("update_staleness_scores").unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool, "admin");
        assert_eq!(calls[0].method, "update_staleness_scores");
    }

    // --- Helpers ---

    fn make_protocol() -> (Protocol, ProtocolState, ProtocolRun) {
        let project_id = Uuid::new_v4();
        let state = ProtocolState::new(Uuid::new_v4(), "test_state");
        let protocol = Protocol::new(Some(project_id), "test_protocol", state.id);
        let run = ProtocolRun::new(protocol.id, state.id, "test_state");
        (protocol, state, run)
    }

    #[tokio::test]
    async fn test_determine_trigger_no_outgoing() {
        let store = MockGraphStore::new();
        let (_, state, run) = make_protocol();
        let trigger = determine_trigger(&store, &state, &run).await.unwrap();
        assert_eq!(trigger, "done");
    }

    #[tokio::test]
    async fn test_determine_trigger_single_outgoing() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        let to_state = Uuid::new_v4();
        let t = ProtocolTransition::new(protocol.id, state.id, to_state, "my_trigger");
        store.upsert_protocol_transition(&t).await.unwrap();

        let trigger = determine_trigger(&store, &state, &run).await.unwrap();
        assert_eq!(trigger, "my_trigger");
    }

    #[tokio::test]
    async fn test_determine_trigger_prefers_done() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        let to1 = Uuid::new_v4();
        let to2 = Uuid::new_v4();
        let t1 = ProtocolTransition::new(protocol.id, state.id, to1, "other");
        let t2 = ProtocolTransition::new(protocol.id, state.id, to2, "done");
        store.upsert_protocol_transition(&t1).await.unwrap();
        store.upsert_protocol_transition(&t2).await.unwrap();

        let trigger = determine_trigger(&store, &state, &run).await.unwrap();
        assert_eq!(trigger, "done");
    }

    #[tokio::test]
    async fn test_determine_trigger_prefers_success_over_first() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        let to1 = Uuid::new_v4();
        let to2 = Uuid::new_v4();
        let t1 = ProtocolTransition::new(protocol.id, state.id, to1, "fail");
        let t2 = ProtocolTransition::new(protocol.id, state.id, to2, "success");
        store.upsert_protocol_transition(&t1).await.unwrap();
        store.upsert_protocol_transition(&t2).await.unwrap();

        let trigger = determine_trigger(&store, &state, &run).await.unwrap();
        assert_eq!(trigger, "success");
    }

    // ==================== determine_trigger_with_fallback tests ====================

    #[tokio::test]
    async fn test_determine_trigger_with_fallback_preferred() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        let to1 = Uuid::new_v4();
        let to2 = Uuid::new_v4();
        let t1 = ProtocolTransition::new(protocol.id, state.id, to1, "preferred");
        let t2 = ProtocolTransition::new(protocol.id, state.id, to2, "fallback");
        store.upsert_protocol_transition(&t1).await.unwrap();
        store.upsert_protocol_transition(&t2).await.unwrap();

        let trigger =
            determine_trigger_with_fallback(&store, &state, &run, "preferred", "fallback")
                .await
                .unwrap();
        assert_eq!(trigger, "preferred");
    }

    #[tokio::test]
    async fn test_determine_trigger_with_fallback_uses_fallback() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        let to = Uuid::new_v4();
        let t = ProtocolTransition::new(protocol.id, state.id, to, "fallback");
        store.upsert_protocol_transition(&t).await.unwrap();

        let trigger =
            determine_trigger_with_fallback(&store, &state, &run, "preferred", "fallback")
                .await
                .unwrap();
        assert_eq!(trigger, "fallback");
    }

    #[tokio::test]
    async fn test_determine_trigger_with_fallback_no_match() {
        let store = MockGraphStore::new();
        let (_, state, run) = make_protocol();

        let trigger =
            determine_trigger_with_fallback(&store, &state, &run, "preferred", "fallback")
                .await
                .unwrap();
        // No transitions at all — returns fallback string
        assert_eq!(trigger, "fallback");
    }

    // ==================== SystemExecutor::execute_state tests ====================

    #[tokio::test]
    async fn test_execute_state_no_action_auto_advances() {
        let store = MockGraphStore::new();
        let (protocol, mut state, run) = make_protocol();
        state.action = None;

        let executor = SystemExecutor::new(Asked::keeper());
        let result = executor
            .execute_state(&state, &run, &protocol, &store)
            .await
            .unwrap();
        assert_eq!(result.trigger, "done");
        assert!(result.notes.iter().any(|n| n.contains("auto-advanced")));
        assert!(!result.should_retry);
    }

    #[tokio::test]
    async fn test_execute_state_empty_action_auto_advances() {
        let store = MockGraphStore::new();
        let (protocol, mut state, run) = make_protocol();
        state.action = Some("".to_string());

        let executor = SystemExecutor::new(Asked::keeper());
        let result = executor
            .execute_state(&state, &run, &protocol, &store)
            .await
            .unwrap();
        assert_eq!(result.trigger, "done");
        assert!(result.notes.iter().any(|n| n.contains("auto-advanced")));
    }

    /// What each call asks for is done, for the project of the run, in the order of the action.
    #[tokio::test]
    async fn the_actions_of_a_state_are_done() {
        let store = MockGraphStore::new();
        let (protocol, mut state, run) = make_protocol();
        let action =
            "admin(persist_health_report) + note(list) + admin(decay_synapses, 0.05, 0.01)";
        state.action = Some(action.to_string());
        let next = ProtocolTransition::new(protocol.id, state.id, Uuid::new_v4(), "next");
        store.upsert_protocol_transition(&next).await.unwrap();

        let asked = Asked::keeper();
        let executor = SystemExecutor::new(asked.clone());
        let result = executor.execute_state(&state, &run, &protocol, &store);
        let result = result.await.unwrap();
        assert_eq!(result.trigger, "next");
        let of = protocol.project_id.unwrap();
        let expected = [
            format!("persist_health_report() for {of}"),
            format!("decay_synapses(0.05, 0.01) for {of}"),
        ];
        assert_eq!(asked.all(), expected);
        assert!(result.notes[1].contains("Skipped read-only call"));
    }

    /// One that nobody knows is no more done than one that fails: the state says which, and its way out is `fail`.
    #[tokio::test]
    async fn an_action_that_is_not_done_makes_the_state_fail() {
        let store = MockGraphStore::new();
        for (action, why) in [
            ("admin(unknown)", "FAILED: admin(unknown) — no such action"),
            (
                "foobar(do_stuff)",
                "FAILED: foobar(do_stuff) — no tool 'foobar' here",
            ),
        ] {
            let (protocol, mut state, run) = make_protocol();
            state.action = Some(format!("{action} + admin(audit_gaps)"));
            for trigger in ["done", "fail"] {
                let to = Uuid::new_v4();
                let way = ProtocolTransition::new(protocol.id, state.id, to, trigger);
                store.upsert_protocol_transition(&way).await.unwrap();
            }
            let asked = Asked::keeper();
            let executor = SystemExecutor::new(asked.clone());
            let result = executor.execute_state(&state, &run, &protocol, &store);
            let result = result.await.unwrap();
            assert_eq!(
                (result.trigger.as_str(), result.notes[0].as_str()),
                ("fail", why)
            );
            // The others are done all the same.
            assert_eq!(asked.all().len(), 1);
        }
    }

    // ---------------------------------------------------------------- G1: typed guards

    use crate::protocol::guard::Guard;

    async fn add_edge(
        store: &MockGraphStore,
        protocol: &Protocol,
        from: &ProtocolState,
        trigger: &str,
        guard_expr: Option<Guard>,
    ) {
        let mut t = ProtocolTransition::new(protocol.id, from.id, Uuid::new_v4(), trigger);
        t.guard_expr = guard_expr;
        store.upsert_protocol_transition(&t).await.unwrap();
    }

    fn never() -> Guard {
        Guard::StateVisited {
            state: "Nowhere".into(),
        }
    }

    fn already() -> Guard {
        Guard::StateVisited {
            state: "test_state".into(),
        }
    }

    #[tokio::test]
    async fn determine_trigger_skips_an_edge_whose_guard_is_false() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        // The false edge comes first: the old rule ("first edge") would have taken it.
        add_edge(&store, &protocol, &state, "alpha", Some(never())).await;
        add_edge(&store, &protocol, &state, "beta", Some(already())).await;

        assert_eq!(
            determine_trigger(&store, &state, &run).await.unwrap(),
            "beta"
        );
    }

    #[tokio::test]
    async fn determine_trigger_fails_closed_when_every_guard_is_false() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        add_edge(&store, &protocol, &state, "alpha", Some(never())).await;
        add_edge(&store, &protocol, &state, "beta", Some(never())).await;

        let error = determine_trigger(&store, &state, &run)
            .await
            .unwrap_err()
            .to_string();

        assert!(error.contains("every guard failed"), "{error}");
        assert!(
            error.contains("alpha") && error.contains("beta"),
            "each refused edge is named: {error}"
        );
    }

    #[tokio::test]
    async fn an_unguarded_edge_stays_available_next_to_false_guards() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        add_edge(&store, &protocol, &state, "alpha", Some(never())).await;
        add_edge(&store, &protocol, &state, "fallback", None).await;

        assert_eq!(
            determine_trigger(&store, &state, &run).await.unwrap(),
            "fallback"
        );
    }

    #[tokio::test]
    async fn without_typed_guards_the_old_selection_is_unchanged() {
        let store = MockGraphStore::new();
        let (protocol, state, run) = make_protocol();
        add_edge(&store, &protocol, &state, "other", None).await;
        add_edge(&store, &protocol, &state, "done", None).await;

        assert_eq!(
            determine_trigger(&store, &state, &run).await.unwrap(),
            "done"
        );
    }
}
