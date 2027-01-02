//! A task given to an agent, from what is asked to the session that is woken when it ends.

use axum::extract::{Path, State};
use axum::Json;

use super::end::*;
use super::listen::*;
use super::*;
use crate::modules::delegations::delegate as delegate_task;

/// No run under way, and nothing that it left.
async fn reset_runner_globals() {
    use std::sync::atomic::Ordering;
    *crate::runner::RUNNER_STATE.write().await = None;
    crate::runner::RUNNER_CANCEL.store(false, Ordering::SeqCst);
    crate::runner::runner::RUNNER_BUDGET.store(0, Ordering::Relaxed);
}

// ── delegate_task: the spawn envelope (decision A17) ───────────────────

fn parent_envelope(ceiling: &str) -> crate::chat::envelope::ParentEnvelope {
    crate::chat::envelope::ParentEnvelope {
        parent_session_id: Uuid::new_v4(),
        ceiling: ceiling.to_string(),
        roots: vec!["/work/repo".to_string()],
        project_slug: Some("demo".to_string()),
        workspace_slug: None,
        workspace_projects: None,
    }
}

#[test]
fn a_session_in_ask_mode_cannot_delegate_to_a_bypass_child() {
    let env = parent_envelope("default");
    let req = delegation_chat_request(
        "/work/repo".into(),
        None,
        Uuid::new_v4(),
        "t",
        Some(&env),
        "default",
    )
    .unwrap();
    assert_eq!(
        req.permission_mode.as_deref(),
        Some("default"),
        "the child of an Ask-mode session must stay in Ask mode"
    );
    assert_eq!(req.project_slug.as_deref(), Some("demo"));
}

/// P18b round 3, fix D: a delegation by a chat session inherits that session's
/// workspace (`ParentEnvelope::apply`), so its child goes through the same clamp of
/// `add_dirs` as an `Agent` child. A delegation by a person has no envelope and names no
/// workspace (unchanged).
#[test]
fn a_session_delegation_inherits_the_parents_workspace() {
    let mut env = parent_envelope("default");
    env.workspace_slug = Some("ws".to_string());
    let req = delegation_chat_request(
        "/work/repo".into(),
        None,
        Uuid::new_v4(),
        "t",
        Some(&env),
        "default",
    )
    .unwrap();
    assert_eq!(req.workspace_slug.as_deref(), Some("ws"));
    let by_a_person =
        delegation_chat_request("/a".into(), None, Uuid::new_v4(), "t", None, "default").unwrap();
    assert_eq!(by_a_person.workspace_slug, None);
}

#[test]
fn a_bypass_parent_still_delegates_in_bypass() {
    let env = parent_envelope("bypassPermissions");
    let req = delegation_chat_request(
        "/work/repo/sub".into(),
        Some("demo".into()),
        Uuid::new_v4(),
        "t",
        Some(&env),
        "default",
    )
    .unwrap();
    assert_eq!(req.permission_mode.as_deref(), Some("bypassPermissions"));
}

#[test]
fn a_delegation_outside_the_parents_directory_or_project_is_refused() {
    let env = parent_envelope("bypassPermissions");
    let err = delegation_chat_request("/".into(), None, Uuid::new_v4(), "t", Some(&env), "default")
        .unwrap_err();
    assert_eq!(err.code(), "envelope_cwd_outside_parent");

    let err = delegation_chat_request(
        "/work/repo".into(),
        Some("other".into()),
        Uuid::new_v4(),
        "t",
        Some(&env),
        "default",
    )
    .unwrap_err();
    assert_eq!(err.code(), "envelope_project_mismatch");
}

/// The handler itself, not just `envelope::` below it: `delegate_task` identifies
/// the caller from the request and resolves the spawn envelope from the LIVE
/// cap (`chat_manager.max_live_children()`), not from a constant.
///
/// The cap is set to 0 on the manager — a server that allows no live child at all
///     /// directly). With a parent session and 0 live children, the FIRST child is already
/// over budget, so the refusal can only be the cap. If the handler passed a constant
/// instead of the config, the same call would fall through to the envelope's
/// directories and be refused with `envelope_cwd_outside_parent` — the request's cwd
/// is deliberately outside the parent's, so this test reaches no session opening
/// either way.
#[tokio::test]
async fn delegate_task_resolves_the_envelope_with_the_configured_cap() {
    use crate::neo4j::GraphStore;

    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let project = crate::test_helpers::test_project();
    mock.create_project(&project).await.unwrap();
    let plan = crate::test_helpers::test_plan_for_project(project.id);
    mock.create_plan(&plan).await.unwrap();
    let task = crate::test_helpers::test_task();
    mock.create_task(plan.id, &task).await.unwrap();
    // The calling session: its cwd is the only root its children may work in.
    let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
    mock.create_chat_session(&parent).await.unwrap();

    let dyn_graph: Arc<dyn GraphStore> = mock.clone();
    let manager = crate::chat::manager::ChatManager::new_without_memory(
        dyn_graph,
        crate::test_helpers::mock_app_state().meili,
        Default::default(),
    );
    // Set on the counter directly: the public setter refuses 0.
    manager
        .live_children_cap
        .store(0, std::sync::atomic::Ordering::Relaxed);
    let manager = Arc::new(manager);
    let state = crate::test_helpers::server_state_with_chat(manager, mock.clone()).await;

    // No auth on this state: the `X-Session-Id` header is what makes the caller an
    // agent (`SpawnCaller::Agent`), so the envelope is resolved from that session.
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        crate::chat::envelope::SESSION_ID_HEADER,
        parent.id.to_string().parse().unwrap(),
    );
    let req = DelegateTaskRequest {
        cwd: "/work/elsewhere".to_string(),
        project_slug: None,
        custom_sections: Vec::new(),
        parent_session_id: None,
        provider: None,
        model: None,
        task_class: None,
        execution_place: None,
    };

    let result = delegate_task(
        State(state),
        None,
        headers,
        Path((plan.id, task.id)),
        Json(req),
    )
    .await;

    match result {
        Err(AppError::Forbidden(message)) => {
            assert!(
                message.starts_with("envelope_too_many_children"),
                "the configured cap must refuse the delegation first, got: {message}"
            );
            assert!(
                message.contains("maximum 0"),
                "the cap comes from chat_manager.max_live_children(): {message}"
            );
        }
        other => panic!("expected the configured cap to refuse, got {other:?}"),
    }
}

/// DELEG-500: a delegation that cannot open its session says WHY. `create_session` fails
/// with a typed error (an engine nobody registered here); the handler used to flatten
/// every such error into the bare 500 "Internal server error", so nobody — neither the
/// agent that delegated nor the operator without the server's terminal — could tell a
/// refused engine from a crash. It answers like the chat route does: status and code.
#[tokio::test]
async fn a_delegation_whose_session_cannot_open_answers_why_not_a_bare_500() {
    use crate::neo4j::GraphStore;

    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let project = crate::test_helpers::test_project();
    mock.create_project(&project).await.unwrap();
    let plan = crate::test_helpers::test_plan_for_project(project.id);
    mock.create_plan(&plan).await.unwrap();
    let task = crate::test_helpers::test_task();
    mock.create_task(plan.id, &task).await.unwrap();
    let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
    mock.create_chat_session(&parent).await.unwrap();

    let dyn_graph: Arc<dyn GraphStore> = mock.clone();
    let manager = Arc::new(crate::chat::manager::ChatManager::new_without_memory(
        dyn_graph,
        crate::test_helpers::mock_app_state().meili,
        Default::default(),
    ));
    let state = crate::test_helpers::server_state_with_chat(manager, mock.clone()).await;
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        crate::chat::envelope::SESSION_ID_HEADER,
        parent.id.to_string().parse().unwrap(),
    );
    // Inside the parent's directory, naming an engine nobody registered.
    let req = DelegateTaskRequest {
        cwd: parent.cwd.clone(),
        project_slug: None,
        custom_sections: Vec::new(),
        parent_session_id: None,
        provider: Some("nobody-registered".to_string()),
        model: None,
        task_class: None,
        execution_place: None,
    };

    let result = delegate_task(
        State(state),
        None,
        headers,
        Path((plan.id, task.id)),
        Json(req),
    )
    .await;

    match result {
        Err(AppError::Provider(failure)) => {
            assert_eq!(failure.status, 404, "an unregistered engine is a 404");
            assert_eq!(failure.provider_id.as_deref(), Some("nobody-registered"));
        }
        other => panic!("expected a typed refusal naming the engine, got {other:?}"),
    }
}

// ── B36: a delegation's execution and its cost ─────────────────────────

fn open_delegation_node() -> crate::neo4j::agent_execution::AgentExecutionNode {
    crate::neo4j::agent_execution::AgentExecutionNode {
        id: Uuid::new_v4(),
        run_id: Uuid::nil(),
        task_id: Uuid::new_v4(),
        started_at: chrono::Utc::now(),
        status: crate::neo4j::agent_execution::AgentExecutionStatus::Running,
        tools_used: "{}".to_string(),
        persona_profile: "delegation".to_string(),
        ..Default::default()
    }
}

/// A store holding one open delegation execution, and the guard that closes it.
async fn delegation_execution() -> (
    Arc<crate::neo4j::mock::MockGraphStore>,
    Uuid,
    DelegationExecution,
) {
    use crate::neo4j::GraphStore;
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let graph: Arc<dyn GraphStore> = mock.clone();
    let ae = open_delegation_node();
    graph.create_agent_execution(&ae).await.unwrap();
    let id = ae.id;
    (mock, id, DelegationExecution::new(ae, graph, None, None))
}

// ── DELEG-WAKE : la fin d'une délégation réveille la session qui l'a lancée ──

/// The session to wake is the one that delegated — unless a plan run owns the
/// delegation: the run's executor reads the task and drives the plan itself, and a
/// turn injected there would be a second driver.
#[test]
fn only_a_session_that_delegated_is_woken() {
    let parent = Uuid::new_v4();
    assert_eq!(
        waking_parent(&DelegationOwner {
            run_id: None,
            parent_session_id: Some(parent),
        }),
        Some(parent)
    );
    assert_eq!(
        waking_parent(&DelegationOwner {
            run_id: Some(Uuid::new_v4()),
            parent_session_id: Some(parent),
        }),
        None,
        "a delegation a plan run owns wakes nobody"
    );
    assert_eq!(
        waking_parent(&DelegationOwner {
            run_id: None,
            parent_session_id: None,
        }),
        None,
        "a delegation nobody launched from a session wakes nobody"
    );
}

/// What the agent reads: the task, its end, and where the answer is. It is the same
/// `DelegationEnd` that closes the execution, so the two cannot disagree.
#[test]
fn the_delegation_notification_names_the_task_and_its_end() {
    let task_id = Uuid::new_v4();
    let completed = DelegationEnd {
        is_error: false,
        cost_usd: Some(0.5),
        duration_secs: Some(120.0),
        ..Default::default()
    };
    let message = delegation_notification(task_id, "borne les prédictions", &completed);
    assert!(message.contains(&task_id.to_string()), "{message}");
    assert!(message.contains("borne les prédictions"), "{message}");
    assert!(message.contains("status=\"completed\""), "{message}");
    assert!(message.contains("in 120s"), "{message}");
    assert!(message.contains("$0.5000"), "{message}");
    assert!(
        message.contains("task(action: \"get\")"),
        "it says where the answer is: {message}"
    );

    let failed = DelegationEnd {
        is_error: true,
        stop: Some(nexus_claude::agent::StopReason::MaxTurns),
        ..Default::default()
    };
    let message = delegation_notification(task_id, "t", &failed);
    assert!(message.contains("status=\"failed\""), "{message}");
    assert!(message.contains("stopped ("), "{message}");
    assert!(
        !message.contains('$'),
        "an unknown cost is not a 0: {message}"
    );
}

/// #1301 — `HaltSession` is the halt a real delegation uses; the listener tests drive
/// `HaltRecorder` instead, so the two delegations that go through the manager are
/// exercised here: the in-place switch predicate the listener reads, and a subscription
/// the manager cannot honour (the child it names does not exist).
#[tokio::test]
async fn a_halt_session_reads_the_switch_and_cannot_follow_an_unknown_child() {
    use crate::chat::manager::{test_support, ChatManager};

    let state = crate::test_helpers::mock_app_state();
    let manager = Arc::new(ChatManager::new_without_memory(
        state.neo4j.clone(),
        state.meili.clone(),
        test_support::chat_config(),
    ));
    let halt = HaltSession {
        manager,
        session_id: "no-such-session".to_string(),
    };

    assert!(
        !DelegationHalt::is_switching(&halt).await,
        "a session nobody marked is not switching"
    );
    assert!(
        DelegationHalt::resubscribe(&halt).await.is_none(),
        "a session the manager does not know cannot be followed"
    );
}

/// A delegation a plan run owns builds no wake at all, and a parent that is gone is
/// not an error: the delegation still ended, its result is on the task.
#[tokio::test]
async fn a_run_owned_delegation_builds_no_wake_and_a_gone_parent_is_silent() {
    use crate::chat::manager::{test_support, ChatManager};

    let state = crate::test_helpers::mock_app_state();
    let manager = Arc::new(ChatManager::new_without_memory(
        state.neo4j.clone(),
        state.meili.clone(),
        test_support::chat_config(),
    ));
    let task_id = Uuid::new_v4();

    assert!(
        delegation_wake(
            &DelegationOwner {
                run_id: Some(Uuid::new_v4()),
                parent_session_id: Some(Uuid::new_v4()),
            },
            &manager,
            task_id,
            "une tâche",
        )
        .is_none(),
        "a delegation a plan run owns wakes nobody"
    );

    // A parent that never lived on this instance: the wake fails quietly.
    let wake = delegation_wake(
        &DelegationOwner {
            run_id: None,
            parent_session_id: Some(Uuid::new_v4()),
        },
        &manager,
        task_id,
        "une tâche",
    )
    .expect("a session that delegated is woken");
    wake.notify(&DelegationEnd {
        is_error: true,
        ..Default::default()
    })
    .await;
}

/// Closing a delegation TELLS the session that launched it — the turn it starts is
/// what lets an agent go on by itself instead of waiting for a human message.
#[tokio::test]
async fn closing_a_delegation_wakes_the_session_that_delegated() {
    use crate::chat::manager::{test_support, ChatManager};

    let state = crate::test_helpers::mock_app_state();
    let manager = Arc::new(ChatManager::new_without_memory(
        state.neo4j.clone(),
        state.meili.clone(),
        test_support::chat_config(),
    ));
    let parent = Uuid::new_v4();
    let parent_id = parent.to_string();
    test_support::insert_live_session_without_cli(&manager, &parent_id).await;
    let mut rx = {
        let sessions = manager.active_sessions.read().await;
        sessions[&parent_id].events_tx.subscribe()
    };

    let graph: Arc<dyn crate::neo4j::GraphStore> =
        Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let ae = open_delegation_node();
    graph.create_agent_execution(&ae).await.unwrap();
    let task_id = ae.task_id;
    let wake = delegation_wake(
        &DelegationOwner {
            run_id: None,
            parent_session_id: Some(parent),
        },
        &manager,
        task_id,
        "borne les prédictions",
    )
    .expect("a session that delegated is woken");
    let execution = DelegationExecution::new(ae, graph, None, Some(wake));

    execution
        .close(&DelegationEnd {
            duration_secs: Some(3.0),
            ..Default::default()
        })
        .await;

    // The parent session received the notification (it is what starts its turn).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "the delegation never reached its parent"
        );
        match tokio::time::timeout(remaining, rx.recv()).await {
            Ok(Ok(crate::chat::types::ChatEvent::UserMessage { content }))
            | Ok(Ok(crate::chat::types::ChatEvent::SystemHint { content }))
            | Ok(Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. }))
                if content.contains(&task_id.to_string()) =>
            {
                break;
            }
            Ok(Ok(_)) => continue,
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
            Ok(Err(_)) => panic!("the session's broadcast closed before the notification"),
            Err(_) => continue,
        }
    }
}

/// The whole route: a delegation that OPENS (on the in-process fake provider, no
/// binary) is wired to wake its parent, and does so when its turn ends. The parent
/// is a session a person drives (no plan run owns it), so `waking_parent` keeps it.
#[tokio::test]
async fn a_delegation_that_opens_wakes_its_parent_when_its_turn_ends() {
    use crate::chat::manager::{test_support, ChatManager};
    use crate::neo4j::GraphStore;
    use nexus_claude::agent::{AgentEvent, Cost, CostBasis, StopReason};

    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let project = crate::test_helpers::test_project();
    mock.create_project(&project).await.unwrap();
    let plan = crate::test_helpers::test_plan_for_project(project.id);
    mock.create_plan(&plan).await.unwrap();
    let task = crate::test_helpers::test_task();
    mock.create_task(plan.id, &task).await.unwrap();
    let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
    mock.create_chat_session(&parent).await.unwrap();
    let parent_id = parent.id.to_string();

    let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
    let dyn_graph: Arc<dyn GraphStore> = mock.clone();
    let manager = Arc::new(
        ChatManager::new_without_memory(
            dyn_graph,
            crate::test_helpers::mock_app_state().meili,
            crate::chat::config::ChatConfig {
                provider_path: crate::chat::config::ProviderPath::Agent,
                ..Default::default()
            },
        )
        .with_provider_source(Arc::new(fake.clone())),
    );
    // The parent is live (a child only opens under a live parent) and listened to.
    test_support::insert_live_session_without_cli(&manager, &parent_id).await;
    let mut rx = {
        let sessions = manager.active_sessions.read().await;
        sessions[&parent_id].events_tx.subscribe()
    };
    let state = crate::test_helpers::server_state_with_chat(manager, mock.clone()).await;

    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        crate::chat::envelope::SESSION_ID_HEADER,
        parent_id.parse().unwrap(),
    );
    let req = DelegateTaskRequest {
        cwd: parent.cwd.clone(),
        project_slug: None,
        custom_sections: Vec::new(),
        parent_session_id: None,
        provider: None,
        model: None,
        task_class: None,
        execution_place: None,
    };

    // The child's turn ends once its prompt reached the provider.
    let pusher = fake.clone();
    tokio::spawn(async move {
        while pusher.state.turns_started.lock().unwrap().is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        // Let `listen_delegation_result` subscribe to the child first.
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        pusher.state.push(AgentEvent::Done {
            stop_reason: StopReason::Completed,
            subtype: Some("success".into()),
            is_error: false,
            result_text: Some("done".into()),
            usage: Default::default(),
            cost: Cost {
                usd: Some(0.01),
                basis: CostBasis::Reported,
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

    let response = delegate_task(
        State(state),
        None,
        headers,
        Path((plan.id, task.id)),
        Json(req),
    )
    .await
    .unwrap_or_else(|e| panic!("the delegation opens on the fake provider: {e:?}"));
    let (status, Json(outcome)) = response;
    assert_eq!(status, axum::http::StatusCode::ACCEPTED);
    match outcome {
        DelegateTaskOutcome::Launched(launched) => {
            assert_eq!(launched.task_id, task.id);
            assert!(!launched.session_id.is_empty());
        }
        DelegateTaskOutcome::ConfirmationRequired(_) => {
            panic!("no execution place was asked for: nothing to confirm")
        }
    }

    // The parent receives the end of the delegation: it names the task.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "the end of the delegation never reached the parent"
        );
        match tokio::time::timeout(remaining, rx.recv()).await {
            Ok(Ok(crate::chat::types::ChatEvent::UserMessage { content }))
            | Ok(Ok(crate::chat::types::ChatEvent::SystemHint { content }))
            | Ok(Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. }))
                if content.contains(&task.id.to_string()) =>
            {
                break;
            }
            Ok(Ok(_)) => continue,
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
            Ok(Err(_)) => panic!("the parent's broadcast closed before the notification"),
            Err(_) => continue,
        }
    }
}

/// A turn of the fake provider that ended well, with the cumulative spend it states.
fn a_finished_turn(cost_usd: f64) -> nexus_claude::agent::AgentEvent {
    use nexus_claude::agent::{AgentEvent, Cost, CostBasis, StopReason};
    AgentEvent::Done {
        stop_reason: StopReason::Completed,
        subtype: Some("success".into()),
        is_error: false,
        result_text: Some("done".into()),
        usage: Default::default(),
        cost: Cost {
            usd: Some(cost_usd),
            basis: CostBasis::Reported,
        },
        duration_ms: 5,
        duration_api_ms: None,
        num_turns: 1,
        model: Some("m".into()),
        provider_session_id: Some("p-1".into()),
        structured_output: None,
        error: None,
    }
}

/// A `run_in_background` command the child started and still waits on.
fn a_running_shell_task() -> nexus_claude::agent::BackgroundTask {
    use nexus_claude::agent::{BackgroundTask, BackgroundTaskKind, BackgroundTaskStatus};
    BackgroundTask {
        id: "nt-1".into(),
        kind: BackgroundTaskKind::Shell,
        description: "sleep 30".into(),
        status: BackgroundTaskStatus::Running,
        started_at_ms: Some(1_700_000_000_000),
        tool_call_id: Some("c7".into()),
        parent: None,
        pid: Some(4242),
    }
}

/// Waits until the fake provider opened its `n`-th turn.
async fn wait_for_turns(fake: &crate::chat::agent_runtime::fake::FakeProvider, n: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if fake.state.turns_started.lock().unwrap().len() >= n {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the fake provider never opened turn {n}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// What the parent was told about the delegation within `within`, if anything: the
/// notification names the task.
async fn delegation_told_within(
    rx: &mut tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    within: std::time::Duration,
    task_id: Uuid,
) -> Option<String> {
    let deadline = std::time::Instant::now() + within;
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return None;
        }
        match tokio::time::timeout(remaining, rx.recv()).await {
            Ok(Ok(crate::chat::types::ChatEvent::UserMessage { content }))
            | Ok(Ok(crate::chat::types::ChatEvent::SystemHint { content }))
            | Ok(Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. }))
                if content.contains(&task_id.to_string()) =>
            {
                return Some(content)
            }
            Ok(Ok(_)) => continue,
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
            Ok(Err(_)) => return None,
            Err(_) => return None,
        }
    }
}

/// The rig of a delegation that OPENS on the in-process fake provider: the parent (a
/// session a person drives) is live and listened to, its child runs on the fake, and the
/// fake's queue is what a test pushes that child's events into. Returns the manager, the
/// fake, the parent's events, the delegated task and the child's session id.
#[allow(clippy::type_complexity)]
async fn open_a_delegation_on_the_fake() -> (
    Arc<crate::chat::manager::ChatManager>,
    crate::chat::agent_runtime::fake::FakeProvider,
    tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    Uuid,
    String,
) {
    open_a_delegation_on(crate::chat::agent_runtime::fake::FakeProvider::new()).await
}

/// [`open_a_delegation_on_the_fake`], on a fake provider the test set up beforehand (to
/// refuse the delegation's prompt, for one).
#[allow(clippy::type_complexity)]
async fn open_a_delegation_on(
    fake: crate::chat::agent_runtime::fake::FakeProvider,
) -> (
    Arc<crate::chat::manager::ChatManager>,
    crate::chat::agent_runtime::fake::FakeProvider,
    tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    Uuid,
    String,
) {
    use crate::chat::manager::{test_support, ChatManager};
    use crate::neo4j::GraphStore;

    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let project = crate::test_helpers::test_project();
    mock.create_project(&project).await.unwrap();
    let plan = crate::test_helpers::test_plan_for_project(project.id);
    mock.create_plan(&plan).await.unwrap();
    let task = crate::test_helpers::test_task();
    mock.create_task(plan.id, &task).await.unwrap();
    let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
    mock.create_chat_session(&parent).await.unwrap();
    let parent_id = parent.id.to_string();

    let dyn_graph: Arc<dyn GraphStore> = mock.clone();
    let manager = Arc::new(
        ChatManager::new_without_memory(
            dyn_graph,
            crate::test_helpers::mock_app_state().meili,
            crate::chat::config::ChatConfig {
                provider_path: crate::chat::config::ProviderPath::Agent,
                ..Default::default()
            },
        )
        .with_provider_source(Arc::new(fake.clone())),
    );
    // The parent is live (a child only opens under a live parent) and listened to.
    test_support::insert_live_session_without_cli(&manager, &parent_id).await;
    let rx = {
        let sessions = manager.active_sessions.read().await;
        sessions[&parent_id].events_tx.subscribe()
    };
    let state = crate::test_helpers::server_state_with_chat(manager.clone(), mock.clone()).await;

    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        crate::chat::envelope::SESSION_ID_HEADER,
        parent_id.parse().unwrap(),
    );
    let req = DelegateTaskRequest {
        cwd: parent.cwd.clone(),
        project_slug: None,
        custom_sections: Vec::new(),
        parent_session_id: None,
        provider: None,
        model: None,
        task_class: None,
        execution_place: None,
    };

    let response = delegate_task(
        State(state),
        None,
        headers,
        Path((plan.id, task.id)),
        Json(req),
    )
    .await
    .unwrap_or_else(|e| panic!("the delegation opens on the fake provider: {e:?}"));
    let (status, Json(outcome)) = response;
    assert_eq!(status, axum::http::StatusCode::ACCEPTED);
    let DelegateTaskOutcome::Launched(launched) = outcome else {
        panic!("no execution place was asked for: nothing to confirm")
    };
    (manager, fake, rx, task.id, launched.session_id)
}

/// The rig of the re-delegation tests (#1188 §1b): like [`open_a_delegation_on_the_fake`],
/// but nothing is delegated yet and the plan holds TWO tasks.
#[allow(clippy::type_complexity)]
async fn a_rig_to_delegate_twice() -> (
    Arc<crate::chat::manager::ChatManager>,
    crate::chat::agent_runtime::fake::FakeProvider,
    tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    OrchestratorState,
    axum::http::HeaderMap,
    Uuid,
    [Uuid; 2],
    String,
) {
    use crate::chat::manager::{test_support, ChatManager};
    use crate::neo4j::GraphStore;

    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let project = crate::test_helpers::test_project();
    mock.create_project(&project).await.unwrap();
    let plan = crate::test_helpers::test_plan_for_project(project.id);
    mock.create_plan(&plan).await.unwrap();
    let task_a = crate::test_helpers::test_task();
    let task_b = crate::test_helpers::test_task();
    mock.create_task(plan.id, &task_a).await.unwrap();
    mock.create_task(plan.id, &task_b).await.unwrap();
    let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
    mock.create_chat_session(&parent).await.unwrap();
    let parent_id = parent.id.to_string();
    let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
    let dyn_graph: Arc<dyn GraphStore> = mock.clone();
    let manager = Arc::new(
        ChatManager::new_without_memory(
            dyn_graph,
            crate::test_helpers::mock_app_state().meili,
            crate::chat::config::ChatConfig {
                provider_path: crate::chat::config::ProviderPath::Agent,
                ..Default::default()
            },
        )
        .with_provider_source(Arc::new(fake.clone())),
    );
    test_support::insert_live_session_without_cli(&manager, &parent_id).await;
    let rx = {
        let sessions = manager.active_sessions.read().await;
        sessions[&parent_id].events_tx.subscribe()
    };
    let state = crate::test_helpers::server_state_with_chat(manager.clone(), mock.clone()).await;
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        crate::chat::envelope::SESSION_ID_HEADER,
        parent_id.parse().unwrap(),
    );
    (
        manager,
        fake,
        rx,
        state,
        headers,
        plan.id,
        [task_a.id, task_b.id],
        parent.cwd.clone(),
    )
}

/// Delegates `task` as the rig's parent; the child's session id, or the refusal.
async fn delegate_in_the_rig(
    state: &OrchestratorState,
    headers: &axum::http::HeaderMap,
    plan: Uuid,
    task: Uuid,
    cwd: &str,
) -> Result<String, AppError> {
    let req = DelegateTaskRequest {
        cwd: cwd.to_string(),
        project_slug: None,
        custom_sections: Vec::new(),
        parent_session_id: None,
        provider: None,
        model: None,
        task_class: None,
        execution_place: None,
    };
    let (_, Json(outcome)) = delegate_task(
        State(state.clone()),
        None,
        headers.clone(),
        Path((plan, task)),
        Json(req),
    )
    .await?;
    let DelegateTaskOutcome::Launched(launched) = outcome else {
        panic!("no execution place was asked for")
    };
    Ok(launched.session_id)
}

/// #1188 §1b: a task whose delegation is still in flight is not delegated again (two agents
/// worked one task in one worktree); another task still can be delegated at the same time.
#[tokio::test]
async fn a_task_already_being_delegated_is_refused_but_another_task_is_not() {
    let (_manager, fake, _rx, state, headers, plan, [task_a, task_b], cwd) =
        a_rig_to_delegate_twice().await;

    let first = delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
        .await
        .expect("the first delegation of a task opens");
    wait_for_turns(&fake, 1).await;

    let second = delegate_in_the_rig(&state, &headers, plan, task_a, &cwd).await;
    match second {
        Err(AppError::Conflict(message)) => assert!(
            message.contains(&first),
            "the refusal names the session already on the task: {message}"
        ),
        other => panic!("the same task was delegated twice (#1188 §1b): {other:?}"),
    }

    delegate_in_the_rig(&state, &headers, plan, task_b, &cwd)
        .await
        .expect("a delegation of ANOTHER task in parallel stays allowed");
}

/// Two calls at once: one has the task, and the other is told so, when neither the child nor its execution can be
/// read yet.
#[tokio::test]
async fn a_task_delegated_twice_at_once_has_one_child() {
    let (_manager, fake, _rx, state, headers, plan, [task, _], cwd) =
        a_rig_to_delegate_twice().await;
    let ask = || delegate_in_the_rig(&state, &headers, plan, task, &cwd);
    let refused = match tokio::join!(ask(), ask()) {
        (Ok(_), Err(refused)) | (Err(refused), Ok(_)) => refused,
        other => panic!("one child, and one refusal: {other:?}"),
    };
    assert!(matches!(refused, AppError::Conflict(_)), "{refused:?}");
    wait_for_turns(&fake, 1).await;
}

/// #1188 §1b: a delegation that is over does not block the next attempt (a legitimate retry).
#[tokio::test]
async fn a_task_whose_delegation_is_over_can_be_delegated_again() {
    let (_manager, fake, mut rx, state, headers, plan, [task_a, _], cwd) =
        a_rig_to_delegate_twice().await;

    delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
        .await
        .expect("the first delegation opens");
    wait_for_turns(&fake, 1).await;
    fake.state.push(a_finished_turn(0.01));
    let told = delegation_told_within(&mut rx, std::time::Duration::from_secs(10), task_a)
        .await
        .expect("the end of the delegation never reached the parent");
    assert!(told.contains("status=\"completed\""), "{told}");

    delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
        .await
        .expect("a finished delegation must not block a retry");
}

/// #1188 §1b: an execution left `running` whose session is gone (a dead process) does not
/// block the task: only a child that still works does.
#[tokio::test]
async fn an_execution_whose_session_is_gone_does_not_block_its_task() {
    use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};

    let (_manager, _fake, _rx, state, headers, plan, [task_a, _], cwd) =
        a_rig_to_delegate_twice().await;
    state
        .orchestrator
        .neo4j_arc()
        .create_agent_execution(&AgentExecutionNode {
            id: Uuid::new_v4(),
            run_id: Uuid::nil(),
            task_id: task_a,
            session_id: Some(Uuid::new_v4()),
            started_at: chrono::Utc::now(),
            status: AgentExecutionStatus::Running,
            persona_profile: "delegation".to_string(),
            ..Default::default()
        })
        .await
        .unwrap();

    delegate_in_the_rig(&state, &headers, plan, task_a, &cwd)
        .await
        .expect("a running execution whose session is gone must not block the task");
}

/// #1188 §1: a `Result` closes a TURN, not the delegation. A child that ends its turn
/// while it still waits on a `run_in_background` command is woken again and goes on
/// working; reporting « completed » there made the parent re-delegate the same task into
/// the same worktree, and two agents worked one task at once.
#[tokio::test]
async fn a_delegation_is_not_over_while_its_child_still_has_work() {
    use nexus_claude::agent::AgentEvent;

    let (manager, fake, mut rx, task_id, child) = open_a_delegation_on_the_fake().await;
    wait_for_turns(&fake, 1).await;
    // The child started a background command and ends its turn waiting on it.
    fake.state.push(AgentEvent::BackgroundTasks {
        tasks: vec![a_running_shell_task()],
    });
    fake.state.push(a_finished_turn(0.01));

    assert!(
        delegation_told_within(&mut rx, std::time::Duration::from_millis(2500), task_id)
            .await
            .is_none(),
        "a child that still has a background task running was reported over (#1188 §1)"
    );

    // The task ends, the child is woken and finishes: THIS is the end of the delegation.
    manager
        .send_message(&child, "the task ended, carry on")
        .await
        .unwrap();
    wait_for_turns(&fake, 2).await;
    fake.state
        .push(AgentEvent::BackgroundTasks { tasks: vec![] });
    fake.state.push(a_finished_turn(0.02));

    let told = delegation_told_within(&mut rx, std::time::Duration::from_secs(10), task_id)
        .await
        .expect("the end of the delegation never reached the parent");
    assert!(told.contains("status=\"completed\""), "{told}");
    assert!(
        told.contains("$0.0200"),
        "the spend closed on is the cumulative one, not the first turn's: {told}"
    );
}

/// #1188 §3: a delegated child whose provider process dies is reported FAILED. Its death
/// used to reach nobody — the task stayed `in_progress` and the delegation waited for its
/// delay while the parent believed the work was going on.
#[tokio::test]
async fn a_delegation_whose_child_dies_is_reported_failed() {
    use nexus_claude::agent::{AgentEvent, ProviderError};

    let (_manager, fake, mut rx, task_id, _child) = open_a_delegation_on_the_fake().await;
    wait_for_turns(&fake, 1).await;
    fake.state.push(AgentEvent::Error {
        error: ProviderError::ProcessExited { code: Some(137) },
    });

    let told = delegation_told_within(&mut rx, std::time::Duration::from_secs(10), task_id)
        .await
        .expect("the death of the child never reached the parent");
    assert!(told.contains("status=\"failed\""), "{told}");
    assert!(told.contains("NOT finished"), "{told}");
}

/// The stored execution, once it is no longer `running` (the drop path
/// writes from a spawned task).
async fn closed_execution(
    mock: &crate::neo4j::mock::MockGraphStore,
    id: Uuid,
) -> crate::neo4j::agent_execution::AgentExecutionNode {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    for _ in 0..200 {
        let stored = mock.agent_executions.read().await.get(&id).cloned();
        if let Some(ae) = stored.filter(|ae| ae.status != AgentExecutionStatus::Running) {
            return ae;
        }
        tokio::task::yield_now().await;
    }
    panic!("the delegation's execution is still running");
}

fn delegation_result(
    cost_usd: Option<f64>,
    cost: Option<serde_json::Value>,
    usage: Option<serde_json::Value>,
) -> crate::chat::types::ChatEvent {
    crate::chat::types::ChatEvent::Result {
        session_id: "child".to_string(),
        duration_ms: 1500,
        cost_usd,
        subtype: "success".to_string(),
        is_error: false,
        num_turns: Some(3),
        result_text: None,
        cost,
        usage,
        model: Some("child-model".to_string()),
        stop_reason: None,
        error_code: None,
        error_message: None,
    }
}

/// Runs the delegation listener on `events` (then a closed channel).
async fn listen_to(
    events: Vec<crate::chat::types::ChatEvent>,
    execution: DelegationExecution,
    owner: DelegationOwner,
) {
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    for event in events {
        tx.send(event).unwrap();
    }
    drop(tx);
    let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
        crate::events::EventBus::default(),
    )));
    listen_delegation_result(
        rx,
        Uuid::new_v4(),
        "delegated",
        event_bus,
        None,
        None,
        execution,
        owner,
        crate::runner::DelegationLimits::default(),
        None,
    )
    .await;
}

/// A run of `plan_id` whose executor runs `executor_session`.
fn run_with_executor(plan_id: Uuid, executor_session: Uuid) -> crate::runner::RunnerState {
    let mut state = crate::runner::RunnerState::new(
        Uuid::new_v4(),
        plan_id,
        1,
        crate::runner::models::TriggerSource::Manual,
    );
    let mut agent = crate::runner::models::ActiveAgent::new(Uuid::new_v4(), "exec".into());
    agent.session_id = Some(executor_session);
    state.add_agent(agent);
    state
}

fn reported(usd: f64) -> crate::chat::types::ChatEvent {
    delegation_result(
        Some(usd),
        Some(serde_json::json!({"usd": usd, "basis": "reported"})),
        Some(serde_json::json!({"input_tokens": 100, "output_tokens": 20})),
    )
}

/// B36 (review 1) — a delegation nobody in the run spawned (a manual one,
/// on the same plan) does not touch the run's counters.
#[tokio::test]
async fn a_manual_delegation_during_a_run_does_not_charge_it() {
    let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
    let plan_id = Uuid::new_v4();
    *crate::runner::RUNNER_STATE.write().await = Some(run_with_executor(plan_id, Uuid::new_v4()));
    let (_mock, _id, execution) = delegation_execution().await;

    let owner = DelegationOwner {
        run_id: None,
        parent_session_id: Some(Uuid::new_v4()),
    };
    listen_to(vec![reported(0.5)], execution, owner).await;

    let state = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
    reset_runner_globals().await;
    assert_eq!(state.cost_usd, 0.0, "not the run's spend");
    assert_eq!(state.tokens_used, 0);
}

/// B36 (review 1) — a delegation of an earlier run that ends during the
/// next run (same plan) is not the new run's spend.
#[tokio::test]
async fn a_delegation_of_an_earlier_run_does_not_charge_the_next_one() {
    let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
    let plan_id = Uuid::new_v4();
    *crate::runner::RUNNER_STATE.write().await = Some(run_with_executor(plan_id, Uuid::new_v4()));
    let (_mock, _id, execution) = delegation_execution().await;

    let owner = DelegationOwner {
        run_id: Some(Uuid::new_v4()), // R1, gone
        parent_session_id: Some(Uuid::new_v4()),
    };
    listen_to(vec![reported(0.5)], execution, owner).await;

    let state = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
    reset_runner_globals().await;
    assert_eq!(state.cost_usd, 0.0, "R1's delegation is not R2's spend");
}

/// B36 (review 1, 2) — a delegation spawned by the run's executor adds its
/// real cost AND its tokens (input + output) to the run, even when the
/// executor is gone by the time the delegation ends.
#[tokio::test]
async fn a_delegation_of_the_runs_executor_charges_cost_and_tokens() {
    let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
    let plan_id = Uuid::new_v4();
    let executor = Uuid::new_v4();
    let state = run_with_executor(plan_id, executor);
    let run_id = state.run_id;
    *crate::runner::RUNNER_STATE.write().await = Some(state);
    let (_mock, _id, execution) = delegation_execution().await;

    let owner = DelegationOwner {
        run_id: run_of_session(Some(executor)).await,
        parent_session_id: Some(executor),
    };
    assert_eq!(
        owner.run_id,
        Some(run_id),
        "the executor's run is read at launch"
    );
    // The executor finishes before its child.
    if let Some(state) = crate::runner::RUNNER_STATE.write().await.as_mut() {
        state.active_agents.clear();
    }
    listen_to(vec![reported(0.5)], execution, owner).await;

    let state = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
    reset_runner_globals().await;
    assert_eq!(state.cost_usd, 0.5);
    assert_eq!(state.tokens_used, 120, "input + output tokens of the child");
}

/// B36 (review 3) — the closed execution carries its cost, basis, tokens
/// and model, as the runner's attempts do.
#[tokio::test]
async fn delegation_execution_closed_with_cost_basis_tokens_and_model() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, execution) = delegation_execution().await;

    let result = delegation_result(
        Some(0.25),
        Some(serde_json::json!({"usd": 0.25, "basis": "priced"})),
        Some(serde_json::json!({"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 7})),
    );
    listen_to(vec![result], execution, DelegationOwner::default()).await;

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Completed);
    assert_eq!(stored.cost_usd, 0.25);
    assert_eq!(stored.cost_basis.as_deref(), Some("priced"));
    assert_eq!(stored.tokens_in, Some(100));
    assert_eq!(stored.tokens_out, Some(20));
    assert_eq!(stored.tokens_cache_read, Some(7));
    assert_eq!(stored.model.as_deref(), Some("child-model"));
    assert_eq!(stored.num_turns, Some(3));
    assert!(stored.completed_at.is_some());
}

/// B36 (review 3) — a delegation whose provider stated no price is closed
/// `unknown`, never a `reported` 0 (the aggregates read no basis as a real
/// spend).
#[tokio::test]
async fn a_delegation_without_a_price_is_closed_unknown_not_reported_zero() {
    let (mock, id, execution) = delegation_execution().await;

    listen_to(
        vec![delegation_result(None, None, None)],
        execution,
        DelegationOwner::default(),
    )
    .await;

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
}

/// B36 (review 4) — the channel closes without a `Result` (the cascade
/// closed the child): the execution is closed `failed`, cost unknown.
#[tokio::test]
async fn a_delegation_whose_channel_closes_without_result_is_closed_failed() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, execution) = delegation_execution().await;

    listen_to(vec![], execution, DelegationOwner::default()).await;

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Failed);
    assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
    assert!(stored.completed_at.is_some());
}

/// A live session that delegated, listened to on its own channel, and the open execution
/// of its delegation — the one whose close wakes it (#1272). Returns the parent's channel,
/// the delegated task and the execution.
async fn a_parent_and_its_open_delegation() -> (
    tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    Uuid,
    DelegationExecution,
) {
    use crate::chat::manager::{test_support, ChatManager};
    use crate::neo4j::GraphStore;

    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let graph: Arc<dyn GraphStore> = mock.clone();
    let ae = open_delegation_node();
    graph.create_agent_execution(&ae).await.unwrap();

    let project = crate::test_helpers::test_project();
    mock.create_project(&project).await.unwrap();
    let parent = crate::test_helpers::test_chat_session(Some(&project.slug));
    mock.create_chat_session(&parent).await.unwrap();
    let parent_id = parent.id.to_string();

    let manager = Arc::new(ChatManager::new_without_memory(
        graph.clone(),
        crate::test_helpers::mock_app_state().meili,
        crate::chat::config::ChatConfig::default(),
    ));
    test_support::insert_live_session_without_cli(&manager, &parent_id).await;
    let rx = {
        let sessions = manager.active_sessions.read().await;
        sessions[&parent_id].events_tx.subscribe()
    };

    let task_id = Uuid::new_v4();
    let wake = DelegationWake {
        manager,
        parent_session_id: parent.id,
        task_id,
        task_title: "delegated".to_string(),
    };
    (
        rx,
        task_id,
        DelegationExecution::new(ae, graph, None, Some(wake)),
    )
}

/// What the parent is told about `task_id`: the notification it receives, awaited for
/// ten seconds at most.
async fn what_the_parent_is_told(
    rx: &mut tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    task_id: Uuid,
) -> String {
    let task = task_id.to_string();
    let told = async {
        loop {
            match rx.recv().await {
                Ok(crate::chat::types::ChatEvent::UserMessage { content })
                | Ok(crate::chat::types::ChatEvent::SystemHint { content })
                | Ok(crate::chat::types::ChatEvent::BackgroundOutput { content, .. })
                    if content.contains(&task) =>
                {
                    return content;
                }
                // The wake holds the parent's manager: dropped unfired, it closes this
                // channel, and the parent will never be told.
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    panic!("the parent was never told: the delegation's wake was dropped")
                }
                _ => continue,
            }
        }
    };
    tokio::time::timeout(std::time::Duration::from_secs(10), told)
        .await
        .expect("the parent was never told that the delegation ended")
}

/// Listens to `channel` as the delegation of `task_id`, with nothing else wired.
async fn listen_on(
    channel: tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    task_id: Uuid,
    execution: DelegationExecution,
) {
    listen_delegation_result(
        channel,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        ))),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        None,
    )
    .await;
}

/// #1272 — a channel that closes without any `Result` read (the child gone) ends the
/// delegation `failed` AND wakes the session that delegated.
/// It used to `break`, and the execution's drop closed it `failed` without telling
/// the parent: the parent waited for a notification that never came.
#[tokio::test]
async fn a_delegation_whose_channel_closes_without_result_wakes_its_parent() {
    let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

    // A channel that is closed with nothing in it: no `Result` is ever read.
    let (tx, channel) = tokio::sync::broadcast::channel(16);
    drop(tx);
    listen_on(channel, task_id, execution).await;

    // The parent hears of it, and the notification says the delegation failed.
    let told = what_the_parent_is_told(&mut parent, task_id).await;
    assert!(told.contains("status=\"failed\""), "{told}");
}

/// #1272 — the same end reached through a `Lagged`, which is how a `Result` goes unread:
/// the listener's buffer overflowed, then the channel closed.
#[tokio::test]
async fn a_delegation_whose_channel_closes_after_a_lag_wakes_its_parent() {
    let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

    // Four events in a buffer of two, sent before the listener reads: its first read is a
    // `Lagged`, and the channel is then closed with no `Result` left in it.
    let (tx, channel) = tokio::sync::broadcast::channel(2);
    for _ in 0..4 {
        tx.send(crate::chat::types::ChatEvent::StreamDelta {
            text: "x".into(),
            parent_tool_use_id: None,
            turn_id: None,
            offset: None,
        })
        .unwrap();
    }
    drop(tx);
    listen_on(channel, task_id, execution).await;

    let told = what_the_parent_is_told(&mut parent, task_id).await;
    assert!(told.contains("status=\"failed\""), "{told}");
}

/// The switch statement an in-place provider switch leaves on the channel it replaces.
fn a_provider_switch() -> crate::chat::types::ChatEvent {
    crate::chat::types::ChatEvent::ProviderSwitched {
        session_id: "child".to_string(),
        from_provider: "claude-code".to_string(),
        to_provider: "deepseek".to_string(),
        model: "child-model".to_string(),
        relayed_entries: None,
        omitted_entries: None,
    }
}

/// Listens on `channel` with `halt` as the handle on the child, with nothing else wired.
async fn listen_with(
    channel: tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>,
    task_id: Uuid,
    execution: DelegationExecution,
    halt: Arc<dyn DelegationHalt>,
) {
    listen_delegation_result(
        channel,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        ))),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt),
    )
    .await;
}

/// #1301 — the child's provider is switched IN PLACE: its channel is replaced, and the
/// old one stays open and mute after `provider_switched`. The listener followed the old
/// one for good, never heard the `Result` the child gave on the new one, and the
/// delegation only ended at its delay (stopping a child that had finished long before).
/// It now follows the session onto its new channel and ends `completed`.
#[tokio::test]
async fn a_delegation_follows_its_child_through_an_in_place_provider_switch() {
    let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

    // The old channel: the switch statement, then nothing — and it is NOT closed.
    let (old_tx, old_channel) = tokio::sync::broadcast::channel(16);
    old_tx.send(a_provider_switch()).unwrap();
    // The new channel: where the child's `Result` goes out.
    let (new_tx, new_channel) = tokio::sync::broadcast::channel(16);
    new_tx
        .send(delegation_result(Some(0.01), None, None))
        .unwrap();
    let halt = Arc::new(HaltRecorder::moved_to(new_channel));

    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        listen_with(old_channel, task_id, execution, halt),
    )
    .await
    .expect("the delegation never heard the child's Result: it stayed on the replaced channel");

    let told = what_the_parent_is_told(&mut parent, task_id).await;
    assert!(told.contains("status=\"completed\""), "{told}");
    drop(old_tx);
}

/// #1301 — a switch that kept the channel is not a move: what is already queued on the
/// receiver, a `Result` among it, must not be dropped by following it.
#[tokio::test]
async fn a_provider_switch_that_kept_the_channel_loses_nothing_queued() {
    let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;

    let (tx, channel) = tokio::sync::broadcast::channel(16);
    tx.send(a_provider_switch()).unwrap();
    tx.send(delegation_result(Some(0.01), None, None)).unwrap();
    // A receiver of the SAME channel, positioned at its tail, after the two events above.
    // `ChatManager::subscribe` always returns the new channel after a real in-place
    // switch, so production does not reach this case; the guard exists for a
    // `provider_switched` read on a channel that was not replaced, and swapping the
    // listener's receiver there would lose the `Result` queued on the first one.
    let same = tx.subscribe();
    let halt = Arc::new(HaltRecorder::moved_to(same));

    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        listen_with(channel, task_id, execution, halt),
    )
    .await
    .expect("the Result queued behind the switch statement was dropped");

    let told = what_the_parent_is_told(&mut parent, task_id).await;
    assert!(told.contains("status=\"completed\""), "{told}");
    drop(tx);
}

/// The `Result` the agent runtime gives for a turn that was interrupted from outside
/// (`agent_runtime.rs`: `subtype` and `stop_reason` both `interrupted`, not an error).
fn interrupted_result(cost_usd: Option<f64>) -> crate::chat::types::ChatEvent {
    let mut result = delegation_result(cost_usd, None, None);
    if let crate::chat::types::ChatEvent::Result {
        subtype,
        stop_reason,
        ..
    } = &mut result
    {
        *subtype = "interrupted".to_string();
        *stop_reason = Some("interrupted".to_string());
    }
    result
}

/// #1301, review F2 — the child is switched while a turn RUNS. The switch cuts that turn
/// first (`settle_cut_turn`): its `Result { stop_reason: "interrupted" }` goes out on the
/// old channel ahead of `provider_switched`, and the listener took it for the child's end:
/// the parent read `completed` on a partial answer while the child went on, on the new
/// provider, with the same message — two agents on one task. While the session is marked
/// as switching, the cut turn is held, the switch is followed, and the delegation ends on
/// the `Result` the new provider gives.
#[tokio::test]
async fn a_delegation_whose_child_is_switched_mid_turn_ends_on_the_new_providers_result() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, task_id, execution) = delegation_of_a_task().await;

    let (old_tx, old_channel) = tokio::sync::broadcast::channel(16);
    old_tx.send(interrupted_result(Some(0.01))).unwrap();
    old_tx.send(a_provider_switch()).unwrap();
    let (new_tx, new_channel) = tokio::sync::broadcast::channel(16);
    new_tx
        .send(delegation_result(Some(0.02), None, None))
        .unwrap();
    let halt = Arc::new(HaltRecorder::moved_to(new_channel).switching());

    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        listen_with(old_channel, task_id, execution, halt),
    )
    .await
    .expect("the delegation did not end on the new provider's Result");

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Completed);
    assert_eq!(
        stored.cost_usd, 0.02,
        "the delegation was closed on the cut turn, not on the child's real end"
    );
    drop(old_tx);
    drop(new_tx);
}

/// #1301, review F2 — the switch that cut the turn never reaches this channel (the reopen
/// failed and the old provider was restored, or the switch ended with the child idle):
/// once the session is no longer switching and the child has no work, the held turn is
/// the end, as it was before the switch was known. A regression guard for the fallback,
/// not a red-without test: without the change the outcome is the same, reached at once.
#[tokio::test(start_paused = true)]
async fn a_cut_turn_whose_switch_never_reaches_the_listener_ends_the_delegation() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, task_id, execution) = delegation_of_a_task().await;

    let (tx, channel) = tokio::sync::broadcast::channel(16);
    tx.send(interrupted_result(Some(0.01))).unwrap();
    let halt = Arc::new(HaltRecorder::default().switching());
    let rolled_back = halt.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
        rolled_back.switch_over();
    });

    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        listen_with(channel, task_id, execution, halt),
    )
    .await
    .expect("the delegation did not close on the cut turn once the switch was over");

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Completed);
    assert_eq!(stored.cost_usd, 0.01);
    drop(tx);
}

/// #1301, review F1 — the child's `Result` went out on the new channel BEFORE the listener
/// subscribed to it. Unlike a `Lagged`, nothing follows a `Result`: the listener would
/// hear nothing until the delegation's delay (3 h by default), then interrupt a child that
/// finished long before. Found idle and silent for the grace after the switch, the child
/// has ended unseen: the delegation closes `failed` now, and the parent decides.
#[tokio::test(start_paused = true)]
async fn a_child_whose_end_went_out_before_it_was_followed_ends_failed_not_at_the_delay() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, task_id, execution) = delegation_of_a_task().await;

    let (old_tx, old_channel) = tokio::sync::broadcast::channel(16);
    old_tx.send(a_provider_switch()).unwrap();
    let (new_tx, _) = tokio::sync::broadcast::channel::<crate::chat::types::ChatEvent>(16);
    // Sent with no subscriber yet: a receiver made afterwards never sees it.
    let _ = new_tx.send(delegation_result(Some(0.02), None, None));
    let new_channel = new_tx.subscribe();
    let halt = Arc::new(HaltRecorder::moved_to(new_channel));

    tokio::time::timeout(
        std::time::Duration::from_secs(120),
        listen_with(old_channel, task_id, execution, halt),
    )
    .await
    .expect("the delegation waited for its delay although its child had ended");

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Failed);
    drop(old_tx);
    drop(new_tx);
}

/// #1301 — a provider switch with no handle on the child cannot be followed: the
/// listener keeps the channel it has, the switch is reported unfollowed, and
/// `delegation_switching`'s `None` says no switch is held against the child's end.
#[tokio::test]
async fn a_provider_switch_with_no_handle_cannot_be_followed() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, task_id, execution) = delegation_of_a_task().await;

    let (tx, channel) = tokio::sync::broadcast::channel(16);
    tx.send(a_provider_switch()).unwrap();
    tx.send(interrupted_result(Some(0.01))).unwrap();

    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        listen_delegation_result(
            channel,
            task_id,
            "delegated",
            std::sync::Arc::new(crate::events::HybridEmitter::new(std::sync::Arc::new(
                crate::events::EventBus::default(),
            ))),
            None,
            None,
            execution,
            DelegationOwner::default(),
            crate::runner::DelegationLimits::default(),
            None,
        ),
    )
    .await
    .expect("the delegation did not end");

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Completed);
    drop(tx);
}

/// The `DelegationHalt` defaults: without a real handle, `resubscribe` gives nothing and
/// `is_switching` reports no switch. Exercised directly — the test double overrides both,
/// which would otherwise leave these lines uncovered.
#[tokio::test]
async fn the_delegation_halt_defaults_give_nothing_and_no_switch() {
    struct Bare;
    #[async_trait::async_trait]
    impl DelegationHalt for Bare {
        async fn interrupt(&self) {}
        async fn is_working(&self) -> bool {
            false
        }
        async fn is_turn_running(&self) -> bool {
            false
        }
        async fn close(&self) {}
    }
    let bare: std::sync::Arc<dyn DelegationHalt> = std::sync::Arc::new(Bare);
    assert!(bare.resubscribe().await.is_none());
    assert!(!bare.is_switching().await);
}

/// #1272 — a delegation nobody could listen to (its prompt was refused, its channel
/// could not be subscribed) is not left to its drop either: it is closed `failed`, the
/// session that delegated is woken, and the `delegation_failed` that pairs with
/// `delegation_started` is emitted.
#[tokio::test]
async fn a_delegation_that_could_not_be_listened_to_wakes_its_parent() {
    let (mut parent, task_id, execution) = a_parent_and_its_open_delegation().await;
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();

    conclude_delegation(
        None,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        None,
    )
    .await;

    let told = what_the_parent_is_told(&mut parent, task_id).await;
    assert!(told.contains("status=\"failed\""), "{told}");
    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_failed", "{event}");
}

/// #1272, the whole route — a delegation whose prompt the provider refuses is not left
/// to its drop: `launch_delegation` closes it through `conclude_delegation`, and the
/// session that delegated is woken and told it failed.
#[tokio::test]
async fn a_delegation_whose_prompt_is_refused_wakes_its_parent() {
    let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
    // The child's session opens with no message: the delegation's prompt is its first
    // turn, and the only provider refuses it (no retry, no fallback).
    *fake.state.fail_next_turn.lock().unwrap() =
        Some(nexus_claude::agent::ProviderError::Unauthorized);

    let (_manager, fake, mut parent, task_id, _child) = open_a_delegation_on(fake).await;

    let told = what_the_parent_is_told(&mut parent, task_id).await;
    assert!(told.contains("status=\"failed\""), "{told}");
    assert!(
        fake.state.turns_started.lock().unwrap().is_empty(),
        "the refused prompt never started a turn"
    );
}

/// #1272 — a delegation closed unheard does not sweep the agent worktrees of the
/// repository: its child produced nothing, and the sweep removes every agent worktree
/// with no new commit — here, the one a sibling is still working in.
#[tokio::test]
async fn a_delegation_that_could_not_be_listened_to_leaves_agent_worktrees_alone() {
    let repo = tempfile::tempdir().unwrap();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .args([
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.invalid",
            ])
            .args(args)
            .current_dir(repo.path())
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?} failed");
    };
    git(&["init", "-q", "-b", "main"]);
    git(&["commit", "-q", "--allow-empty", "-m", "root"]);
    git(&[
        "worktree",
        "add",
        "-q",
        ".claude/worktrees/agent-sibling",
        "-b",
        "agent-sibling",
    ]);
    let sibling = repo.path().join(".claude/worktrees/agent-sibling");
    assert!(sibling.exists());

    let (_parent, task_id, execution) = a_parent_and_its_open_delegation().await;
    conclude_delegation(
        None,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        ))),
        Some(repo.path().to_string_lossy().into_owned()),
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        None,
    )
    .await;

    assert!(
        sibling.exists(),
        "a delegation that never ran removed a sibling's worktree"
    );
}

/// B36 (review 4) — the delegation's delay (the runner's default, PYSR-3) expires
/// with no halt wired: the execution is closed `timeout` (it was `failed` under the old
/// hidden 1 h net).
#[tokio::test(start_paused = true)]
async fn a_delegation_past_its_default_delay_is_closed_timeout() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, execution) = delegation_execution().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
        crate::events::EventBus::default(),
    )));

    listen_delegation_result(
        rx,
        Uuid::new_v4(),
        "delegated",
        event_bus,
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        None,
    )
    .await;
    drop(tx);

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Timeout);
}

/// A `DelegationHalt` that records what it was asked (`interrupted`, `closed`) and, when
/// it holds the child's channel, answers the interrupt with the `Result` an interrupted
/// turn gives.
///
/// Its child has nothing left to do unless the test says so ([`Self::still_working`]),
/// which is what a `Result` in the middle of a session looks like (#1188 §1).
#[derive(Default)]
struct HaltRecorder {
    interrupted: std::sync::atomic::AtomicBool,
    closed: std::sync::atomic::AtomicBool,
    /// Whether the child still has work — a background task, a turn still open.
    working: std::sync::atomic::AtomicBool,
    /// Whether a turn runs (a new turn began after a finished one).
    turn_running: std::sync::atomic::AtomicBool,
    /// How many times the listener asked: a test waits for the question, then answers it.
    work_checks: std::sync::atomic::AtomicUsize,
    on_interrupt:
        std::sync::Mutex<Option<tokio::sync::broadcast::Sender<crate::chat::types::ChatEvent>>>,
    result: std::sync::Mutex<Option<crate::chat::types::ChatEvent>>,
    /// The channel an in-place provider switch moved the child onto (#1301): what
    /// `resubscribe` hands back, once.
    moved_to:
        std::sync::Mutex<Option<tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>>>,
    /// Whether the child's provider is being switched in place (#1301).
    switching: std::sync::atomic::AtomicBool,
}

impl HaltRecorder {
    /// The child's provider is being switched in place, until [`Self::switch_over`].
    fn switching(self) -> Self {
        self.switching
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self
    }
    /// The switch is over (it reached its end, or was rolled back).
    fn switch_over(&self) {
        self.switching
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }
    /// The child's channel is replaced by `channel` when its provider is switched.
    fn moved_to(channel: tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>) -> Self {
        Self {
            moved_to: std::sync::Mutex::new(Some(channel)),
            ..Default::default()
        }
    }
    fn answering(
        tx: tokio::sync::broadcast::Sender<crate::chat::types::ChatEvent>,
        result: crate::chat::types::ChatEvent,
    ) -> Self {
        Self {
            on_interrupt: std::sync::Mutex::new(Some(tx)),
            result: std::sync::Mutex::new(Some(result)),
            ..Default::default()
        }
    }
    /// The child still has work until the test says otherwise ([`Self::stopped_working`]).
    fn still_working(self) -> Self {
        self.working
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self
    }
    /// A new turn is running (the child was woken by its background work).
    fn in_a_turn(self) -> Self {
        self.turn_running
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self
    }
    /// The work the child was waiting on is over: the next turn is its last.
    fn stopped_working(&self) {
        self.working
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }
    fn interrupted(&self) -> bool {
        self.interrupted.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl DelegationHalt for HaltRecorder {
    async fn resubscribe(
        &self,
    ) -> Option<tokio::sync::broadcast::Receiver<crate::chat::types::ChatEvent>> {
        self.moved_to.lock().unwrap().take()
    }
    async fn is_switching(&self) -> bool {
        self.switching.load(std::sync::atomic::Ordering::SeqCst)
    }
    async fn is_turn_running(&self) -> bool {
        self.turn_running.load(std::sync::atomic::Ordering::SeqCst)
    }
    async fn is_working(&self) -> bool {
        self.work_checks
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.working.load(std::sync::atomic::Ordering::SeqCst)
    }
    async fn interrupt(&self) {
        self.interrupted
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let tx = self.on_interrupt.lock().unwrap().take();
        let result = self.result.lock().unwrap().take();
        if let (Some(tx), Some(result)) = (tx, result) {
            let _ = tx.send(result);
        }
    }
    async fn close(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A store holding one task and one open delegation execution of it.
async fn delegation_of_a_task() -> (
    Arc<crate::neo4j::mock::MockGraphStore>,
    Uuid,
    Uuid,
    DelegationExecution,
) {
    use crate::neo4j::GraphStore;
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let graph: Arc<dyn GraphStore> = mock.clone();
    let mut task = crate::test_helpers::test_task();
    task.status = crate::neo4j::models::TaskStatus::InProgress;
    graph.create_task(Uuid::new_v4(), &task).await.unwrap();
    let mut ae = open_delegation_node();
    ae.task_id = task.id;
    graph.create_agent_execution(&ae).await.unwrap();
    let id = ae.id;
    (
        mock,
        id,
        task.id,
        DelegationExecution::new(ae, graph, None, None),
    )
}

/// The `delegation_completed` / `delegation_failed` event the bus received, if any.
fn delegation_event(
    events: &mut tokio::sync::broadcast::Receiver<crate::events::CrudEvent>,
) -> Option<serde_json::Value> {
    while let Ok(event) = events.try_recv() {
        let name = event.payload["event"].as_str().unwrap_or("");
        if name == "delegation_completed" || name == "delegation_failed" {
            return Some(event.payload);
        }
    }
    None
}

/// #1239 — with the REAL `ChatManager` (not `HaltRecorder`): a child that finished a
/// turn (while a background task of it still runs) and began a NEW turn, whose CLI then
/// dies. The death reaches the listener as the `SessionError` the out-of-band listener
/// publishes (`emit_subprocess_death`); while the new turn's own stream is closing on the
/// same dead output. The delegation is `failed`: the dead turn's work is not a success.
/// Since #1239 the verdict does not depend on `is_session_streaming` at the read (the
/// runtime resets it in `next_queued`/`drive` with no synchronisation with the death's
/// emission): the `StreamingStatus { true }` of T2 on the channel, before the
/// `SessionError`, is what says a new turn began.
#[tokio::test]
async fn a_child_whose_cli_dies_in_a_new_turn_fails_its_delegation_with_the_real_manager() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    use crate::neo4j::GraphStore;
    use nexus_claude::Message;

    let (mock, id, task_id, execution) = delegation_of_a_task().await;
    let graph: Arc<dyn GraphStore> = mock.clone();
    let search = Arc::new(crate::meilisearch::mock::MockSearchStore::new());
    let manager = Arc::new(crate::chat::ChatManager::new_without_memory(
        graph,
        search,
        crate::chat::manager::test_support::chat_config(),
    ));
    let sid = Uuid::new_v4().to_string();
    let cli = crate::chat::manager::test_support::insert_dying_cli_session(&manager, &sid).await;
    // The child waits on a background task of its own, so a `Result` is a turn's end.
    crate::chat::manager::test_support::set_cli_background_tasks(&manager, &sid, 1).await;
    let rx = manager.subscribe(&sid).await.unwrap();
    // What the manager says at the instant the `SessionError` is published.
    let mut probe = manager.subscribe(&sid).await.unwrap();
    let probe_manager = manager.clone();
    let probe_sid = sid.clone();
    let streaming_at_death = tokio::spawn(async move {
        loop {
            if let Ok(crate::chat::types::ChatEvent::SessionError { .. }) = probe.recv().await {
                return probe_manager.is_session_streaming(&probe_sid).await;
            }
        }
    });

    let result = || Message::Result {
        subtype: "success".into(),
        duration_ms: 1,
        duration_api_ms: 1,
        is_error: false,
        num_turns: 1,
        session_id: "cli-1".into(),
        total_cost_usd: Some(0.1),
        usage: None,
        result: None,
        structured_output: None,
    };
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    let halt = Arc::new(HaltSession {
        manager: manager.clone(),
        session_id: sid.clone(),
    });
    let listener = tokio::spawn(listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt),
    ));

    // T1 runs and ends: the listener keeps the finished turn, the child still has work.
    manager.send_message(&sid, "t1").await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    cli.say(result());
    wait_until(|| async { !manager.is_session_streaming(&sid).await }).await;
    // T2 begins, and the CLI dies in it.
    manager.send_message(&sid, "t2").await.unwrap();
    wait_until(|| async { manager.is_session_streaming(&sid).await }).await;
    cli.die();

    let stop = tokio::time::timeout(std::time::Duration::from_secs(15), listener)
        .await
        .expect("the delegation ends")
        .unwrap();
    let streaming = streaming_at_death.await.unwrap();

    let stored = closed_execution(&mock, id).await;
    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(
        stored.status,
        AgentExecutionStatus::Failed,
        "stop={stop:?} streaming_at_death={streaming} event={event}"
    );
    assert_eq!(event["event"], "delegation_failed");
}

/// Polls `condition` for up to 10 s.
async fn wait_until<F, Fut>(condition: F)
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    for _ in 0..200 {
        if condition().await {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("the condition never held");
}

/// PYSR-3b — a delegation stopped by its DELAY goes through the same closure as one that
/// ends on its own: the event is emitted, what the interrupted turn spent is the run's,
/// the execution carries that cost, the task is marked with the reason (the StopReason's
/// name first), and the child is closed with its descendants. Red before: the delay path
/// only halted the child and closed the execution (no event, no cost, task untouched).
#[tokio::test(start_paused = true)]
async fn a_delegation_stopped_by_its_delay_goes_through_the_normal_closure() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
    let executor = Uuid::new_v4();
    let state = run_with_executor(Uuid::new_v4(), executor);
    let run_id = state.run_id;
    *crate::runner::RUNNER_STATE.write().await = Some(state);
    let (mock, id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::answering(tx.clone(), reported(0.7)));
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    let event_bus = Arc::new(crate::events::HybridEmitter::new(bus));

    let stop = listen_delegation_result(
        rx,
        task_id,
        "delegated",
        event_bus,
        None,
        None,
        execution,
        DelegationOwner {
            run_id: Some(run_id),
            parent_session_id: Some(executor),
        },
        crate::runner::DelegationLimits {
            timeout_secs: 90,
            ..Default::default()
        },
        Some(halt.clone()),
    )
    .await;
    drop(tx);
    let run = crate::runner::RUNNER_STATE.read().await.clone().unwrap();
    reset_runner_globals().await;

    assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
    assert!(halt.interrupted(), "the child's turn is interrupted");
    assert!(halt.closed(), "the child is closed (with its descendants)");
    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Timeout);
    assert_eq!(stored.cost_usd, 0.7, "what the interrupted turn spent");
    assert_eq!(run.cost_usd, 0.7, "the delegation's spend is its run's");
    let task = mock.get_task(task_id).await.unwrap().unwrap();
    assert_eq!(task.status, crate::neo4j::models::TaskStatus::Interrupted);
    let reason = task.interrupted_reason.unwrap_or_default();
    assert!(reason.starts_with("interrupted:"), "{reason}");
    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_failed");
    assert_eq!(event["stop_reason"], "interrupted");
    assert_eq!(event["cost_usd"], 0.7);
}

/// PYSR-3b — the interrupted turn never answers: the closure still runs, at an `unknown`
/// cost (never a `reported` 0).
#[tokio::test(start_paused = true)]
async fn a_delegation_stopped_by_its_delay_without_a_last_result_is_closed_unknown() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::default());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();

    listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits {
            timeout_secs: 90,
            ..Default::default()
        },
        Some(halt.clone()),
    )
    .await;
    drop(tx);

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Timeout);
    assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
    assert!(halt.closed());
    let task = mock.get_task(task_id).await.unwrap().unwrap();
    assert_eq!(task.status, crate::neo4j::models::TaskStatus::Interrupted);
    assert!(delegation_event(&mut events).is_some());
}

/// PYSR-3b — a delegation stopped by its BUDGET: same closure — its task says why
/// (`budget_exceeded: ...`), and the child is closed with its descendants (before, the
/// budget stop left the child open and the task untouched).
#[tokio::test]
async fn a_delegation_stopped_by_its_budget_marks_its_task_and_closes_its_tree() {
    let (mock, _id, task_id, execution) = delegation_of_a_task().await;
    let over = crate::runner::DelegationLimits::default().max_cost_usd + 1.0;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    tx.send(reported(over)).unwrap();
    let halt = Arc::new(HaltRecorder::default());

    let stop = listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        ))),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt.clone()),
    )
    .await;

    assert_eq!(stop, Some(nexus_claude::agent::StopReason::BudgetExceeded));
    assert!(halt.closed(), "a budget stop closes the child's tree");
    assert!(!halt.interrupted(), "its turn already ended");
    let task = mock.get_task(task_id).await.unwrap().unwrap();
    assert_eq!(task.status, crate::neo4j::models::TaskStatus::Interrupted);
    let reason = task.interrupted_reason.unwrap_or_default();
    assert!(reason.starts_with("budget_exceeded:"), "{reason}");
}

/// PYSR-3b — a delegation that ends on its own is not stopped: its task is left to the
/// agent, and its session to its owner.
#[tokio::test]
async fn a_delegation_that_ends_on_its_own_is_not_stopped() {
    let (mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    tx.send(reported(0.5)).unwrap();
    let halt = Arc::new(HaltRecorder::default());

    let stop = listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        ))),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt.clone()),
    )
    .await;

    assert_eq!(stop, None);
    assert!(!halt.closed() && !halt.interrupted());
    let task = mock.get_task(task_id).await.unwrap().unwrap();
    assert_eq!(task.status, crate::neo4j::models::TaskStatus::InProgress);
}

/// #1188 §1 — a `Result` that arrives while the child still has work closes a TURN, not
/// the delegation: the listener keeps waiting, and what it closes on is the CUMULATIVE
/// spend of the LAST turn (the parent used to be told « completed » on the first one and
/// re-delegated the same task, so two agents worked one task in one worktree).
#[tokio::test]
async fn a_result_while_the_child_still_works_closes_a_turn_not_the_delegation() {
    let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::default().still_working());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();

    let listening = tokio::spawn({
        let halt = halt.clone();
        let event_bus = Arc::new(crate::events::HybridEmitter::new(bus));
        async move {
            listen_delegation_result(
                rx,
                task_id,
                "delegated",
                event_bus,
                None,
                None,
                execution,
                DelegationOwner::default(),
                crate::runner::DelegationLimits::default(),
                Some(halt),
            )
            .await
        }
    });

    // The first `Result` reached the listener, which asked whether the child still works.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while halt.work_checks.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the listener never asked whether the child still works"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert!(
        delegation_event(&mut events).is_none(),
        "a turn's `Result` was reported as the end of the delegation (#1188 §1)"
    );

    // The command the child waited on is over; its last turn states the total spent.
    halt.stopped_working();
    tx.send(reported(0.9)).unwrap();

    let stop = listening.await.unwrap();
    assert_eq!(stop, None, "the delegation ended on its own");
    assert!(!halt.closed() && !halt.interrupted());
    let event = delegation_event(&mut events).expect("the end of the delegation is emitted");
    assert_eq!(event["event"], "delegation_completed");
    assert_eq!(
        event["cost_usd"], 0.9,
        "the delegation closes on the last turn's cumulative spend: {event}"
    );
}

/// #1188 — the delay expires while the child, its turn ended, only waits on background
/// work: no turn is running, so the interrupt gives no `Result`. The delegation closes on
/// the finished turn (completed, its spend), at once. Red before: the listener waited the
/// whole `INTERRUPT_RESULT_GRACE` for a `Result` that never comes, then closed `failed`
/// at an unknown cost.
#[tokio::test(start_paused = true)]
async fn a_delay_after_a_finished_turn_closes_on_that_turn() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::default().still_working());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    let start = tokio::time::Instant::now();

    let stop = listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits {
            timeout_secs: 90,
            ..Default::default()
        },
        Some(halt.clone()),
    )
    .await;
    let waited = start.elapsed();
    drop(tx);

    assert!(halt.interrupted(), "the background work is stopped");
    assert!(halt.closed(), "the child is closed, with what it spawned");
    assert_eq!(stop, None, "the finished turn is the delegation's end");
    assert!(
        waited < std::time::Duration::from_secs(90) + INTERRUPT_RESULT_GRACE,
        "no grace is waited for a `Result` no turn will give: {waited:?}"
    );
    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Completed);
    assert_eq!(stored.cost_usd, 0.4, "the finished turn's spend");
    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_completed");
    assert_eq!(event["cost_usd"], 0.4);
}

/// #1188 §3 — the child's session dies AFTER a finished turn (it only waited on
/// background work): the work it did stands, the delegation closes on that turn,
/// completed. Red before: any `SessionError` closed the delegation `failed`.
#[tokio::test]
async fn a_session_error_after_a_finished_turn_closes_on_that_turn() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::default().still_working());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    tx.send(crate::chat::types::ChatEvent::SessionError {
        reason: "subprocess_exited".to_string(),
        message: "the provider process exited".to_string(),
        received_at: chrono::Utc::now(),
    })
    .unwrap();

    let stop = listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt.clone()),
    )
    .await;
    drop(tx);

    assert_eq!(stop, None);
    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Completed);
    assert_eq!(stored.cost_usd, 0.4, "the finished turn's spend");
    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_completed");
    assert_eq!(event["cost_usd"], 0.4);
}

/// #1188 — T1 ended, the background work finished, the child woke and T2 RUNS when the
/// delay expires: T2 is interrupted and its `Result` read (its cumulative spend), the
/// delegation closes `Interrupted`, the child closed. Red before: the listener closed
/// `completed` on T1's spend and dropped T2's.
#[tokio::test(start_paused = true)]
async fn a_delay_during_a_new_turn_reads_that_turns_result() {
    let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::answering(tx.clone(), reported(0.9)).in_a_turn());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    halt.working
        .store(true, std::sync::atomic::Ordering::SeqCst);

    let stop = listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits {
            timeout_secs: 90,
            ..Default::default()
        },
        Some(halt.clone()),
    )
    .await;
    drop(tx);

    assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
    assert!(halt.interrupted() && halt.closed());
    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_failed");
    assert_eq!(
        event["cost_usd"], 0.9,
        "T2's cumulative spend is read, not T1's: {event}"
    );
}

/// #1188 — the child's session dies while a NEW turn runs, after a finished one: that
/// turn's death is a failure, not a success on T1. Red before: `completed` at T1's spend.
#[tokio::test]
async fn a_session_error_during_a_new_turn_fails_the_delegation() {
    let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::default().still_working().in_a_turn());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    tx.send(crate::chat::types::ChatEvent::SessionError {
        reason: "subprocess_exited".to_string(),
        message: "the provider process exited".to_string(),
        received_at: chrono::Utc::now(),
    })
    .unwrap();

    listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt.clone()),
    )
    .await;
    drop(tx);

    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_failed", "{event}");
}

/// #1239 — the DANGEROUS ORDER, forced: T1 ended, T2 began (`StreamingStatus { true }` on
/// the channel), and the runtime's streaming flag is ALREADY back to `false` (the halt says
/// « no turn ») when the `SessionError` is read. The order of the events decides, not the
/// flag: the delegation is `failed`. Red before: `completed` on T1's answer.
#[tokio::test]
async fn a_session_error_after_a_new_turn_began_fails_even_if_the_flag_is_already_reset() {
    let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    // Working (so T1's `Result` is a turn's end), no turn running at the read.
    let halt = Arc::new(HaltRecorder::default().still_working());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    tx.send(crate::chat::types::ChatEvent::StreamingStatus { is_streaming: true })
        .unwrap();
    tx.send(crate::chat::types::ChatEvent::SessionError {
        reason: "subprocess_exited".to_string(),
        message: "the provider process exited".to_string(),
        received_at: chrono::Utc::now(),
    })
    .unwrap();

    listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt.clone()),
    )
    .await;
    drop(tx);

    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_failed", "{event}");
    assert!(halt.closed(), "the dead child is closed");
}

/// #1239 — a turn that began and ENDED (`StreamingStatus { false }`) before the death is
/// not a running one: the delegation closes on T1's last `Result`, as before.
#[tokio::test]
async fn a_session_error_after_the_new_turn_ended_closes_on_the_last_result() {
    let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::default().still_working());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    tx.send(crate::chat::types::ChatEvent::StreamingStatus { is_streaming: true })
        .unwrap();
    tx.send(reported(0.6)).unwrap();
    tx.send(crate::chat::types::ChatEvent::StreamingStatus {
        is_streaming: false,
    })
    .unwrap();
    tx.send(crate::chat::types::ChatEvent::SessionError {
        reason: "subprocess_exited".to_string(),
        message: "the provider process exited".to_string(),
        received_at: chrono::Utc::now(),
    })
    .unwrap();
    halt.working
        .store(true, std::sync::atomic::Ordering::SeqCst);

    listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt.clone()),
    )
    .await;
    drop(tx);

    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_completed", "{event}");
    assert_eq!(event["cost_usd"], 0.6, "{event}");
}

/// #1239 — the same order for the DELAY: a new turn began (seen on the channel) while the
/// streaming flag already reads `false`: the turn is interrupted and its `Result` read
/// (`Interrupted`, T2's spend), not closed `completed` on T1. Red before: `completed`.
#[tokio::test(start_paused = true)]
async fn a_delay_after_a_new_turn_began_interrupts_even_if_the_flag_is_already_reset() {
    let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halt = Arc::new(HaltRecorder::answering(tx.clone(), reported(0.9)).still_working());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    tx.send(crate::chat::types::ChatEvent::StreamingStatus { is_streaming: true })
        .unwrap();

    let stop = listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits {
            timeout_secs: 90,
            ..Default::default()
        },
        Some(halt.clone()),
    )
    .await;
    drop(tx);

    assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["cost_usd"], 0.9, "{event}");
}

/// #1239 — a `Lagged` broadcast may have swallowed the start of a turn: the death is then
/// read the prudent way (`failed`).
#[tokio::test]
async fn a_session_error_after_a_lag_fails_the_delegation() {
    let (_mock, _id, task_id, execution) = delegation_of_a_task().await;
    let (tx, rx) = tokio::sync::broadcast::channel(2);
    let halt = Arc::new(HaltRecorder::default().still_working());
    let bus = Arc::new(crate::events::EventBus::default());
    let mut events = bus.subscribe();
    tx.send(reported(0.4)).unwrap();
    let listener = tokio::spawn(listen_delegation_result(
        rx,
        task_id,
        "delegated",
        Arc::new(crate::events::HybridEmitter::new(bus)),
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        Some(halt.clone()),
    ));
    // The listener kept T1's `Result` (it asked whether the child works).
    wait_until(|| async { halt.work_checks.load(std::sync::atomic::Ordering::SeqCst) > 0 }).await;
    // The buffer overflows with the listener not reading: it lags, losing the start of
    // a turn, then reads the death.
    for _ in 0..4 {
        tx.send(crate::chat::types::ChatEvent::StreamDelta {
            text: "x".into(),
            parent_tool_use_id: None,
            turn_id: None,
            offset: None,
        })
        .unwrap();
    }
    tx.send(crate::chat::types::ChatEvent::SessionError {
        reason: "subprocess_exited".to_string(),
        message: "the provider process exited".to_string(),
        received_at: chrono::Utc::now(),
    })
    .unwrap();
    listener.await.unwrap();
    drop(tx);

    let event = delegation_event(&mut events).expect("the delegation's end is emitted");
    assert_eq!(event["event"], "delegation_failed", "{event}");
}

/// PYSR-3b — the halt of a delegation closes the child AND what the child spawned (a
/// sub-agent of its own): before, it used `close_session`, which left the grandchild live.
#[tokio::test]
async fn halting_a_delegation_closes_its_grandchildren() {
    use crate::chat::manager::{test_support, ChatManager};
    let state = crate::test_helpers::mock_app_state();
    let manager = Arc::new(ChatManager::new_without_memory(
        state.neo4j,
        state.meili,
        crate::chat::config::ChatConfig::default(),
    ));
    let child = crate::test_helpers::test_chat_session(None);
    let mut grandchild = crate::test_helpers::test_chat_session(None);
    grandchild.spawned_by = Some(
        crate::chat::types::SpawnedBy::Conversation {
            parent_session_id: child.id,
            tool_use_id: None,
        }
        .to_json_string(),
    );
    for node in [&child, &grandchild] {
        manager.graph.create_chat_session(node).await.unwrap();
    }
    let (child_id, grandchild_id) = (child.id.to_string(), grandchild.id.to_string());
    test_support::insert_live_session_without_cli(&manager, &child_id).await;
    test_support::insert_live_session_without_cli(&manager, &grandchild_id).await;

    let halt = HaltSession {
        manager: manager.clone(),
        session_id: child_id.clone(),
    };
    DelegationHalt::close(&halt).await;

    assert!(!manager.is_session_active(&child_id).await);
    assert!(
        !manager.is_session_active(&grandchild_id).await,
        "the grandchild is closed with the delegation"
    );
}

/// PYSR-3 — a delegation past ITS OWN delay is stopped: the child is halted (not only
/// listened to no more), the stop is `Interrupted` and the execution is closed `timeout`.
/// Red before the fix: the listener had a hidden 1 h constant that only stopped LISTENING;
/// the child went on running and nothing named why.
#[tokio::test(start_paused = true)]
async fn a_delegation_past_its_own_delay_is_halted_and_interrupted() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, execution) = delegation_execution().await;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    let halted = Arc::new(HaltRecorder::default());
    let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
        crate::events::EventBus::default(),
    )));
    let limits = crate::runner::DelegationLimits {
        timeout_secs: 90,
        ..Default::default()
    };

    let stop = listen_delegation_result(
        rx,
        Uuid::new_v4(),
        "delegated",
        event_bus,
        None,
        None,
        execution,
        DelegationOwner::default(),
        limits,
        Some(halted.clone()),
    )
    .await;
    drop(tx);

    assert_eq!(stop, Some(nexus_claude::agent::StopReason::Interrupted));
    assert!(
        halted.interrupted() && halted.closed(),
        "the child must be stopped"
    );
    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Timeout);
}

/// PYSR-3 — a delegation whose result is over its own spend cap ends `BudgetExceeded`,
/// closed `failed`, even when the engine did not flag it (`is_error: false`).
#[tokio::test]
async fn a_delegation_over_its_own_budget_ends_budget_exceeded() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    let (mock, id, execution) = delegation_execution().await;
    let over = crate::runner::DelegationLimits::default().max_cost_usd + 1.0;
    let (tx, rx) = tokio::sync::broadcast::channel(16);
    tx.send(reported(over)).unwrap();
    let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
        crate::events::EventBus::default(),
    )));

    let stop = listen_delegation_result(
        rx,
        Uuid::new_v4(),
        "delegated",
        event_bus,
        None,
        None,
        execution,
        DelegationOwner::default(),
        crate::runner::DelegationLimits::default(),
        None,
    )
    .await;

    assert_eq!(stop, Some(nexus_claude::agent::StopReason::BudgetExceeded));
    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Failed);
}

/// PYSR-3 — the engine's own word counts: a `Result` the engine stopped on its budget
/// (`error_max_budget*`, `stop_reason: budget_exceeded`) is a budget stop although it is
/// under the cap by the reported spend.
#[test]
fn the_engines_budget_stop_is_a_budget_stop() {
    use nexus_claude::agent::StopReason::BudgetExceeded;
    let limits = crate::runner::DelegationLimits::default();
    assert_eq!(
        budget_stop_of(&limits, Some("budget_exceeded"), "success", Some(0.1), None),
        Some(BudgetExceeded)
    );
    assert_eq!(
        budget_stop_of(&limits, None, "error_max_budget_usd", None, None),
        Some(BudgetExceeded)
    );
    assert_eq!(
        budget_stop_of(&limits, Some("completed"), "success", Some(0.1), Some(10)),
        None,
        "a delegation inside its limits is left alone"
    );
    let tokens = crate::runner::DelegationLimits {
        max_tokens: Some(100),
        ..limits
    };
    assert_eq!(
        budget_stop_of(&tokens, None, "success", None, Some(101)),
        Some(BudgetExceeded)
    );
    let unlimited = crate::runner::DelegationLimits {
        max_cost_usd: 0.0,
        ..limits
    };
    assert_eq!(
        budget_stop_of(&unlimited, None, "success", Some(1e9), None),
        None,
        "0 = unlimited"
    );
}

/// PYSR-3 / PYSR-3b — ONE source of defaults: a delegation gets the PlanRunner's delay and
/// budget. Not a comparison of a value with itself (`DelegationLimits::default` reads
/// `RunnerConfig::default`): `of_runner` must carry EACH field of a runner configuration
/// whose values are all unlike the defaults (a field dropped, swapped or hard-coded fails);
/// the defaults must be the PlanRunner's constants, pinned to their values; and the
/// request a delegation opens must carry exactly the runner's spend cap (a launch that
/// put a cap of its own on the request fails).
#[test]
fn a_delegations_defaults_are_the_plan_runners() {
    let runner = crate::runner::RunnerConfig {
        task_timeout_secs: 4321,
        max_cost_usd: 1.25,
        max_tokens: Some(777),
        ..Default::default()
    };
    assert_eq!(
        crate::runner::DelegationLimits::of_runner(&runner),
        crate::runner::DelegationLimits {
            timeout_secs: 4321,
            max_cost_usd: 1.25,
            max_tokens: Some(777),
        }
    );

    let defaults = crate::runner::RunnerConfig::default();
    let limits = crate::runner::DelegationLimits::default();
    assert_eq!(
        (
            defaults.task_timeout_secs,
            defaults.max_cost_usd,
            defaults.max_tokens
        ),
        (
            crate::runner::models::DEFAULT_TASK_TIMEOUT_SECS,
            crate::runner::models::DEFAULT_MAX_COST_USD,
            None
        ),
        "the PlanRunner reads the shared constants"
    );
    assert_eq!(
        limits,
        crate::runner::DelegationLimits::of_runner(&defaults)
    );
    assert_eq!((limits.timeout_secs, limits.max_cost_usd), (10800, 50.0));

    let mut request =
        delegation_chat_request("/tmp".into(), None, Uuid::new_v4(), "t", None, "default").unwrap();
    put_delegation_caps(&mut request, &limits);
    assert_eq!(request.max_cost_usd, Some(defaults.max_cost_usd));
    assert_eq!(request.max_tokens, defaults.max_tokens);
}

/// B36 (review 4) — an execution that is DROPPED without `close` (the delegation's own
/// task cut short: a panic, the runtime shutting down) is still closed `failed`, after
/// the open node is written. A prompt that could not be sent no longer ends here: it
/// goes through `conclude_delegation` (#1272).
#[tokio::test]
async fn a_delegation_dropped_before_listening_is_closed_failed() {
    use crate::neo4j::agent_execution::AgentExecutionStatus;
    use crate::neo4j::GraphStore;
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let graph: Arc<dyn GraphStore> = mock.clone();
    let ae = open_delegation_node();
    let id = ae.id;
    let (graph_create, ae_create) = (graph.clone(), ae.clone());
    let created = tokio::spawn(async move {
        tokio::task::yield_now().await;
        graph_create
            .create_agent_execution(&ae_create)
            .await
            .unwrap();
    });

    drop(DelegationExecution::new(ae, graph, Some(created), None));

    let stored = closed_execution(&mock, id).await;
    assert_eq!(stored.status, AgentExecutionStatus::Failed);
    assert_eq!(stored.cost_basis.as_deref(), Some("unknown"));
}

#[test]
fn a_delegation_names_the_model_it_wants_for_this_task() {
    let mut req = delegation_chat_request(
        "/anywhere".into(),
        None,
        Uuid::new_v4(),
        "t",
        None,
        "default",
    )
    .unwrap();
    assert!(req.provider.is_none() && req.model.is_none() && req.task_class.is_none());
    DelegationTarget::new(
        Some("deepseek".into()),
        Some("deepseek-v4-pro".into()),
        Some("complex".into()),
    )
    .apply(&mut req);
    assert_eq!(req.provider.as_deref(), Some("deepseek"));
    assert_eq!(req.model.as_deref(), Some("deepseek-v4-pro"));
    assert_eq!(req.task_class.as_deref(), Some("complex"));
    // The envelope's clamp on permissions is not touched by the choice.
    assert_eq!(req.permission_mode.as_deref(), Some("bypassPermissions"));
}

#[test]
fn a_blank_choice_names_nothing_and_changes_nothing() {
    let mut req = delegation_chat_request(
        "/anywhere".into(),
        None,
        Uuid::new_v4(),
        "t",
        None,
        "default",
    )
    .unwrap();
    let before = (
        req.provider.clone(),
        req.model.clone(),
        req.task_class.clone(),
    );
    DelegationTarget::new(Some("  ".into()), Some(String::new()), None).apply(&mut req);
    assert_eq!((req.provider, req.model, req.task_class), before);
}

#[test]
fn a_model_alone_keeps_the_resolved_provider_and_a_provider_alone_keeps_its_default_model() {
    let mut req =
        delegation_chat_request("/a".into(), None, Uuid::new_v4(), "t", None, "default").unwrap();
    DelegationTarget::new(None, Some("fast".into()), None).apply(&mut req);
    assert_eq!(
        (req.provider.as_deref(), req.model.as_deref()),
        (None, Some("fast"))
    );
    let mut req =
        delegation_chat_request("/a".into(), None, Uuid::new_v4(), "t", None, "default").unwrap();
    DelegationTarget::new(Some("local-llama".into()), None, None).apply(&mut req);
    assert_eq!(
        (req.provider.as_deref(), req.model.as_deref()),
        (Some("local-llama"), None)
    );
}

#[test]
fn a_person_delegating_keeps_the_previous_behaviour() {
    let req = delegation_chat_request(
        "/anywhere".into(),
        Some("p".into()),
        Uuid::new_v4(),
        "t",
        None,
        "default",
    )
    .unwrap();
    assert_eq!(req.permission_mode.as_deref(), Some("bypassPermissions"));
    assert_eq!(req.project_slug.as_deref(), Some("p"));
}

#[tokio::test]
async fn a_delegation_passes_the_alias_set_on_its_task() {
    let graph = crate::neo4j::mock::MockGraphStore::new();
    let task_id = Uuid::new_v4();
    let mut req =
        delegation_chat_request("/a".into(), None, task_id, "t", None, "default").unwrap();
    assert!(req.task_alias.is_none());
    apply_task_alias(&graph, &mut req, task_id).await;
    assert!(req.task_alias.is_none(), "no alias set: still none");

    graph
        .put_llm_setting(&format!("task:{task_id}"), "model_alias", "cheap")
        .await
        .unwrap();
    apply_task_alias(&graph, &mut req, task_id).await;
    assert_eq!(req.task_alias.as_deref(), Some("cheap"));
}

// ── B18: a delegated task runs on its parent's engine ──────────────────

/// A parent session on `provider` (`model`), as the harness writes it.
async fn parent_on(
    graph: &crate::neo4j::mock::MockGraphStore,
    provider: Option<&str>,
    model: &str,
) -> Uuid {
    let parent = crate::neo4j::models::ChatSessionNode {
        provider_id: provider.map(str::to_string),
        model: model.to_string(),
        ..crate::test_helpers::test_chat_session(Some("demo"))
    };
    graph.create_chat_session(&parent).await.unwrap();
    parent.id
}

/// Acceptance 4 (the request): a delegation that names nothing takes its parent's
/// provider and model at the run level; one that names a provider, an alias or a
/// persona's model, or one the router decided for, keeps what it has.
#[tokio::test]
async fn a_delegation_that_names_nothing_inherits_its_parents_engine() {
    let graph = crate::neo4j::mock::MockGraphStore::new();
    let task_id = Uuid::new_v4();
    let base = delegation_chat_request("/a".into(), None, task_id, "t", None, "default").unwrap();
    let parent = parent_on(&graph, Some("deepseek"), "deepseek-v4-pro").await;

    let mut plain = base.clone();
    inherit_parent_engine(&graph, &mut plain, Some(parent), false).await;
    assert_eq!(plain.run_provider.as_deref(), Some("deepseek"));
    assert_eq!(plain.run_model.as_deref(), Some("deepseek-v4-pro"));
    assert!(
        plain.provider.is_none() && plain.model.is_none(),
        "inherited at the run level, not as an explicit choice"
    );

    // A model named alone: the parent's provider, that model.
    let mut model_only = base.clone();
    model_only.model = Some("deepseek-v4-flash".into());
    inherit_parent_engine(&graph, &mut model_only, Some(parent), false).await;
    assert_eq!(model_only.run_provider.as_deref(), Some("deepseek"));
    assert_eq!(model_only.run_model, None);
    assert_eq!(model_only.model.as_deref(), Some("deepseek-v4-flash"));

    // Something more explicit stands above: untouched.
    for (label, named) in [
        ("provider", {
            let mut r = base.clone();
            r.provider = Some("acp".into());
            r
        }),
        ("task alias", {
            let mut r = base.clone();
            r.task_alias = Some("cheap".into());
            r
        }),
        ("persona", {
            let mut r = base.clone();
            r.persona_alias = Some("opus".into());
            r
        }),
    ] {
        let mut r = named.clone();
        inherit_parent_engine(&graph, &mut r, Some(parent), false).await;
        assert_eq!(format!("{r:?}"), format!("{named:?}"), "{label}: untouched");
    }
    // The router's applied decision is the project's own choice: untouched.
    let mut routed = base.clone();
    inherit_parent_engine(&graph, &mut routed, Some(parent), true).await;
    assert_eq!(routed.run_provider, None);
    // No parent (a person delegating without one): untouched.
    let mut orphan = base.clone();
    inherit_parent_engine(&graph, &mut orphan, None, false).await;
    assert_eq!(orphan.run_provider, None);
    // A parent written before the harness is Claude Code.
    let old = parent_on(&graph, None, "claude-opus-4-6").await;
    let mut legacy = base.clone();
    inherit_parent_engine(&graph, &mut legacy, Some(old), false).await;
    assert_eq!(legacy.run_provider.as_deref(), Some("claude-code"));
    assert_eq!(legacy.run_model.as_deref(), Some("claude-opus-4-6"));
}

/// Two fake providers under two ids, for the delegation test below.
struct ParentAndClaude {
    claude: crate::chat::agent_runtime::fake::FakeProvider,
    acp: crate::chat::agent_runtime::fake::FakeProvider,
}

impl crate::chat::agent_runtime::ProviderSource for ParentAndClaude {
    fn get(&self, provider_id: &str) -> Option<Arc<dyn nexus_claude::agent::AgentProvider>> {
        match provider_id {
            "claude-code" => Some(Arc::new(self.claude.clone())),
            "acp" => Some(Arc::new(self.acp.clone())),
            _ => None,
        }
    }
}

/// Acceptance 4 (the session): the inherited request, opened through the chat manager
/// and the resolver, opens the child on the PARENT's instance — `acp` here, allowed
/// for the project — while the built-in Claude Code (the configured default of this
/// manager) is never touched. The node says which level decided (`run`).
#[tokio::test]
async fn a_delegated_task_runs_on_the_provider_of_its_parent_session() {
    use crate::chat::provider::settings::{
        ConsentRecord, InstanceRecord, CONSENT_PREFIX, GLOBAL, INSTANCE_PREFIX,
    };
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let graph: Arc<dyn crate::neo4j::GraphStore> = mock.clone();
    let search: Arc<dyn crate::meilisearch::traits::SearchStore> =
        Arc::new(crate::meilisearch::mock::MockSearchStore::new());
    let config = crate::chat::config::ChatConfig {
        provider_path: crate::chat::config::ProviderPath::Agent,
        jwt_secret: Some("a-signing-secret-for-the-tests".into()),
        ..crate::chat::config::ChatConfig::default()
    };
    let claude = crate::chat::agent_runtime::fake::FakeProvider::new();
    let acp = crate::chat::agent_runtime::fake::FakeProvider::new();
    let manager = ChatManager::new_without_memory(graph.clone(), search, config)
        .with_provider_source(Arc::new(ParentAndClaude {
            claude: claude.clone(),
            acp: acp.clone(),
        }));
    let record = InstanceRecord {
        id: "acp".into(),
        kind: "acp".into(),
        label: "acp".into(),
        origin: "acp:openclaw".into(),
        credential_ref: "none".into(),
        default_model: Some("acp-default".into()),
        ..Default::default()
    };
    graph
        .put_llm_setting(
            GLOBAL,
            &format!("{INSTANCE_PREFIX}acp"),
            &serde_json::to_string(&record).unwrap(),
        )
        .await
        .unwrap();
    let consent = ConsentRecord {
        provider_id: "acp".into(),
        origin: record.origin.clone(),
        consented_by: "me@example.com".into(),
        consented_at: chrono::Utc::now().to_rfc3339(),
        credential_ref: Some("none".into()),
        ..Default::default()
    };
    graph
        .put_llm_setting(
            "project:demo",
            &format!("{CONSENT_PREFIX}acp"),
            &serde_json::to_string(&consent).unwrap(),
        )
        .await
        .unwrap();
    let parent = parent_on(&mock, Some("acp"), "acp-default").await;

    let task_id = Uuid::new_v4();
    let mut request = delegation_chat_request(
        "/a".into(),
        Some("demo".into()),
        task_id,
        "t",
        None,
        "default",
    )
    .unwrap();
    request.spawned_by = Some(
        crate::chat::types::SpawnedBy::Delegation {
            plan_id: Uuid::new_v4(),
            task_id,
            parent_session_id: Some(parent),
            scaffolding_level: None,
        }
        .to_json_string(),
    );
    inherit_parent_engine(graph.as_ref(), &mut request, Some(parent), false).await;

    let created = manager
        .create_session(&request)
        .await
        .unwrap_or_else(|e| panic!("the child opens: {e:#}"));
    let node = graph
        .get_chat_session(Uuid::parse_str(&created.session_id).unwrap())
        .await
        .unwrap()
        .expect("the child's node");
    assert_eq!(
        node.provider_id.as_deref(),
        Some("acp"),
        "the parent's instance"
    );
    assert_eq!(node.model, "acp-default");
    assert_eq!(node.routed_by.as_deref(), Some("run"));
    assert_eq!(acp.state.opened_specs.lock().unwrap().len(), 1);
    assert!(
        claude.state.opened_specs.lock().unwrap().is_empty(),
        "the default was never opened"
    );
}

#[tokio::test]
async fn a_routed_delegation_carries_the_decision_id_and_nothing_else_changes() {
    use crate::chat::provider::cognitive::candidates::Slot;
    use crate::runner::routing::test_support::FakeDecider;
    let graph = crate::neo4j::mock::MockGraphStore::new();
    let task = crate::test_helpers::test_task();
    let base = delegation_chat_request("/a".into(), None, task.id, "t", None, "default").unwrap();

    // No handle: nothing decided, request untouched.
    let mut untouched = base.clone();
    assert!(
        route_delegation(None, &graph, &mut untouched, &task, 2, None)
            .await
            .is_none()
    );
    assert_eq!(format!("{untouched:?}"), format!("{base:?}"));

    // An unapplied decision: same request but for the id; the slot is automatic.
    let (decider, handle) = FakeDecider::handle(false);
    let mut routed = base.clone();
    let decided = route_delegation(
        Some(&handle),
        &graph,
        &mut routed,
        &task,
        2,
        Some("complex"),
    )
    .await
    .expect("decided");
    assert_eq!(routed.routing_decision_id, Some(decided.id));
    assert!(!decided.applied);
    routed.routing_decision_id = None;
    assert_eq!(format!("{routed:?}"), format!("{base:?}"));
    let seen = decider.requests();
    assert_eq!(seen[0].slot, Slot::Automatic);
    assert_eq!(
        seen[0].signature.class.key(),
        "complex",
        "the stated class wins"
    );
    assert_eq!(seen[0].task_id, Some(task.id));

    // The task's own alias makes the slot explicit.
    let mut aliased = base.clone();
    aliased.task_alias = Some("cheap".into());
    route_delegation(Some(&handle), &graph, &mut aliased, &task, 2, None)
        .await
        .expect("decided");
    assert_eq!(decider.requests()[1].slot, Slot::Explicit);
}

#[tokio::test]
async fn a_task_persona_makes_the_slot_explicit_only_when_it_names_a_model() {
    use crate::chat::provider::cognitive::candidates::Slot;
    use crate::runner::routing::test_support::FakeDecider;
    let graph = crate::neo4j::mock::MockGraphStore::new();
    graph
        .create_persona(&crate::test_helpers::test_persona("generalist", None))
        .await
        .unwrap();
    graph
        .create_persona(&crate::test_helpers::test_persona("deep", Some("opus")))
        .await
        .unwrap();
    let (decider, handle) = FakeDecider::handle(true);
    let mut task = crate::test_helpers::test_task();
    let base = delegation_chat_request("/a".into(), None, task.id, "t", None, "default").unwrap();

    task.persona = Some("generalist".into());
    let mut silent = base.clone();
    route_delegation(Some(&handle), &graph, &mut silent, &task, 2, None)
        .await
        .expect("decided");
    assert_eq!(decider.requests()[0].slot, Slot::Automatic);
    assert_eq!(silent.persona_alias, None);

    task.persona = Some("deep".into());
    let mut named = base.clone();
    route_delegation(Some(&handle), &graph, &mut named, &task, 2, None)
        .await
        .expect("decided");
    assert_eq!(decider.requests()[1].slot, Slot::Explicit);
    assert_eq!(named.persona_alias.as_deref(), Some("opus"));

    // The persona level is fed even when no router is wired.
    let mut unrouted = base.clone();
    assert!(
        route_delegation(None, &graph, &mut unrouted, &task, 2, None)
            .await
            .is_none()
    );
    assert_eq!(unrouted.persona_alias.as_deref(), Some("opus"));
}

// ── The session that a request names as the parent ──

/// The refusal itself: a 403, one stable code, and the way out. The arm that raises it in
/// the handler is a single call to this, so this is where its wire contract is checked.
#[test]
fn the_refusal_of_someone_elses_conversation_is_a_403_that_says_why() {
    match delegation_parent_not_yours() {
        crate::api::handlers::AppError::Forbidden(message) => {
            assert!(
                message.starts_with("delegation_parent_not_yours"),
                "{message}"
            );
            assert!(message.contains("another person"), "{message}");
            assert!(
                message.contains("Name a conversation of your own"),
                "{message}"
            );
        }
        other => panic!("expected a 403, got {other:?}"),
    }
}

fn node(owner: Option<&str>) -> crate::neo4j::models::ChatSessionNode {
    crate::neo4j::models::ChatSessionNode {
        owner: owner.map(str::to_string),
        ..crate::test_helpers::test_chat_session(None)
    }
}

/// The blocker of the review of #1406: a body field decides which session a delegation hangs
/// from, and the child inherits that session's owner. Another person's session is refused;
/// an ownerless one and one's own pass. Red before: everything passed.
#[test]
fn a_delegation_may_only_hang_from_an_ownerless_or_its_own_conversation() {
    let mine = "11111111-1111-1111-1111-111111111111";
    let theirs = node(Some("22222222-2222-2222-2222-222222222222"));
    assert!(!a_body_named_parent_is_acceptable(
        Some(mine),
        Some(&theirs)
    ));
    assert!(!a_body_named_parent_is_acceptable(None, Some(&theirs)));
    // Nobody's, mine, and gone: accepted (nothing is inherited from a session nobody owns).
    assert!(a_body_named_parent_is_acceptable(
        Some(mine),
        Some(&node(None))
    ));
    assert!(a_body_named_parent_is_acceptable(
        Some(mine),
        Some(&node(Some(mine)))
    ));
    assert!(a_body_named_parent_is_acceptable(Some(mine), None));
    // A blank owner is nobody, not a person to steal from.
    assert!(a_body_named_parent_is_acceptable(
        Some(mine),
        Some(&node(Some("")))
    ));
}
