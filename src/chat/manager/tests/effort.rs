//! The reasoning effort of a conversation through the real manager and runtime, on
//! scripted engines (`chat::effort`).
use super::*;
use crate::chat::agent_runtime::fake::FakeProvider;
use crate::chat::effort::{EffortChoice, EffortLevel, SessionEffortError};
use crate::neo4j::mock::MockGraphStore;
use nexus_claude::agent::{AgentEvent, ModelInfo, ProviderError};
use EffortLevel::{High, Low, Medium, Xhigh};

const PROBLEM: &str = "Debug the deadlock in the session pool: the runtime hangs after a \
    provider crash, the watchdog never fires, and the stack trace shows two locks taken in \
    opposite orders across the close path and the resume path. Find the root cause of this bug, \
    fix the race condition, and explain why the previous fix did not hold in production.";

/// The same with its details: long enough to count as complex.
fn complex() -> String {
    PROBLEM.repeat(3)
}

struct World {
    manager: ChatManager,
    graph: Arc<MockGraphStore>,
    fake: FakeProvider,
    sid: String,
    rx: broadcast::Receiver<ChatEvent>,
}

fn model(id: &str, efforts: &[EffortLevel]) -> ModelInfo {
    let mut model = ModelInfo::new(id);
    model.supported_efforts = Some(efforts.to_vec());
    model
}

fn applied(level: Option<EffortLevel>) -> AgentEvent {
    AgentEvent::ProviderNotice {
        kind: "reasoning_effort_applied".into(),
        data: serde_json::json!({"provider": "claude-code", "applied": level}),
    }
}

/// A conversation opened with `effort`, its first turn sent and not ended. `efforts`: what
/// the engine lists for its model.
async fn world(effort: Option<&str>, message: &str, efforts: Option<&[EffortLevel]>) -> World {
    let (manager, graph, fake) = agent_manager();
    if let Some(efforts) = efforts {
        *fake.catalog.lock().unwrap() = vec![model("m", efforts)];
    }
    let mut request = agent_request(message);
    request.model = Some("m".into());
    request.effort = effort.map(str::to_owned);
    let sid = manager.create_session(&request).await.unwrap().session_id;
    let rx = manager.subscribe(&sid).await.unwrap();
    World {
        manager,
        graph,
        fake,
        sid,
        rx,
    }
}

impl World {
    fn id(&self) -> Uuid {
        self.sid.parse().unwrap()
    }

    fn efforts(&self) -> Vec<Option<EffortLevel>> {
        self.fake.state.efforts.lock().unwrap().clone()
    }

    fn turns(&self) -> usize {
        self.fake.state.turns_started.lock().unwrap().len()
    }

    async fn node(&self) -> crate::neo4j::models::ChatSessionNode {
        self.graph
            .get_chat_session(self.id())
            .await
            .unwrap()
            .unwrap()
    }

    fn says(&self, text: &str) {
        self.fake.state.push(AgentEvent::Text {
            text: text.into(),
            seq: None,
            parent: None,
        });
    }

    /// Ends the running turn and waits until the session is idle, or until PO's reminder
    /// started another turn.
    async fn end_turn(&mut self) {
        let before = self.turns();
        self.fake.state.push(done_event(false, None));
        next_matching(&mut self.rx, |e| matches!(e, ChatEvent::Result { .. })).await;
        let waited = tokio::time::timeout(Duration::from_secs(5), async {
            while self.turns() == before
                && self
                    .manager
                    .agent_runtime
                    .get(&self.sid)
                    .await
                    .is_some_and(|h| h.is_streaming.load(std::sync::atomic::Ordering::SeqCst))
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert!(waited.is_ok(), "the turn ended");
    }

    async fn send(&self, text: &str) {
        self.manager.send_message(&self.sid, text).await.unwrap();
    }

    async fn effort_changed(&mut self) -> serde_json::Value {
        let event = next_matching(&mut self.rx, |e| {
            matches!(e, ChatEvent::EffortChanged { .. })
        })
        .await;
        serde_json::to_value(event).unwrap()
    }

    /// How many `effort_changed` the thread keeps.
    async fn stored_changes(&self) -> usize {
        self.graph
            .get_chat_events(self.id(), 0, 1000)
            .await
            .unwrap()
            .iter()
            .filter(|e| e.event_type == "effort_changed")
            .count()
    }

    async fn choose(&self, effort: Option<EffortChoice>) {
        self.manager
            .set_session_effort(&self.sid, effort)
            .await
            .unwrap();
    }

    /// Gives the session a task in progress, which PO reminds it of.
    async fn start_a_task(&self) {
        let mut task = crate::test_helpers::test_task_titled("The work");
        task.status = crate::neo4j::models::TaskStatus::InProgress;
        self.graph.create_task(Uuid::new_v4(), &task).await.unwrap();
        self.graph
            .session_links
            .write()
            .await
            .entry(self.id())
            .or_default()
            .linked_tasks
            .push(crate::neo4j::models::LinkedTaskInfo {
                id: task.id,
                title: String::new(),
                source: "auto".into(),
            });
    }
}

#[tokio::test]
async fn a_conversation_without_a_choice_asks_nothing_of_its_engine() {
    let mut w = world(None, &complex(), Some(&EffortLevel::ALL)).await;
    w.end_turn().await;
    w.send("next").await;
    assert_eq!(w.efforts(), vec![]);
    assert_eq!(w.stored_changes().await, 0);
    assert_eq!(w.node().await.effort, None);
    let rows = w.graph.turn_effort_stalls().await.unwrap();
    assert_eq!((rows[0].effort.as_str(), rows[0].turns), ("not_set", 1));
}

#[tokio::test]
async fn the_effort_of_the_opening_is_given_before_the_turn_and_confirmed_by_the_engine() {
    let mut w = world(Some("high"), "go", None).await;
    assert_eq!(w.efforts(), vec![Some(High)]);
    assert_eq!(w.node().await.effort.as_deref(), Some("high"));
    assert_eq!(w.node().await.effort_applied, None, "not confirmed yet");
    w.fake.state.push(applied(Some(High)));
    let event = w.effort_changed().await;
    assert_eq!(event["effort"], "high");
    assert_eq!(event["source"], "user");
    assert_eq!(w.node().await.effort_applied.as_deref(), Some("high"));
    w.end_turn().await;
    // The engine has it: not given again, not said again.
    w.send("next").await;
    w.fake.state.push(applied(Some(High)));
    w.end_turn().await;
    assert_eq!(w.efforts(), vec![Some(High)]);
    assert_eq!(w.stored_changes().await, 1);
    let rows = w.graph.turn_effort_stalls().await.unwrap();
    assert_eq!((rows[0].effort.as_str(), rows[0].turns), ("high", 2));
}

#[tokio::test(start_paused = true)]
async fn a_slow_store_does_not_drop_the_confirmed_effort_or_hold_the_turn() {
    let w = world(Some("high"), "go", None).await;
    let handle = w.manager.agent_runtime.get(&w.sid).await.unwrap();
    let blocked = w.graph.chat_sessions.write().await;
    let changed = ChatEvent::EffortChanged {
        effort: Some(High),
        requested: Some(High),
        source: crate::chat::effort::EffortSource::User,
        reason: None,
    };
    let budget = crate::chat::session_record::RECORD_WRITE_BUDGET;
    tokio::time::timeout(budget + Duration::from_secs(1), handle.emit(changed))
        .await
        .expect("a blocked record write cannot hold the turn");
    drop(blocked);
    tokio::time::timeout(Duration::from_secs(1), async {
        while w.node().await.effort_applied.as_deref() != Some("high") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("a late confirmation must still reach a reloaded session");
}

#[tokio::test]
async fn an_invalid_effort_refuses_the_opening() {
    let (manager, graph, _) = agent_manager();
    let mut request = agent_request("go");
    request.effort = Some("minimal".into());
    let error = manager.create_session(&request).await.unwrap_err();
    let refused = error.downcast_ref::<SessionEffortError>().unwrap();
    assert_eq!(refused.code(), "invalid_effort");
    assert!(graph.chat_sessions.read().await.is_empty());
}

#[tokio::test]
async fn a_change_waits_for_the_next_turn_and_null_takes_it_back() {
    let mut w = world(Some("low"), "go", None).await;
    w.fake.state.push(applied(Some(Low)));
    w.effort_changed().await;
    w.choose(Some(EffortChoice::Level(High))).await;
    assert_eq!(w.efforts(), vec![Some(Low)], "never the running turn");
    w.end_turn().await;
    w.send("next").await;
    assert_eq!(w.efforts(), vec![Some(Low), Some(High)]);
    w.end_turn().await;
    w.choose(None).await;
    assert_eq!(w.node().await.effort, None);
    w.send("next").await;
    assert_eq!(w.efforts(), vec![Some(Low), Some(High), None]);
    w.fake.state.push(AgentEvent::ProviderNotice {
        kind: "reasoning_effort_applied".into(),
        data: serde_json::json!({"provider":"native", "requested":null, "applied":null}),
    });
    let reset = w.effort_changed().await;
    assert_eq!(reset["source"], "default");
    assert_eq!(reset["reason"], serde_json::Value::Null);
}

#[tokio::test]
async fn an_unknown_session_a_mirror_or_a_level_the_model_lacks_is_refused() {
    let w = world(None, "go", Some(&[Low, Medium])).await;
    let refusal = |error: anyhow::Error| error.downcast::<SessionEffortError>().unwrap();
    for unknown in ["not-an-id".to_owned(), Uuid::new_v4().to_string()] {
        let error = w
            .manager
            .set_session_effort(&unknown, None)
            .await
            .unwrap_err();
        assert_eq!(refusal(error), SessionEffortError::NotFound);
    }
    let error = w
        .manager
        .set_session_effort(&w.sid, Some(EffortChoice::Level(High)))
        .await
        .unwrap_err();
    assert_eq!(
        refusal(error),
        SessionEffortError::NotSupported {
            level: "high".into(),
            supported: vec![Low, Medium],
        }
    );
    assert_eq!(w.node().await.effort, None, "nothing was changed");
    w.choose(Some(EffortChoice::Auto)).await;
    assert_eq!(w.node().await.effort.as_deref(), Some("auto"));

    let mut mirror = test_chat_session(None);
    mirror.mirror_of = Some("claude_code".into());
    w.graph.create_chat_session(&mirror).await.unwrap();
    let error = w
        .manager
        .set_session_effort(&mirror.id.to_string(), None)
        .await
        .unwrap_err();
    assert!(error.is::<crate::chat::mirror::MirrorReadOnly>());
}

#[tokio::test]
async fn the_historical_engine_refuses_an_effort_and_takes_its_withdrawal() {
    let (manager, graph) = manager_with_mock();
    let session = test_chat_session(None);
    graph.create_chat_session(&session).await.unwrap();
    let sid = session.id.to_string();
    for choice in [EffortChoice::Auto, EffortChoice::Level(Low)] {
        let error = manager
            .set_session_effort(&sid, Some(choice))
            .await
            .unwrap_err();
        assert_eq!(
            error.downcast::<SessionEffortError>().unwrap(),
            SessionEffortError::NotSupported {
                level: choice.as_str().into(),
                supported: vec![],
            }
        );
    }
    assert!(manager.set_session_effort(&sid, None).await.is_ok());
}

#[tokio::test]
async fn an_engine_or_a_model_that_takes_none_is_said_and_the_turn_runs() {
    // The engine refuses it at once.
    let (manager, graph, fake) = agent_manager();
    *fake.state.fail_set_effort.lock().unwrap() =
        Some(ProviderError::unsupported("reasoning_effort"));
    let mut request = agent_request("go");
    request.effort = Some("high".into());
    let sid = manager.create_session(&request).await.unwrap().session_id;
    assert_eq!(fake.state.turns_started.lock().unwrap().len(), 1);
    let stored = graph
        .get_chat_events(sid.parse().unwrap(), 0, 100)
        .await
        .unwrap();
    let said: Vec<serde_json::Value> = stored
        .iter()
        .filter(|e| e.event_type == "effort_changed")
        .map(|e| serde_json::from_str(&e.data).unwrap())
        .collect();
    assert_eq!(said.len(), 1);
    assert_eq!(said[0]["reason"], "not_supported");
    assert_eq!(said[0]["effort"], serde_json::Value::Null);

    // Its catalogue says the model has none: nothing is sent.
    let w = world(Some("high"), "go", Some(&[])).await;
    assert_eq!(w.efforts(), vec![]);
    assert_eq!((w.turns(), w.stored_changes().await), (1, 1));

    // The turn says it was ignored.
    let mut w = world(Some("high"), "go", None).await;
    w.fake.state.push(AgentEvent::ProviderNotice {
        kind: "reasoning_effort_ignored".into(),
        data: serde_json::json!({}),
    });
    assert_eq!(w.effort_changed().await["reason"], "not_supported");
}

#[tokio::test]
async fn an_engine_that_fails_to_keep_the_effort_is_asked_again_at_the_next_turn() {
    let (manager, _graph, fake) = agent_manager();
    *fake.state.fail_set_effort.lock().unwrap() = Some(ProviderError::TurnInProgress);
    let mut request = agent_request("go");
    request.effort = Some("high".into());
    let sid = manager.create_session(&request).await.unwrap().session_id;
    let mut rx = manager.subscribe(&sid).await.unwrap();
    assert_eq!(fake.state.turns_started.lock().unwrap().len(), 1);
    *fake.state.fail_set_effort.lock().unwrap() = None;
    fake.state.push(done_event(false, None));
    next_matching(&mut rx, |e| {
        matches!(
            e,
            ChatEvent::StreamingStatus {
                is_streaming: false
            }
        )
    })
    .await;
    manager.send_message(&sid, "next").await.unwrap();
    assert_eq!(
        *fake.state.efforts.lock().unwrap(),
        vec![Some(High), Some(High)]
    );
}

#[tokio::test]
async fn an_effort_confirmed_between_two_turns_is_heard_and_not_shown_as_output() {
    let mut w = world(Some("low"), "go", None).await;
    w.end_turn().await;
    w.fake.state.push_oob(applied(Some(Low)));
    assert_eq!(w.effort_changed().await["effort"], "low");
    let stored = w.graph.get_chat_events(w.id(), 0, 100).await.unwrap();
    assert!(stored.iter().all(|e| e.event_type != "background_output"));
}

#[tokio::test]
async fn auto_needs_no_router_and_its_level_survives_a_reopening() {
    let mut w = world(Some("auto"), &complex(), None).await;
    assert!(w.manager.turn_routing.get(&w.sid).is_none(), "no router");
    assert_eq!(w.efforts(), vec![Some(High)]);
    w.fake.state.push(applied(Some(High)));
    let event = w.effort_changed().await;
    assert_eq!(event["source"], "auto");
    assert_eq!(event["reason"], "segment_complex");
    w.end_turn().await;
    w.fake.state.end_turn();
    w.manager.agent_runtime.close(&w.sid).await.unwrap();
    w.manager
        .resume_session(&w.sid, "thanks", None)
        .await
        .unwrap();
    assert_eq!(
        w.efforts(),
        vec![Some(High), Some(High)],
        "the new process is given the level of the segment, not one of `thanks`"
    );
}

#[tokio::test]
async fn moving_to_another_engine_clamps_the_choice_again_and_says_it() {
    let (manager, graph, claude, acp) = two_provider_manager();
    consented_acp_instance(&graph, "acp", "proj").await;
    let sid = first_turn_on_claude(&manager, &claude).await;
    manager
        .set_session_effort(&sid, Some(EffortChoice::Level(Xhigh)))
        .await
        .unwrap();
    *acp.catalog.lock().unwrap() = vec![model("small", &[Low, Medium])];
    manager
        .switch_session_provider(&sid, "acp", Some("small"), "second question", None)
        .await
        .unwrap();
    assert_eq!(*acp.state.efforts.lock().unwrap(), vec![Some(Medium)]);
    let mut rx = manager.subscribe(&sid).await.unwrap();
    acp.state.push(applied(Some(Medium)));
    let event = next_matching(&mut rx, |e| matches!(e, ChatEvent::EffortChanged { .. })).await;
    let event = serde_json::to_value(event).unwrap();
    assert_eq!(event["effort"], "medium");
    assert_eq!(event["requested"], "xhigh");
    assert_eq!(event["reason"], "not_supported");
    let node = graph
        .get_chat_session(sid.parse().unwrap())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(node.effort.as_deref(), Some("xhigh"), "the choice stays");
}

#[tokio::test]
async fn another_model_of_the_same_engine_clamps_the_choice_again() {
    let mut w = world(Some("high"), "go", Some(&EffortLevel::ALL)).await;
    w.end_turn().await;
    w.manager
        .effort_catalog
        .keep("claude-code", &[model("small", &[Low])]);
    w.manager.set_session_model(&w.sid, "small").await.unwrap();
    w.send("next").await;
    assert_eq!(w.efforts(), vec![Some(High), Some(Low)]);
}

#[tokio::test]
async fn auto_is_refused_when_the_only_level_is_below_the_floor() {
    let w = world(None, "go", Some(&[Low])).await;
    w.choose(Some(EffortChoice::Level(Low))).await;
    let err = w
        .manager
        .set_session_effort(&w.sid, Some(EffortChoice::Auto))
        .await
        .unwrap_err();
    assert_eq!(
        err.downcast::<SessionEffortError>().unwrap(),
        SessionEffortError::NotSupported {
            level: "auto".into(),
            supported: vec![Low],
        }
    );
    assert_eq!(w.node().await.effort.as_deref(), Some("low"));
}

#[tokio::test]
async fn moving_to_a_model_without_effort_withdraws_the_previous_sticky_value() {
    let mut w = world(Some("high"), "go", Some(&EffortLevel::ALL)).await;
    w.fake.state.push(applied(Some(High)));
    w.end_turn().await;
    w.manager
        .effort_catalog
        .keep("claude-code", &[model("plain", &[])]);
    w.manager.set_session_model(&w.sid, "plain").await.unwrap();
    w.send("next").await;
    assert_eq!(w.efforts(), vec![Some(High), None]);
    assert_eq!(w.node().await.effort.as_deref(), Some("high"));
    let refusal = w.effort_changed().await;
    assert_eq!(refusal["requested"], "high");
    assert_eq!(refusal["effort"], serde_json::Value::Null);
    assert_eq!(refusal["reason"], "not_supported");
    // The native adapter later acknowledges the technical withdrawal. This
    // must not erase the refusal, nor be mistaken for the user choosing null.
    w.fake.state.push(AgentEvent::ProviderNotice {
        kind: "reasoning_effort_applied".into(),
        data: serde_json::json!({"provider":"native", "requested":null, "applied":null}),
    });
    w.end_turn().await;
    assert_eq!(
        w.stored_changes().await,
        2,
        "one confirmation then one refusal"
    );
    assert_eq!(w.node().await.effort_applied, None);
}

/// The rows of the turns that stalled.
async fn stalled_turns(w: &World) -> i64 {
    let rows = w.graph.turn_effort_stalls().await.unwrap();
    rows.iter().map(|row| row.stalled).sum()
}

#[tokio::test]
async fn a_turn_that_stalls_on_a_started_task_makes_auto_think_harder_once() {
    let mut w = world(Some("auto"), "thanks", Some(&EffortLevel::ALL)).await;
    w.start_a_task().await;
    assert_eq!(w.efforts(), vec![Some(Medium)]);
    w.fake.state.push(applied(Some(Medium)));
    assert_eq!(w.effort_changed().await["reason"], "segment_simple");
    w.says("I will do it later.");
    w.end_turn().await;
    assert_eq!(w.turns(), 2, "PO reminded it");
    assert_eq!(w.efforts(), vec![Some(Medium), Some(High)]);
    w.fake.state.push(applied(Some(High)));
    assert_eq!(w.effort_changed().await["reason"], "stalled_turn");
    let rows = w.graph.turn_effort_stalls().await.unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        (rows[0].effort.as_str(), rows[0].source.as_str()),
        ("medium", "auto"),
        "the turn is recorded at the effort it ran at"
    );
    assert_eq!((rows[0].turns_without_tools, rows[0].stalled), (1, 1));
    // The turn after a reminder gets none; the next one stalls again in the same segment.
    w.says("Later.");
    w.end_turn().await;
    w.send("thanks").await;
    w.says("Later.");
    w.end_turn().await;
    assert_eq!((w.turns(), stalled_turns(&w).await), (4, 2));
    assert_eq!(
        w.efforts(),
        vec![Some(Medium), Some(High)],
        "raised once in the segment"
    );
}

#[tokio::test]
async fn a_turn_that_asks_waits_or_works_is_not_stalled() {
    // A question to the person.
    let mut w = world(Some("auto"), "thanks", Some(&EffortLevel::ALL)).await;
    w.start_a_task().await;
    w.says("Which file do you mean?");
    w.end_turn().await;
    assert_eq!((w.turns(), stalled_turns(&w).await), (2, 0));
    assert_eq!(w.efforts(), vec![Some(Medium)]);

    // A task of the engine still running in the background.
    let mut w = world(Some("auto"), "thanks", Some(&EffortLevel::ALL)).await;
    w.start_a_task().await;
    w.fake.state.push(AgentEvent::BackgroundTasks {
        tasks: vec![serde_json::from_value(serde_json::json!({
            "id": "b1", "description": "cargo test", "status": "running",
        }))
        .unwrap()],
    });
    w.says("The tests are running.");
    w.end_turn().await;
    assert_eq!((w.turns(), stalled_turns(&w).await), (2, 0));

    // A sub-agent at work in a conversation of its own.
    let mut w = world(Some("auto"), "thanks", Some(&EffortLevel::ALL)).await;
    w.start_a_task().await;
    let tx = w.fake.state.turn_tx.lock().unwrap().clone();
    let mut child = agent_request("sub-task");
    child.spawned_by = Some(crate::chat::envelope::conversation_spawned_by(w.id()));
    w.manager.create_session(&child).await.unwrap();
    let _child_at_work = std::mem::replace(&mut *w.fake.state.turn_tx.lock().unwrap(), tx);
    w.says("The sub-agent is on it.");
    w.end_turn().await;
    assert_eq!(stalled_turns(&w).await, 0);

    // A tool was called, one that does not keep the reminder from going out.
    let mut w = world(Some("auto"), "thanks", Some(&EffortLevel::ALL)).await;
    w.start_a_task().await;
    w.fake.state.push(AgentEvent::ToolCall {
        id: "t".into(),
        name: "Bash".into(),
        input: serde_json::json!({"command": "git commit -m wip"}),
        category: Default::default(),
        canonical: None,
        input_complete: true,
        seq: None,
        parent: None,
    });
    w.end_turn().await;
    assert_eq!((w.turns(), stalled_turns(&w).await), (2, 0));
    let rows = w.graph.turn_effort_stalls().await.unwrap();
    assert_eq!(rows[0].turns_without_tools, 0);
}

#[tokio::test]
async fn a_stopped_turn_is_not_recorded_and_raises_nothing() {
    let w = world(Some("auto"), "thanks", Some(&EffortLevel::ALL)).await;
    w.start_a_task().await;
    w.manager.interrupt(&w.sid).await.unwrap();
    settle_until(
        || w.fake.state.turn_tx.lock().unwrap().is_none(),
        "the turn was stopped",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(w.graph.turn_effort_stalls().await.unwrap().is_empty());
    assert_eq!(w.efforts(), vec![Some(Medium)]);
}

#[tokio::test]
async fn what_the_cli_listed_by_itself_clamps_the_next_turn() {
    let mut w = world(Some("xhigh"), "go", None).await;
    assert_eq!(w.efforts(), vec![Some(Xhigh)], "nothing is known yet");
    *w.fake.known.lock().unwrap() = vec![model("m", &[Low, High])];
    w.end_turn().await;
    w.send("next").await;
    assert_eq!(w.efforts(), vec![Some(Xhigh), Some(High)]);
    let known = w.manager.model_efforts("claude-code", "m").unwrap();
    assert_eq!(known.supported, vec![Low, High]);
    assert_eq!(w.manager.model_efforts("claude-code", "other"), None);
}

#[test]
fn the_built_in_engine_knows_no_model_before_a_session() {
    use crate::chat::agent_runtime::{BuiltinProviders, ProviderSource};
    let source = BuiltinProviders::new(None);
    assert!(source.known_models("claude-code").is_empty());
    assert!(source.known_models("deepseek").is_empty());
}
