//! Deterministic legacy-engine delivery witnesses for AUTO-SUB. The CLI is an
//! in-memory transport: no account, process, network or human follow-up is used.

use super::{test_support, ChatManager};
use crate::chat::types::{ChatEvent, PendingMessageKind};
use futures::poll;
use nexus_claude::{transport::mock::MockTransportHandle, Message};
use std::sync::atomic::Ordering;
use std::time::Duration;
use uuid::Uuid;

const REPORT: &str = "<task-notification tool_use_id=\"child-1\" status=\"completed\">child result</task-notification>";

async fn parent() -> (ChatManager, String, MockTransportHandle) {
    let state = crate::test_helpers::mock_app_state();
    let node = crate::test_helpers::test_chat_session(None);
    state.neo4j.create_chat_session(&node).await.unwrap();
    let sid = node.id.to_string();
    let manager =
        ChatManager::new_without_memory(state.neo4j, state.meili, super::tests::test_config());
    let cli = test_support::insert_mock_cli_session(&manager, &sid).await;
    (manager, sid, cli)
}

async fn receives(cli: &mut MockTransportHandle, text: &str) {
    let prompt = tokio::time::timeout(Duration::from_secs(5), cli.sent_input_rx.recv())
        .await
        .expect("the CLI receives a prompt without a human follow-up")
        .expect("the CLI input stays open");
    assert!(prompt.message["content"].to_string().contains(text));
}

fn finish(cli: &MockTransportHandle, sid: &str) {
    cli.inbound_message_tx
        .send(Message::Result {
            subtype: "success".into(),
            duration_ms: 1,
            duration_api_ms: 1,
            is_error: false,
            num_turns: 1,
            session_id: sid.to_owned(),
            total_cost_usd: None,
            usage: None,
            result: None,
            structured_output: None,
        })
        .unwrap();
}

#[tokio::test]
async fn a_report_waiting_on_the_queue_rechecks_that_the_legacy_turn_ended() {
    let (manager, sid, mut cli) = parent().await;
    let (queue, streaming, interrupted) = {
        let sessions = manager.active_sessions.read().await;
        let session = sessions.get(&sid).unwrap();
        (
            session.pending_messages.clone(),
            session.is_streaming.clone(),
            session.interrupt_flag.clone(),
        )
    };
    streaming.store(true, Ordering::SeqCst);
    // The finalizer owns the queue lock. Drive the REAL injection until it waits
    // on that lock, then let the old turn finish before the injection acquires it.
    let held = queue.lock().await;
    let mut injection = Box::pin(manager.wake_with_notification(&sid, REPORT));
    assert!(poll!(&mut injection).is_pending());
    assert!(held.is_empty());
    streaming.store(false, Ordering::SeqCst);
    drop(held);

    injection
        .await
        .expect("the idle parent starts its own turn");
    assert!(
        queue.lock().await.is_empty(),
        "no hint stranded behind a finished turn"
    );
    receives(&mut cli, "child result").await;
    assert!(!interrupted.load(Ordering::SeqCst));
    manager.close_session(&sid).await.unwrap();
}

#[tokio::test]
async fn a_running_legacy_turn_drains_the_child_report_without_interrupting() {
    let (manager, sid, mut cli) = parent().await;
    let mut events = manager.subscribe(&sid).await.unwrap();
    manager.send_message(&sid, "parent work").await.unwrap();
    receives(&mut cli, "parent work").await;

    manager.wake_with_notification(&sid, REPORT).await.unwrap();
    {
        let sessions = manager.active_sessions.read().await;
        let session = sessions.get(&sid).unwrap();
        assert!(session.is_streaming.load(Ordering::SeqCst));
        assert!(!session.interrupt_flag.load(Ordering::SeqCst));
        let queued = session.pending_messages.lock().await;
        assert_eq!(queued.len(), 1);
        assert!(matches!(queued[0].kind, PendingMessageKind::SystemHint));
    }
    // The parent's current turn ends naturally: only its queued report starts
    // the next turn. No user message is sent after the child finishes.
    finish(&cli, &sid);
    receives(&mut cli, "child result").await;
    let delivered = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let event = events.recv().await.unwrap();
            if matches!(event, ChatEvent::SystemHint { ref content } if content == REPORT) {
                break;
            }
        }
    })
    .await;
    assert!(delivered.is_ok(), "the report is recorded as a system hint");
    manager.close_session(&sid).await.unwrap();
}

#[tokio::test]
async fn a_child_report_never_reopens_a_closed_legacy_parent() {
    let (manager, sid, _cli) = parent().await;
    manager.close_session(&sid).await.unwrap();
    assert!(manager.wake_with_notification(&sid, REPORT).await.is_err());
    assert!(!manager.active_sessions.read().await.contains_key(&sid));
    // The thread remains stored; the refusal is about its closed execution,
    // not a deleted history being recreated under the same id.
    assert!(manager
        .graph
        .get_chat_session(Uuid::parse_str(&sid).unwrap())
        .await
        .unwrap()
        .is_some());
}
