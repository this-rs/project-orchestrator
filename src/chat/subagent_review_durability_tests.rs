//! The real legacy stream broadcasts Result before its batch is durable. A
//! reviewer may not be declared completed (and cancel that stream) at this gap.
//! This exercises answer delivery, not legacy create_session (covered separately).

use super::{answer_of, ChatManager};
use crate::chat::config::{ChatConfig, ProviderPath};
use crate::chat::manager::test_support;
use crate::chat::types::ChatEvent;
use crate::neo4j::mock::MockGraphStore;
use crate::neo4j::traits::ChatStore;
use futures::poll;
use nexus_claude::Message;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn a_live_legacy_review_waits_for_durable_result_before_its_delivery_is_cancelled() {
    let graph = Arc::new(MockGraphStore::new());
    let node = crate::test_helpers::test_chat_session(None);
    graph.create_chat_session(&node).await.unwrap();
    let sid = node.id.to_string();
    let manager = ChatManager::new_without_memory(
        graph.clone(),
        crate::test_helpers::mock_app_state().meili,
        ChatConfig {
            provider_path: ProviderPath::Legacy,
            mcp_server_path: std::path::PathBuf::from("/nonexistent/mcp"),
            auto_continue: false,
            native_turn_timeout_secs: None,
            ..Default::default()
        },
    );
    let mut cli = test_support::insert_mock_cli_session(&manager, &sid).await;
    let mut events = manager.subscribe(&sid).await.unwrap();
    let delivery = CancellationToken::new();
    manager
        .wake_with_notification_in_lifetime(&sid, "REVIEW REQUEST", &delivery)
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), cli.sent_input_rx.recv())
        .await
        .expect("the real legacy stream sends its task")
        .expect("the in-memory CLI stays connected");

    // First subscribe/read-back while the store is free: the wait really reaches
    // its live subscription, so a held initial read cannot fake this regression.
    let mut wait = Box::pin(manager.wait_for_review_answer_after(&sid, 0));
    assert!(poll!(&mut wait).is_pending());
    let held = graph.chat_events.write().await;
    cli.inbound_message_tx
        .send(Message::Result {
            subtype: "success".into(),
            duration_ms: 1,
            duration_api_ms: 1,
            is_error: false,
            num_turns: 1,
            session_id: sid.clone(),
            total_cost_usd: Some(0.001),
            usage: None,
            result: Some("DURABLE REVIEW ANSWER".into()),
            structured_output: None,
        })
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if matches!(events.recv().await.unwrap(), ChatEvent::Result { .. }) {
                return;
            }
        }
    })
    .await
    .expect("Result is actually broadcast while its store is held");
    assert!(
        poll!(&mut wait).is_pending(),
        "a live answer is not a completed review without its durable proof"
    );
    assert!(held
        .get(&node.id)
        .into_iter()
        .flatten()
        .all(|record| record.event_type != "result"));

    drop(held);
    let answer = tokio::time::timeout(Duration::from_secs(5), wait)
        .await
        .expect("the review completes once the real batch can persist")
        .unwrap();
    assert_eq!(answer, "DURABLE REVIEW ANSWER");
    // This is the coordinator's actual order: success, cancel the delivery gate,
    // close/charge. Its cancellation cannot now erase the successful proof.
    delivery.cancel();
    tokio::time::timeout(Duration::from_secs(5), manager.close_session(&sid))
        .await
        .expect("legacy review cleanup is bounded")
        .unwrap();
    let stored = manager.persisted_events_after(&sid, 0).await;
    assert_eq!(answer_of(&stored), Some(Ok(answer)));
    assert_eq!(
        stored
            .iter()
            .filter(|event| matches!(event, ChatEvent::Result { .. }))
            .count(),
        1,
        "the proof is written once, not reconstructed from a live result"
    );
}
