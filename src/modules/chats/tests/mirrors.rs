//! The mirror of a sub-agent of Claude Code (P18c): it is read, and never written.

use super::*;
use crate::chat::mirror::test_support::{mirrors_of, thread};
use crate::chat::mirror::MIRROR_OF_CLAUDE_CODE;
use crate::chat::types::SpawnedBy;

/// A conversation, and the mirror of a sub-agent that it ran.
async fn seed_mirror(h: &ActionHarness) -> (Uuid, Uuid) {
    let parent = seed_session(h).await;
    let mut mirror = test_chat_session(None);
    let call = SpawnedBy::Conversation {
        parent_session_id: parent,
        tool_use_id: Some("toolu_task".into()),
    };
    mirror.spawned_by = Some(call.to_json_string());
    mirror.mirror_of = Some(MIRROR_OF_CLAUDE_CODE.to_string());
    h.graph.create_chat_session(&mirror).await.unwrap();
    (parent, mirror.id)
}

/// Nothing reaches its thread, and no other session is opened that would hold its call.
#[tokio::test]
async fn nothing_is_written_to_a_mirror() {
    let h = action_harness(None).await;
    let (parent, mirror) = seed_mirror(&h).await;
    let another = format!("/api/chat/sessions/{mirror}/switch-provider");
    for (uri, says) in [
        (msg_uri(mirror), json!({"content": "hello"})),
        (
            "/api/chat/sessions".to_string(),
            json!({"message": "hello", "session_id": mirror}),
        ),
        (perm_uri(mirror, "r1"), json!({"allow": true})),
        (
            another,
            json!({"provider": "claude-code", "message": "go on"}),
        ),
    ] {
        let (status, why) = call(&h.app, auth_json("POST", &uri, says)).await;
        assert_eq!(status, StatusCode::CONFLICT, "{uri}: {why}");
        assert_eq!(why["code"], "mirror_read_only", "{why}");
        assert_eq!(why["retryable"], false, "{why}");
    }
    let written = h.graph.get_chat_events(mirror, 0, 100).await.unwrap();
    assert!(written.is_empty());
    assert!(!h.manager.is_session_active(&mirror.to_string()).await);
    let children = h.graph.get_session_children(parent).await.unwrap();
    assert_eq!(children.len(), 1);
}

/// One that is still written stops, and does not come back for its call (M7).
#[tokio::test]
async fn a_mirror_that_is_deleted_is_written_no_more() {
    let h = action_harness(None).await;
    let parent = seed_session(&h).await;
    let tap = h.manager.mirror_tap(&parent.to_string()).expect("a tap");
    tap.observe(&ChatEvent::ToolUse {
        id: "toolu_task".into(),
        tool: "Task".into(),
        input: json!({"prompt": "go"}),
        parent_tool_use_id: None,
        category: None,
        canonical: None,
    });
    let says = |text: &str| ChatEvent::AssistantText {
        content: text.into(),
        parent_tool_use_id: Some("toolu_task".into()),
    };
    tap.observe(&says("working"));
    tap.flushed().await;
    let mirror = mirrors_of(h.graph.as_ref(), parent).await[0].id;
    let named = mirror.to_string();
    assert!(h.manager.is_session_streaming(&named).await);

    let uri = format!("/api/chat/sessions/{mirror}");
    let (status, gone) = call(&h.app, asks(&test_bearer_token(), "DELETE", &uri, None)).await;
    assert_eq!(status, StatusCode::OK, "{gone}");
    assert!(!h.manager.is_session_streaming(&named).await);
    tap.observe(&says("after the delete"));
    tap.flushed().await;
    assert!(h.graph.get_chat_session(mirror).await.unwrap().is_none());
    let late = |event: &ChatEvent| matches!(event, ChatEvent::AssistantText { content, .. } if content == "after the delete");
    assert!(!thread(h.graph.as_ref(), mirror).await.iter().any(late));
    assert!(mirrors_of(h.graph.as_ref(), parent).await.is_empty());
}

#[tokio::test]
async fn a_mirror_says_that_it_is_one() {
    let h = action_harness(None).await;
    let (parent, mirror) = seed_mirror(&h).await;
    let read = async |uri: String| call(&h.app, auth_get(&uri)).await;
    let (status, it) = read(format!("/api/chat/sessions/{mirror}")).await;
    assert_eq!(status, StatusCode::OK, "{it}");
    assert_eq!(it["mirror_of"], "claude_code", "{it}");
    assert_eq!(it["spawned_by"]["tool_use_id"], "toolu_task", "{it}");
    let (_, children) = read(format!("/api/chat/sessions/{parent}/children")).await;
    assert_eq!(children.as_array().unwrap().len(), 1, "{children}");
    assert_eq!(children[0]["mirror_of"], "claude_code", "{children}");
    let (_, of_a_person) = read(format!("/api/chat/sessions/{parent}")).await;
    assert!(of_a_person.get("mirror_of").is_none(), "{of_a_person}");
}
