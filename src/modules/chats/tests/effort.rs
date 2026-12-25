//! How hard a model thinks: a person chooses it for a conversation, and the engines say what theirs can do.

use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::{Extension, Json};
use nexus_claude::agent::{ModelInfo, ReasoningEffort};

use super::*;
use crate::api::handlers::AppError;
use crate::chat::effort::TurnEffort;
use crate::modules::chats::talk;
use crate::runner::dispatch::tests::agent_session_claims;

const BAD: StatusCode = StatusCode::BAD_REQUEST;

async fn put_effort(app: &Router, id: Uuid, says: Value) -> (StatusCode, Value) {
    let uri = format!("/api/chat/sessions/{id}/effort");
    call(app, auth_json("PUT", &uri, says)).await
}

#[tokio::test]
async fn a_person_chooses_the_effort_of_a_conversation() {
    let h = action_harness(None).await;
    let mut it = test_chat_session(None);
    it.model = "m".into();
    it.engine = Some("agent".into());
    it.effort_applied = Some("low".into());
    h.graph.create_chat_session(&it).await.unwrap();
    let mut known = ModelInfo::new("m");
    known.supported_efforts = Some(vec![ReasoningEffort::Low, ReasoningEffort::Medium]);
    h.manager.effort_catalog.keep("claude-code", &[known]);
    let mut events = h.state.event_bus.subscribe();
    let read = async || {
        let uri = format!("/api/chat/sessions/{}", it.id);
        call(&h.app, auth_get(&uri)).await.1["effort"].clone()
    };

    // The engine has said nothing yet: what it confirmed is still what it was.
    let (status, set) = put_effort(&h.app, it.id, json!({"effort": "medium"})).await;
    assert_eq!(status, StatusCode::OK, "{set}");
    let says = (&set["effort"], &set["effort_applied"]);
    assert_eq!(says, (&json!("medium"), &json!("low")));
    assert_eq!(events.recv().await.unwrap().payload["effort"], "medium");
    assert_eq!(read().await, "medium");

    let (status, why) = put_effort(&h.app, it.id, json!({"effort": "max"})).await;
    let says = (status, &why["code"], &why["supported"], &why["retryable"]);
    let (code, supported) = (json!("effort_not_supported"), json!(["low", "medium"]));
    assert_eq!(says, (BAD, &code, &supported, &json!(false)));
    // What is no choice changes nothing.
    for whim in [
        json!([]),
        json!(42),
        json!("high"),
        Value::Null,
        json!({"effort": "minimal"}),
        json!({"effort": 2}),
    ] {
        let (status, why) = put_effort(&h.app, it.id, whim).await;
        assert_eq!(
            (status, &why["code"]),
            (BAD, &json!("invalid_effort")),
            "{why}"
        );
    }
    assert_eq!(read().await, "medium");

    let none = json!({"effort": null});
    let (status, why) = put_effort(&h.app, Uuid::new_v4(), none.clone()).await;
    let unknown = json!("session_not_found");
    assert_eq!((status, &why["code"]), (StatusCode::NOT_FOUND, &unknown));
    let (status, set) = put_effort(&h.app, it.id, none).await;
    assert_eq!(status, StatusCode::OK);
    assert!(set.get("effort").is_none(), "{set}");
}

#[tokio::test]
async fn nobody_chooses_that_of_a_mirror_nor_an_agent_its_own() {
    let h = action_harness(None).await;
    let mut mirror = test_chat_session(None);
    mirror.mirror_of = Some("claude_code".into());
    h.graph.create_chat_session(&mirror).await.unwrap();
    let (status, why) = put_effort(&h.app, mirror.id, json!({"effort": null})).await;
    let says = (status, &why["code"]);
    assert_eq!(says, (StatusCode::CONFLICT, &json!("mirror_read_only")));

    // The middleware refuses an agent, and so does what sets it.
    let agent = agent_session_claims(&mirror.id.to_string(), false, None, "default");
    let (agent, max) = (Some(Extension(agent)), Json(json!({"effort": "max"})));
    let of = Path(mirror.id);
    let refused = talk::set_effort(State(h.state), agent, HeaderMap::new(), of, max).await;
    let refused = refused.unwrap_err();
    assert!(matches!(refused, AppError::Forbidden(_)), "{refused:?}");
}

#[tokio::test]
async fn a_new_conversation_says_an_effort_that_there_is() {
    let h = action_harness(None).await;
    let asked = json!({"message": "hi", "effort": "minimal"});
    let (status, why) = call(&h.app, auth_json("POST", "/api/chat/sessions", asked)).await;
    assert_eq!((status, &why["code"]), (BAD, &json!("invalid_effort")));
}

/// Only the end of a turn that was kept says how hard its model was told to think.
#[tokio::test]
async fn the_turns_that_stopped_short_are_compared_by_effort() {
    let h = action_harness(None).await;
    let session = Uuid::new_v4();
    let event = |seq, kind: &str| ChatEventRecord {
        id: Uuid::new_v4(),
        session_id: session,
        seq,
        event_type: kind.into(),
        data: "{}".into(),
        created_at: chrono::Utc::now(),
    };
    let events = vec![event(1, "result"), event(2, "assistant_text")];
    h.graph.store_chat_events(session, events).await.unwrap();
    let turn = TurnEffort {
        effort: "low".into(),
        source: "user".into(),
        model: "m".into(),
        tool_calls: 0,
        stalled: true,
    };
    for seq in [1, 2, 3] {
        let kept = h.graph.record_turn_effort(session, seq, &turn).await;
        kept.unwrap();
    }
    let (status, report) = call(&h.app, auth_get("/api/chat/effort/stalls")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(report["note"].as_str().unwrap().contains("Hypothesis"));
    let row = json!({
        "effort": "low", "source": "user", "model": "m", "turns": 1, "turns_without_tools": 1,
        "stalled": 1, "stall_rate": 1.0,
    });
    assert_eq!(report["rows"], json!([row]));
}

#[tokio::test]
async fn the_models_say_the_efforts_that_the_cli_told() {
    let h = action_harness(None).await;
    let models = async || call(&h.app, auth_get("/api/chat/models")).await.1;
    let before = models().await;
    assert!(before[0].get("supportedEfforts").is_none(), "{before}");
    let mut told = ModelInfo::new(before[0]["id"].as_str().unwrap());
    told.supported_efforts = Some(ReasoningEffort::ALL.to_vec());
    told.default_effort = Some(ReasoningEffort::High);
    h.manager.effort_catalog.keep("claude-code", &[told]);
    let after = models().await;
    let all = json!(["low", "medium", "high", "xhigh", "max"]);
    assert_eq!(after[0]["supportedEfforts"], all);
    assert_eq!(after[0]["defaultEffort"], "high");
}
