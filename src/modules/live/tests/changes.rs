//! `/ws/events`: what one asks to hear, and the conversations that come with it.

use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};

use super::{frame_that, frame_where, kind, rig, Client, WsMessage};
use crate::chat::manager::test_support;
use crate::chat::types::ChatEvent;
use crate::events::{EntityType, GraphEvent, GraphEventType, GraphLayer};
use crate::test_helpers::test_chat_session;

/// The next write that is told, by its id.
async fn next(ws: &mut Client) -> Value {
    let told = frame_where(ws, |it| it.get("entity_id").is_some()).await;
    told["entity_id"].clone()
}

fn moved(layer: GraphLayer, node: &str, project: &str) -> GraphEvent {
    GraphEvent::node(GraphEventType::NodeUpdated, layer, node, project)
}

#[tokio::test]
async fn one_hears_the_kinds_and_the_project_that_one_asks_for() {
    let rig = rig().await;
    let (mine, other) = (rig.project("mine").await.id, rig.project("other").await.id);
    let asked = format!("/ws/events?entity_types=Plan, task&project_id={mine}");
    let mut ws = rig.connect(&asked.replace(' ', "%20")).await;
    rig.emit(EntityType::Note, "a note", json!({}), Some(mine));
    rig.emit(EntityType::Plan, "elsewhere", json!({}), Some(other));
    rig.emit(EntityType::Plan, "a plan", json!({}), Some(mine));
    // One that says no project is of all of them.
    rig.emit(EntityType::Task, "of all", json!({}), None);
    assert_eq!(next(&mut ws).await, "a plan");
    assert_eq!(next(&mut ws).await, "of all");

    // A name that does not exist would hear nothing, and nothing would say why.
    for wrong in ["entity_types=plans", "layers=knowledge,neurons"] {
        assert_eq!(rig.refused(&format!("/ws/events?{wrong}")).await, 400);
    }
}

#[tokio::test]
async fn what_moves_in_the_graph_comes_by_groups() {
    let rig = rig().await;
    let mut ws = rig
        .connect("/ws/events?layers=neural&project_id=mine")
        .await;
    let bus = &rig.state.event_bus;
    bus.emit_graph(moved(GraphLayer::Code, "not asked", "mine"));
    bus.emit_graph(moved(GraphLayer::Neural, "elsewhere", "other"));
    for node in 0..12 {
        bus.emit_graph(moved(GraphLayer::Neural, &node.to_string(), "mine"));
    }
    // Ten at once, and the others once nothing more comes.
    let first = kind(&mut ws, "graph_batch").await;
    assert_eq!(first["count"], 10, "{first}");
    assert_eq!(first["events"][0]["node_id"], "0");
    let rest = kind(&mut ws, "graph_batch").await;
    assert_eq!(rest["count"], 2, "{rest}");
    assert_eq!(rest["events"][1]["node_id"], "11");
    assert_eq!(rest["events"][1]["kind"], "graph");
}

/// It was followed only when it ran at the time when the socket was opened, and until its program stopped.
#[tokio::test]
async fn a_conversation_is_followed_before_it_starts_and_after_it_stops() {
    let rig = rig().await;
    let session = test_chat_session(None).id.to_string();
    let other = test_chat_session(None).id.to_string();
    let asked = format!("/ws/events?sessions={session},{other}&entity_types=alert");
    let mut ws = rig.connect(&asked).await;
    let says = async |content: &str| {
        let event = ChatEvent::UserMessage {
            content: content.into(),
        };
        rig.manager.emit_on_session(&session, event).await;
    };
    for turn in ["first", "second"] {
        test_support::insert_live_session_without_cli(&rig.manager, &session).await;
        says(turn).await;
        let heard = kind(&mut ws, "chat").await;
        assert_eq!(heard["session_id"], *session);
        let event = json!({"type": "user_message", "content": turn});
        assert_eq!(heard["event"], event);
        rig.manager.close_session(&session).await.unwrap();
        let heard = kind(&mut ws, "chat").await;
        assert_eq!(heard["event"]["type"], "session_closed", "{heard}");
    }
    // One socket does not follow more than it can.
    let many = vec![session.as_str(); 65].join(",");
    let once = format!("/ws/events?sessions={many}");
    rig.connect(&once).await;
    let ids: Vec<String> = (0..65).map(|id| format!("session-{id}")).collect();
    let many = format!("/ws/events?sessions={}", ids.join(","));
    assert_eq!(rig.refused(&many).await, 400);
}

/// The client is told why nothing more comes, and does not take it for a failure.
#[tokio::test]
async fn a_socket_says_that_it_closes() {
    let rig = rig().await;
    let mut ws = rig.connect("/ws/events").await;
    ws.close(None).await.unwrap();
    let last = tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(frame) = ws.next().await {
            frame.expect("the server answers a close, and does not break the connection");
        }
    });
    last.await.expect("the connection ends");
}

/// Nobody takes it for a failure, and nobody keeps it from stopping.
#[tokio::test]
async fn a_server_that_stops_says_so_to_who_listens() {
    let rig = rig().await;
    let mut ws = rig.connect("/ws/events").await;
    let mut gone = rig.connect("/ws/activity").await;
    rig.stop.send(()).unwrap();
    let last = frame_that(&mut ws, |frame| frame.is_close()).await;
    let WsMessage::Close(Some(says)) = last else {
        panic!("it does not say why: {last}");
    };
    assert_eq!(u16::from(says.code), 1001);
    // This one hears nothing more, and does not answer.
    let ended = tokio::time::timeout(crate::listener::GRACE, rig.serving).await;
    ended.expect("the server stops").unwrap().unwrap();
    frame_that(&mut gone, |frame| frame.is_close()).await;
}

/// What it shows may be wrong from then on, and nothing else would ever tell it.
#[tokio::test]
async fn a_client_that_missed_writes_is_told() {
    let rig = rig().await;
    let mut ws = rig.connect("/ws/events").await;
    // Nothing lets the server send meanwhile: it is one thread, and this does not wait.
    for n in 0..1_500 {
        rig.emit(EntityType::Note, &n.to_string(), json!({}), None);
    }
    let told = kind(&mut ws, "missed").await;
    assert!(told["count"].as_u64().unwrap() > 0, "{told}");
    // And it goes on.
    rig.emit(EntityType::Plan, "after", json!({}), None);
    let after = frame_where(&mut ws, |it| it["entity_id"] == "after").await;
    assert_eq!(after["entity_type"], "plan");
}

#[tokio::test]
async fn filtered_stream_survives_three_overflows_beside_a_legacy_reader() {
    let rig = rig().await;
    let mut legacy = rig.connect("/ws/events?entity_types=plan").await;
    let mut numbered = rig
        .connect("/ws/events?entity_types=plan&continuity=1")
        .await;
    for wave in 0..3 {
        for _ in 0..1_500 {
            rig.emit(EntityType::Note, "filtered", json!({}), None);
        }
        let missed = kind(&mut numbered, "missed").await;
        assert!(missed["count"].as_u64().unwrap() > 0);
        assert_eq!(missed["stream_seq"], (wave * 2 + 1).to_string());
        assert!(kind(&mut legacy, "missed")
            .await
            .get("stream_seq")
            .is_none());
        let mark = format!("after-{wave}");
        rig.emit(EntityType::Plan, &mark, json!({}), None);
        let write = frame_where(&mut numbered, |v| v["entity_id"] == mark).await;
        assert_eq!(write["stream_seq"], (wave * 2 + 2).to_string());
        let old = frame_where(&mut legacy, |v| v["entity_id"] == mark).await;
        assert!(old.get("stream_seq").is_none());
    }
}
