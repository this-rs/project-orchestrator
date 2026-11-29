//! The attributed ingress, end to end on a LOCAL fixture: the real router (REST) and the
//! real chat WebSocket, authentication ON, a mock store, synthetic claims, a NATIVE
//! session (the one arm that writes the provenance) whose creator is NOT the author, a
//! synthetic reference and a synthetic attachment. No Docker, no real store, no deployment.
//!
//! What each test fails on:
//! - the author, the typed text (BEFORE composition) or the admitted turn id is not what
//!   the private reader answers for the line the turn stored;
//! - the historical ACK, the live `user_message` frame or the public listing change shape,
//!   or carry the author;
//! - the server's own account, or the WS `queue` branch, gets a provenance.
//!
//! Out of this proof, on purpose (T4 owns it): the writer may be absent or late (the 10 s
//! record budget), and a `queue=false` frame that reaches a busy session joins the queue
//! and loses its stamp. A stored line proves neither the admission nor any effect.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tower::ServiceExt;
use uuid::Uuid;

use crate::api::handlers::OrchestratorState;
use crate::auth::jwt::{Claims, SERVICE_ACCOUNT_EMAIL};
use crate::chat::agent_runtime::fake::FakeProvider;
use crate::chat::manager::{test_support, ChatManager};
use crate::neo4j::mock::MockGraphStore;
use crate::neo4j::models::{ChatEventRecord, ChatSessionNode};
use crate::refs::test_support::{task_titled, world};
use crate::test_helpers::{mock_app_state_with_graph, test_auth_config, test_chat_session};

const TYPED: &str = "regarde ceci #task:x";
const ATTACHMENT_BODY: &str = "synthetic attachment body, never stored in the message";
const WAIT: Duration = Duration::from_secs(10);

type Client =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

struct Rig {
    graph: Arc<MockGraphStore>,
    state: OrchestratorState,
    /// Two live native sessions, both created by `creator` (never by an author below).
    sessions: [Uuid; 2],
    creator: Uuid,
    task_id: Uuid,
    attachment_id: Uuid,
    _providers: Vec<FakeProvider>,
}

/// Authentication ON, a mock store holding one task, one attachment and two live native
/// sessions whose creator is neither of the authors the tests sign in as.
async fn rig() -> Rig {
    let w = world().await;
    let graph = w.graph.clone();
    let plan = crate::neo4j::models::PlanNode::new_for_project(
        "plan".into(),
        "d".into(),
        "t".into(),
        5,
        w.a,
    );
    graph.create_plan(&plan).await.unwrap();
    let task = task_titled(Some("Tâche synthétique"), "corps secret");
    graph.create_task(plan.id, &task).await.unwrap();

    let attachment_id = Uuid::new_v4();
    graph.documents.write().await.insert(
        attachment_id,
        crate::neo4j::document::Document {
            id: attachment_id,
            filename: "notes.txt".to_string(),
            format: crate::documents::DocumentFormat::PlainText,
            sha256: "0".repeat(64),
            size_bytes: ATTACHMENT_BODY.len() as u64,
            page_count: 0,
            chunk_count: 1,
            warnings: vec![],
            created_at: chrono::Utc::now(),
            project_id: None,
            session_id: None,
            extracted: true,
            mime_type: Some("text/plain".to_string()),
        },
    );
    graph.document_chunks.write().await.insert(
        attachment_id,
        vec![crate::neo4j::document::DocumentChunk {
            id: Uuid::new_v4(),
            text: ATTACHMENT_BODY.to_string(),
            start_byte: 0,
            end_byte: ATTACHMENT_BODY.len(),
            page: None,
            ordinal: 0,
            embedding: None,
        }],
    );

    let creator = Uuid::new_v4();
    let app_state = mock_app_state_with_graph(graph.clone());
    let manager = Arc::new(
        ChatManager::new_without_memory(
            graph.clone(),
            app_state.meili.clone(),
            test_support::chat_config(),
        )
        .with_refs_v1(true),
    );
    let mut sessions = Vec::new();
    let mut providers = Vec::new();
    for _ in 0..2 {
        let session = ChatSessionNode {
            owner: Some(creator.to_string()),
            ..test_chat_session(None)
        };
        graph.create_chat_session(&session).await.unwrap();
        let provider = FakeProvider::new();
        manager
            .agent_runtime
            .adopt(
                &session.id.to_string(),
                "local",
                provider.session(),
                1,
                "native",
                json!({}),
                None,
            )
            .await;
        sessions.push(session.id);
        providers.push(provider);
    }
    let mut state =
        crate::test_helpers::server_state_with_chat_and_transport(manager, graph.clone(), None)
            .await;
    Arc::get_mut(&mut state)
        .expect("a fresh state is not shared yet")
        .auth_config = Some(test_auth_config());
    Rig {
        graph,
        state,
        sessions: [sessions[0], sessions[1]],
        creator,
        task_id: task.id,
        attachment_id,
        _providers: providers,
    }
}

fn signed(id: Uuid, email: &str, method: &str, uri: &str, body: Option<Value>) -> Request<Body> {
    let token =
        crate::auth::jwt::encode_jwt(id, email, "A Person", &test_auth_config().jwt_secret, 3600)
            .unwrap();
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", format!("Bearer {token}"));
    let body = match body {
        Some(value) => {
            builder = builder.header("content-type", "application/json");
            Body::from(value.to_string())
        }
        None => Body::empty(),
    };
    builder.body(body).unwrap()
}

async fn call(app: &axum::Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// The one stored `user_message` of a session, once it landed.
async fn user_line(graph: &MockGraphStore, session: Uuid) -> ChatEventRecord {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let lines: Vec<ChatEventRecord> = graph
            .get_chat_events(session, -1, 100)
            .await
            .unwrap()
            .into_iter()
            .filter(|e| e.event_type == "user_message")
            .collect();
        if let Some(line) = lines.first() {
            assert_eq!(lines.len(), 1, "one message, one stored line");
            return line.clone();
        }
        assert!(Instant::now() < deadline, "no user_message was stored");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn find_user_message(value: &Value) -> Option<Value> {
    match value {
        Value::Object(map) => {
            if map.get("type") == Some(&Value::String("user_message".into())) {
                return Some(value.clone());
            }
            map.values().find_map(find_user_message)
        }
        Value::Array(items) => items.iter().find_map(find_user_message),
        _ => None,
    }
}

fn all_keys(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, inner) in map {
                out.push(key.clone());
                all_keys(inner, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|i| all_keys(i, out)),
        _ => {}
    }
}

/// A public message without the fields that are different by nature (ids, order, time).
fn without_volatile(mut message: Value) -> Value {
    if let Some(map) = message.as_object_mut() {
        for key in ["id", "seq", "created_at"] {
            map.remove(key);
        }
    }
    message
}

fn composed_body() -> impl Fn(&Rig) -> Value {
    |rig: &Rig| {
        json!({
            "content": TYPED,
            "refs": [{"kind": "task", "id": rig.task_id}],
            "attachments": [rig.attachment_id],
        })
    }
}

/// REST, authenticated person: the line keeps the admitted turn id AND carries the author
/// and the TYPED text (not the composed one) in its private properties; the historical
/// ACK, the stored line and the public listing are exactly those of the server's own
/// account, which is never attributed.
#[tokio::test]
async fn rest_a_persons_direct_message_stores_its_provenance_and_changes_no_public_output() {
    let rig = rig().await;
    let app = crate::api::routes::create_router(rig.state.clone());
    let person = Uuid::new_v4();
    assert_ne!(
        person, rig.creator,
        "the author is not the session's creator"
    );
    let body = composed_body()(&rig);

    // A: a signed-in person. B: the server's account (same route, same body).
    let mut turn_ids = Vec::new();
    for (session, id, email) in [
        (rig.sessions[0], person, "ada@example.org"),
        (rig.sessions[1], Uuid::new_v4(), SERVICE_ACCOUNT_EMAIL),
    ] {
        let uri = format!("/api/chat/sessions/{session}/messages");
        let (status, ack) = call(&app, signed(id, email, "POST", &uri, Some(body.clone()))).await;
        assert_eq!(status, StatusCode::OK, "{ack}");
        // The historical ACK, exactly: these two keys.
        let mut keys: Vec<&str> = ack
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort();
        assert_eq!(keys, ["routed", "turn_id"]);
        assert_eq!(ack["routed"], "local");
        turn_ids.push(Uuid::parse_str(ack["turn_id"].as_str().unwrap()).unwrap());
    }

    // A: the admitted id, the composed public text, the private provenance.
    let line_a = user_line(&rig.graph, rig.sessions[0]).await;
    assert_eq!(line_a.id, turn_ids[0]);
    let stored: Value = serde_json::from_str(&line_a.data).unwrap();
    let composed = stored["content"].as_str().unwrap();
    assert!(composed.starts_with(TYPED), "{composed}");
    assert!(composed.contains("<po-refs>"), "the reference is folded in");
    assert!(
        composed.contains("<po-attachments>"),
        "the attachment is folded in"
    );
    assert!(
        !composed.contains(ATTACHMENT_BODY),
        "never the attachment body"
    );
    assert_ne!(composed, TYPED, "the stored text is the composed one");
    let read = rig
        .graph
        .get_chat_event_provenance(rig.sessions[0], turn_ids[0])
        .await
        .unwrap()
        .expect("the author's line carries its provenance");
    assert_eq!(read.provenance.actor, person);
    assert_ne!(read.provenance.actor, rig.creator);
    assert_eq!(read.visible_text, TYPED, "the text BEFORE composition");

    // B: same stored line, no provenance.
    let line_b = user_line(&rig.graph, rig.sessions[1]).await;
    assert_eq!(line_b.id, turn_ids[1]);
    assert!(
        rig.graph
            .get_chat_event_provenance(rig.sessions[1], turn_ids[1])
            .await
            .unwrap()
            .is_none(),
        "the server's own account is never attributed"
    );
    assert_eq!(
        line_a.data, line_b.data,
        "the stored public line is identical"
    );

    // The public listing: no author, no provenance key, identical to the unattributed one.
    let mut public = Vec::new();
    for session in rig.sessions {
        let uri = format!("/api/chat/sessions/{session}/messages");
        let (status, listing) =
            call(&app, signed(person, "ada@example.org", "GET", &uri, None)).await;
        assert_eq!(status, StatusCode::OK, "{listing}");
        assert!(
            !listing.to_string().contains(&person.to_string()),
            "the author never reaches a public reader"
        );
        let mut keys = Vec::new();
        all_keys(&listing, &mut keys);
        assert!(
            keys.iter()
                .all(|k| !k.contains("provenance") && k != "actor"),
            "{keys:?}"
        );
        public.push(without_volatile(
            find_user_message(&listing).expect("a user_message in the listing"),
        ));
    }
    assert_eq!(
        public[0], public[1],
        "an attributed line is listed exactly as an unattributed one"
    );
}

async fn open_ws(rig: &Rig, addr: std::net::SocketAddr, session: Uuid, claims: Claims) -> Client {
    let ticket = rig.state.ws_ticket_store.create_ticket(claims).await;
    let url = format!("ws://{addr}/ws/chat/{session}?last_event=999999999999999&ticket={ticket}");
    let (mut ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    ws.send(WsMessage::text("ready")).await.unwrap();
    frame_where(&mut ws, |v| v["type"] == "auth_ok").await;
    ws
}

async fn frame_where(ws: &mut Client, pred: impl Fn(&Value) -> bool) -> Value {
    loop {
        let msg = tokio::time::timeout(WAIT, ws.next())
            .await
            .expect("a frame within 10 s")
            .expect("the socket is open")
            .expect("a frame");
        if let WsMessage::Text(t) = msg {
            if let Ok(v) = serde_json::from_str::<Value>(t.as_str()) {
                if pred(&v) {
                    return v;
                }
            }
        }
    }
}

async fn serve(rig: &Rig) -> std::net::SocketAddr {
    let app = crate::api::routes::create_router(rig.state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

/// WS, authenticated person, direct frame (`queue` absent): the same provenance as REST.
/// The live `user_message` frame is the composed text and says nothing of the author.
#[tokio::test]
async fn ws_a_persons_direct_frame_stores_its_provenance_and_the_live_frame_is_unchanged() {
    let rig = rig().await;
    let addr = serve(&rig).await;
    let person = Uuid::new_v4();
    let session = rig.sessions[0];
    let claims = Claims::person(&person.to_string(), "ada@example.org", "Ada");
    let mut ws = open_ws(&rig, addr, session, claims).await;
    let frame = json!({"type": "user_message", "content": TYPED,
        "refs": [{"kind": "task", "id": rig.task_id}], "attachments": [rig.attachment_id]});
    ws.send(WsMessage::text(frame.to_string())).await.unwrap();
    let shown = frame_where(&mut ws, |v| v["type"] == "user_message").await;

    let line = user_line(&rig.graph, session).await;
    let stored: Value = serde_json::from_str(&line.data).unwrap();
    assert_eq!(
        shown["content"], stored["content"],
        "the live frame is the composed text"
    );
    assert_ne!(shown["content"], TYPED);
    assert!(
        !shown.to_string().contains(&person.to_string()),
        "the live frame says nothing of the author"
    );
    let read = rig
        .graph
        .get_chat_event_provenance(session, line.id)
        .await
        .unwrap()
        .expect("the author's line carries its provenance");
    assert_eq!(read.provenance.actor, person);
    assert_ne!(read.provenance.actor, rig.creator);
    assert_eq!(read.visible_text, TYPED, "the text BEFORE composition");
}

/// WS `queue: true` is the queue's branch (T3): the line is stored as before, with no
/// provenance, whoever signs in.
#[tokio::test]
async fn ws_the_queue_branch_stores_no_provenance() {
    let rig = rig().await;
    let addr = serve(&rig).await;
    let person = Uuid::new_v4();
    let session = rig.sessions[1];
    let claims = Claims::person(&person.to_string(), "ada@example.org", "Ada");
    let mut ws = open_ws(&rig, addr, session, claims).await;
    let frame = json!({"type": "user_message", "content": TYPED, "queue": true});
    ws.send(WsMessage::text(frame.to_string())).await.unwrap();
    let line = user_line(&rig.graph, session).await;
    assert!(
        rig.graph
            .get_chat_event_provenance(session, line.id)
            .await
            .unwrap()
            .is_none(),
        "the queue branch carries no stamp"
    );
}
