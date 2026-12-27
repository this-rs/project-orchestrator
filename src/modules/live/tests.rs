//! The sockets, with a server that listens and clients that connect to it.

mod activity;
mod beat;
mod changes;
mod execution;
mod journal;
mod keepalive;
mod opening;
mod permissions;
mod refs;
mod times;

use std::sync::Arc;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use uuid::Uuid;

use crate::api::handlers::ServerState;
use crate::chat::manager::{test_support, ChatManager};
use crate::events::{EntityType, EventEmitter};
use crate::neo4j::mock::MockGraphStore;
use crate::neo4j::traits::*;
use crate::runner::{RunnerState, TriggerSource};
use crate::test_helpers::{mock_app_state_with_graph, server_state_with, test_project_named};
use crate::AuthConfig;

const WAIT: Duration = Duration::from_secs(10);

type Client =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

struct Rig {
    state: Arc<ServerState>,
    graph: Arc<MockGraphStore>,
    manager: Arc<ChatManager>,
    addr: std::net::SocketAddr,
    stop: oneshot::Sender<()>,
    serving: JoinHandle<std::io::Result<()>>,
}

/// A server without authentication, over a store where nothing is. A test tells what happens on its bus.
async fn rig() -> Rig {
    rig_that_asks(None).await
}

async fn rig_that_asks(auth: Option<AuthConfig>) -> Rig {
    let graph = Arc::new(MockGraphStore::new());
    let app_state = mock_app_state_with_graph(graph.clone());
    let manager = Arc::new(ChatManager::new_without_memory(
        graph.clone(),
        app_state.meili.clone(),
        test_support::chat_config(),
    ));
    let state = server_state_with(app_state, Some(manager.clone()), auth).await;
    let app = crate::api::routes::create_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, asked) = oneshot::channel();
    let asked = async { asked.await.unwrap_or_default() };
    let serving = tokio::spawn(crate::listener::serve_until(listener, app, asked));
    Rig {
        state,
        graph,
        manager,
        addr,
        stop,
        serving,
    }
}

impl Rig {
    /// Opens a socket, says `ready`, and is told who it is.
    async fn connect(&self, path: &str) -> Client {
        let url = format!("ws://{}{path}", self.addr);
        let (mut ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
        ws.send(WsMessage::text("ready")).await.unwrap();
        frame_where(&mut ws, |v| v["type"] == "auth_ok").await;
        ws
    }

    /// The status that a socket is refused with.
    async fn refused(&self, path: &str) -> u16 {
        let url = format!("ws://{}{path}", self.addr);
        match tokio_tungstenite::connect_async(url).await {
            Err(tokio_tungstenite::tungstenite::Error::Http(response)) => {
                response.status().as_u16()
            }
            other => panic!("expected a refused upgrade, got {:?}", other.map(|_| ())),
        }
    }

    fn emit(&self, entity_type: EntityType, id: &str, payload: Value, project: Option<Uuid>) {
        self.state
            .event_bus
            .emit_updated(entity_type, id, payload, project.map(|p| p.to_string()));
    }

    async fn project(&self, name: &str) -> crate::neo4j::models::ProjectNode {
        let project = test_project_named(name);
        self.graph.create_project(&project).await.unwrap();
        project
    }

    async fn plan_run(&self, project: Option<Uuid>) -> Uuid {
        an_execution(&self.graph, project).await
    }
}

/// The next frame that is as asked.
async fn frame_that(ws: &mut Client, pred: impl Fn(&WsMessage) -> bool) -> WsMessage {
    loop {
        let msg = tokio::time::timeout(WAIT, ws.next())
            .await
            .expect("a frame within 10 s")
            .expect("the socket is open")
            .expect("a frame");
        if pred(&msg) {
            return msg;
        }
    }
}

/// The next one that says something as asked.
async fn frame_where(ws: &mut Client, pred: impl Fn(&Value) -> bool) -> Value {
    let says = |frame: &WsMessage| serde_json::from_str::<Value>(frame.to_text().ok()?).ok();
    let frame = frame_that(ws, |frame| says(frame).is_some_and(|v| pred(&v)));
    says(&frame.await).expect("it says something")
}

async fn kind(ws: &mut Client, wanted: &'static str) -> Value {
    frame_where(ws, move |v| v["kind"] == wanted).await
}

/// The execution of a plan, of this project, that is under way on a server which is not this one.
async fn an_execution(graph: &MockGraphStore, project: Option<Uuid>) -> Uuid {
    let (run, plan) = (Uuid::new_v4(), Uuid::new_v4());
    let mut run = RunnerState::new(run, plan, 1, TriggerSource::Manual);
    run.project_id = project;
    graph.create_plan_run(&run).await.unwrap();
    run.run_id
}

#[cfg(feature = "obrain-backend")]
mod browser_lag;
