//! The conversations by their routes, over a chat that runs: its program is what the test plays, or none.
//! What the routes answer without a chat is in `tests/api_contract.rs`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::api::handlers::OrchestratorState;
use crate::api::routes::create_router;
use crate::chat::manager::{test_support, ChatManager};
use crate::chat::types::ChatEvent;
use crate::neo4j::mock::MockGraphStore;
use crate::neo4j::models::ChatEventRecord;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::test_helpers::{
    agent_bearer, answers, asks, mock_app_state_with_graph, server_state_with,
    test_auth_config_with_root, test_bearer_token, test_chat_session,
};

mod anchors;
mod effort;
mod effort_live_tcp;
mod history;
mod mirrors;
mod permissions;
mod refs;
mod screens;
mod sessions;
mod setup;
mod talk;

fn auth_get(uri: &str) -> Request<Body> {
    asks(&test_bearer_token(), "GET", uri, None)
}

fn auth_json(method: &str, uri: &str, says: Value) -> Request<Body> {
    asks(&test_bearer_token(), method, uri, Some(&says))
}

fn auth_post(uri: &str, says: &str) -> Request<Body> {
    auth_json("POST", uri, serde_json::from_str(says).unwrap())
}

async fn call(app: &Router, asked: Request<Body>) -> (StatusCode, Value) {
    let (status, said) = answers(app, asked).await;
    (status, serde_json::from_str(&said).unwrap_or(Value::Null))
}

struct ActionHarness {
    app: Router,
    /// For what is called without the router, by who the middleware would have stopped.
    state: OrchestratorState,
    manager: Arc<ChatManager>,
    graph: Arc<dyn GraphStore>,
    mock: Arc<MockGraphStore>,
}

/// A chat whose program is at `cli_path`.
async fn action_harness(cli_path: Option<&str>) -> ActionHarness {
    action_harness_with(cli_path, true).await
}

async fn action_harness_with(cli_path: Option<&str>, refs_v1: bool) -> ActionHarness {
    action_harness_keeping(cli_path, refs_v1, None).await
}

/// [`action_harness_with`], what a person allows for good kept in `lasting_rules_dir`.
async fn action_harness_keeping(
    cli_path: Option<&str>,
    refs_v1: bool,
    lasting_rules_dir: Option<PathBuf>,
) -> ActionHarness {
    let mock = Arc::new(MockGraphStore::new());
    let app_state = mock_app_state_with_graph(mock.clone());
    let graph = app_state.neo4j.clone();
    let mut config = test_support::chat_config();
    config.claude_cli_path = cli_path.map(str::to_string);
    config.lasting_rules_dir = lasting_rules_dir;
    let chat = ChatManager::new_without_memory(graph.clone(), app_state.meili.clone(), config);
    let manager = Arc::new(chat.with_refs_v1(refs_v1));
    let accounts = Some(test_auth_config_with_root());
    let state = server_state_with(app_state, Some(manager.clone()), accounts).await;
    ActionHarness {
        app: create_router(state.clone()),
        state,
        manager,
        graph,
        mock,
    }
}

async fn seed_session(h: &ActionHarness) -> Uuid {
    let it = test_chat_session(None);
    h.graph.create_chat_session(&it).await.unwrap();
    it.id
}

async fn seed_event(h: &ActionHarness, sid: Uuid, seq: i64, kind: &str, says: ChatEvent) {
    let event = ChatEventRecord {
        id: Uuid::new_v4(),
        session_id: sid,
        seq,
        event_type: kind.to_string(),
        data: serde_json::to_string(&says).unwrap(),
        created_at: chrono::Utc::now(),
    };
    h.graph.store_chat_events(sid, vec![event]).await.unwrap();
}

fn msg_uri(sid: Uuid) -> String {
    format!("/api/chat/sessions/{sid}/messages")
}

fn perm_uri(sid: Uuid, rid: &str) -> String {
    format!("/api/chat/sessions/{sid}/permissions/{rid}")
}
