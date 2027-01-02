//! Network test of PO's real HTTP API, manager and runtime. Only the provider
//! and stores are scripted. No CLI, paid model, production endpoint or browser.
use super::*;
use crate::chat::agent_runtime::fake::FakeProvider;
use crate::chat::config::{ChatConfig, ProviderPath};
use nexus_claude::agent::{AgentEvent, ModelInfo, ReasoningEffort, StopReason};
use std::time::Duration;

fn config() -> ChatConfig {
    // All values are synthetic, not process credentials or operator settings.
    ChatConfig {
        provider_path: ProviderPath::Agent,
        mcp_server_path: "/unused/test-mcp-server".into(),
        nexus_tools_path: None,
        nexus_browser_path: None,
        obscura_path: None,
        default_model: "m".into(),
        max_sessions: 10,
        session_timeout: Duration::from_secs(1800),
        person_wait_cap: Duration::from_secs(300),
        neo4j_uri: "bolt://mock:7687".into(),
        neo4j_user: "mock".into(),
        neo4j_password: "mock".into(),
        meilisearch_url: "http://mock:7700".into(),
        meilisearch_key: "mock".into(),
        nats_url: None,
        max_turns: 10,
        permission: Default::default(),
        auto_continue: false,
        auto_review: Default::default(),
        retry: Default::default(),
        process_path: None,
        claude_cli_path: None,
        auto_update_cli: false,
        auto_update_app: false,
        jwt_secret: None,
        server_port: 0,
        session_token_expiry_secs: 600,
        read_only_mcp_tools: vec![],
        lasting_rules_dir: None,
        native_turn_timeout_secs: None,
        native_session_max_tokens: None,
    }
}

// Build the actual modular-router test state with the shared test harness.
// The provider alone is injected; the current manager, authentication and
// store are the same ones used by the other chat route tests.
async fn mock_server_state_with_chat_config(
    chat_config: ChatConfig,
    provider: Option<Arc<dyn crate::chat::agent_runtime::ProviderSource>>,
) -> OrchestratorState {
    let mock = Arc::new(MockGraphStore::new());
    let app_state = mock_app_state_with_graph(mock);
    let chat = ChatManager::new_without_memory(
        app_state.neo4j.clone(),
        app_state.meili.clone(),
        chat_config,
    );
    let manager = Arc::new(match provider {
        Some(source) => chat.with_provider_source(source),
        None => chat,
    });
    server_state_with(app_state, Some(manager), Some(test_auth_config_with_root())).await
}

struct Http {
    client: reqwest::Client,
    base: String,
    token: String,
}
impl Http {
    async fn call(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<serde_json::Value>,
        token: Option<&str>,
    ) -> (StatusCode, serde_json::Value) {
        let mut request = self.client.request(method, format!("{}{path}", self.base));
        if let Some(token) = token {
            request = request.header("authorization", token);
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        let response = request.send().await.expect("loopback HTTP response");
        let status = response.status();
        let body = response.bytes().await.expect("loopback HTTP body");
        (
            status,
            serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null),
        )
    }

    async fn get(&self, path: &str) -> serde_json::Value {
        let (status, body) = self
            .call(reqwest::Method::GET, path, None, Some(&self.token))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        body
    }

    async fn put(&self, path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        self.call(reqwest::Method::PUT, path, Some(body), Some(&self.token))
            .await
    }

    async fn post(&self, path: &str, body: serde_json::Value) -> serde_json::Value {
        let (status, body) = self
            .call(reqwest::Method::POST, path, Some(body), Some(&self.token))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        body
    }
}

// The unique synthetic session owns its token; unwind also revokes it.
struct AgentTokenGuard<'a> {
    sid: &'a str,
    jti: &'a str,
}

impl Drop for AgentTokenGuard<'_> {
    fn drop(&mut self) {
        crate::auth::agent_tokens::revoke_minted(self.sid, self.jti);
    }
}

fn applied(level: Option<ReasoningEffort>) -> AgentEvent {
    AgentEvent::ProviderNotice {
        kind: "reasoning_effort_applied".into(),
        data: json!({"provider":"claude-code", "requested":level, "applied":level}),
    }
}
fn done() -> AgentEvent {
    AgentEvent::Done {
        stop_reason: StopReason::Completed,
        subtype: Some("success".into()),
        is_error: false,
        result_text: None,
        usage: Default::default(),
        cost: Default::default(),
        duration_ms: 1,
        duration_api_ms: None,
        num_turns: 1,
        model: None,
        provider_session_id: Some("local-script".into()),
        structured_output: None,
        error: None,
    }
}
async fn wait_idle(manager: &crate::chat::ChatManager, sid: &str) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while manager.is_session_streaming(sid).await {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("scripted turn ends");
}
async fn observed(
    http: &Http,
    session: &str,
    wanted: serde_json::Value,
    applied: serde_json::Value,
    count: usize,
) -> Vec<serde_json::Value> {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let state = http.get(session).await;
            let messages = http.get(&format!("{session}/messages?limit=200")).await;
            let events = messages["messages"]
                .as_array()
                .expect("actual persisted event list")
                .iter()
                .filter(|e| e["type"] == "effort_changed")
                .cloned()
                .collect::<Vec<_>>();
            if state["effort"] == wanted
                && state["effort_applied"] == applied
                && events.len() == count
            {
                return events;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("GET and persisted event stream agree within 5 seconds")
}

#[tokio::test]
async fn live_tcp_effort_requested_applied_and_next_turn_with_real_router() {
    use ReasoningEffort::{Low, Medium};
    let fake = FakeProvider::new();
    let mut model = ModelInfo::new("m");
    model.supported_efforts = Some(vec![Low, Medium]);
    *fake.catalog.lock().unwrap() = vec![model];
    let state = mock_server_state_with_chat_config(config(), Some(Arc::new(fake.clone()))).await;
    let manager = state.chat_manager.as_ref().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("CI runner must permit TCP loopback");
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = create_router(state.clone());
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });
    let http = Http {
        client: reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap(),
        base,
        token: test_bearer_token(),
    };
    let cwd = tempfile::tempdir().unwrap();
    let opened = http
        .post(
            "/api/chat/sessions",
            json!({"message":"first local test turn", "model":"m", "provider":"claude-code",
                   "cwd":cwd.path(), "access":"read_only", "effort":"low"}),
        )
        .await;
    let sid = opened["session_id"].as_str().expect("real session opened");
    let id = Uuid::parse_str(sid).unwrap();
    let session = format!("/api/chat/sessions/{id}");
    let effort = format!("{session}/effort");
    assert_eq!(*fake.state.efforts.lock().unwrap(), vec![Some(Low)]);
    assert_eq!(fake.state.turns_started.lock().unwrap().len(), 1);
    assert!(manager.is_session_streaming(sid).await);
    let initial = http.get(&session).await;
    assert_eq!(initial["effort"], "low");
    assert!(initial["effort_applied"].is_null());

    // Change the next-turn choice during the *actual* first pending turn.
    // The following acknowledgement intentionally arrives after the HTTP PUT.
    let (status, changed) = http.put(&effort, json!({"effort":"medium"})).await;
    assert_eq!(status, StatusCode::OK, "{changed}");
    assert_eq!(changed["effort"], "medium");
    assert!(changed["effort_applied"].is_null());
    let (status, refused) = http.put(&effort, json!({"effort":"max"})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(refused["code"], "effort_not_supported");
    assert_eq!(refused["retryable"], false);
    assert_eq!(refused["supported"], json!(["low", "medium"]));
    let (status, invalid) = http.put(&effort, json!({"effort":42})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(invalid["code"], "invalid_effort");
    let (status, missing) = http
        .put(
            &format!("/api/chat/sessions/{}/effort", Uuid::new_v4()),
            json!({"effort":"medium"}),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(missing["code"], "session_not_found");
    let (status, _) = http
        .call(
            reqwest::Method::PUT,
            &effort,
            Some(json!({"effort":null})),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // A real, signed agent token must also be refused by the actual router.
    let binding = crate::auth::jwt::AgentSessionBinding {
        session_id: id.to_string(),
        ceiling: None,
        tool_profile: None,
        third_party: false,
    };
    let person = crate::auth::jwt::decode_jwt(
        http.token.strip_prefix("Bearer ").unwrap(),
        &state.auth_config.as_ref().unwrap().jwt_secret,
    )
    .unwrap();
    let (token, jti) = crate::auth::jwt::generate_session_token(
        &person,
        Some(&binding),
        &state.auth_config.as_ref().unwrap().jwt_secret,
        600,
    )
    .unwrap();
    let agent = format!("Bearer {token}");
    let guard = AgentTokenGuard { sid, jti: &jti };
    assert!(!crate::auth::agent_tokens::is_live(&jti));
    let agent_put = || {
        http.call(
            reqwest::Method::PUT,
            &effort,
            Some(json!({"effort":null})),
            Some(&agent),
        )
    };
    assert_eq!(agent_put().await.0, StatusCode::UNAUTHORIZED);
    crate::auth::agent_tokens::register(&jti, Some(sid));
    assert!(crate::auth::agent_tokens::is_live(&jti));
    assert_eq!(agent_put().await.0, StatusCode::FORBIDDEN);
    crate::auth::agent_tokens::revoke_minted(sid, &jti);
    assert!(!crate::auth::agent_tokens::is_live(&jti));
    assert_eq!(agent_put().await.0, StatusCode::UNAUTHORIZED);
    drop(guard);
    assert_eq!(http.get(&session).await["effort"], "medium");
    assert_eq!(*fake.state.efforts.lock().unwrap(), vec![Some(Low)]);

    fake.state.push(applied(Some(Low)));
    let first = observed(&http, &session, json!("medium"), json!("low"), 1).await;
    assert_eq!(first[0]["effort"], "low");
    assert_eq!(
        first[0]["requested"], "low",
        "this event belongs to the old turn"
    );
    assert_eq!(first[0]["source"], "user");
    fake.state.push(done());
    wait_idle(manager, sid).await;

    http.post(
        &format!("{session}/messages"),
        json!({"content":"second local test turn"}),
    )
    .await;
    assert_eq!(
        *fake.state.efforts.lock().unwrap(),
        vec![Some(Low), Some(Medium)]
    );
    assert_eq!(fake.state.turns_started.lock().unwrap().len(), 2);
    fake.state.push(applied(Some(Medium)));
    let second = observed(&http, &session, json!("medium"), json!("medium"), 2).await;
    assert_eq!(second[0], first[0], "the late event remains historical");
    assert_eq!(second[1]["requested"], "medium");
    assert_eq!(second[1]["effort"], "medium");
    assert!(second[0]["seq"].as_i64().unwrap() < second[1]["seq"].as_i64().unwrap());

    // Reset now, but do not reset the running provider until the next turn.
    let (status, reset) = http.put(&effort, json!({"effort":null})).await;
    assert_eq!(status, StatusCode::OK, "{reset}");
    assert!(reset["effort"].is_null());
    assert_eq!(reset["effort_applied"], "medium");
    assert_eq!(
        *fake.state.efforts.lock().unwrap(),
        vec![Some(Low), Some(Medium)]
    );
    fake.state.push(done());
    wait_idle(manager, sid).await;
    http.post(
        &format!("{session}/messages"),
        json!({"content":"third local test turn"}),
    )
    .await;
    assert_eq!(
        *fake.state.efforts.lock().unwrap(),
        vec![Some(Low), Some(Medium), None]
    );
    assert_eq!(fake.state.turns_started.lock().unwrap().len(), 3);
    fake.state.push(applied(None));
    let final_events = observed(&http, &session, json!(null), json!(null), 3).await;
    assert!(final_events[2]["effort"].is_null());
    assert_eq!(final_events[2]["source"], "default");
    fake.state.push(done());
    wait_idle(manager, sid).await;
    assert_eq!(fake.state.opened_specs.lock().unwrap().len(), 1);
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
}
