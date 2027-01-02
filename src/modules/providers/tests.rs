//! The engines that a person plugs in, by the routes of a person and by those of an agent: the same answers, and what an
//! agent does not decide.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use nexus_claude::agent::{AgentProvider, ContextWindow, ContextWindowSource, ModelInfo};
use nexus_claude::providers::claude_code::{ClaudeCodeConfig, ClaudeCodeProvider};
use serde_json::{json, Value};
use tower::ServiceExt;
use uuid::Uuid;

use super::instances::{default_first, measured, scan, shown};
use super::quotas::wrong;
use crate::api::handlers::OrchestratorState;
use crate::api::routes::create_router;
use crate::chat::provider::endpoint_guard::EndpointPolicy;
use crate::chat::provider::quota::ManualQuota;
use crate::chat::provider::settings::{self as st, InstanceRecord, GLOBAL, INSTANCE_PREFIX};
use crate::chat::{ChatConfig, ChatManager};
use crate::neo4j::mock::MockGraphStore;
use crate::test_helpers::{
    answers, asks, mock_app_state, server_state_with, test_auth_config, test_auth_config_with_root,
    test_bearer_token, test_project_named, ROOT_EMAIL,
};
use crate::AuthConfig;

mod consents;
mod instances;
mod remote;

const SECRET: &str = "test-secret-key-minimum-32-chars!!";
const KEY: &str =
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEXTCY3J636nEyMNqNrVj6HXnIXUnXL8sk4c5J6tek3N";
const FP: &str = "SHA256:lP63ZdLutNnRU0/59cDaFw2mPoJzdasi0I3zFrtS3Ak";

async fn app() -> (axum::Router, Arc<MockGraphStore>) {
    let graph = Arc::new(MockGraphStore::new());
    let app = crate::test_helpers::router_with_auth(graph.clone()).await;
    (app, graph)
}

/// A person's session token.
fn person() -> String {
    test_bearer_token()
}

fn with_root() -> Option<AuthConfig> {
    Some(test_auth_config_with_root())
}

/// A server with these accounts and the projects p and q, whose chat finds the Claude CLI or does not; `None`: it runs
/// none.
async fn server(claude_cli: Option<bool>, accounts: Option<AuthConfig>) -> OrchestratorState {
    let state = mock_app_state();
    for project in ["p", "q"].map(test_project_named) {
        state.neo4j.create_project(&project).await.unwrap();
    }
    let chat = claude_cli.map(|present| {
        let (graph, search) = (state.neo4j.clone(), state.meili.clone());
        let chat = ChatManager::new_without_memory(graph, search, ChatConfig::default());
        Arc::new(chat.with_claude_cli_present(present))
    });
    server_state_with(state, chat, accounts).await
}

async fn test_app() -> Router {
    create_router(server(None, with_root()).await)
}

fn auth_get(uri: &str) -> Request<Body> {
    asks(&person(), "GET", uri, None)
}

fn auth_json(method: &str, uri: &str, says: Value) -> Request<Body> {
    asks(&person(), method, uri, Some(&says))
}

/// The account of [`ROOT_EMAIL`]: its identifier comes from its address.
fn root_json(method: &str, uri: &str, says: Value) -> Request<Body> {
    let root = Uuid::new_v5(&Uuid::NAMESPACE_URL, ROOT_EMAIL.as_bytes());
    json_as(root, ROOT_EMAIL, method, uri, says)
}

/// Somebody who signed in, by OIDC for instance: their identifier says nothing of their address.
fn json_as(id: Uuid, email: &str, method: &str, uri: &str, says: Value) -> Request<Body> {
    let token = crate::auth::jwt::encode_jwt(id, email, "A Person", SECRET, 3600).unwrap();
    asks(&format!("Bearer {token}"), method, uri, Some(&says))
}

async fn reply(app: &Router, asked: Request<Body>) -> (StatusCode, Value) {
    let (status, said) = answers(app, asked).await;
    (status, serde_json::from_str(&said).unwrap_or(Value::Null))
}

fn deepseek(url: &str) -> Value {
    json!({
        "id": "deepseek", "kind": "openai_compatible", "label": "DeepSeek", "base_url": url,
        "default_model": "deepseek-chat", "cost_source": "priced", "credential_ref": "vault:deepseek"
    })
}

/// QUOTA: deleting an instance takes its quota with it. An id can be created again, and a
/// quota that outlived its instance would hold the NEW one out until a reset nobody can
/// explain. The stored document is what matters: the registry reloads it at startup.
#[tokio::test]
async fn deleting_an_instance_forgets_its_quota_so_a_new_one_starts_clean() {
    use crate::chat::provider::quota::QUOTA_PREFIX;

    let (app, graph) = app().await;
    let id = "deepseek-spent";
    let instance_key = format!("{INSTANCE_PREFIX}{id}");
    let quota_key = format!("{QUOTA_PREFIX}{id}");
    // An instance, and an account of it reported as used up until some instant.
    graph
        .put_llm_setting(GLOBAL, &instance_key, "{}")
        .await
        .unwrap();
    graph
        .put_llm_setting(
            GLOBAL,
            &quota_key,
            r#"{"windows":[],"source":"live","observed_at_ms":1792500000000,
                "exhaustion":{"resets_at_ms":1792900000000,"reset_known":true,
                "cause":"rate_limited"}}"#,
        )
        .await
        .unwrap();

    let gone = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/api/chat/providers/{id}"))
                .header("authorization", person())
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(gone.status(), axum::http::StatusCode::NO_CONTENT);

    assert!(
        graph
            .get_llm_setting(GLOBAL, &instance_key)
            .await
            .unwrap()
            .is_none(),
        "the instance itself is gone"
    );
    assert!(
        graph
            .get_llm_setting(GLOBAL, &quota_key)
            .await
            .unwrap()
            .is_none(),
        "its quota is gone too, or a new instance of the same id inherits it"
    );

    // The same id created again starts with nothing known about its account.
    graph
        .put_llm_setting(GLOBAL, &instance_key, "{}")
        .await
        .unwrap();
    assert!(
        graph
            .get_llm_setting(GLOBAL, &quota_key)
            .await
            .unwrap()
            .is_none(),
        "no quota is resurrected with the id"
    );
}

/// A chat session's token, its permission ceiling signed into it (B21).
fn session(id: &str, ceiling: Option<&str>) -> String {
    let bare = crate::test_helpers::test_bearer_token();
    let bare = bare.trim_start_matches("Bearer ");
    let human = crate::auth::jwt::decode_jwt(bare, SECRET).expect("the test token");
    let binding = crate::auth::jwt::AgentSessionBinding {
        session_id: id.to_string(),
        ceiling: ceiling.map(str::to_string),
        tool_profile: None,
        third_party: false,
    };
    let (token, jti) =
        crate::auth::jwt::generate_session_token(&human, Some(&binding), SECRET, 600)
            .expect("an agent token");
    crate::auth::agent_tokens::register(&jti, Some(id));
    format!("Bearer {token}")
}

async fn call(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
    token: &str,
) -> (u16, String) {
    let mut req = Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", token);
    let body = match body {
        Some(b) => {
            req = req.header("content-type", "application/json");
            Body::from(b.to_string())
        }
        None => Body::empty(),
    };
    let res = app
        .clone()
        .oneshot(req.body(body).expect("a request"))
        .await
        .expect("the router answers");
    let status = res.status().as_u16();
    let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
        .await
        .expect("a body");
    (status, String::from_utf8_lossy(&bytes).to_string())
}

/// A remote instance asking for the two grants: a pinned key and no-confirmation.
fn remote_machine() -> Value {
    json!({
        "id": "claude-code@n1",
        "kind": "claude_code_remote",
        "label": "n1",
        "host": "n1.example.net",
        "host_key": KEY,
        "remote_cwd": "/work/repo",
        "credential_ref": "vault:ssh-n1",
        "allow_trust": true,
    })
}

// ── the parity itself ──────────────────────────────────────────────────

/// Every refusal the person's route produces, the agent surface produces
/// byte for byte. This is what "no second path" means: an agent cannot get a
/// weaker validation, and the person's route does not get a stronger one.
#[tokio::test]
async fn the_agent_surface_answers_exactly_as_the_human_one() {
    let (app, _graph) = app().await;
    let token = person();
    let cases: Vec<(&str, Value)> = vec![
        (
            "an unknown kind",
            json!({"id": "x", "kind": "nope", "label": "X"}),
        ),
        ("no id at all", json!({"kind": "codex", "label": "X"})),
        (
            "an id that is not a slug",
            json!({"id": "Not A Slug", "label": "X"}),
        ),
        (
            "the built-in id",
            json!({"id": "claude-code", "label": "X", "base_url": "https://api.example.com/v1"}),
        ),
        (
            "a credential VALUE instead of a reference",
            json!({"id": "x", "label": "X", "base_url": "https://api.example.com/v1",
                   "credential_ref": "sk-live-0123456789"}),
        ),
        (
            "an env reference that is not in the allow-list",
            json!({"id": "x", "label": "X", "base_url": "https://api.example.com/v1",
                   "credential_ref": "env:NOT_ALLOWED_VAR"}),
        ),
        (
            "a remote field on a URL instance",
            json!({"id": "x", "label": "X", "base_url": "https://api.example.com/v1",
                   "allow_trust": true}),
        ),
        (
            "a remote machine without a working directory",
            json!({"id": "claude-code@n1", "kind": "claude_code_remote", "label": "n1",
                   "host": "n1.example.net", "host_key": KEY,
                   "credential_ref": "vault:ssh-n1"}),
        ),
        (
            "a host key that is not a key",
            json!({"id": "claude-code@n1", "kind": "claude_code_remote", "label": "n1",
                   "host": "n1.example.net", "host_key": "ssh-ed25519 not*base64*at-all",
                   "remote_cwd": "/work", "credential_ref": "vault:ssh-n1"}),
        ),
        (
            "an ssh key that does not come from the vault",
            json!({"id": "claude-code@n1", "kind": "claude_code_remote", "label": "n1",
                   "host": "n1.example.net", "host_key": KEY,
                   "remote_cwd": "/work", "credential_ref": "env:SSH_KEY"}),
        ),
        (
            "an ssh host that looks like an option",
            json!({"id": "claude-code@n1", "kind": "claude_code_remote", "label": "n1",
                   "host": "-oProxyCommand=sh", "host_key": KEY,
                   "remote_cwd": "/work", "credential_ref": "vault:ssh-n1"}),
        ),
        (
            "plain http towards a public host",
            json!({"id": "x", "label": "X", "base_url": "http://api.example.com/v1"}),
        ),
        (
            "a URL with a credential inside it",
            json!({"id": "x", "label": "X", "base_url": "https://user:pw@api.example.com/v1"}),
        ),
        (
            "an acp agent that is not declared",
            json!({"id": "x", "kind": "acp", "label": "X", "preset": "sh -c id"}),
        ),
        (
            "a base URL on a process kind",
            json!({"id": "x", "kind": "codex", "label": "X", "base_url": "https://api.example.com/v1"}),
        ),
        (
            "an unknown cost source",
            json!({"id": "x", "kind": "codex", "label": "X", "cost_source": "guesswork"}),
        ),
    ];
    for (label, body) in cases {
        let (human_status, human_body) = call(
            &app,
            "POST",
            "/api/chat/providers",
            Some(body.clone()),
            &token,
        )
        .await;
        let (agent_status, agent_body) = call(
            &app,
            "POST",
            "/api/agent/providers",
            Some(body.clone()),
            &token,
        )
        .await;
        assert_eq!(human_status, agent_status, "{label}: status\n{body}");
        assert_eq!(human_body, agent_body, "{label}: body\n{body}");
        // A parity test where everything is refused for a good reason proves
        // nothing unless it also proves these ARE refusals.
        assert!(
            human_status >= 400,
            "{label}: both surfaces accepted it ({human_status}) — the case is not a \
             refusal any more, find another one\n{body}\n{human_body}"
        );
    }
}

/// The same on the other verbs: reading, editing, removing.
#[tokio::test]
async fn the_agent_surface_answers_like_the_human_one_on_every_verb() {
    let (app, _graph) = app().await;
    let token = person();
    let patch = json!({"base_url": "http://api.example.com/v1"});
    let cases: Vec<(&str, &str, &str, &str, Option<Value>)> = vec![
        (
            "a stored instance nobody created",
            "GET",
            "/api/chat/providers/ghost",
            "/api/agent/providers/ghost",
            None,
        ),
        (
            "the built-in instance",
            "GET",
            "/api/chat/providers/claude-code",
            "/api/agent/providers/claude-code",
            None,
        ),
        (
            "the health of an instance nobody created",
            "GET",
            "/api/chat/providers/ghost/status",
            "/api/agent/providers/ghost/status",
            None,
        ),
        (
            "the models of an instance nobody created",
            "GET",
            "/api/chat/providers/ghost/models",
            "/api/agent/providers/ghost/models",
            None,
        ),
        (
            "a patch of an instance nobody created",
            "PATCH",
            "/api/chat/providers/ghost",
            "/api/agent/providers/ghost",
            Some(patch),
        ),
        (
            "a patch of the built-in instance",
            "PATCH",
            "/api/chat/providers/claude-code",
            "/api/agent/providers/claude-code",
            Some(json!({"label": "mine"})),
        ),
        (
            "the removal of an instance nobody created",
            "DELETE",
            "/api/chat/providers/ghost",
            "/api/agent/providers/ghost",
            None,
        ),
        (
            "the removal of the built-in instance",
            "DELETE",
            "/api/chat/providers/claude-code",
            "/api/agent/providers/claude-code",
            None,
        ),
    ];
    for (label, method, human_uri, agent_uri, body) in cases {
        let (human_status, human_body) = call(&app, method, human_uri, body.clone(), &token).await;
        let (agent_status, agent_body) = call(&app, method, agent_uri, body.clone(), &token).await;
        assert_eq!(human_status, agent_status, "{label}: status");
        assert_eq!(human_body, agent_body, "{label}: body");
        assert!(human_status >= 400, "{label}: accepted ({human_status})");
    }
}

// ── what an agent may not give itself ──────────────────────────────────

/// The point of the tool: a chat session with no special mode can still add
/// the machines and endpoints it needs, as long as it grants nothing.
#[tokio::test]
async fn an_agent_adds_an_instance_that_grants_nothing() {
    let (app, graph) = app().await;
    let (status, body) = call(
        &app,
        "POST",
        "/api/agent/providers",
        Some(json!({"id": "lagent", "kind": "codex", "label": "Codex"})),
        &session("sess-1", Some("default")),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    assert!(
        body.contains("lagent"),
        "the created instance comes back: {body}"
    );
    // The store is the same one the settings page reads (one store, not two).
    assert!(graph
        .get_llm_setting(GLOBAL, "instance:lagent")
        .await
        .unwrap()
        .is_some());
    // Nothing was granted, so nothing was journaled.
    assert!(graph
        .list_llm_settings("journal", "provider:")
        .await
        .unwrap()
        .is_empty());
}

/// A machine that runs WITHOUT asking, on a session that still asks: refused,
/// nothing stored, stable code.
#[tokio::test]
async fn an_agent_in_default_cannot_trust_a_machine() {
    let (app, graph) = app().await;
    let (status, body) = call(
        &app,
        "POST",
        "/api/agent/providers",
        Some(remote_machine()),
        &session("sess-2", Some("default")),
    )
    .await;
    assert_eq!(status, 403, "{body}");
    assert!(
        body.contains("provider_trust_needs_a_human"),
        "the refusal names the grant: {body}"
    );
    assert!(
        graph
            .get_llm_setting(GLOBAL, "instance:claude-code@n1")
            .await
            .unwrap()
            .is_none(),
        "nothing is stored when the grant is refused"
    );
}

/// The same call on a session the person put in trust: accepted, and the
/// journal names the caller, the session and both grants.
#[tokio::test]
async fn an_agent_in_trust_adds_the_machine_and_the_grant_is_journaled() {
    let (app, graph) = app().await;
    let (status, body) = call(
        &app,
        "POST",
        "/api/agent/providers",
        Some(remote_machine()),
        &session("sess-3", Some("bypassPermissions")),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let rows = graph
        .list_llm_settings("journal", "provider:")
        .await
        .unwrap();
    assert_eq!(rows.len(), 1, "one grant, one line: {rows:?}");
    let entry: Value = serde_json::from_str(&rows[0].1).expect("a journal entry");
    assert_eq!(entry["session"], "sess-3");
    assert_eq!(entry["instance"], "claude-code@n1");
    assert_eq!(entry["ceiling"], "bypassPermissions");
    assert_eq!(
        entry["grants"],
        json!([
            "provider_trust_needs_a_human",
            "provider_host_key_needs_a_human"
        ])
    );
    assert!(
        entry["caller"].as_str().is_some_and(|c| !c.is_empty()),
        "the calling identity is in the line: {entry}"
    );
    // Not a secret anywhere in what was written.
    assert!(!rows[0].1.contains("PRIVATE KEY"));
}

/// A patch only grants what it CHANGES: sending back the value an instance
/// already has is not a new agreement.
#[tokio::test]
async fn a_patch_that_changes_nothing_grants_nothing() {
    let (app, graph) = app().await;
    let person = person();
    let (status, body) = call(
        &app,
        "POST",
        "/api/chat/providers",
        Some(remote_machine()),
        &person,
    )
    .await;
    assert_eq!(status, 201, "{body}");
    // An agent of a session that does NOT run in trust patches it, re-sending
    // the same `allow_trust`: no change, no grant, no refusal.
    let (status, body) = call(
        &app,
        "PATCH",
        "/api/agent/providers/claude-code@n1",
        Some(json!({"allow_trust": true, "host_key": KEY, "label": "n1 renamed"})),
        &session("sess-4", Some("default")),
    )
    .await;
    assert_eq!(status, 200, "a no-op grant must not be refused: {body}");
    assert!(body.contains("n1 renamed"), "{body}");
    assert!(
        graph
            .list_llm_settings("journal", "provider:")
            .await
            .unwrap()
            .is_empty(),
        "a patch that widens nothing writes no approval"
    );
}

/// And when it does widen: refused for an agent in default, accepted in trust.
#[tokio::test]
async fn an_agent_cannot_flip_trust_on_an_instance_that_has_none() {
    let (app, _graph) = app().await;
    let person = person();
    let (status, body) = call(
        &app,
        "POST",
        "/api/chat/providers",
        Some(json!({
            "id": "claude-code@n2", "kind": "claude_code_remote", "label": "n2",
            "host": "n2.example.net", "host_key": KEY,
            "remote_cwd": "/work", "credential_ref": "vault:ssh-n2",
        })),
        &person,
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let (status, body) = call(
        &app,
        "PATCH",
        "/api/agent/providers/claude-code@n2",
        Some(json!({"allow_trust": true})),
        &session("sess-5", Some("ask")),
    )
    .await;
    assert_eq!(status, 403, "{body}");
    assert!(body.contains("provider_trust_needs_a_human"), "{body}");
}

/// The person's route keeps its rule (A25): an agent token cannot write it,
/// even in trust — the agent has its own door, with its own refusals.
#[tokio::test]
async fn the_persons_route_still_refuses_an_agent_token() {
    let (app, _graph) = app().await;
    let agent = session("sess-6", Some("bypassPermissions"));
    for (method, uri, body) in [
        (
            "POST",
            "/api/chat/providers",
            Some(json!({"id": "lagent", "kind": "codex", "label": "X"})),
        ),
        (
            "PATCH",
            "/api/chat/providers/x",
            Some(json!({"label": "X"})),
        ),
        ("DELETE", "/api/chat/providers/x", None),
    ] {
        let (status, body) = call(&app, method, uri, body, &agent).await;
        assert_eq!(status, 403, "{method} {uri}: {body}");
    }
}

#[tokio::test]
async fn a_codex_window_roundtrips_through_agent_update_store_get_and_list() {
    let (app, graph) = app().await;
    let token = session("codex-window-roundtrip", Some("default"));
    let id = "codex-window-roundtrip";
    let route = format!("/api/agent/providers/{id}");
    let (status, body) = call(
        &app,
        "POST",
        "/api/agent/providers",
        Some(json!({
            "id": id, "kind": "codex", "label": "Codex window fixture",
            "credential_ref": "none", "cost_source": "subscription",
        })),
        &token,
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let created: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(created.get("context_window"), Some(&Value::Null));
    let (status, body) = call(
        &app,
        "PATCH",
        &route,
        Some(json!({"context_window": 272_000})),
        &token,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let updated: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(updated["context_window"], json!(272_000));
    assert_eq!(updated["consents_invalidated"], json!(false));
    assert_eq!(updated["auto_consent"], json!(false));
    let key = format!("{INSTANCE_PREFIX}{id}");
    let stored: InstanceRecord =
        serde_json::from_str(&graph.get_llm_setting(GLOBAL, &key).await.unwrap().unwrap()).unwrap();
    assert_eq!(stored.context_window, Some(272_000));
    assert!(!stored.auto_consent);
    let caps = crate::chat::provider::native_factory::declared_capabilities(&stored);
    let window = caps
        .context_window
        .expect("stored declaration reaches actual SDK caps without opening a process");
    assert_eq!(window.value, 272_000);
    assert_eq!(
        window.source,
        nexus_claude::agent::ContextWindowSource::Configured
    );
    for (route, auth) in [
        (route.clone(), token.clone()),
        (format!("/api/chat/providers/{id}"), person()),
    ] {
        let (status, body) = call(&app, "GET", &route, None, &auth).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["context_window"],
            json!(272_000)
        );
    }
    let (status, body) = call(&app, "GET", "/api/agent/providers", None, &token).await;
    assert_eq!(status, 200, "{body}");
    let list: Value = serde_json::from_str(&body).unwrap();
    let listed = list["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == id)
        .unwrap();
    assert_eq!(listed["context_window"], json!(272_000));
    // Absent preserves the floor, null clears it; neither grants consent.
    for patch in [
        json!({"label": "label only"}),
        json!({"context_window": null}),
    ] {
        let expected = if patch.get("context_window").is_some() {
            Value::Null
        } else {
            json!(272_000)
        };
        let (status, body) = call(&app, "PATCH", &route, Some(patch), &token).await;
        assert_eq!(status, 200, "{body}");
        let view: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(view.get("context_window"), Some(&expected));
        assert_eq!(view["consents_invalidated"], json!(false));
        assert_eq!(view["auto_consent"], json!(false));
    }
    let cleared: InstanceRecord =
        serde_json::from_str(&graph.get_llm_setting(GLOBAL, &key).await.unwrap().unwrap()).unwrap();
    assert_eq!(cleared.context_window, None);
    assert!(
        crate::chat::provider::native_factory::declared_capabilities(&cleared)
            .context_window
            .is_none()
    );
    assert!(
        graph
            .list_llm_settings("journal", "provider:")
            .await
            .unwrap()
            .is_empty(),
        "metadata is not a permission grant"
    );
}

/// Reading what the settings page reads, with a session token: the tool has
/// to be usable, and it never hands back a secret.
#[tokio::test]
async fn an_agent_reads_the_instances_it_needs() {
    let (app, _graph) = app().await;
    let person = person();
    let (status, body) = call(
        &app,
        "POST",
        "/api/chat/providers",
        Some(json!({
            "id": "nim", "label": "NVIDIA NIM",
            "base_url": "https://integrate.api.nvidia.com/v1",
            "credential_ref": "vault:nvidia-nim",
        })),
        &person,
    )
    .await;
    // No network here: the endpoint guard resolves `integrate.api.nvidia.com`.
    // It either resolves (201) or does not (400) — never a 500, and never a
    // secret in the body.
    assert!(status == 201 || status == 400, "{status} {body}");
    let agent = session("sess-7", Some("default"));
    let (status, body) = call(&app, "GET", "/api/agent/providers", None, &agent).await;
    assert_eq!(status, 200, "{body}");
    let listed: Value = serde_json::from_str(&body).expect("a listing");
    assert!(listed["providers"].is_array(), "{body}");
    assert!(!body.contains("sk-"), "never a value: {body}");
}

/// A fake `ssh-keyscan`: a shell script printing `body`.
fn script(dir: &tempfile::TempDir, body: &str) -> String {
    let path = dir.path().join("fake-keyscan");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path.display().to_string()
}

#[test]
fn the_first_valid_key_line_is_parsed_and_noise_is_skipped() {
    let out = format!(
        "# build-1:22 SSH-2.0-OpenSSH\n\nbuild-1 ssh-rsa not*base64*key-at-all\nbuild-1 ssh-ed25519\nbuild-1 {KEY}\nbuild-1 ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQC7\n"
    );
    let (key, fp) = scan::read(&out).expect("a key");
    assert_eq!(key, KEY);
    assert_eq!(fp, FP);
    assert!(scan::read("# only a comment\n").is_none());
    assert!(scan::read("host ssh-ed25519 AAAA\n").is_none());
    assert!(
        scan::read("host ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEXTCY3J636n extra words\n").is_none()
    );
}

#[test]
fn the_host_always_follows_the_end_of_options_marker() {
    let args = scan::asks("build-1.example.net", 2222);
    let end = args.iter().position(|a| a == "--").expect("a `--`");
    assert_eq!(args[end + 1], "build-1.example.net");
    assert_eq!(end + 2, args.len());
    assert_eq!(&args[..2], ["-T", "5"]);
    assert!(args.windows(2).any(|w| w == ["-p", "2222"]));
    assert!(args.windows(2).any(|w| w == ["-t", "ed25519,ecdsa,rsa"]));
}

#[tokio::test]
async fn a_scan_returns_the_key_and_its_fingerprint() {
    let dir = tempfile::TempDir::new().unwrap();
    let program = script(&dir, &format!("printf 'h {KEY}\\n'"));
    let (key, fp) = scan::run(&program, &scan::asks("h", 22), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!((key.as_str(), fp.as_str()), (KEY, FP));
}

#[tokio::test]
async fn a_scan_that_hangs_is_cut_at_the_deadline() {
    let dir = tempfile::TempDir::new().unwrap();
    let program = script(&dir, "sleep 30");
    let started = Instant::now();
    let r = scan::run(&program, &[], Duration::from_millis(300)).await;
    assert_eq!(r, Err(scan::Failed::NoKey));
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn a_scan_that_never_stops_writing_is_capped() {
    let dir = tempfile::TempDir::new().unwrap();
    let program = script(&dir, "yes 'host ssh-ed25519 junk'");
    let started = Instant::now();
    let mut r = scan::run(&program, &[], Duration::from_secs(8)).await;
    // The shared CI runner is occasionally memory/load-starved and a
    // fork/exec fails with EAGAIN, surfacing as NotAvailable. That is an
    // ENVIRONMENT failure, not a regression of the output ceiling, so retry
    // a bounded number of times before trusting the verdict.
    for _ in 0..5 {
        if !matches!(r, Err(scan::Failed::NotHere)) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        r = scan::run(&program, &[], Duration::from_secs(8)).await;
    }
    assert_eq!(r, Err(scan::Failed::NoKey));
    assert!(
        started.elapsed() < Duration::from_secs(6),
        "the output ceiling must end the read, not the deadline"
    );
}

#[tokio::test]
async fn a_missing_program_is_not_available() {
    let r = scan::run("/nonexistent/ssh-keyscan", &[], Duration::from_secs(1)).await;
    assert_eq!(r, Err(scan::Failed::NotHere));
}

// ---- RL5: the route reads the measured numbers -----------------------------

#[test]
fn the_limits_route_reads_the_gate_when_there_is_one() {
    use crate::chat::provider::limits::{Ask, Gate};
    let limit = st::RateLimit {
        kind: st::RateLimitKind::Requests,
        window: st::RateLimitWindow::Unit(st::RateLimitUnit::Minute),
        calendar: None,
        max: 5.0,
        scope: st::RateLimitScope::Instance(st::InstanceScope::Instance),
    };
    let record = st::InstanceRecord {
        id: "deepseek".into(),
        rate_limit: vec![limit.clone()],
        ..Default::default()
    };
    // Nothing is counting: the settled shape, unknown and null.
    let unmeasured = measured(None, &record);
    assert_eq!(unmeasured.limits[0].used, None);
    // A gate that admitted one call: the measured number.
    let gate = Gate::unlimited();
    assert!(gate
        .admit("deepseek", &[limit], &Ask::default())
        .is_admitted());
    let counted = measured(Some(&gate), &record);
    // A unit window is a bucket that refills continuously: a hair under one.
    assert!(counted.limits[0].used.is_some_and(|u| u > 0.9 && u <= 1.0));
    assert!(counted.limits[0]
        .remaining
        .is_some_and(|r| (4.0..4.1).contains(&r)));
}

// ---- RL7: the limits travel with the instance, and never as a value ------

#[test]
fn the_instance_view_carries_the_limits_and_never_a_value() {
    let draft = st::InstanceDraft {
        id: Some("nim".into()),
        kind: Some("openai_compatible".into()),
        base_url: Some("https://integrate.api.nvidia.com/v1".into()),
        credential_ref: Some("vault:nvidia-nim".into()),
        rate_limit: serde_json::from_value(serde_json::json!([
            {"kind": "requests", "window": "minute", "max": 40.0,
             "scope": {"credential": "vault:nvidia-nim"}}
        ]))
        .expect("the golden limit"),
        ..Default::default()
    };
    let record = st::record_from_draft(&draft, &EndpointPolicy::default(), &[]).unwrap();
    let view = shown(&record);
    assert_eq!(view["rate_limit"].as_array().unwrap().len(), 1);
    assert_eq!(
        view["rate_limit"][0]["scope"]["credential"], "vault:nvidia-nim",
        "the reference is what the response names"
    );
    let text = view.to_string();
    assert!(text.contains("vault:nvidia-nim"), "{text}");
    assert!(!text.contains("sk-"), "never a value: {text}");
    // And an instance that never configured a limit carries an EMPTY list: no
    // default limit is invented for it.
    let plain = InstanceRecord {
        id: "plain".into(),
        ..Default::default()
    };
    assert_eq!(shown(&plain)["rate_limit"], serde_json::json!([]));
}

#[test]
fn the_instance_view_exposes_the_declared_window_and_explicit_unknown() {
    let mut record = InstanceRecord {
        id: "codex-window".into(),
        kind: "codex".into(),
        context_window: Some(272_000),
        ..Default::default()
    };
    let view = shown(&record);
    assert_eq!(view.get("context_window"), Some(&json!(272_000)));
    assert!(crate::mcp::formatter::json_to_compact(&view).contains("context_window: 272000"));
    record.context_window = None;
    let unknown = shown(&record);
    assert_eq!(
        unknown.get("context_window"),
        Some(&Value::Null),
        "unknown is explicit in the API, not an omitted field"
    );
}

#[test]
fn the_instance_view_exposes_the_vision_declaration_and_probe() {
    let mut draft = st::InstanceDraft {
        id: Some("nim".into()),
        kind: Some("openai_compatible".into()),
        base_url: Some("https://integrate.api.nvidia.com/v1".into()),
        credential_ref: Some("vault:nvidia-nim".into()),
        ..Default::default()
    };
    draft.vision = Some(true);
    draft.vision_probe = Some(true);
    let record = st::record_from_draft(&draft, &EndpointPolicy::default(), &[]).unwrap();
    let view = shown(&record);
    // The settings round-trip: a declaration and a probe opt-in come back, so
    // they are not write-only.
    assert_eq!(view["vision"], serde_json::json!(true));
    assert_eq!(view["vision_probe"], serde_json::json!(true));
    // Nothing declared claims nothing: `null`, probe off.
    let plain = InstanceRecord {
        id: "plain".into(),
        ..Default::default()
    };
    let view = shown(&plain);
    assert!(view["vision"].is_null());
    assert_eq!(view["vision_probe"], serde_json::json!(false));
}

#[test]
fn the_limits_report_of_an_instance_is_the_golden_shape() {
    let path = format!(
        "{}/tests/fixtures/rate_limit/limits.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let limits: Vec<st::RateLimit> = serde_json::from_value(
        serde_json::from_str::<serde_json::Value>(&text).unwrap()["limits"].clone(),
    )
    .expect("the golden limits");
    let draft = st::InstanceDraft {
        id: Some("deepseek".into()),
        kind: Some("openai_compatible".into()),
        base_url: Some("https://api.deepseek.com/v1".into()),
        credential_ref: Some("vault:deepseek".into()),
        rate_limit: limits,
        ..Default::default()
    };
    let record = st::record_from_draft(&draft, &EndpointPolicy::default(), &[]).unwrap();
    let report = serde_json::to_value(st::rate_limit_report(&record)).unwrap();
    // The very shape the status route answers and the frontend reads.
    assert_eq!(report["provider_id"], "deepseek");
    assert_eq!(report["status"], "unknown");
    assert_eq!(report["limits"].as_array().unwrap().len(), 5);
    assert_eq!(report["limits"][3]["credential"], "vault:nvidia-nim");
    assert!(report["limits"][0]["used"].is_null());
    assert!(!report.to_string().contains("sk-"));
}

// ---- the models that an endpoint lists ------------------------------------

/// The default comes first, whole, and once; one that the endpoint does not list is kept, and nothing is invented of it.
#[test]
fn the_default_comes_first_and_keeps_what_is_known_of_it() {
    let listed = |ids: &[&str]| ids.iter().map(|id| ModelInfo::new(*id)).collect::<Vec<_>>();
    let ids = |models: &[ModelInfo]| models.iter().map(|it| it.id.clone()).collect::<Vec<_>>();
    for (given, default, order) in [
        (&["b", "a"][..], None, &["b", "a"][..]),
        (&["a", "b", "c", "a"], Some("b"), &["b", "a", "c"]),
        (&["a"], Some("z"), &["z", "a"]),
    ] {
        assert_eq!(ids(&default_first(listed(given), default)), order);
    }
    let mut seen = ModelInfo::new("vision");
    seen.supports_images = Some(true);
    seen.context_window = Some(ContextWindow {
        value: 128_000,
        source: ContextWindowSource::Catalog,
    });
    let models = default_first(vec![ModelInfo::new("text"), seen.clone()], Some("vision"));
    assert_eq!(models[0], seen);
    let models = default_first(listed(&["listed"]), Some("configured"));
    let unknown = (models[0].supports_images, models[0].context_window);
    assert_eq!(unknown, (None, None));
}

// ---- what a person says of a quota -----------------------------------------

const NOW: u64 = 1_792_500_000_000;

fn manual(until: Option<u64>) -> ManualQuota {
    ManualQuota {
        exhausted_until_ms: until,
        utilization: None,
        resets_at_ms: None,
        window: None,
    }
}

#[test]
fn a_plausible_entry_is_accepted() {
    assert_eq!(wrong(&manual(Some(NOW + 3_600_000)), NOW), None);
    let gauge = ManualQuota {
        exhausted_until_ms: None,
        utilization: Some(0.4),
        resets_at_ms: Some(NOW + 86_400_000),
        window: Some("seven_day".into()),
    };
    assert_eq!(wrong(&gauge, NOW), None);
}

#[test]
fn a_typo_is_refused_with_its_reason() {
    assert!(wrong(&manual(None), NOW).is_some(), "nothing said");
    let far = wrong(&manual(Some(NOW + 500 * 86_400_000)), NOW);
    assert!(far.unwrap().contains("400 days"));
    let mut bad = manual(Some(NOW + 1000));
    bad.utilization = Some(1.5);
    assert!(wrong(&bad, NOW).is_some());
    let mut bad = manual(Some(NOW + 1000));
    bad.window = Some("a b".into());
    assert!(wrong(&bad, NOW).is_some());
}

/// Only a person writes it, and anybody who is signed in reads it.
#[test]
fn a_quota_is_said_by_a_person() {
    use crate::auth::middleware::is_human_only_mutation;
    use axum::http::Method;
    let one = "/api/chat/providers/claude-code/quota";
    for (method, path, refused) in [
        (Method::PUT, one, true),
        (Method::DELETE, one, true),
        (Method::GET, one, false),
        (Method::GET, "/api/chat/provider-quotas", false),
    ] {
        assert_eq!(is_human_only_mutation(&method, path), refused, "{method}");
    }
}

// ---- what would go elsewhere ------------------------------------------------

/// A key goes where a person said, and so does the content of the projects when nobody is asked: an agent that points an
/// instance elsewhere takes neither along.
#[tokio::test]
async fn an_agent_sends_no_key_and_no_project_elsewhere() {
    let (app, graph) = app().await;
    let (here, there) = ("http://127.0.0.1:9/v1", "http://127.0.0.1:10/v1");
    let instance = |id: &str, more: Value| {
        let mut it = json!({"id": id, "kind": "openai_compatible", "base_url": here});
        for (said, value) in more.as_object().unwrap() {
            it[said] = value.clone();
        }
        Some(it)
    };
    let (all, mine) = ("/api/chat/providers", "/api/agent/providers");
    for it in [
        instance("keyed", json!({"credential_ref": "vault:a-key"})),
        instance("open", json!({"auto_consent": true})),
    ] {
        let (status, why) = call(&app, "POST", all, it, &person()).await;
        assert_eq!(status, 201, "{why}");
    }
    let asks = session("sess-6", Some("default"));
    let patch = async |id: &str, says: Value, who: &str| {
        let to = format!("{mine}/{id}");
        call(&app, "PATCH", &to, Some(says), who).await
    };
    let (key, consent) = (
        "provider_credential_needs_a_human",
        "provider_consent_needs_a_human",
    );
    for (id, says, code) in [
        ("keyed", json!({"base_url": there}), key),
        ("keyed", json!({"credential_ref": "vault:another"}), key),
        ("keyed", json!({"auto_consent": true}), consent),
        ("open", json!({"base_url": there}), consent),
    ] {
        let (status, why) = patch(id, says.clone(), &asks).await;
        assert!(
            status == 403 && why.contains(code),
            "{says}: {status} {why}"
        );
    }
    let made = instance("mine", json!({"auto_consent": true}));
    let (status, why) = call(&app, "POST", mine, made, &asks).await;
    assert!(status == 403 && why.contains(consent), "{status} {why}");

    // What takes nothing along is theirs to change; the key does not come back once it was left.
    for says in [
        json!({"label": "another name"}),
        json!({"credential_ref": "none", "base_url": there}),
    ] {
        let (status, why) = patch("keyed", says, &asks).await;
        assert_eq!(status, 200, "{why}");
    }
    let back = json!({"credential_ref": "vault:a-key"});
    let (status, why) = patch("keyed", back.clone(), &asks).await;
    assert!(status == 403 && why.contains(key), "{status} {why}");
    let journal = async || {
        let all = graph.list_llm_settings("journal", "provider:");
        all.await.unwrap()
    };
    assert!(journal().await.is_empty());

    // A person who lets a session run without asking accepted it, and can read that it was done.
    let trusted = session("sess-7", Some("trust"));
    let (status, why) = patch("keyed", back, &trusted).await;
    assert_eq!(status, 200, "{why}");
    let written = journal().await;
    assert!(matches!(&written[..], [(_, says)] if says.contains(key)));
}

/// A variable of the server is read at once: an instance that is new and names one sends it where it says.
#[test]
fn a_new_instance_that_names_a_variable_sends_it() {
    use super::instances::Widens;
    let it = |credential: &str, kind: &str| InstanceRecord {
        kind: kind.into(),
        credential_ref: credential.into(),
        ..Default::default()
    };
    for (credential, kind, adds) in [
        ("env:A_KEY", "openai_compatible", &[Widens::Credential][..]),
        ("vault:a-key", "openai_compatible", &[]),
        ("none", "openai_compatible", &[]),
        ("vault:a-key", st::KIND_CLAUDE_CODE_REMOTE, &[]),
    ] {
        assert_eq!(
            Widens::of(None, &it(credential, kind)),
            adds,
            "{credential}"
        );
    }
}
