//! Claude Code on another machine (`claude_code_remote`): from the route that names the machine to the chat that would
//! open there.

use chrono::Duration as For;
use nexus_claude::agent::ProviderKind;

use super::*;
use crate::auth::jwt::Claims;
use crate::chat::provider::errors::classify_open_error;
use crate::chat::types::ChatRequest;
use crate::vault::grants::{GrantScope, SecretSelector};
use crate::vault::VaultService;

const ALL: &str = "/api/chat/providers";
const ID: &str = "claude-code@build-box-1";
const PRIVATE: &str = "-----BEGIN OPENSSH PRIVATE KEY-----\nx\n-----END OPENSSH PRIVATE KEY-----";

/// Nothing listens on this port.
fn machine() -> Value {
    json!({
        "kind": "claude_code_remote", "label": "Build box 1", "host": "127.0.0.1",
        "ssh_user": "deploy", "ssh_port": 1, "host_key": KEY, "remote_cwd": "/srv/work",
        "credential_ref": "vault:ssh-box", "default_model": "sonnet",
    })
}

/// Its name comes from its label, what is consented to is the machine, and its key is shown by its fingerprint. No private
/// key is taken, nor said again.
#[tokio::test]
async fn a_machine_is_named_by_a_route() {
    let app = test_app().await;
    let (status, made) = reply(&app, auth_json("POST", ALL, machine())).await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    let says = ["id", "origin", "host_key_fingerprint"].map(|field| made[field].clone());
    assert_eq!(json!(says), json!([ID, "ssh:deploy@127.0.0.1:1", FP]));
    for (field, says, status) in [
        ("id", "claude-code", StatusCode::FORBIDDEN),
        ("credential_ref", PRIVATE, StatusCode::BAD_REQUEST),
        ("private_key", "x", StatusCode::UNPROCESSABLE_ENTITY),
    ] {
        let mut draft = machine();
        draft[field] = json!(says);
        let (refused, why) = reply(&app, auth_json("POST", ALL, draft)).await;
        assert_eq!(refused, status, "{field}: {why}");
        assert!(!why.to_string().contains("BEGIN OPENSSH"), "{why}");
    }
    let (_, listing) = reply(&app, auth_get(&format!("{ALL}?project_slug=p"))).await;
    let [local, there] = &listing["providers"].as_array().unwrap()[..] else {
        panic!("{listing}");
    };
    assert_eq!(
        (&local["id"], local.get("remote")),
        (&json!("claude-code"), None)
    );
    let says = ["id", "kind", "endpoint_origin", "allowed_for_project"];
    let says = says.map(|field| there[field].clone());
    assert_eq!(json!(says), json!([ID, "claude_code_remote", null, false]));
    let says = ["host", "ssh_port", "host_key_fingerprint"];
    let says = says.map(|field| there["remote"][field].clone());
    assert_eq!(json!(says), json!(["127.0.0.1", 1, FP]));
    let blob = KEY.split(' ').nth(1).unwrap();
    assert!(!listing.to_string().contains(blob), "{listing}");
}

/// The chat goes there or nowhere: never to the Claude Code of this server.
#[tokio::test]
async fn a_chat_opens_on_that_machine_or_not_at_all() {
    let state = server(None, with_root()).await;
    let app = create_router(state.clone());
    let one = format!("{ALL}/{ID}");
    let done = async |method: &str, uri: &str, says: Value| {
        let (status, done) = reply(&app, auth_json(method, uri, says)).await;
        assert!(status.is_success(), "{method} {uri}: {status} {done}");
        done
    };
    done("POST", ALL, machine()).await;
    let consent = json!({"provider_id": ID, "origin": "ssh:deploy@127.0.0.1:1"});
    done("PUT", "/api/projects/p/llm-consent", consent).await;

    // The key is in a vault, and granted to this instance.
    let vault = VaultService::ephemeral();
    let hour = For::hours(1);
    vault
        .init("correct horse battery staple".into(), hour)
        .await
        .unwrap();
    let now = chrono::Utc::now();
    vault.put("ssh-box", PRIVATE, None, now).unwrap();
    let key = SecretSelector::Names(["ssh-box".to_string()].into());
    let scope = GrantScope::Provider(ID.into());
    vault.grant(key, scope, hour, None, now).unwrap();
    let config = ChatConfig {
        jwt_secret: Some("test-secret-test-secret-test-secret".to_string()),
        max_sessions: 10,
        ..Default::default()
    };
    let (graph, search) = (state.orchestrator.neo4j_arc(), mock_app_state().meili);
    let manager = ChatManager::new_without_memory(graph, search, config).with_vault(vault);
    let provider = manager.provider_for(ID).await.unwrap();
    assert_eq!(
        (provider.id(), provider.kind()),
        (ID, ProviderKind::ClaudeCode)
    );

    let asked = |mode: &str| ChatRequest {
        message: "hi".into(),
        cwd: std::env::temp_dir().display().to_string(),
        project_slug: Some("p".into()),
        provider: Some(ID.into()),
        permission_mode: Some(mode.into()),
        user_claims: Some(Claims::service_account("t")),
        ..Default::default()
    };
    let refused = async |mode: &str| {
        let why = manager.create_session(&asked(mode)).await.unwrap_err();
        let typed = classify_open_error(&why, Some(ID));
        let typed = typed.unwrap_or_else(|| panic!("not a typed failure: {why:#}"));
        assert!(!format!("{why:#} {typed:?}").contains("PRIVATE KEY"));
        assert!(manager.agent_runtime.is_empty().await);
        typed.code
    };
    // The machine does not answer, and that is as far as it goes.
    assert_eq!(refused("default").await, "endpoint_unreachable");
    // It runs nothing in trust until its record says so.
    assert_eq!(refused("bypassPermissions").await, "unsupported");
    done("PATCH", &one, json!({"allow_trust": true})).await;
    assert_eq!(refused("bypassPermissions").await, "endpoint_unreachable");
    // Another machine is another consent.
    let moved = done("PATCH", &one, json!({"host": "127.0.0.2"})).await;
    assert_eq!(moved["consents_invalidated"], true);
    assert_eq!(refused("default").await, "endpoint_not_allowed");
}

/// What would be read as an option, or as a command, is refused before `ssh-keyscan` starts.
#[tokio::test]
async fn the_key_of_a_machine_is_asked_to_a_name_that_is_one() {
    let app = test_app().await;
    let scan = format!("{ALL}/ssh-host-key");
    let asked = async |says: Value| reply(&app, auth_json("POST", &scan, says)).await;
    for host in [
        "-oProxyCommand=touch /tmp/pwned",
        "-oProxyCommand=x",
        "host name",
        "a;b",
        "a|b",
        "$(id)",
        "`id`",
        "",
        "a\nb",
    ] {
        let (status, why) = asked(json!({ "host": host })).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{host:?}: {why}");
    }
    let no_port = json!({"host": "h", "ssh_port": 0});
    assert_eq!(asked(no_port).await.0, StatusCode::BAD_REQUEST);
    let more = json!({"host": "h", "extra": 1});
    assert_eq!(asked(more).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    let by_nobody = asks("", "POST", &scan, Some(&json!({"host": "h"})));
    assert_eq!(reply(&app, by_nobody).await.0, StatusCode::UNAUTHORIZED);
}
