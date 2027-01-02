//! What a program asks, and who answers it: this time, for the session, or for good.

use axum::Extension;
use tokio::sync::mpsc::Receiver;

use super::*;
use crate::api::handlers::AppError;
use crate::auth::jwt::{encode_jwt, encode_mcp_token, Claims};
use crate::chat::attention::{permission_status, PermissionStatus};
use crate::chat::lasting_rules::{LastingRuleStore, LastingScope};
use crate::chat::session_grants::{lasting_grant_for, AskedCall, Asker};
use crate::modules::chats::setup::whose;
use crate::test_helpers::test_auth_config;

/// The program of this conversation asked to run `ls`, and waits.
async fn asked(h: &ActionHarness, sid: Uuid, id: &str) {
    let request = ChatEvent::PermissionRequest {
        id: id.to_string(),
        tool: "Bash".to_string(),
        input: json!({"command": "ls"}),
        parent_tool_use_id: None,
        category: None,
        canonical: None,
        tool_use_id: None,
        always: None,
        consent: None,
    };
    seed_event(h, sid, 1, "permission_request", request).await;
}

fn answer(sid: Uuid, id: &str, allow: bool) -> Request<Body> {
    auth_json("POST", &perm_uri(sid, id), json!({ "allow": allow }))
}

/// Somebody signed in.
fn as_person(person: Uuid) -> String {
    let secret = test_auth_config().jwt_secret;
    let token = encode_jwt(person, "someone@ffs.holdings", "Someone", &secret, 3600);
    format!("Bearer {}", token.unwrap())
}

async fn status_of(h: &ActionHarness, sid: Uuid, id: &str) -> PermissionStatus {
    let events = h.graph.get_attention_events(&[sid]).await.unwrap();
    permission_status(&events, id)
}

fn read(told: &mut Receiver<String>) -> Value {
    let told = told.try_recv().expect("the program has the answer");
    serde_json::from_str::<Value>(&told).unwrap()["response"].clone()
}

/// What it asked comes back with the answer; a second one (two clicks, two tabs) is refused and not sent.
#[tokio::test]
async fn an_answer_reaches_the_program_once() {
    let h = action_harness(None).await;
    let sid = seed_session(&h).await;
    asked(&h, sid, "a").await;
    asked(&h, sid, "b").await;
    let (mut told, _) =
        test_support::insert_live_session(&h.manager, &sid.to_string(), false, &["a", "b"]).await;
    let (status, routed) = call(&h.app, answer(sid, "a", true)).await;
    assert_eq!(
        (status, routed),
        (StatusCode::OK, json!({"routed": "local"}))
    );
    let says = read(&mut told);
    assert_eq!(says["request_id"], "a");
    assert_eq!(says["response"]["behavior"], "allow");
    assert_eq!(says["response"]["updatedInput"]["command"], "ls");
    let (status, _) = call(&h.app, answer(sid, "a", false)).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(told.try_recv().is_err());

    let (status, _) = call(&h.app, answer(sid, "b", false)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(read(&mut told)["response"]["behavior"], "deny");
}

/// The program lives, and waits for no such answer.
#[tokio::test]
async fn an_answer_that_nobody_waits_for() {
    let h = action_harness(None).await;
    let sid = seed_session(&h).await;
    asked(&h, sid, "taken").await;
    let (mut told, _) =
        test_support::insert_live_session(&h.manager, &sid.to_string(), false, &[]).await;
    // Somebody else has just answered, and it is not written yet.
    assert_eq!(
        call(&h.app, answer(sid, "taken", true)).await.0,
        StatusCode::CONFLICT
    );
    // It was never asked.
    assert_eq!(
        call(&h.app, answer(sid, "never", true)).await.0,
        StatusCode::NOT_FOUND
    );
    assert!(told.try_recv().is_err());
    // There is no such conversation.
    let nowhere = answer(Uuid::new_v4(), "taken", true);
    assert_eq!(call(&h.app, nowhere).await.0, StatusCode::NOT_FOUND);
    let whim = auth_json("POST", &perm_uri(sid, "taken"), json!({"allowed": true}));
    let (status, _) = call(&h.app, whim).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

/// The program that asked is gone: it is said, and how to go on. What was decided before stays decided.
#[tokio::test]
async fn an_answer_to_a_program_that_is_gone() {
    let h = action_harness(None).await;
    let sid = seed_session(&h).await;
    asked(&h, sid, "left").await;
    let (status, why) = call(&h.app, answer(sid, "left", true)).await;
    assert_eq!(status, StatusCode::GONE, "{why}");
    let why = why["error"].as_str().unwrap();
    assert!(why.contains("s'est arrêté"), "{why}");
    assert!(why.contains("continue par un message"), "{why}");
    let decision = ChatEvent::PermissionDecision {
        id: "left".into(),
        allow: true,
        scope: None,
        rule: None,
    };
    seed_event(&h, sid, 2, "permission_decision", decision).await;
    assert_eq!(
        call(&h.app, answer(sid, "left", true)).await.0,
        StatusCode::CONFLICT
    );
}

/// Review #679, finding 6: another person is refused, and the request still waits. The program is gone here: who is let
/// through is told so.
#[tokio::test]
async fn a_person_answers_in_their_own_conversations() {
    let h = action_harness(None).await;
    let owner = Uuid::new_v4();
    let mut it = test_chat_session(None);
    it.owner = Some(owner.to_string());
    h.graph.create_chat_session(&it).await.unwrap();
    asked(&h, it.id, "mine").await;
    let says = json!({"allow": true, "scope": "session"});
    let by = |who: String| asks(&who, "POST", &perm_uri(it.id, "mine"), Some(&says));
    let (status, why) = call(&h.app, by(as_person(Uuid::new_v4()))).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{why}");
    assert_eq!(
        status_of(&h, it.id, "mine").await,
        PermissionStatus::Pending
    );
    let (status, why) = call(&h.app, by(as_person(owner))).await;
    assert_eq!(status, StatusCode::GONE, "{why}");
    // One that belongs to nobody (the server opened it) is answered by whoever is signed in.
    let free = seed_session(&h).await;
    asked(&h, free, "free").await;
    assert_eq!(
        call(&h.app, answer(free, "free", true)).await.0,
        StatusCode::GONE
    );
}

/// Review of #714, S1: the MCP token of the owner answers this time or for the session, never for good.
#[tokio::test]
async fn an_mcp_token_allows_nothing_for_good() {
    let h = action_harness(None).await;
    let owner = Uuid::new_v4();
    let mut it = test_chat_session(None);
    it.owner = Some(owner.to_string());
    h.graph.create_chat_session(&it).await.unwrap();
    asked(&h, it.id, "it").await;
    let (secret, scope) = (test_auth_config().jwt_secret, "mcp:read mcp:write");
    let token = encode_mcp_token(owner, "o@ffs.holdings", "Owner", scope, &secret, 3600);
    let (token, jti) = token.unwrap();
    let until = chrono::Utc::now() + chrono::Duration::hours(1);
    let kept = h
        .graph
        .create_mcp_token(owner, &jti, "client", scope, until);
    kept.await.unwrap();
    let mcp = format!("Bearer {token}");
    let by = |who: &str, scope: &str| {
        let says = json!({"allow": true, "scope": scope});
        asks(who, "POST", &perm_uri(it.id, "it"), Some(&says))
    };
    let (status, why) = call(&h.app, by(&mcp, "always")).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{why}");
    assert_eq!(status_of(&h, it.id, "it").await, PermissionStatus::Pending);
    let (status, why) = call(&h.app, by(&mcp, "session")).await;
    assert_eq!(status, StatusCode::GONE, "{why}");
    let (status, why) = call(&h.app, by(&as_person(owner), "always")).await;
    assert_eq!(status, StatusCode::GONE, "{why}");
}

/// P11b: each sees and revokes what they allowed, and nothing of the others.
#[tokio::test]
async fn a_person_revokes_what_they_allowed_for_good() {
    let dir = tempfile::tempdir().unwrap();
    let (rules, project) = (dir.path().join("rules"), dir.path().join("project"));
    std::fs::create_dir_all(&project).unwrap();
    let h = action_harness_keeping(None, true, Some(rules.clone())).await;
    let (alice, bob) = (Uuid::new_v4(), Uuid::new_v4());
    let kept = LastingRuleStore::new(rules);
    let hers = alice.to_string();
    let scope = LastingScope::of_session(
        Some(&kept),
        Some(&hers),
        Some("proj"),
        Some(&project),
        &project,
    );
    let call_of_a_tool = AskedCall {
        asker: Asker::ClaudeCode,
        tool: "Bash".into(),
        canonical: None,
        input: json!({"command": "cat README.md"}),
    };
    let grant = lasting_grant_for(&call_of_a_tool).unwrap();
    let rule = scope.unwrap().keep(&call_of_a_tool, &grant, "s1").unwrap();

    let all = "/api/chat/permission-rules";
    let ask = async |who: Uuid, method: &str, uri: &str| {
        call(&h.app, asks(&as_person(who), method, uri, None)).await
    };
    let (status, listed) = ask(alice, "GET", all).await;
    assert_eq!(
        (status, &listed["enabled"]),
        (StatusCode::OK, &json!(true)),
        "{listed}"
    );
    let read: po_contract::engines::LastingRules = serde_json::from_value(listed.clone()).unwrap();
    assert!(read.enabled && read.rules[0].holds);
    assert_eq!(read.rules[0].id, rule.id);
    let shown = &listed["rules"][0];
    let shown = ["rule", "engine", "project", "holds", "sandbox_disabled"].map(|says| &shown[says]);
    assert_eq!(
        json!(shown),
        json!(["Bash: cat README.md", "claude_code", "proj", true, false])
    );
    let (_, of_another) = ask(alice, "GET", &format!("{all}?project=other")).await;
    assert_eq!(of_another["rules"], json!([]));
    let (_, of_bob) = ask(bob, "GET", all).await;
    assert_eq!(of_bob["rules"], json!([]));

    let one = format!("{all}/{}", rule.id);
    assert_eq!(ask(bob, "DELETE", &one).await.0, StatusCode::NOT_FOUND);
    assert_eq!(kept.rules(&hers).len(), 1);
    assert_eq!(ask(alice, "DELETE", &one).await.0, StatusCode::NO_CONTENT);
    assert!(kept.rules(&hers).is_empty());
    assert_eq!(ask(alice, "DELETE", &one).await.0, StatusCode::NOT_FOUND);
}

#[test]
fn only_a_person_who_signed_in_has_such_rules() {
    let person = Claims {
        sub: Uuid::new_v4().to_string(),
        email: "a@ffs.holdings".into(),
        ..Claims::anonymous()
    };
    let of = |claims: Claims| whose(&Some(Extension(claims)));
    assert_eq!(of(person.clone()).unwrap(), person.sub);
    let tokens = ["agent_session", "mcp", "vault"].map(|kind| Claims {
        token_type: Some(kind.into()),
        ..person.clone()
    });
    let nobody = [Claims::service_account("po"), Claims::anonymous()];
    for claims in tokens.into_iter().chain(nobody) {
        let refused = of(claims.clone());
        assert!(matches!(refused, Err(AppError::Forbidden(_))), "{claims:?}");
    }
    assert!(matches!(whose(&None), Err(AppError::Unauthorized(_))));
}

#[tokio::test]
async fn nothing_is_said_nor_answered_by_somebody_unknown() {
    let h = action_harness(None).await;
    let sid = Uuid::new_v4();
    for (method, uri, says) in [
        ("POST", perm_uri(sid, "it"), Some(json!({"allow": true}))),
        ("POST", msg_uri(sid), Some(json!({"content": "x"}))),
        ("GET", "/api/chat/permission-rules".to_string(), None),
    ] {
        let (status, _) = call(&h.app, asks("", method, &uri, says.as_ref())).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}");
    }
}
