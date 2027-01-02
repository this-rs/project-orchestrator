//! Opening one, saying something, its files, its sub-agents, and going on with another engine.

use axum::extract::State;
use axum::http::HeaderMap;
use axum::{Extension, Json};
use nexus_claude::agent::ProviderError;

use super::*;
use crate::api::handlers::{AppError, INTERNAL_ERROR_MESSAGE};
use crate::auth::jwt::{Claims, TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP};
use crate::chat::envelope::SpawnCaller;
use crate::chat::provider::policy::SessionAccess;
use crate::chat::types::{ChatRequest, SwitchProviderError};
use crate::documents::DocumentFormat;
use crate::modules::chats::talk;
use crate::neo4j::document::{Document, DocumentChunk};
use crate::runner::dispatch::tests::agent_session_claims;

const SESSIONS: &str = "/api/chat/sessions";

fn one(id: Uuid) -> String {
    format!("{SESSIONS}/{id}")
}

// ============================================================================
// Opening one, or taking one up again
// ============================================================================

/// The conversation of an agent (issue #1056): its call lasts as long as it takes to say that the child opens.
#[tokio::test]
async fn an_agent_is_answered_before_its_child_opens() {
    let h = action_harness(None).await;
    let parent = seed_session(&h).await;
    let agent = agent_session_claims(&parent.to_string(), false, None, "bypassPermissions");
    // In the directories of who asks: the envelope refuses anything else.
    let asked = json!({"message": "open a child", "cwd": "/tmp/test"});
    let asked = Json(serde_json::from_value(asked).unwrap());
    let state = State(h.state.clone());
    let opened = talk::open(state, Some(Extension(agent)), HeaderMap::new(), asked).await;
    let Json(opened) = opened.unwrap();
    let goes_on = |notice: &String| notice.contains("background");
    assert!(opened.notices.iter().any(goes_on), "{:?}", opened.notices);
    assert!(Uuid::parse_str(&opened.session_id).is_ok());
}

/// Who takes one up again learns what it may do: one that only reads says so.
#[tokio::test]
async fn one_that_is_taken_up_again_says_what_it_may_do() {
    let h = action_harness(None).await;
    for (access, told) in [
        (SessionAccess::ReadOnly, json!("read_only")),
        (SessionAccess::Normal, Value::Null),
    ] {
        let mut it = test_chat_session(None);
        it.access = access;
        h.graph.create_chat_session(&it).await.unwrap();
        let id = it.id.to_string();
        let _runs = test_support::insert_live_session(&h.manager, &id, true, &[]).await;
        let next = json!({"message": "go on", "cwd": "/tmp", "session_id": id});
        let (status, said) = call(&h.app, auth_json("POST", SESSIONS, next)).await;
        assert_eq!((status, &said["access"]), (StatusCode::OK, &told), "{said}");
        assert_eq!(said["stream_url"], json!(format!("/ws/chat/{id}")));
    }
}

fn person() -> Claims {
    Claims {
        sub: Uuid::new_v4().to_string(),
        email: "me@example.com".into(),
        ..Claims::anonymous()
    }
}

fn opening(claims: Option<Claims>, mode: Option<&str>) -> ChatRequest {
    ChatRequest {
        user_claims: claims,
        permission_mode: mode.map(str::to_owned),
        ..Default::default()
    }
}

/// Decision fce98b8a: a person who opens a new session and says trust by its name, and nobody else.
#[test]
fn only_a_person_who_opens_a_session_in_trust_lets_it_leave_its_directory() {
    let leaves =
        |caller: &SpawnCaller, asked: &ChatRequest| talk::leaves_its_directory(caller, asked);
    let human = SpawnCaller::Human;
    for mode in ["trust", "bypassPermissions"] {
        assert!(
            leaves(&human, &opening(Some(person()), Some(mode))),
            "{mode}"
        );
    }
    for mode in [
        None,
        Some("default"),
        Some("acceptEdits"),
        Some("auto"),
        Some("plan"),
    ] {
        assert!(!leaves(&human, &opening(Some(person()), mode)), "{mode:?}");
    }
    let with_a = |token: &str| {
        Some(Claims {
            token_type: Some(token.into()),
            ..person()
        })
    };
    for (who, claims) in [
        ("an MCP token", with_a(TOKEN_TYPE_MCP)),
        ("an agent", with_a(TOKEN_TYPE_AGENT_SESSION)),
        (
            "the server",
            Some(Claims::service_account("runner-agent:x")),
        ),
        ("the anonymous user", Some(Claims::anonymous())),
        ("nobody", None),
    ] {
        assert!(!leaves(&human, &opening(claims, Some("trust"))), "{who}");
    }
    let agent = SpawnCaller::Agent {
        session_id: Uuid::new_v4().to_string(),
        token_ceiling: None,
    };
    assert!(!leaves(&agent, &opening(Some(person()), Some("trust"))));
    let again = ChatRequest {
        session_id: Some(Uuid::new_v4().to_string()),
        ..opening(Some(person()), Some("trust"))
    };
    assert!(!leaves(&human, &again));
}

/// The body cannot say it: it is not read there.
#[test]
fn a_request_cannot_say_that_it_leaves_its_directory() {
    let asked: ChatRequest = serde_json::from_value(json!({
        "message": "go", "cwd": "/tmp", "permission_mode": "trust", "file_scope_lifted": true,
    }))
    .unwrap();
    assert!(!asked.file_scope_lifted);
}

// ============================================================================
// Saying something
// ============================================================================

#[tokio::test]
async fn a_message_waits_for_the_turn_that_runs() {
    let h = action_harness(None).await;
    let id = seed_session(&h).await;
    let (_stdin, queue) =
        test_support::insert_live_session(&h.manager, &id.to_string(), true, &[]).await;
    let (status, said) = call(&h.app, auth_post(&msg_uri(id), r#"{"content":"vas-y"}"#)).await;
    assert_eq!(
        (status, &said["routed"]),
        (StatusCode::OK, &json!("local")),
        "{said}"
    );
    assert_eq!(queue.lock().await.len(), 1);
}

/// One that stopped is started again; here its program is not there, and nothing else of the inside is told.
#[tokio::test]
async fn a_message_starts_again_what_has_stopped() {
    let h = action_harness(Some("/nonexistent/claude-cli")).await;
    let id = seed_session(&h).await;
    assert!(!h.manager.is_session_active(&id.to_string()).await);
    let (status, said) = call(&h.app, auth_post(&msg_uri(id), r#"{"content":"reprends"}"#)).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{said}");
    assert_eq!(said["error"], INTERNAL_ERROR_MESSAGE);
}

#[tokio::test]
async fn a_message_says_something_to_a_conversation_that_there_is() {
    let h = action_harness(None).await;
    let id = seed_session(&h).await;
    let (status, _) = call(&h.app, auth_post(&msg_uri(id), r#"{"content":"   "}"#)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let nobody = msg_uri(Uuid::new_v4());
    let (status, _) = call(&h.app, auth_post(&nobody, r#"{"content":"x"}"#)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

/// A document of one passage.
async fn seed_document(h: &ActionHarness) -> Uuid {
    let id = Uuid::new_v4();
    let document = Document {
        id,
        filename: "notes.txt".to_string(),
        format: DocumentFormat::PlainText,
        sha256: "0".repeat(64),
        size_bytes: 5,
        page_count: 0,
        chunk_count: 1,
        warnings: vec![],
        created_at: chrono::Utc::now(),
        project_id: None,
        session_id: None,
        extracted: true,
        mime_type: Some("text/plain".to_string()),
    };
    let passage = DocumentChunk {
        id: Uuid::new_v4(),
        text: "hello".to_string(),
        start_byte: 0,
        end_byte: 5,
        page: None,
        ordinal: 0,
        embedding: None,
    };
    h.graph
        .create_document(&document, &[passage])
        .await
        .unwrap();
    id
}

/// A message whose file is not there is refused, and not sent without it; it opens nothing either.
#[tokio::test]
async fn the_files_of_a_message_are_there() {
    let h = action_harness(Some("/nonexistent/claude-cli")).await;
    let nothing = Uuid::new_v4();
    let first = json!({"message": "lis ça", "cwd": "/tmp", "attachments": [nothing]});
    let (status, why) = call(&h.app, auth_json("POST", SESSIONS, first)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{why}");
    let sessions = h.graph.list_chat_sessions(None, None, 10, 0, true).await;
    assert!(sessions.unwrap().0.is_empty());

    let id = seed_session(&h).await;
    let with = |file: Uuid| json!({"content": "lis ça", "attachments": [file]});
    let (status, why) = call(&h.app, auth_json("POST", &msg_uri(id), with(nothing))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{why}");
    assert!(why.to_string().contains("does not exist"), "{why}");
    // One that is there goes on to the program, which is not.
    let file = seed_document(&h).await;
    let (status, why) = call(&h.app, auth_json("POST", &msg_uri(id), with(file))).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{why}");
}

// ============================================================================
// By an agent
// ============================================================================

/// It writes to what it opened, and says of its own conversation what that is about; it reads all of them.
#[tokio::test]
async fn an_agent_writes_to_no_conversation_that_it_did_not_open() {
    let h = action_harness(None).await;
    let parent = seed_session(&h).await;
    let mut child = test_chat_session(None);
    let opened = json!({"type": "conversation", "parent_session_id": parent});
    child.spawned_by = Some(opened.to_string());
    h.graph.create_chat_session(&child).await.unwrap();
    let other = seed_session(&h).await;
    let agent = agent_bearer(parent);
    let ask = async |who: &str, method: &str, uri: String, says: Value| {
        call(&h.app, asks(who, method, &uri, Some(&says))).await.0
    };
    let stop = |id: Uuid| format!("{}/interrupt", one(id));

    for (method, uri, says) in [
        ("POST", msg_uri(other), json!({"content": "x"})),
        ("POST", stop(other), json!({})),
        ("POST", format!("{}/cancel-tools", one(other)), json!({})),
        ("PATCH", one(other), json!({"title": "x"})),
        ("DELETE", one(other), json!({})),
        // Its own is none of those that it opened.
        ("POST", stop(parent), json!({})),
    ] {
        let status = ask(&agent, method, uri.clone(), says).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri}");
    }
    let about = format!("{}/discussed", one(parent));
    for (method, uri, says) in [
        ("POST", about, json!({"entities": []})),
        ("POST", stop(child.id), json!({})),
        ("GET", one(other), json!({})),
    ] {
        let status = ask(&agent, method, uri.clone(), says).await;
        assert_eq!(status, StatusCode::OK, "{method} {uri}");
    }
    let person = test_bearer_token();
    assert_eq!(
        ask(&person, "POST", stop(other), json!({})).await,
        StatusCode::OK
    );
}

/// Two were opened, and one of them runs.
#[tokio::test]
async fn an_interruption_goes_down_when_it_is_asked_to() {
    let h = action_harness(None).await;
    let parent = seed_session(&h).await;
    let opened = json!({"type": "delegation", "parent_session_id": parent}).to_string();
    let mut children = [(); 2].map(|()| test_chat_session(None));
    for child in &mut children {
        child.spawned_by = Some(opened.clone());
        h.graph.create_chat_session(child).await.unwrap();
    }
    for id in [parent, children[0].id] {
        test_support::insert_live_session_without_cli(&h.manager, &id.to_string()).await;
    }
    let stop = format!("{}/interrupt", one(parent));
    let all = json!({"scope": "turn_and_tools", "cascade": true});
    let (status, said) = call(&h.app, auth_json("POST", &stop, all)).await;
    assert_eq!(status, StatusCode::OK, "{said}");
    assert_eq!(said["cascade"], json!({"stopped": 1, "total": 2}));
    // Without a word, it is this one, and nothing is said of the others.
    let (status, said) = call(&h.app, asks(&test_bearer_token(), "POST", &stop, None)).await;
    assert_eq!(status, StatusCode::OK, "{said}");
    assert!(said.get("cascade").is_none(), "{said}");
}

fn agent(session: Uuid) -> SpawnCaller {
    SpawnCaller::Agent {
        session_id: session.to_string(),
        token_ceiling: None,
    }
}

#[test]
fn a_conversation_runs_its_own_sub_agents_only() {
    let [own, other] = [(); 2].map(|()| Uuid::new_v4());
    let named = own.to_string();
    for says in [None, Some(named.as_str()), Some("  ")] {
        assert_eq!(talk::parent(&agent(own), says).unwrap(), named, "{says:?}");
        // A person has none, even one that names a conversation.
        let refused = talk::parent(&SpawnCaller::Human, says).unwrap_err();
        assert!(matches!(refused, AppError::Forbidden(_)), "{refused:?}");
    }
    let other = other.to_string();
    let refused = talk::parent(&agent(own), Some(&other)).unwrap_err();
    assert!(
        matches!(&refused, AppError::Forbidden(why) if why.contains(&other)),
        "{refused:?}"
    );
}

/// Refused before anything is opened: this server runs no conversation, and would say so.
#[tokio::test]
async fn a_sub_agent_is_asked_for_by_the_token_of_its_conversation() {
    let state = mock_app_state_with_graph(Arc::new(MockGraphStore::new()));
    let state = server_state_with(state, None, Some(test_auth_config_with_root())).await;
    let app = create_router(state);
    let own = Uuid::new_v4();
    let asked = async |who: &str, of: Option<Uuid>| {
        let task = json!({"prompt": "audit", "session_id": of});
        call(&app, asks(who, "POST", "/api/chat/subagents", Some(&task)))
            .await
            .0
    };
    assert_eq!(
        asked(&test_bearer_token(), None).await,
        StatusCode::FORBIDDEN
    );
    let token = agent_bearer(own);
    let another = Some(Uuid::new_v4());
    assert_eq!(asked(&token, another).await, StatusCode::FORBIDDEN);
    assert_eq!(asked(&token, Some(own)).await, StatusCode::NOT_IMPLEMENTED);
}

// ============================================================================
// On another engine
// ============================================================================

/// What was said goes to another place: a person decides it. An agent is refused even for its own conversation.
#[tokio::test]
async fn a_person_moves_a_conversation_to_another_engine() {
    let h = action_harness(None).await;
    let own = seed_session(&h).await;
    let uri = format!("{}/switch-provider", one(own));
    let to = json!({"provider": "claude-code", "message": "go on"});
    let (status, why) = call(&h.app, asks(&agent_bearer(own), "POST", &uri, Some(&to))).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{why}");
    let (status, why) = call(&h.app, auth_json("POST", &uri, to)).await;
    assert_eq!(
        (status, &why["code"]),
        (StatusCode::BAD_REQUEST, &json!("same_provider"))
    );
    // What goes with the message is looked for before anything moves.
    let to =
        json!({"provider": "claude-code", "message": "go on", "attachments": [Uuid::new_v4()]});
    let (status, why) = call(&h.app, auth_json("POST", &uri, to)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{why}");
    assert!(why.to_string().contains("does not exist"), "{why}");
}

#[test]
fn why_a_conversation_is_not_moved() {
    let id = Uuid::new_v4();
    let not_moved = |why: SwitchProviderError| talk::not_moved(why.into(), id);
    let unknown = not_moved(SwitchProviderError::NotFound);
    assert!(
        matches!(&unknown, AppError::NotFound(why) if why.contains(&id.to_string())),
        "{unknown:?}"
    );
    let malformed = SwitchProviderError::InvalidSession;
    let says = malformed.to_string();
    let malformed = not_moved(malformed);
    assert!(
        matches!(&malformed, AppError::BadRequest(why) if *why == says),
        "{malformed:?}"
    );
    let coded = |why: SwitchProviderError| match not_moved(why) {
        AppError::Provider(failure) => (failure.status, failure.to_json()),
        other => panic!("{other:?}"),
    };
    let (status, empty) = coded(SwitchProviderError::EmptyMessage);
    let says = "a message is needed to continue the conversation on the new provider";
    assert_eq!((status, &empty["code"]), (400, &json!("empty_message")));
    assert_eq!(
        (&empty["error"], &empty["retryable"]),
        (&json!(says), &json!(false))
    );
    let (status, same) = coded(SwitchProviderError::SameProvider("local".into()));
    let says = "the session is already on 'local': change its model instead";
    assert_eq!((status, &same["code"]), (400, &json!("same_provider")));
    assert_eq!(
        (&same["error"], &same["provider_id"]),
        (&json!(says), &json!("local"))
    );
    // One that cannot be opened there says so as an opening does.
    let not_opened = || anyhow::Error::new(ProviderError::invalid("no default model"));
    let as_an_opening = AppError::from_open_error(not_opened(), None);
    let told = talk::not_moved(not_opened(), id);
    assert_eq!(format!("{told:?}"), format!("{as_an_opening:?}"));
}
