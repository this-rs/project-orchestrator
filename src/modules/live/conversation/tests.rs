//! What is refused, and to whom.

use super::*;
use crate::auth::jwt::{TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP};
use crate::neo4j::mock::MockGraphStore;
use crate::test_helpers::test_chat_session;

fn person() -> Claims {
    Claims {
        sub: Uuid::new_v4().to_string(),
        ..Claims::anonymous()
    }
}

/// Who is not a person signed in with their own session.
fn others() -> Vec<Claims> {
    let token = |kind: &str| Claims {
        token_type: Some(kind.into()),
        ..person()
    };
    vec![
        token(TOKEN_TYPE_MCP),
        token(TOKEN_TYPE_AGENT_SESSION),
        token("vault"),
        Claims::service_account("protocol-agent:x"),
        Claims::anonymous(),
    ]
}

/// What the engine says comes with its code: the screen offers to open the vault from it. Without that the person had one
/// line, and no way out (03/11/2026).
#[test]
fn a_message_that_an_engine_refuses_says_why_with_its_code() {
    let locked = nexus_claude::agent::ProviderError::CredentialsLocked;
    let locked = anyhow::Error::new(locked).context("reopening the session to send");
    let says = undelivered(&MessageDeliveryError::SendAndResume {
        send: locked,
        resume: anyhow!("never reached"),
    });
    assert_eq!(says["type"], "error");
    assert_eq!(says["code"], "credentials_locked");
    assert_eq!(says["retryable"], false);
    let message = says["message"].as_str().unwrap();
    assert!(message.contains("locked"), "{says}");

    // One that nobody knows has no code: no card is drawn for it.
    let says = undelivered(&MessageDeliveryError::Resume(anyhow!("socket went away")));
    let message = "Failed to resume session: socket went away";
    assert_eq!(says, json!({"type": "error", "message": message}));
}

#[test]
fn a_mirror_refuses_in_one_form_whichever_way_it_comes() {
    let mirror = || anyhow::Error::new(MirrorReadOnly);
    let ways = [
        MessageDeliveryError::MirrorReadOnly,
        MessageDeliveryError::Resume(mirror()),
        MessageDeliveryError::SendAndResume {
            send: anyhow!("no stdin"),
            resume: mirror(),
        },
    ];
    for way in ways {
        let says = undelivered(&way);
        assert_eq!(says, read_only());
        assert_eq!(says["code"], "mirror_read_only");
    }
}

/// Two requests wait: what is refused of one is never shown on the other.
#[test]
fn a_refusal_names_the_request_that_it_is_about() {
    let a = unsupported("pr_A", PermissionAnswerScope::Session);
    let b = unsupported("pr_B", PermissionAnswerScope::Always);
    assert_eq!(a["code"], "permission_scope_unsupported", "{a}");
    assert_eq!([&a["reason"], &a["request_id"]], ["session", "pr_A"]);
    assert_eq!([&b["reason"], &b["request_id"]], ["always", "pr_B"]);
    // Any client reads it: it is an `error` like the others.
    let read: ChatEvent = serde_json::from_value(a).unwrap();
    assert!(matches!(read, ChatEvent::Error { request_id: Some(id), .. } if id == "pr_A"));

    let says = forbidden("pr_9", Refused::NotOwner);
    assert_eq!(says["code"], "permission_forbidden", "{says}");
    assert_eq!(
        [&says["reason"], &says["request_id"]],
        ["not_owner", "pr_9"]
    );
}

#[tokio::test]
async fn a_conversation_is_answered_for_by_whom_it_belongs_to() {
    let store = MockGraphStore::new();
    let (ada, bob) = (person(), person());
    let hers = ChatSessionNode {
        owner: Some(ada.sub.clone()),
        ..test_chat_session(None)
    };
    let nobodys = test_chat_session(None);
    for it in [&hers, &nobodys] {
        store.create_chat_session(it).await.unwrap();
    }
    let asked = async |id: Uuid, who: &Claims| answers_for(&store, id, who).await.map(|it| it.id);
    assert_eq!(asked(hers.id, &ada).await, Ok(hers.id));
    assert_eq!(asked(hers.id, &bob).await, Err(Refused::NotOwner));
    assert_eq!(asked(nobodys.id, &bob).await, Ok(nobodys.id));
    // One whose owner cannot be read is refused to everybody, and never let through.
    let unread = Err(Refused::OwnerUnreadable);
    assert_eq!(asked(Uuid::new_v4(), &ada).await, unread);
    let failing = || store.fail_reads.lock().unwrap();
    failing().insert("get_chat_session");
    assert_eq!(asked(hers.id, &ada).await, unread);
}

#[test]
fn only_a_person_allows_a_call_for_good() {
    use PermissionAnswerScope::{Always, Once, Session};
    assert_eq!(not_for_good(&person(), true, Always), None);
    for other in others() {
        let refused = Some(Refused::NotAPerson);
        assert_eq!(not_for_good(&other, true, Always), refused, "{other:?}");
        for (allow, scope) in [(true, Once), (true, Session), (false, Always)] {
            assert_eq!(not_for_good(&other, allow, scope), None, "{other:?}");
        }
    }
}

/// Decision fce98b8a. One that is nobody's is never let out of its directory, whoever changes its mode.
#[test]
fn only_a_person_who_trusts_their_own_session_lets_it_leave_its_directory() {
    let ada = person();
    let hers = Some(ada.sub.as_str());
    for mode in ["trust", "bypassPermissions"] {
        assert!(trusts_theirs(&ada, mode, hers), "{mode}");
        assert!(!trusts_theirs(&ada, mode, None), "{mode}");
        assert!(!trusts_theirs(&ada, mode, Some("someone else")), "{mode}");
    }
    for mode in ["default", "acceptEdits", "auto", "plan"] {
        assert!(!trusts_theirs(&ada, mode, hers), "{mode}");
    }
    for other in others() {
        assert!(
            !trusts_theirs(&other, "trust", Some(&other.sub)),
            "{other:?}"
        );
    }
}

#[test]
fn more_messages_than_can_wait_are_refused_not_lost() {
    let (asks, mut asked) = mpsc::channel(1);
    let stop = r#"{"type": "interrupt"}"#;
    assert_eq!(takes(stop, &asks), Ok(()));
    let refused = takes(stop, &asks).unwrap_err();
    assert_eq!(refused["type"], "error", "{refused}");
    assert!(matches!(asked.try_recv(), Ok(Asks::Interrupt)));
    assert!(asked.try_recv().is_err());
    // What is not a message is said to who sent it.
    let refused = takes(r#"{"type": "dance"}"#, &asks).unwrap_err();
    let why = refused["message"].as_str().unwrap();
    assert!(why.starts_with("Invalid message format"), "{why}");
}
