//! What may be sent where, and by which engine: who allows it for a project, for the chats outside of one, and how it
//! stops holding.

use super::*;
use crate::test_helpers::agent_bearer;

const ALL: &str = "/api/chat/providers";
const OUTSIDE: &str = "/api/chat/llm-consents";
const OF_P: &str = "/api/projects/p/llm-consents";
const THERE: &str = "https://8.8.8.8";

/// A server where DeepSeek is plugged in.
async fn with_deepseek(accounts: AuthConfig) -> Router {
    let app = create_router(server(None, Some(accounts)).await);
    let engine = deepseek(&format!("{THERE}/v1"));
    let (status, made) = reply(&app, auth_json("POST", ALL, engine)).await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    app
}

async fn read(app: &Router, uri: &str) -> Value {
    let (status, says) = reply(app, auth_get(uri)).await;
    assert_eq!(status, StatusCode::OK, "{says}");
    says
}

/// Whether the chats of a project, or those outside of any, may use it.
async fn is_allowed(app: &Router, project: Option<&str>) -> bool {
    let of = project.map_or(String::new(), |slug| format!("?project_slug={slug}"));
    let listing = read(app, &format!("{ALL}{of}")).await;
    let mut engines = listing["providers"].as_array().unwrap().iter();
    let it = engines.find(|it| it["id"] == "deepseek").unwrap();
    it["allowed_for_project"] == true
}

fn from(origin: &str) -> Value {
    json!({ "origin": origin })
}

fn of_deepseek(origin: &str) -> Value {
    json!({"provider_id": "deepseek", "origin": origin})
}

// ============================================================================
// For a project
// ============================================================================

/// It is for where the engine was when the person saw it. Moved, it is asked again.
#[tokio::test]
async fn a_consent_holds_for_the_place_that_was_shown() {
    let app = with_deepseek(test_auth_config_with_root()).await;
    let one = "/api/projects/p/llm-consent";
    let another = auth_json("PUT", one, of_deepseek("https://1.1.1.1"));
    assert_eq!(reply(&app, another).await.0, StatusCode::CONFLICT);
    let (status, given) = reply(&app, auth_json("PUT", one, of_deepseek(THERE))).await;
    assert_eq!(
        (status, &given["valid"]),
        (StatusCode::OK, &json!(true)),
        "{given}"
    );
    assert!(given["consented_by"].is_string() && given["consented_at"].is_string());
    assert!(is_allowed(&app, Some("p")).await);
    assert!(!is_allowed(&app, Some("q")).await && !is_allowed(&app, None).await);

    let moved = json!({"base_url": "https://1.1.1.1/v1"});
    let engine = format!("{ALL}/deepseek");
    let (status, moved) = reply(&app, auth_json("PATCH", &engine, moved)).await;
    let says = (status, &moved["consents_invalidated"]);
    assert_eq!(says, (StatusCode::OK, &json!(true)), "{moved}");
    assert_eq!(read(&app, OF_P).await[0]["valid"], false);
    assert!(!is_allowed(&app, Some("p")).await);
    let withdraw = || asks(&person(), "DELETE", &format!("{one}/deepseek"), None);
    assert_eq!(reply(&app, withdraw()).await.0, StatusCode::NO_CONTENT);
    assert_eq!(reply(&app, withdraw()).await.0, StatusCode::NOT_FOUND);
}

// ============================================================================
// For the chats outside of any project
// ============================================================================

/// The same rules (B3), apart from those of the projects. It decides where the chats of everybody may go, and makes the
/// instance their default: the account that decides for all gives it, and takes it back (review of #722, finding 1).
#[tokio::test]
async fn one_account_decides_for_the_chats_outside_of_any_project() {
    let app = with_deepseek(test_auth_config_with_root()).await;
    let one = format!("{OUTSIDE}/deepseek");
    let by_root = async |method: &str, uri: &str, says: Value| {
        reply(&app, root_json(method, uri, says)).await
    };
    for (uri, says) in [(OUTSIDE, of_deepseek(THERE)), (one.as_str(), from(THERE))] {
        let (status, why) = reply(&app, auth_json("PUT", uri, says)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{uri}: {why}");
    }
    let nobody = json!({"provider_id": "ghost", "origin": THERE});
    for (uri, says, status) in [
        (one.as_str(), from("https://1.1.1.1"), StatusCode::CONFLICT),
        // Claude Code needs none.
        (
            &format!("{OUTSIDE}/claude-code"),
            from("x"),
            StatusCode::BAD_REQUEST,
        ),
        (OUTSIDE, nobody, StatusCode::NOT_FOUND),
    ] {
        assert_eq!(by_root("PUT", uri, says).await.0, status, "{uri}");
    }
    assert_eq!(read(&app, OUTSIDE).await, json!([]));

    let (status, given) = by_root("PUT", OUTSIDE, of_deepseek(THERE)).await;
    assert_eq!(
        (status, &given["valid"]),
        (StatusCode::OK, &json!(true)),
        "{given}"
    );
    assert_eq!(read(&app, OUTSIDE).await, json!([given]));
    assert!(is_allowed(&app, None).await && !is_allowed(&app, Some("p")).await);
    assert_eq!(read(&app, OF_P).await, json!([]));
    let by_another = asks(&person(), "DELETE", &one, None);
    assert_eq!(reply(&app, by_another).await.0, StatusCode::FORBIDDEN);
    assert_eq!(read(&app, OUTSIDE).await.as_array().unwrap().len(), 1);
    assert_eq!(
        by_root("DELETE", &one, json!({})).await.0,
        StatusCode::NO_CONTENT
    );
    assert_eq!(read(&app, OUTSIDE).await, json!([]));
    // That of a project stays the choice of whoever is signed in.
    let of_p = auth_json("PUT", &format!("{OF_P}/deepseek"), from(THERE));
    assert_eq!(reply(&app, of_p).await.0, StatusCode::OK);
}

/// On a server where one signs in by OIDC alone, that account has an identifier that nothing foretells: it is known by its
/// address (`auth.root_email`). Before that, its owner was refused too; without it, the refusal says which setting is
/// missing, and does not send one to an administrator that there is not (measured on dev.ffs.dev, 24/11/2026).
#[tokio::test]
async fn that_account_is_known_by_its_address() {
    const OWNER: &str = "owner@ffs.holdings";
    let one = format!("{OUTSIDE}/deepseek");
    let ask = async |app: &Router, email: &str| {
        let who = Uuid::new_v4();
        let (status, why) = answers(app, json_as(who, email, "PUT", &one, from(THERE))).await;
        (status, why)
    };
    let accounts = AuthConfig {
        root_email: Some(OWNER.to_string()),
        ..test_auth_config()
    };
    let app = with_deepseek(accounts).await;
    let (status, why) = ask(&app, "person@ffs.holdings").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(why.contains("root_required"), "{why}");
    assert_eq!(ask(&app, "Owner@FFS.holdings").await.0, StatusCode::OK);

    let app = with_deepseek(test_auth_config()).await;
    let (status, why) = ask(&app, OWNER).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(
        why.contains("deciding_account_missing") && why.contains("auth.root_email"),
        "{why}"
    );
}

// ============================================================================
// Which engine does what, and what was sent
// ============================================================================

#[tokio::test]
async fn the_pilot_the_names_and_the_policy() {
    let app = with_deepseek(test_auth_config_with_root()).await;
    let put =
        async |uri: &str, says: &Value| reply(&app, auth_json("PUT", uri, says.clone())).await.0;
    let (names, policy) = ("/api/chat/model-aliases", "/api/chat/model-policy");
    let fast = json!([{"alias": "fast", "provider": "deepseek", "model": "deepseek-chat"}]);
    assert_eq!(put(names, &fast).await, StatusCode::OK);
    assert_eq!(read(&app, names).await, fast);

    let (roles, of_p) = ("/api/chat/roles", "/api/projects/p/llm-roles");
    assert_eq!(read(&app, roles).await, json!({}));
    let both = json!({
        "pilot": {"provider": "claude-code"}, "executor": {"provider": "deepseek", "alias": "fast"},
    });
    // The pilot of all is that of the chats of everybody.
    let by_another = auth_json("PUT", roles, both.clone());
    assert_eq!(reply(&app, by_another).await.0, StatusCode::FORBIDDEN);
    assert_eq!(read(&app, roles).await, json!({}));
    let by_root = root_json("PUT", roles, both.clone());
    assert_eq!(reply(&app, by_root).await.0, StatusCode::OK);
    assert_eq!(read(&app, roles).await, both);
    let ghost = root_json("PUT", roles, json!({"pilot": {"provider": "ghost"}}));
    assert_eq!(reply(&app, ghost).await.0, StatusCode::NOT_FOUND);

    let mine = json!({"executor": {"provider": "claude-code"}});
    assert_eq!(put(of_p, &mine).await, StatusCode::OK);
    assert_eq!(read(&app, of_p).await, mine);
    assert_eq!(read(&app, policy).await["mode"], "off");
    let by_name = json!({
        "mode": "shadow", "rules": {"runner.simple": "fast"}, "fallback": ["fast"],
        "caps": {"per_run_usd": 5.0},
    });
    assert_eq!(put(policy, &by_name).await, StatusCode::OK);
    let nobody = json!({"mode": "enforce", "rules": {"chat": "ghost"}, "fallback": [], "caps": {}});
    assert_eq!(put(policy, &nobody).await, StatusCode::BAD_REQUEST);
}

/// The last one first, and not for an agent.
#[tokio::test]
async fn a_person_reads_what_was_sent() {
    let (app, graph) = app().await;
    for (at, project) in [(1_000, "a"), (2_000, "b"), (3_000, "a")] {
        let sent = json!({"session_id": at.to_string(), "project": project}).to_string();
        let key = format!("send:{at}:{at}");
        graph.put_llm_setting("journal", &key, &sent).await.unwrap();
    }
    let sent = async |asked: &str| {
        let journal = read(&app, &format!("/api/chat/send-journal{asked}")).await;
        let entries = journal["entries"].as_array().unwrap().iter();
        entries
            .map(|it| it["session_id"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(sent("").await, ["3000", "2000", "1000"]);
    assert_eq!(sent("?project_slug=a&limit=1").await, ["3000"]);
    let agent = agent_bearer(Uuid::new_v4());
    let by_an_agent = asks(&agent, "GET", "/api/chat/send-journal", None);
    assert_eq!(reply(&app, by_an_agent).await.0, StatusCode::FORBIDDEN);
}
