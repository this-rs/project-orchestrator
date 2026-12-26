//! Who a note says that it was written by, and who may pin one: the agent of a conversation, or a person.
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use crate::neo4j::mock::MockGraphStore;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::test_helpers::{agent_bearer, router_with_auth, test_bearer_token};

async fn body_json(resp: axum::http::Response<Body>) -> serde_json::Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

/// Provenance: a note a chat session writes names the agent behind it — the same
/// agent for two sessions of one model, another for another model — and a note a
/// person writes keeps `api`, as every note did before. Superseding stamps it too.
#[tokio::test]
async fn a_note_written_by_a_chat_session_names_its_agent() {
    let graph = Arc::new(MockGraphStore::new());
    let mut sessions = Vec::new();
    for model in ["claude-opus-5-5", "claude-opus-5-5", "deepseek-v4"] {
        let mut s = crate::test_helpers::test_chat_session(None);
        s.model = model.into();
        graph.create_chat_session(&s).await.unwrap();
        sessions.push(s.id);
    }
    let app = router_with_auth(graph.clone()).await;
    let write = |uri: String, bearer: String| {
        let app = app.clone();
        async move {
            let resp = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("authorization", bearer)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            serde_json::json!({"note_type": "tip", "content": "a tip"}).to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::CREATED);
            body_json(resp).await
        }
    };

    let first = write("/api/notes".into(), agent_bearer(sessions[0])).await;
    let second = write("/api/notes".into(), agent_bearer(sessions[1])).await;
    let other = write("/api/notes".into(), agent_bearer(sessions[2])).await;
    let person = write("/api/notes".into(), test_bearer_token()).await;

    let expected = crate::notes::provenance::actor(
        crate::notes::provenance::agent_id_of_session(graph.as_ref(), sessions[0])
            .await
            .unwrap()
            .unwrap(),
    );
    assert_eq!(first["created_by"], expected.as_str());
    assert_eq!(
        second["created_by"], first["created_by"],
        "one model, one agent"
    );
    assert_eq!(
        other["created_by"], first["created_by"],
        "another model, the same self"
    );
    assert!(other["created_by"].as_str().unwrap().starts_with("agent:"));
    assert_eq!(
        person["created_by"], "api",
        "a person's note keeps its author"
    );

    let old = first["id"].as_str().unwrap();
    let replaced = write(
        format!("/api/notes/{old}/supersede"),
        agent_bearer(sessions[2]),
    )
    .await;
    assert_eq!(replaced["created_by"], other["created_by"]);
}

/// A model that writes through the tools has the token of a person, and is not one: nobody vouches for its note.
#[tokio::test]
async fn a_note_written_through_the_tools_is_not_a_persons() {
    use crate::mcp::{McpHttpClient, RouterClient, ToolTransport};

    let app = router_with_auth(Arc::new(MockGraphStore::new())).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let here = format!("http://{}", listener.local_addr().unwrap());
    let served = app.clone();
    tokio::spawn(async move { axum::serve(listener, served).await.unwrap() });
    let bearer = test_bearer_token();
    let token = bearer.strip_prefix("Bearer ").map(str::to_string);
    let tip = serde_json::json!({"note_type": "tip", "content": "a tip"});

    let request = Request::post("/api/notes")
        .header("authorization", &bearer)
        .header("content-type", "application/json")
        .body(Body::from(tip.to_string()));
    let by_a_person = body_json(app.clone().oneshot(request.unwrap()).await.unwrap()).await;
    assert_eq!(by_a_person["author_kind"], "human");
    assert_eq!(by_a_person["human_confirmed_by"], "api");

    let tools: [Box<dyn ToolTransport>; 2] = [
        Box::new(McpHttpClient::new(here, token.clone())),
        Box::new(RouterClient::new(app, token)),
    ];
    for tools in tools {
        let written = tools.post("/api/notes", &tip).await.unwrap();
        assert_eq!(written["author_kind"], "agent", "{written}");
        assert!(written["human_confirmed_at"].is_null(), "{written}");
    }
}

/// Pinning is a person's act: a project's pins are set by a signed-in person, checked
/// note by note; an agent is refused (it would inject itself into every turn); the
/// global pins, which reach everyone's chats, need the root account.
#[tokio::test]
async fn only_a_person_pins_notes_and_only_notes_of_the_scope() {
    let graph = Arc::new(MockGraphStore::new());
    let alpha = crate::test_helpers::test_project_named("alpha");
    graph.create_project(&alpha).await.unwrap();
    let beta = crate::test_helpers::test_project_named("beta");
    graph.create_project(&beta).await.unwrap();
    let mut ids = std::collections::HashMap::new();
    for (name, project) in [
        ("global", None),
        ("alpha", Some(alpha.id)),
        ("beta", Some(beta.id)),
    ] {
        let n = crate::notes::models::Note::new(
            project,
            crate::notes::models::NoteType::Guideline,
            name.into(),
            "t".into(),
        );
        graph.create_note(&n).await.unwrap();
        ids.insert(name, n.id);
    }
    let mut session = crate::test_helpers::test_chat_session(Some("alpha"));
    session.model = "claude-opus-5-5".into();
    graph.create_chat_session(&session).await.unwrap();
    let app = router_with_auth(graph.clone()).await;
    let call =
        |method: &'static str, uri: &'static str, bearer: String, body: serde_json::Value| {
            let app = app.clone();
            async move {
                let resp = app
                    .oneshot(
                        Request::builder()
                            .method(method)
                            .uri(uri)
                            .header("authorization", bearer)
                            .header("content-type", "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = resp.status();
                (status, body_json(resp).await)
            }
        };
    let uri = "/api/knowledge/pinned-notes?project=alpha";

    let (status, view) = call(
        "PUT",
        uri,
        test_bearer_token(),
        serde_json::json!({"note_ids": [ids["alpha"], ids["global"], ids["alpha"]]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{view}");
    assert_eq!(view["scope"], "project:alpha");
    let expected = serde_json::json!([ids["alpha"], ids["global"]]);
    assert_eq!(view["note_ids"], expected, "deduplicated, in order");
    let (status, read) = call("GET", uri, test_bearer_token(), serde_json::json!(null)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(read["note_ids"], expected);

    // An agent cannot pin, not even in its own project.
    let (status, _) = call(
        "PUT",
        uri,
        agent_bearer(session.id),
        serde_json::json!({"note_ids": [ids["alpha"]]}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // A note of another project, an unknown note, too many notes: refused, nothing changed.
    for body in [
        serde_json::json!({"note_ids": [ids["beta"]]}),
        serde_json::json!({"note_ids": [uuid::Uuid::new_v4()]}),
        serde_json::json!({"note_ids": (0..11).map(|_| uuid::Uuid::new_v4()).collect::<Vec<_>>()}),
    ] {
        let (status, err) = call("PUT", uri, test_bearer_token(), body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{err}");
    }
    let (_, read) = call("GET", uri, test_bearer_token(), serde_json::json!(null)).await;
    assert_eq!(read["note_ids"], expected);

    // The global pins reach everyone's chats: a person who is not root is refused.
    let (status, _) = call(
        "PUT",
        "/api/knowledge/pinned-notes",
        test_bearer_token(),
        serde_json::json!({"note_ids": [ids["global"]]}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

/// The other writes an agent makes through the API name it too: an RFC, a decision,
/// a confirmation and an invalidation. A person keeps the author each had before.
#[tokio::test]
async fn rfcs_decisions_confirmations_and_invalidations_name_the_agent() {
    let graph = Arc::new(MockGraphStore::new());
    let mut session = crate::test_helpers::test_chat_session(None);
    session.model = "claude-opus-5-5".into();
    graph.create_chat_session(&session).await.unwrap();
    let plan = crate::test_helpers::test_plan();
    graph.create_plan(&plan).await.unwrap();
    let task = crate::test_helpers::test_task();
    graph.create_task(plan.id, &task).await.unwrap();
    let agent = crate::notes::provenance::actor(
        crate::notes::provenance::agent_id_of_session(graph.as_ref(), session.id)
            .await
            .unwrap()
            .unwrap(),
    );
    let app = router_with_auth(graph.clone()).await;
    let send = |uri: String, bearer: String, body: serde_json::Value| {
        let app = app.clone();
        async move {
            let resp = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("authorization", bearer)
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = resp.status();
            (status, body_json(resp).await)
        }
    };
    let rfc_body = serde_json::json!({
        "title": "An RFC",
        "sections": [{"title": "Problem", "content": "p"}]
    });
    let decision_body = serde_json::json!({"description": "d", "rationale": "r"});

    let (status, rfc) = send(
        "/api/rfcs".into(),
        agent_bearer(session.id),
        rfc_body.clone(),
    )
    .await;
    assert!(status.is_success(), "{rfc}");
    assert_eq!(rfc["created_by"], agent.as_str(), "{rfc}");
    let (_, rfc) = send("/api/rfcs".into(), test_bearer_token(), rfc_body).await;
    assert_eq!(rfc["created_by"], "api");

    let uri = format!("/api/tasks/{}/decisions", task.id);
    let (status, decision) =
        send(uri.clone(), agent_bearer(session.id), decision_body.clone()).await;
    assert!(status.is_success(), "{decision}");
    assert_eq!(decision["decided_by"], agent.as_str(), "{decision}");
    let (_, decision) = send(uri, test_bearer_token(), decision_body).await;
    assert_eq!(
        decision["decided_by"], "agent",
        "a person's decision as before"
    );

    let (_, note) = send(
        "/api/notes".into(),
        test_bearer_token(),
        serde_json::json!({"note_type": "tip", "content": "t"}),
    )
    .await;
    let id = note["id"].as_str().unwrap().to_string();
    let (status, confirmed) = send(
        format!("/api/notes/{id}/confirm"),
        agent_bearer(session.id),
        serde_json::json!({}),
    )
    .await;
    assert!(status.is_success(), "{confirmed}");
    assert_eq!(
        confirmed["last_confirmed_by"],
        agent.as_str(),
        "{confirmed}"
    );
    let (status, invalidated) = send(
        format!("/api/notes/{id}/invalidate"),
        agent_bearer(session.id),
        serde_json::json!({"reason": "stale"}),
    )
    .await;
    assert!(status.is_success(), "{invalidated}");
    let changes = invalidated["changes"].to_string();
    assert!(
        changes.contains(&agent),
        "the invalidation is the agent's: {changes}"
    );
}
