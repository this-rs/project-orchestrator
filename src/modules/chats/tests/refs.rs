//! What a message points at (`refs_v1`), by the routes: checked, and written in the message that the program reads.

use super::*;

fn errors_fixture() -> Value {
    let path = format!(
        "{}/tests/fixtures/refs/errors.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn fixture_case(name: &str) -> Value {
    errors_fixture()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no fixture case {name}"))["body"]
        .clone()
}

#[tokio::test]
async fn a_message_with_invalid_refs_is_a_400_with_the_body_of_the_fixture() {
    let h = action_harness(Some("/nonexistent/claude-cli")).await;
    let sid = seed_session(&h).await;
    let plan = Uuid::new_v4();
    // unknown kind at index 2
    let body = format!(
        r#"{{"content":"x","refs":[{{"kind":"plan","id":"{plan}"}},{{"kind":"note","id":"{plan}"}},{{"kind":"step","id":"{plan}"}}]}}"#
    );
    let (status, resp) = call(&h.app, auth_post(&msg_uri(sid), &body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp, fixture_case("unknown kind at index 2"));

    // more than 20
    let many: Vec<_> = (1..=21u128)
        .map(|n| json!({"kind": "task", "id": Uuid::from_u128(n)}))
        .collect();
    let body = json!({"content": "x", "refs": many}).to_string();
    let (status, resp) = call(&h.app, auth_post(&msg_uri(sid), &body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(resp, fixture_case("too many refs"));

    // a link that is not allowed, bad id
    let body = r#"{"content":"x","refs":[{"kind":"link","id":"javascript:alert(1)"}]}"#;
    let (_, resp) = call(&h.app, auth_post(&msg_uri(sid), body)).await;
    assert_eq!(resp, fixture_case("bad link"));
    let body =
        r#"{"content":"x","refs":[{"kind":"plan","id":"nope"},{"kind":"plan","id":"nope"}]}"#;
    let (_, resp) = call(&h.app, auth_post(&msg_uri(sid), body)).await;
    assert_eq!(resp["reason"], "bad_id");
    assert_eq!(resp["index"], 0);
}

#[tokio::test]
async fn a_refused_message_leaves_no_trace_in_the_graph() {
    // A message refused with a 400 must not have fed the knowledge graph
    // (DISCUSSED relations, neural reinforcement) on its way out.
    let h = action_harness(Some("/nonexistent/claude-cli")).await;
    let sid = seed_session(&h).await;
    let text = "regarde src/main.rs et Cargo.toml";
    let body = json!({
        "content": text,
        "refs": [{"kind": "step", "id": Uuid::new_v4()}]
    })
    .to_string();
    let (status, _) = call(&h.app, auth_post(&msg_uri(sid), &body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        h.mock.discussed_calls.read().await.is_empty(),
        "a refused message must not write DISCUSSED relations"
    );

    // Control: the same words, accepted, DO reach the extraction (the check
    // above is not vacuous).
    let body = json!({"content": text}).to_string();
    let _ = call(&h.app, auth_post(&msg_uri(sid), &body)).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!h.mock.discussed_calls.read().await.is_empty());
}

#[tokio::test]
async fn the_first_message_with_invalid_refs_creates_no_session() {
    let h = action_harness(Some("/nonexistent/claude-cli")).await;
    let body =
        r#"{"message":"x","cwd":"/tmp","refs":[{"kind":"link","id":"http://127.0.0.1/admin"}]}"#;
    let (status, resp) = call(&h.app, auth_post("/api/chat/sessions", body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["code"], "refs_invalid");
    assert_eq!(resp["reason"], "bad_link");
    let sessions = h
        .graph
        .list_chat_sessions(None, None, 10, 0, true)
        .await
        .unwrap();
    assert!(sessions.0.is_empty());
}

#[tokio::test]
async fn with_the_switch_off_refs_are_ignored_like_on_an_older_server() {
    let h = action_harness_with(Some("/nonexistent/claude-cli"), false).await;
    let sid = seed_session(&h).await;
    // The same body that is a 400 with the switch on is not refused…
    let body = r#"{"content":"x","refs":[{"kind":"step","id":"nope"}]}"#;
    let (status, resp) = call(&h.app, auth_post(&msg_uri(sid), body)).await;
    // Not refused: it went on to delivery, which fails here only because there
    // is no CLI to resume (a 500), exactly like a message without refs.
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{resp}");
    // …and a valid ref is not folded into the text: the CLI sees the text only.
    let mut cli = test_support::insert_mock_cli_session(&h.manager, &sid.to_string()).await;
    let plan = Uuid::new_v4();
    let body = format!(r#"{{"content":"just text","refs":[{{"kind":"plan","id":"{plan}"}}]}}"#);
    let (status, _) = call(&h.app, auth_post(&msg_uri(sid), &body)).await;
    assert_eq!(status, StatusCode::OK);
    let sent = tokio::time::timeout(Duration::from_secs(10), cli.sent_input_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(sent.message["content"], "just text");
}

#[tokio::test]
async fn a_message_with_refs_reaches_the_cli_expanded_through_the_rest_route() {
    let h = action_harness(Some("/nonexistent/claude-cli")).await;
    let sid = seed_session(&h).await;
    let task = {
        let plan = crate::neo4j::models::PlanNode::new_for_project(
            "p".into(),
            "d".into(),
            "t".into(),
            5,
            Uuid::new_v4(),
        );
        h.graph.create_plan(&plan).await.unwrap();
        let task = crate::refs::test_support::task_titled(Some("Tâche REST"), "corps");
        h.graph.create_task(plan.id, &task).await.unwrap();
        task
    };
    let mut cli = test_support::insert_mock_cli_session(&h.manager, &sid.to_string()).await;
    let body = json!({
        "content": "regarde #task:x",
        "refs": [{"kind": "task", "id": task.id}]
    })
    .to_string();
    let (status, resp) = call(&h.app, auth_post(&msg_uri(sid), &body)).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    let sent = tokio::time::timeout(Duration::from_secs(10), cli.sent_input_rx.recv())
        .await
        .unwrap()
        .unwrap();
    let prompt = sent.message["content"].as_str().unwrap().to_string();
    assert!(prompt.starts_with("regarde #task:x"), "{prompt}");
    assert!(
        prompt.contains("<po-context") && prompt.contains("Tâche REST"),
        "{prompt}"
    );
    assert!(!prompt.contains("<po-refs>"), "{prompt}");
}

#[tokio::test]
async fn the_version_endpoint_announces_refs_v1_only_while_it_is_on() {
    for on in [true, false] {
        let h = action_harness_with(None, on).await;
        let req = Request::builder()
            .uri("/api/version")
            .body(Body::empty())
            .unwrap();
        let (status, resp) = call(&h.app, req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(resp["features"]["refs_v1"], on, "{resp}");
    }
}

/// AM-1: the endpoint says which commit runs (`build.git_sha`, baked by
/// build.rs), so `cargo xtask in-service` can compare it with main. The
/// key is always present: a full sha from a checkout, `null` without git.
#[tokio::test]
async fn the_version_endpoint_exposes_the_commit_it_was_built_from() {
    let h = action_harness_with(None, true).await;
    let req = Request::builder()
        .uri("/api/version")
        .body(Body::empty())
        .unwrap();
    let (status, resp) = call(&h.app, req).await;
    assert_eq!(status, StatusCode::OK);
    let build = resp["build"].as_object().expect("build object");
    assert!(build.contains_key("git_sha"), "{resp}");
    match crate::update::version::git_sha() {
        Some(sha) => {
            assert_eq!(resp["build"]["git_sha"], sha, "{resp}");
            assert_eq!(sha.len(), 40, "{sha}");
        }
        None => assert!(resp["build"]["git_sha"].is_null(), "{resp}"),
    }
}
