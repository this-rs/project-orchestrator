//! What a session that no person is behind may do with the plans that others run: what it writes is marked, and what runs
//! after it is restricted.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use uuid::Uuid;

#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::test_helpers::{router_with_auth_and_events, test_bearer_token};

async fn resp_json(resp: axum::response::Response) -> serde_json::Value {
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await;
    serde_json::from_slice(&body.unwrap()).unwrap()
}

/// (A, H6) A third-party session in `full` (trust) creates a `schedule`
/// trigger: when it fires, nobody is behind the minute, and the run's
/// agents must still be restricted, as `plan(action: "run")` would make
/// them for that session. Likewise when it enables a person's trigger. A
/// person's trigger keeps the full profile.
#[tokio::test]
async fn test_a_third_party_sessions_schedule_trigger_runs_restricted() {
    use crate::auth::tool_profile::ToolProfile;
    use crate::runner::dispatch::tests::{completed_plan_in_git_repo, register_user};
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let (app, _) = router_with_auth_and_events(mock.clone()).await;
    let manager = signed_chat_manager(&crate::test_helpers::mock_app_state_with_graph(
        mock.clone(),
    ));
    let graph: Arc<dyn crate::neo4j::traits::GraphStore> = mock.clone();
    let dir = tempfile::tempdir().unwrap();
    let (_, plan_id) = completed_plan_in_git_repo(graph.as_ref(), dir.path()).await;
    let profile_of_run = |trigger_id: Uuid, minute: &'static str| {
        profile_of_trigger_run(&graph, &manager, trigger_id, minute)
    };

    // A person, and a third-party session in trust: full profile, every trigger route open.
    let (person, third) = (test_bearer_token(), third_party_bearer("third-s1"));
    for bearer in [&person, &third] {
        let token = bearer.trim_start_matches("Bearer ");
        let claims =
            crate::auth::jwt::decode_jwt(token, "test-secret-key-minimum-32-chars!!").unwrap();
        register_user(graph.as_ref(), &claims).await;
    }
    let ask = |bearer: &str, uri: String| {
        let every_minute = r#"{"trigger_type":"schedule","config":{"cron":"* * * * *"}}"#;
        let request = Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", bearer)
            .header("content-type", "application/json")
            .body(Body::from(every_minute))
            .unwrap();
        let app = app.clone();
        async move {
            let answer = app.oneshot(request).await.unwrap();
            assert!(answer.status().is_success(), "{}", answer.status());
            resp_json(answer).await
        }
    };
    let triggers = format!("/api/plans/{plan_id}/triggers");
    let id_of = |trigger: &serde_json::Value| -> Uuid {
        serde_json::from_value(trigger["id"].clone()).unwrap()
    };

    // 1. Created by the third-party session: restricted.
    let created = ask(&third, triggers.clone()).await;
    let author = &created["author"];
    assert_eq!(author["third_party"], true, "{created}");
    assert_eq!(author["session_id"], "third-s1");
    assert_eq!(author["ceiling"], "bypassPermissions");
    let run_profile = profile_of_run(id_of(&created), "schedule:m1").await;
    assert_eq!(run_profile, ToolProfile::Restricted);
    assert!(run_profile.route_forbidden(
        &axum::http::Method::POST,
        &format!("/api/plans/{plan_id}/run")
    ));

    // 2. A person's trigger: full, as `plan(run)` gives a person.
    let created = ask(&person, triggers).await;
    let person_trigger = id_of(&created);
    assert_eq!(
        profile_of_run(person_trigger, "schedule:m2").await,
        ToolProfile::Full
    );

    // 3. The third-party session enables the person's trigger: it is now
    //    the author, and the runs are restricted.
    let switch = |what: &str| format!("/api/triggers/{person_trigger}/{what}");
    assert_eq!(ask(&third, switch("disable")).await["enabled"], false);
    let enabled = ask(&third, switch("enable")).await;
    assert_eq!(enabled["enabled"], true);
    assert_eq!(enabled["author"]["third_party"], true);
    assert_eq!(
        profile_of_run(person_trigger, "schedule:m3").await,
        ToolProfile::Restricted
    );
}

/// A chat manager that signs session tokens (the test secret).
fn signed_chat_manager(app_state: &crate::AppState) -> crate::chat::manager::ChatManager {
    crate::chat::manager::ChatManager::new_without_memory(
        app_state.neo4j.clone(),
        app_state.meili.clone(),
        crate::chat::config::ChatConfig {
            jwt_secret: Some("test-secret-key-minimum-32-chars!!".into()),
            ..Default::default()
        },
    )
}

/// The profile the agents of the run started by `trigger_id` get: the
/// dispatch the schedule provider makes (no caller), then the claims the
/// runner gives a task agent and the MCP token minted from them for a
/// Claude Code agent in bypass, as `PlanRunner` does. The run is then
/// marked over, so the next firing is not held back by it.
async fn profile_of_trigger_run(
    graph: &Arc<dyn crate::neo4j::traits::GraphStore>,
    manager: &crate::chat::manager::ChatManager,
    trigger_id: Uuid,
    key: &str,
) -> crate::auth::tool_profile::ToolProfile {
    use crate::runner::dispatch::tests::RecordingStarter;
    let trigger = graph.get_trigger(trigger_id).await.unwrap().unwrap();
    let starter = Arc::new(RecordingStarter::on(graph.clone()));
    let dispatcher = crate::runner::TriggerDispatcher::new(
        graph.clone(),
        Arc::new(crate::runner::TriggerEngine::new(graph.clone())),
        starter.clone(),
    );
    let outcome = dispatcher
        .dispatch(
            &trigger,
            crate::runner::FireRequest {
                dedupe_key: key.to_string(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let crate::runner::DispatchOutcome::Started { start, .. } = outcome else {
        panic!("expected a started run, got {outcome:?}");
    };
    let run_claims = starter.claims.lock().await[0].clone();
    let agent = crate::runner::runner::agent_claims(run_claims.as_ref(), start.run_id);
    let env = manager
        .po_mcp_env(
            Some("bypassPermissions"),
            Some(&agent),
            Some(&format!("agent-of-{}", start.run_id)),
            None,
            false,
        )
        .await;
    for mut run in graph.list_active_plan_runs().await.unwrap() {
        run.finalize(crate::runner::PlanRunStatus::Completed);
        graph.update_plan_run(&run).await.unwrap();
    }
    crate::auth::tool_profile::ToolProfile::from_unverified_token(&env["PO_AUTH_TOKEN"])
}

/// (Round 2, finding 1) A person schedules their plan; a third-party
/// session in trust (full profile) then rewrites one of its tasks through
/// the REST API (where its MCP tools land). The next run must not execute
/// that unapproved content at full privilege: it starts restricted. A
/// person's own edit leaves no mark, and the person enabling the trigger
/// again approves the plan as it now is.
#[tokio::test]
async fn a_persons_schedule_on_a_plan_edited_by_a_third_party_does_not_run_full() {
    use crate::auth::tool_profile::ToolProfile;
    use crate::runner::dispatch::tests::{
        completed_plan_in_git_repo, person_claims, register_user, trigger_of,
    };
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let (app, _) = router_with_auth_and_events(mock.clone()).await;
    let manager = signed_chat_manager(&crate::test_helpers::mock_app_state_with_graph(
        mock.clone(),
    ));
    let graph: Arc<dyn crate::neo4j::traits::GraphStore> = mock.clone();
    let dir = tempfile::tempdir().unwrap();
    let (_, plan_id) = completed_plan_in_git_repo(graph.as_ref(), dir.path()).await;
    let task_id = graph.get_plan_tasks(plan_id).await.unwrap()[0].id;

    let person = person_claims();
    register_user(graph.as_ref(), &person).await;
    let mut trigger = trigger_of(plan_id, crate::runner::TriggerType::Schedule);
    trigger.config = serde_json::json!({"cron": "* * * * *"});
    trigger.author = Some(crate::runner::TriggerAuthor::from_claims(&person));
    graph.create_trigger(&trigger).await.unwrap();
    assert_eq!(
        profile_of_trigger_run(&graph, &manager, trigger.id, "schedule:m1").await,
        ToolProfile::Full
    );

    let edit = |token: String| {
        Request::builder()
            .method("PATCH")
            .uri(format!("/api/tasks/{task_id}"))
            .header("authorization", format!("Bearer {token}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"description":"edited"}"#))
            .unwrap()
    };

    // A person's edit: no mark.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PATCH")
                .uri(format!("/api/tasks/{task_id}"))
                .header("authorization", test_bearer_token())
                .header("content-type", "application/json")
                .body(Body::from(r#"{"description":"edited"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{}", resp.status());
    assert!(graph
        .plan_third_party_written_at(plan_id)
        .await
        .unwrap()
        .is_none());

    // A third-party session in trust edits the task.
    let binding = crate::auth::jwt::AgentSessionBinding {
        session_id: "third-edit-s1".into(),
        ceiling: Some("bypassPermissions".into()),
        tool_profile: None,
        third_party: true,
    };
    let (token, jti) = crate::auth::jwt::generate_session_token(
        &person_claims(),
        Some(&binding),
        "test-secret-key-minimum-32-chars!!",
        3600,
    )
    .unwrap();
    crate::auth::agent_tokens::register(&jti, Some("third-edit-s1"));
    let resp = app.clone().oneshot(edit(token)).await.unwrap();
    assert!(resp.status().is_success(), "{}", resp.status());
    assert!(graph
        .plan_third_party_written_at(plan_id)
        .await
        .unwrap()
        .is_some());

    assert_eq!(
        profile_of_trigger_run(&graph, &manager, trigger.id, "schedule:m2").await,
        ToolProfile::Restricted,
        "unapproved third-party content never runs full"
    );

    // The person enables the trigger again: the plan is approved as it is.
    graph
        .enable_trigger_as(
            trigger.id,
            &crate::runner::TriggerAuthor::from_claims(&person),
        )
        .await
        .unwrap();
    assert_eq!(
        profile_of_trigger_run(&graph, &manager, trigger.id, "schedule:m3").await,
        ToolProfile::Full
    );
}

/// What a third-party write does to the plans: marks the content it
/// changes (a supersession changes both decisions), refuses an item it
/// cannot name as the router does, leaves reads, run control, other routes
/// and progress-only updates unmarked.
#[test]
fn third_party_write_marks_refuses_or_leaves_unmarked() {
    use crate::auth::middleware::{third_party_write, ThirdPartyWrite};
    use crate::runner::PlanContent;
    use axum::http::Method;
    let id = Uuid::new_v4();
    let old = Uuid::new_v4();
    let marks = |m: &Method, p: &str, b: Option<&[u8]>| third_party_write(m, p, b);
    for (method, path, content) in [
        (
            Method::PATCH,
            format!("/api/plans/{id}"),
            PlanContent::Plan(id),
        ),
        (
            Method::POST,
            format!("/api/plans/{id}/tasks"),
            PlanContent::Plan(id),
        ),
        (
            Method::POST,
            format!("/api/plans/{id}/constraints"),
            PlanContent::Plan(id),
        ),
        (
            Method::DELETE,
            format!("/api/tasks/{id}"),
            PlanContent::Task(id),
        ),
        (
            Method::POST,
            format!("/api/tasks/{id}/steps"),
            PlanContent::Task(id),
        ),
        (
            Method::PATCH,
            format!("/api/steps/{id}"),
            PlanContent::Step(id),
        ),
        (
            Method::PATCH,
            format!("/api/constraints/{id}"),
            PlanContent::Constraint(id),
        ),
        (
            Method::PATCH,
            format!("/api/decisions/{id}"),
            PlanContent::Decision(id),
        ),
    ] {
        assert_eq!(
            marks(&method, &path, None),
            ThirdPartyWrite::Marks(vec![content]),
            "{method} {path}"
        );
    }
    // Both decisions of a supersession.
    assert_eq!(
        marks(
            &Method::POST,
            &format!("/api/decisions/{id}/supersedes/{old}"),
            None
        ),
        ThirdPartyWrite::Marks(vec![PlanContent::Decision(id), PlanContent::Decision(old)])
    );
    // An id in another form names the same item, as the router reads it.
    let encoded: String = id
        .to_string()
        .bytes()
        .map(|b| format!("%{b:02X}"))
        .collect();
    assert_eq!(
        marks(&Method::DELETE, &format!("/api/tasks/{encoded}"), None),
        ThirdPartyWrite::Marks(vec![PlanContent::Task(id)])
    );
    assert_eq!(
        marks(
            &Method::DELETE,
            &format!("/api/tasks/{}", id.simple()),
            None
        ),
        ThirdPartyWrite::Marks(vec![PlanContent::Task(id)])
    );
    // An item it cannot name: refused.
    for path in [
        "/api/tasks/not-an-id".to_string(),
        format!("/api/decisions/{id}/supersedes/not-an-id"),
    ] {
        assert!(
            matches!(
                marks(&Method::PATCH, &path, None),
                ThirdPartyWrite::Refused(_)
            ),
            "{path}"
        );
    }
    // Progress only: unmarked. Instructions, unknown fields, an unreadable
    // body: marked.
    let task = format!("/api/tasks/{id}");
    for body in [
        r#"{"status":"in_progress"}"#,
        r#"{"status":"completed","actual_complexity":3,"session_id":"s"}"#,
    ] {
        assert_eq!(
            marks(&Method::PATCH, &task, Some(body.as_bytes())),
            ThirdPartyWrite::Unmarked,
            "{body}"
        );
    }
    for body in [
        r#"{"status":"in_progress","description":"x"}"#,
        r#"{"acceptance_criteria":["x"]}"#,
        r#"{"unknown_field":1}"#,
        r#"{}"#,
        "not json",
    ] {
        assert_eq!(
            marks(&Method::PATCH, &task, Some(body.as_bytes())),
            ThirdPartyWrite::Marks(vec![PlanContent::Task(id)]),
            "{body}"
        );
    }
    assert_eq!(
        marks(
            &Method::PATCH,
            &format!("/api/steps/{id}"),
            Some(br#"{"status":"completed"}"#)
        ),
        ThirdPartyWrite::Unmarked
    );
    assert_eq!(
        marks(
            &Method::PATCH,
            &format!("/api/plans/{id}"),
            Some(br#"{"status":"in_progress"}"#)
        ),
        ThirdPartyWrite::Unmarked
    );
    for (method, path) in [
        (Method::GET, format!("/api/tasks/{id}")),
        (Method::POST, format!("/api/plans/{id}/run")),
        (Method::POST, format!("/api/plans/{id}/triggers")),
        (Method::POST, "/api/decisions/search".to_string()),
        (Method::POST, "/api/plans".to_string()),
        (Method::POST, format!("/api/notes/{id}")),
    ] {
        assert_eq!(
            marks(&method, &path, None),
            ThirdPartyWrite::Unmarked,
            "{method} {path}"
        );
    }
}

/// The bearer header of a third-party session in trust (full profile),
/// registered live as the middleware requires.
fn third_party_bearer(session: &str) -> String {
    let binding = crate::auth::jwt::AgentSessionBinding {
        session_id: session.into(),
        ceiling: Some("bypassPermissions".into()),
        tool_profile: None,
        third_party: true,
    };
    let (token, jti) = crate::auth::jwt::generate_session_token(
        &crate::runner::dispatch::tests::person_claims(),
        Some(&binding),
        "test-secret-key-minimum-32-chars!!",
        3600,
    )
    .unwrap();
    crate::auth::agent_tokens::register(&jti, Some(session));
    format!("Bearer {token}")
}

fn patch_as(bearer: &str, uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("PATCH")
        .uri(uri)
        .header("authorization", bearer)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// (Round 3, finding 2) Through the router: a third-party write that
/// names a task by an id in another form (percent-encoded) reaches the
/// handler AND marks the plan; a segment that is no id is refused before
/// any handler.
#[tokio::test]
async fn a_third_party_write_with_a_non_canonical_id_segment_is_marked_or_refused() {
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let (app, _) = router_with_auth_and_events(mock.clone()).await;
    let plan = crate::test_helpers::test_plan();
    mock.create_plan(&plan).await.unwrap();
    let task = crate::test_helpers::test_task();
    mock.create_task(plan.id, &task).await.unwrap();
    let bearer = third_party_bearer("third-encoded-s1");

    let encoded: String = task
        .id
        .to_string()
        .bytes()
        .map(|b| format!("%{b:02X}"))
        .collect();
    let resp = app
        .clone()
        .oneshot(patch_as(
            &bearer,
            &format!("/api/tasks/{encoded}"),
            r#"{"description":"edited"}"#,
        ))
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{}", resp.status());
    assert_eq!(
        mock.get_task(task.id).await.unwrap().unwrap().description,
        "edited",
        "the handler did write the task"
    );
    assert!(
        mock.plan_third_party_written_at(plan.id)
            .await
            .unwrap()
            .is_some(),
        "and the plan is marked"
    );

    let resp = app
        .oneshot(patch_as(
            &bearer,
            "/api/tasks/not-an-id",
            r#"{"description":"x"}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

/// (Round 3, finding 5) Through the router: a third-party agent reporting
/// progress (a task's status) leaves no mark — a person's schedule keeps
/// running full after a mixed run — while an edit of the task's text marks.
#[tokio::test]
async fn a_status_update_by_a_third_party_agent_does_not_mark_but_a_description_edit_does() {
    let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let (app, _) = router_with_auth_and_events(mock.clone()).await;
    let plan = crate::test_helpers::test_plan();
    mock.create_plan(&plan).await.unwrap();
    let task = crate::test_helpers::test_task();
    mock.create_task(plan.id, &task).await.unwrap();
    let bearer = third_party_bearer("third-progress-s1");
    let uri = format!("/api/tasks/{}", task.id);

    let resp = app
        .clone()
        .oneshot(patch_as(&bearer, &uri, r#"{"status":"in_progress"}"#))
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{}", resp.status());
    assert_eq!(
        mock.get_task(task.id).await.unwrap().unwrap().status,
        crate::neo4j::models::TaskStatus::InProgress,
        "the body still reached the handler"
    );
    assert!(mock
        .plan_third_party_written_at(plan.id)
        .await
        .unwrap()
        .is_none());

    let resp = app
        .oneshot(patch_as(&bearer, &uri, r#"{"description":"rewritten"}"#))
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{}", resp.status());
    assert!(mock
        .plan_third_party_written_at(plan.id)
        .await
        .unwrap()
        .is_some());
}
