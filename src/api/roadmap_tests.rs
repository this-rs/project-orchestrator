//! `GET /api/projects/{project}/roadmap`: by id and by slug (what the MCP tool
//! `project(get_roadmap)` sends), with the dependencies inside a plan in its graph.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::api::list_routes_tests::{get, router_over};
use crate::neo4j::mock::MockGraphStore;
use crate::test_helpers::{test_plan, test_project_named, test_task_titled};
use axum::http::StatusCode;
use serde_json::json;
use std::sync::Arc;

#[tokio::test]
async fn the_roadmap_answers_to_the_id_and_to_the_slug() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("road map");
    graph.create_project(&project).await.unwrap();
    let plan = test_plan();
    graph.create_plan(&plan).await.unwrap();
    graph
        .link_plan_to_project(plan.id, project.id)
        .await
        .unwrap();
    let (first, second) = (test_task_titled("first"), test_task_titled("second"));
    for task in [&first, &second] {
        graph.create_task(plan.id, task).await.unwrap();
    }
    graph
        .add_task_dependency(second.id, first.id)
        .await
        .unwrap();
    let app = router_over(graph).await;

    let (status, by_id) = get(&app, &format!("/api/projects/{}/roadmap", project.id)).await;
    assert_eq!(status, StatusCode::OK);
    let graph = &by_id["dependency_graph"];
    assert_eq!(graph["nodes"].as_array().unwrap().len(), 2);
    assert_eq!(graph["edges"], json!([{"from": second.id, "to": first.id}]));

    let (status, by_slug) = get(&app, &format!("/api/projects/{}/roadmap", project.slug)).await;
    assert_eq!(status, StatusCode::OK, "{by_slug}");
    assert_eq!(by_slug["dependency_graph"]["edges"], graph["edges"]);

    let (status, _) = get(&app, "/api/projects/no-such-project/roadmap").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

/// The pages of the planning domain through their real routes, on an obrain store: the lists of
/// plans and tasks, the roadmap, a milestone, a release, the counters of the cards, and the
/// writes that link them. None of them meets a method that this backend refuses.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn the_planning_routes_answer_on_obrain() {
    use crate::api::handlers::tests::mock_server_state_from;
    use crate::neo4j::models::{CommitNode, MilestoneNode, MilestoneStatus, TaskStatus};
    use crate::neo4j::models::{ReleaseNode, ReleaseStatus};
    use axum::body::Body;
    use axum::http::Request;
    use chrono::Utc;
    use tower::ServiceExt;
    use uuid::Uuid;

    let graph = Arc::new(crate::obrain::ObrainGraphStore::open_temporary().unwrap());
    let mut state = crate::test_helpers::mock_app_state();
    state.neo4j = graph.clone();
    let app = crate::api::routes::create_router(mock_server_state_from(state).await);

    let project = test_project_named("planning");
    graph.create_project(&project).await.unwrap();
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let (mut first, second) = (test_task_titled("first"), test_task_titled("second"));
    first.status = TaskStatus::Completed;
    for task in [&first, &second] {
        graph.create_task(plan.id, task).await.unwrap();
    }
    graph
        .add_task_dependency(second.id, first.id)
        .await
        .unwrap();
    let commit = CommitNode {
        hash: "c0ffee".into(),
        message: "m".into(),
        author: "a".into(),
        timestamp: Utc::now(),
    };
    graph.create_commit(&commit).await.unwrap();
    let release = ReleaseNode {
        id: Uuid::new_v4(),
        version: "1.0.0".into(),
        title: None,
        description: None,
        status: ReleaseStatus::Planned,
        target_date: None,
        released_at: None,
        created_at: Utc::now(),
        project_id: project.id,
    };
    graph.create_release(&release).await.unwrap();
    let milestone = MilestoneNode {
        id: Uuid::new_v4(),
        title: "m".into(),
        description: None,
        status: MilestoneStatus::Open,
        target_date: None,
        closed_at: None,
        created_at: Utc::now(),
        project_id: project.id,
    };
    graph.create_milestone(&milestone).await.unwrap();

    // The links, written by their routes.
    for (uri, body) in [
        (
            format!("/api/releases/{}/tasks", release.id),
            json!({"task_id": first.id}),
        ),
        (
            format!("/api/releases/{}/commits", release.id),
            json!({"commit_hash": commit.hash}),
        ),
        (
            format!("/api/milestones/{}/tasks", milestone.id),
            json!({"task_id": first.id}),
        ),
        (
            format!("/api/milestones/{}/plans", milestone.id),
            json!({"plan_id": plan.id}),
        ),
    ] {
        let request = Request::post(&uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let status = app.clone().oneshot(request).await.unwrap().status();
        assert!(status.is_success(), "POST {uri}: {status}");
    }

    let read = |uri: String| {
        let app = &app;
        async move {
            let (status, json) = get(app, &uri).await;
            assert_eq!(status, StatusCode::OK, "GET {uri}: {json}");
            json
        }
    };
    let plans = read("/api/plans".into()).await;
    assert_eq!(plans["total"], 1);
    assert_eq!(plans["items"][0]["id"], json!(plan.id));
    let tasks = read(format!(
        "/api/tasks?project_id={}&sort_by=title",
        project.id
    ))
    .await;
    assert_eq!(tasks["total"], 2);
    assert_eq!(tasks["items"][0]["plan_title"], json!(plan.title));
    let roadmap = read(format!("/api/projects/{}/roadmap", project.slug)).await;
    let progress = json!({
        "total": 2, "completed": 1, "in_progress": 0, "pending": 1, "percentage": 50.0
    });
    assert_eq!(roadmap["milestones"][0]["progress"], progress);
    assert_eq!(
        roadmap["releases"][0]["commits"][0]["hash"],
        json!(commit.hash)
    );
    assert_eq!(roadmap["progress"]["pending_tasks"], 1);
    assert_eq!(
        roadmap["dependency_graph"]["edges"],
        json!([{"from": second.id, "to": first.id}])
    );
    let own = read(format!("/api/milestones/{}/progress", milestone.id)).await;
    assert_eq!(own["total"], 2);
    read(format!("/api/milestones/{}", milestone.id)).await;
    let detail = read(format!("/api/releases/{}", release.id)).await;
    assert_eq!(detail["tasks"][0]["id"], json!(first.id));
    for (kind, id) in [
        ("plan", plan.id),
        ("project", project.id),
        ("milestone", milestone.id),
    ] {
        let cards = read(format!("/api/progress?kind={kind}&ids={id}")).await;
        assert_eq!(cards[id.to_string()]["completed"], 1, "{kind}");
    }
}
