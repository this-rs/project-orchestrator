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
