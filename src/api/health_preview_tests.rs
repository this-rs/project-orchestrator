//! The health dashboard and the automatic roadmap quote the last health reports: an
//! accented report is cut between two characters, never inside one.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::api::list_routes_tests::{get, router_over};
use crate::neo4j::mock::MockGraphStore;
use crate::notes::{Note, NoteType};
use crate::test_helpers::test_project_named;
use axum::http::StatusCode;
use std::sync::Arc;

#[tokio::test]
async fn an_accented_health_report_is_cut_between_two_characters() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("accents");
    graph.create_project(&project).await.unwrap();
    let mut report = Note::new(
        Some(project.id),
        NoteType::Observation,
        // One byte, then two per letter: bytes 200 and 500 are both inside one.
        format!("a{}", "é".repeat(300)),
        "test".to_string(),
    );
    report.tags = vec!["health-check".to_string()];
    graph.create_note(&report).await.unwrap();
    let app = router_over(graph).await;

    let uri = |route: &str| format!("/api/projects/{}/{route}", project.slug);
    let (status, dashboard) = get(&app, &uri("health-dashboard")).await;
    assert_eq!(status, StatusCode::OK, "{dashboard}");
    assert_eq!(
        dashboard["latest_health_report"]["content_preview"],
        format!("a{}...", "é".repeat(249))
    );
    let (status, roadmap) = get(&app, &uri("auto-roadmap")).await;
    assert_eq!(status, StatusCode::OK, "{roadmap}");
    assert_eq!(
        roadmap["health_trend"][0]["content_preview"],
        format!("a{}...", "é".repeat(99))
    );
}
