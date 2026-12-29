//! Where a project runs and what was put there, as their screen reads and writes them.

use po_contract::deployments::{
    Deployment, DeploymentStatus, Environment, EnvironmentKind, MatrixEntry, NewDeployment,
    Settled, WrittenEnvironment,
};

use super::*;

#[tokio::test]
async fn the_deployments_are_read_and_written_as_the_screen_does() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let screens = Screens::on(graph.clone()).await;
    let written = |name: &str, kind, url: &str| WrittenEnvironment {
        name: name.into(),
        kind,
        url: url.into(),
        description: String::new(),
        config: r#"{"port":8080}"#.into(),
    };
    let of = format!("/api/projects/{}", project.id);
    let made = format!("{of}/environments");
    let new = written("mac", EnvironmentKind::Production, "http://127.0.0.1:6680");
    let mac: Environment = screens.writes(&made, new).await;
    assert_eq!(
        (mac.kind, mac.project_id),
        (EnvironmentKind::Production, project.id)
    );
    let at = format!("/api/environments/{}", mac.id);
    // An address that is emptied is taken away.
    let again = written("the mac", EnvironmentKind::Staging, "");
    screens.changes("PATCH", &at, sent(&again)).await;
    let now: Environment = screens.reads(&at).await;
    assert_eq!(
        (&*now.name, now.kind),
        ("the mac", EnvironmentKind::Staging)
    );
    assert_eq!(now.url.filter(|it| !it.is_empty()), None);
    assert_eq!(now.config.as_deref(), Some(r#"{"port":8080}"#));

    let put = format!("{at}/deployments");
    let new = |version: &str, status| NewDeployment {
        status,
        created_by: "ui",
        version: Some(version.into()),
        commit_sha: None,
        notes: None,
    };
    for (version, status) in [
        ("v1", DeploymentStatus::Failed),
        ("v2", DeploymentStatus::Running),
    ] {
        let one: Deployment = screens.writes(&put, new(version, status)).await;
        assert_eq!(one.finished_at.is_none(), status.is_open());
    }
    let page: PageOf<Deployment> = screens.reads(&format!("{put}?limit=30&offset=0")).await;
    assert_eq!(page.items.len(), 2);
    let last = &page.items[0];
    assert_eq!(last.version.as_deref(), Some("v2"));
    let how = Settled {
        status: DeploymentStatus::Succeeded,
    };
    let one = format!("/api/deployments/{}", last.id);
    screens.changes("PATCH", &one, sent(&how)).await;
    let matrix: Vec<MatrixEntry> = screens.reads(&format!("{of}/deployment-matrix")).await;
    let its = &matrix[0];
    assert_eq!(its.environment.id, mac.id);
    assert_eq!(
        its.recent_statuses,
        [DeploymentStatus::Succeeded, DeploymentStatus::Failed]
    );
    let latest = its.latest_deployment.as_ref().unwrap();
    assert!(latest.finished_at.is_some(), "it is over");
    screens.changes("DELETE", &at, None).await;
    let matrix: Vec<MatrixEntry> = screens.reads(&format!("{of}/deployment-matrix")).await;
    assert!(matrix.is_empty());
}
