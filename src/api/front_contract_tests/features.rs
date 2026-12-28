//! The feature graphs, as their screens read and change them.

use po_contract::catalog::{NewInProject, Rename};
use po_contract::features::{
    FeatureAround, FeatureGraphSeen, FeatureGraphWhole, FeatureMeasured, FeaturesNear,
    IncludeEntity,
};
use uuid::Uuid;

use super::*;
use crate::neo4j::models::FileNode;

/// As the screens read a page of them.
#[derive(Deserialize)]
struct Page {
    feature_graphs: Vec<FeatureGraphSeen>,
    total: usize,
}

impl Page {
    fn names(&self) -> Vec<&str> {
        let all = self.feature_graphs.iter();
        all.map(|it| &*it.heading.name).collect()
    }
}

#[tokio::test]
async fn the_feature_graphs_are_composed_and_read_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let workspace = test_workspace();
    graph.create_workspace(&workspace).await.unwrap();
    let projects = ["alpha", "beta", "elsewhere"].map(test_project_named);
    for project in &projects {
        graph.create_project(project).await.unwrap();
    }
    for project in &projects[..2] {
        let joined = graph.add_project_to_workspace(workspace.id, project.id);
        joined.await.unwrap();
    }
    let path = "src/chat/manager.rs";
    let file = FileNode {
        path: format!("{}/{path}", projects[0].root_path),
        language: "rust".to_string(),
        hash: "0".to_string(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(projects[0].id),
    };
    graph.upsert_file(&file).await.unwrap();
    let screens = Screens::on(graph.clone()).await;
    let list = "/api/feature-graphs";
    let all = format!("{list}?workspace_slug={}", workspace.slug);
    let written = |project_id: Uuid, name: &str| {
        let fields = Rename {
            name: name.to_string(),
            description: format!("What makes the {name}"),
        };
        NewInProject { project_id, fields }
    };
    let chat: FeatureGraphSeen = screens.writes(list, written(projects[0].id, "chat")).await;
    for (project, name) in [(&projects[1], "Billing"), (&projects[2], "far")] {
        let _: FeatureGraphSeen = screens.writes(list, written(project.id, name)).await;
    }
    let at = format!("{list}/{}", chat.heading.id);
    let include = IncludeEntity {
        entity_type: "file".into(),
        entity_id: path.into(),
        role: Some("core_logic".into()),
    };
    let entities = format!("{at}/entities");
    screens.changes("POST", &entities, sent(&include)).await;

    // Those of the workspace alone, and all that there are is said with a page of them.
    let page: Page = screens.reads(&format!("{all}&sort_by=name")).await;
    assert_eq!((page.names(), page.total), (vec!["Billing", "chat"], 2));
    let page: Page = screens
        .reads(&format!("{all}&sort_by=entities&limit=1"))
        .await;
    assert_eq!((page.names(), page.total), (vec!["chat"], 2));
    assert_eq!(page.feature_graphs[0].entity_count, Some(1));
    let page: Page = screens
        .reads(&format!("{all}&search=MAKES%20the%20b"))
        .await;
    assert_eq!(page.names(), ["Billing"]);
    let one = format!("{all}&project_id={}", projects[2].id);
    assert_eq!(screens.reads::<Page>(&one).await.names(), ["far"]);
    // Who asks for nothing has all of them, as before.
    assert_eq!(screens.reads::<Page>(list).await.feature_graphs.len(), 3);
    for wrong in ["workspace_slug=nowhere", "sort_by=whim"] {
        let (status, _) = screens.ask("GET", &format!("{list}?{wrong}"), None).await;
        assert!(status.is_client_error(), "{wrong}");
    }

    let whole: FeatureGraphWhole = screens.reads(&at).await;
    // One names a file by its place in the project, and it is known by all of its path.
    let entity = &whole.entities[0];
    assert_eq!(
        (&*entity.entity_id, entity.role.as_deref()),
        (&*file.path, Some("core_logic"))
    );
    let measured: FeatureMeasured = screens.reads(&format!("{at}/statistics")).await;
    assert_eq!(measured.entity_count, 1);
    let near: FeaturesNear = screens.reads(&format!("{at}/overlapping")).await;
    assert!(near.overlapping.is_empty());
    let around = FeatureAround {
        name: "nothing".into(),
        description: None,
        project_id: projects[0].id,
        entry_function: "no_such_function".into(),
        depth: 2,
        include_relations: vec!["imports".into()],
        filter_community: true,
    };
    let build = format!("{list}/auto-build");
    let (status, _) = screens.ask("POST", &build, sent(&around)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let its = format!("{entities}/file/{}", file.path.replace('/', "%2F"));
    screens.changes("DELETE", &its, None).await;
    let whole: FeatureGraphWhole = screens.reads(&at).await;
    assert!(whole.entities.is_empty());
    screens.changes("DELETE", &at, None).await;
    let (status, _) = screens.ask("GET", &at, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
