//! The components of a workspace, as their screen reads, writes and ties them.

use po_contract::components::{
    ComponentKind, ComponentSeen, HeldBy, NewNeed, ReadAgain, Topology, WrittenComponent,
};

use super::*;

#[tokio::test]
async fn the_components_are_written_and_tied_as_the_screen_does() {
    let graph = Arc::new(MockGraphStore::new());
    let workspace = test_workspace();
    graph.create_workspace(&workspace).await.unwrap();
    // One that says in its sources what it is made of.
    let dir = tempfile::tempdir().unwrap();
    let manifest =
        "[package]\nname = \"owl\"\nversion = \"0.1.0\"\n\n[dependencies]\nneo4rs = \"0.8\"\n";
    std::fs::write(dir.path().join("Cargo.toml"), manifest).unwrap();
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/main.rs"), "fn main() {}\n").unwrap();
    let mut project = test_project();
    project.root_path = dir.path().to_string_lossy().into_owned();
    graph.create_project(&project).await.unwrap();
    let joined = graph.add_project_to_workspace(workspace.id, project.id);
    joined.await.unwrap();
    let screens = Screens::on(graph.clone()).await;
    let of = format!("/api/workspaces/{}", workspace.slug);
    let drawn = format!("{of}/topology");

    let written = |name: &str, component_type| WrittenComponent {
        name: name.into(),
        component_type,
        description: "What it does".into(),
        runtime: "rust".into(),
        tags: vec!["one".into()],
    };
    let made = format!("{of}/components");
    let queue = written("Queue", ComponentKind::MessageQueue);
    let queue: ComponentSeen = screens.writes(&made, queue).await;
    assert_eq!(queue.component_type, ComponentKind::MessageQueue);
    assert!(queue.read_in().is_none(), "somebody wrote it");
    let page: ComponentSeen = screens
        .writes(&made, written("Page", ComponentKind::Frontend))
        .await;

    let at = format!("/api/components/{}", page.id);
    let again = sent(&written("Screens", ComponentKind::Frontend));
    screens.changes("PATCH", &at, again).await;
    let held = HeldBy {
        project_id: project.id,
    };
    let its_project = format!("{at}/project");
    screens.changes("PUT", &its_project, sent(&held)).await;
    let need = NewNeed {
        depends_on_id: queue.id,
        protocol: Some("nats".into()),
        required: false,
    };
    let needs = format!("{at}/dependencies");
    screens.changes("POST", &needs, sent(&need)).await;
    let seen = |whole: &Topology, id| {
        let mut all = whole.components.iter();
        all.find(|it| it.component.id == id).cloned().unwrap()
    };
    let whole: Topology = screens.reads(&drawn).await;
    let it = seen(&whole, page.id);
    assert_eq!(it.component.name, "Screens");
    assert_eq!(it.project_name.as_ref(), Some(&project.name));
    let tie = &it.dependencies[0];
    assert_eq!((tie.to_id, tie.required), (queue.id, false));
    assert_eq!(tie.protocol.as_deref(), Some("nats"));

    screens
        .changes("DELETE", &format!("{needs}/{}", queue.id), None)
        .await;
    screens.changes("DELETE", &its_project, None).await;
    let whole: Topology = screens.reads(&drawn).await;
    let it = seen(&whole, page.id);
    assert!(it.dependencies.is_empty() && it.project_name.is_none());
    screens.changes("DELETE", &at, None).await;

    // What the sources say is read, and says where.
    let read: ReadAgain = screens.writes(&format!("{drawn}/derive"), json!({})).await;
    assert_eq!(read.projects_skipped, 0);
    let whole: Topology = screens.reads(&drawn).await;
    assert!(whole.components.iter().all(|it| it.component.id != page.id));
    let from: Vec<_> = whole
        .components
        .iter()
        .filter_map(|it| it.component.read_in())
        .collect();
    assert_eq!(from.len(), read.components_written);
    assert!(from.iter().any(|it| it.file == "Cargo.toml"), "{from:?}");
}
