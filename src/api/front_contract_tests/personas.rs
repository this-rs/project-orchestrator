//! The personas, as their screens read and change them.

use po_contract::personas::{
    PersonaChange, PersonaFromCode, PersonaOrigin, PersonaSeen, PersonaStatus, PersonaWritten,
    PersonasProposed, Ties,
};
use uuid::Uuid;

use super::*;
use crate::graph::models::FileAnalyticsUpdate;
use crate::test_helpers::{test_decision, test_note};

fn names(page: PageOf<PersonaSeen>) -> Vec<String> {
    let all = page.items.into_iter();
    all.map(|it| it.heading.name).collect()
}

#[tokio::test]
async fn the_personas_are_read_and_changed_as_the_screens_do() {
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
    let paths = ["src/api/a.rs", "src/api/b.rs", "src/net/c.rs"].map(String::from);
    let files = graph.project_files.write();
    files.await.insert(projects[0].id, paths.to_vec());
    let ranked = |(path, community_id): (&String, u32)| FileAnalyticsUpdate {
        path: path.clone(),
        pagerank: 0.1,
        betweenness: 0.0,
        community_id,
        community_label: "core".into(),
        clustering_coefficient: 0.0,
        component_id: 0,
    };
    let ranked: Vec<_> = paths.iter().zip([4, 4, 5]).map(ranked).collect();
    graph.batch_update_file_analytics(&ranked).await.unwrap();
    let screens = Screens::on(graph.clone()).await;
    let all = format!(
        "/api/personas?workspace_slug={}&sort_by=status&with=knows",
        workspace.slug
    );

    let new = |project_id: Option<Uuid>, name: &str| PersonaWritten {
        project_id,
        name: name.to_string(),
        description: format!("{name} of the ports"),
    };
    let net = new(Some(projects[1].id), "Keeper");
    let net: PersonaSeen = screens.writes("/api/personas", net).await;
    assert_eq!(net.origin, PersonaOrigin::Manual);
    let every: PersonaSeen = screens.writes("/api/personas", new(None, "Every")).await;
    let far = new(Some(projects[2].id), "Far");
    let _: PersonaSeen = screens.writes("/api/personas", far).await;
    let from_code = |name: &str| PersonaFromCode {
        project_id: projects[0].id,
        name: name.to_string(),
        description: String::new(),
        entry_function: None,
        depth: None,
        file_pattern: None,
        community_id: Some(4),
    };
    let build = "/api/personas/auto-build";
    let api: PersonaSeen = screens.writes(build, from_code("Api")).await;
    let description = api.heading.description.as_deref();
    assert_eq!(description, Some("Auto-built persona of community 4"));
    let nowhere = PersonaFromCode {
        community_id: Some(9),
        ..from_code("Nobody")
    };
    let (status, _) = screens.ask("POST", build, sent(&nowhere)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let detect = format!("/api/personas/detect?project_id={}", projects[0].id);
    let _: PersonasProposed = screens.writes(&detect, json!({})).await;

    // Those of the projects of the workspace, and those of none; of a project, its own alone.
    let id = net.heading.id;
    let at = format!("/api/personas/{id}");
    let active = PersonaChange {
        status: Some(PersonaStatus::Active),
        timeout_secs: Some(Some(90)),
        max_cost_usd: Some(Some(2.5)),
        ..Default::default()
    };
    screens.changes("PUT", &at, sent(&active)).await;
    let page: PageOf<PersonaSeen> = screens.reads(&all).await;
    let knows = page.items.iter().find(|it| it.heading.id == api.heading.id);
    let knows = knows.and_then(|it| it.knows.clone()).unwrap();
    assert_eq!((knows.files, knows.first_files.len()), (2, 2));
    let named = names(page);
    assert_eq!(named[0], "Keeper", "the one that serves comes first");
    assert_eq!(named.len(), 3, "{named:?}");
    let of = |more: &str| format!("{all}&{more}");
    assert_eq!(names(screens.reads(&of("search=EVERY")).await), ["Every"]);
    assert_eq!(names(screens.reads(&of("status=active")).await), ["Keeper"]);
    let one = of(&format!("project_id={}", projects[0].id));
    assert_eq!(names(screens.reads(&one).await), ["Api"]);
    let nowhere = "/api/personas?workspace_slug=nowhere";
    let (status, _) = screens.ask("GET", nowhere, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // What is not told stays; what is told to be nothing goes back to what is usual.
    let free = PersonaChange {
        max_cost_usd: Some(None),
        ..Default::default()
    };
    screens.changes("PUT", &at, sent(&free)).await;
    let read: PersonaSeen = screens.reads(&at).await;
    assert_eq!((read.max_cost_usd, read.timeout_secs), (None, Some(90)));
    assert_eq!(read.status, PersonaStatus::Active);
    assert!(read.knows.is_none());

    // What it is linked to says how one calls it.
    let note = test_note(projects[1].id, NoteType::Gotcha, "The port is 6600");
    graph.create_note(&note).await.unwrap();
    let decision = test_decision("Keep one port", "Two were confused");
    let kept = graph.create_decision_global(&decision, Some(projects[1].id));
    kept.await.unwrap();
    for link in [
        format!("{at}/notes/{}", note.id),
        format!("{at}/decisions/{}", decision.id),
        format!("{at}/extends/{}", every.heading.id),
    ] {
        screens.changes("POST", &link, Some(json!({}))).await;
    }
    let file = json!({"file_path": "src/net/c.rs"});
    let files = format!("{at}/files");
    screens.changes("POST", &files, Some(file.clone())).await;
    let subgraph = format!("{at}/subgraph");
    let ties: Ties = screens.reads(&subgraph).await;
    let called = |all: &[po_contract::personas::Tie]| all[0].name.clone();
    assert_eq!(called(&ties.notes).as_deref(), Some("The port is 6600"));
    assert_eq!(ties.notes[0].detail.as_deref(), Some("gotcha"));
    assert_eq!(called(&ties.decisions).as_deref(), Some("Keep one port"));
    assert_eq!(called(&ties.parents).as_deref(), Some("Every"));
    assert_eq!(called(&ties.files), None);
    let of_every = format!("/api/personas/{}/subgraph", every.heading.id);
    let of_every: Ties = screens.reads(&of_every).await;
    assert_eq!(called(&of_every.children).as_deref(), Some("Keeper"));
    screens.changes("DELETE", &files, Some(file)).await;
    let parent = format!("{at}/extends/{}", every.heading.id);
    screens.changes("DELETE", &parent, None).await;
    let ties: Ties = screens.reads(&subgraph).await;
    assert!(ties.files.is_empty() && ties.parents.is_empty());

    screens
        .changes("POST", &format!("{at}/activate"), Some(json!({})))
        .await;
    let read: PersonaSeen = screens.reads(&at).await;
    assert_eq!(read.activation_count, 1);
    screens.changes("DELETE", &at, None).await;
    let (status, _) = screens.ask("GET", &at, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
