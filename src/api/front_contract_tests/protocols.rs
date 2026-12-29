//! The protocols and their runs, as their screens read and change them.

use po_contract::catalog::{NewInProject, Rename};
use po_contract::protocols::{
    NewProtocol, ProtocolChange, ProtocolSeen, ProtocolWhole, RunSeen, RunStatus, RunTree,
    StateType, TriggerMode, TriggerWhen,
};
use uuid::Uuid;

use super::*;
use crate::protocol::Protocol;

fn names(page: PageOf<ProtocolSeen>) -> Vec<String> {
    let all = page.items.into_iter();
    all.map(|it| it.heading.name).collect()
}

#[tokio::test]
async fn the_protocols_are_written_run_and_followed_as_the_screens_do() {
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
    let screens = Screens::on(graph.clone()).await;
    let all = format!(
        "/api/protocols?workspace_slug={}&with=holds",
        workspace.slug
    );
    let of = |more: &str| format!("{all}&{more}");

    // Some steps, one after the other: what one reads is the way from the first to the last.
    let written = |project_id: Uuid, name: &str| {
        let fields = Rename {
            name: name.to_string(),
            description: format!("How one does a {name}"),
        };
        let steps = ["prepare", "check", "ship"].map(String::from).to_vec();
        NewProtocol::of_steps(NewInProject { project_id, fields }, steps).unwrap()
    };
    let release: ProtocolWhole = screens
        .writes("/api/protocols", written(projects[0].id, "release"))
        .await;
    let id = release.protocol.heading.id;
    let at = format!("/api/protocols/{id}");
    let mut nightly = written(projects[1].id, "nightly");
    nightly.trigger_mode = TriggerMode::Scheduled;
    nightly.trigger_config = Some(TriggerWhen {
        schedule: Some("daily".into()),
        ..Default::default()
    });
    let _: ProtocolWhole = screens.writes("/api/protocols", nightly).await;
    let far = written(projects[2].id, "far");
    let _: ProtocolWhole = screens.writes("/api/protocols", far).await;
    let whole: ProtocolWhole = screens.reads(&at).await;
    let kind = |name: &str| {
        let state = whole.states.iter().find(|it| it.name == name).unwrap();
        (state.id, state.state_type)
    };
    let (prepare, check, ship) = (kind("prepare"), kind("check"), kind("ship"));
    assert_eq!(prepare.1, StateType::Start);
    assert_eq!(check.1, StateType::Intermediate);
    assert_eq!(ship.1, StateType::Terminal);
    let mut ways: Vec<_> = whole.transitions.iter().collect();
    ways.sort_by_key(|it| it.from_state != prepare.0);
    let ways: Vec<_> = ways
        .iter()
        .map(|it| (it.from_state, it.to_state, &*it.trigger))
        .collect();
    assert_eq!(
        ways,
        [(prepare.0, check.0, "next"), (check.0, ship.0, "next")]
    );

    // One of no project is in every workspace.
    let everyones = Protocol::new(None, "everyones", Uuid::new_v4());
    graph.upsert_protocol(&everyones).await.unwrap();
    let mut listed = names(screens.reads(&all).await);
    listed.sort();
    assert_eq!(listed, ["everyones", "nightly", "release"]);
    assert_eq!(
        names(screens.reads(&of("search=RELEASE")).await),
        ["release"]
    );
    let itself = names(screens.reads(&of("starts=itself")).await);
    assert_eq!(itself, ["nightly"]);
    assert!(names(screens.reads(&of("category=system")).await).is_empty());
    let one = of(&format!("project_id={}", projects[1].id));
    let mut one = names(screens.reads(&one).await);
    one.sort();
    assert_eq!(one, ["everyones", "nightly"]);

    // It runs, and one follows it: in its list, among all of them, and with those that it waits for.
    let runs = format!("{at}/runs");
    let run: RunSeen = screens.writes(&runs, json!({})).await;
    assert_eq!(run.state_name(), Some("prepare"));
    let goes = format!("/api/protocols/runs/{}/transition", run.id);
    screens
        .changes("POST", &goes, Some(json!({"trigger": "next"})))
        .await;
    let page: PageOf<RunSeen> = screens.reads(&runs).await;
    let now = &page.items[0];
    assert_eq!(
        (now.state_name(), now.states_visited.len()),
        (Some("check"), 2)
    );
    assert_eq!(now.states_visited[1].trigger.as_deref(), Some("next"));
    let every = format!("/api/protocols/runs?workspace_slug={}", workspace.slug);
    let every: PageOf<RunSeen> = screens.reads(&every).await;
    assert_eq!(every.items[0].protocol_name.as_deref(), Some("release"));
    let tree = format!("/api/protocols/runs/{}/tree", run.id);
    let tree: RunTree = screens.reads(&tree).await;
    assert_eq!((tree.run.id, tree.children.len()), (run.id, 0));
    let page: PageOf<ProtocolSeen> = screens.reads(&of("search=release")).await;
    let holds = page.items[0].holds.clone().unwrap();
    assert_eq!(
        (holds.states, holds.transitions, holds.sub_protocols),
        (3, 2, 0)
    );
    let last = holds.last_run.unwrap();
    assert_eq!((last.id, last.status), (run.id, RunStatus::Running));
    let stops = format!("/api/protocols/runs/{}/cancel", run.id);
    screens.changes("POST", &stops, Some(json!({}))).await;
    let stopped: RunSeen = screens
        .reads(&format!("/api/protocols/runs/{}", run.id))
        .await;
    assert_eq!(stopped.status, RunStatus::Cancelled);

    // What is not told stays as it is.
    let change = ProtocolChange {
        trigger_mode: Some(TriggerMode::Event),
        trigger_config: Some(TriggerWhen {
            events: vec!["post_sync".into()],
            ..Default::default()
        }),
        ..Default::default()
    };
    screens.changes("PUT", &at, sent(&change)).await;
    let now: ProtocolWhole = screens.reads(&at).await;
    assert_eq!(now.protocol.heading.name, "release");
    assert_eq!(now.protocol.trigger_mode, TriggerMode::Event);
    assert_eq!(now.protocol.trigger_config, change.trigger_config);
    assert_eq!(now.states.len(), 3);
    screens.changes("DELETE", &at, None).await;
    let (status, _) = screens.ask("GET", &at, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
