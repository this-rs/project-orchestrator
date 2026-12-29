//! What starts by itself, and the runs of every plan, as their screens read them.

use po_contract::plan_runs::PlanRunSeen;
use po_contract::triggers::{NewTrigger, TriggerSays, TriggerSeen, WaitsFor};
use uuid::Uuid;

use super::*;
use crate::protocol::Protocol;
use crate::runner::{RunnerState, TriggerSource};

/// A workspace, and its one project.
async fn here(graph: &MockGraphStore) -> (String, Uuid) {
    let (workspace, project) = (test_workspace(), test_project_named("alpha"));
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    let joins = graph.add_project_to_workspace(workspace.id, project.id);
    joins.await.unwrap();
    (workspace.slug, project.id)
}

#[tokio::test]
async fn the_triggers_are_read_and_written_as_the_screen_does() {
    let graph = Arc::new(MockGraphStore::new());
    let (slug, project) = here(&graph).await;
    let protocol = Protocol::new(Some(project), "Release", Uuid::new_v4());
    graph.upsert_protocol(&protocol).await.unwrap();
    let screens = Screens::on(graph.clone()).await;
    let says = TriggerSays {
        name: "When a task is done".into(),
        waits_for: WaitsFor {
            entity_type_pattern: Some("task".into()),
            action_pattern: Some("status_changed".into()),
            payload_conditions: Some(json!({"new_status": "completed"})),
        },
        cooldown_secs: 60,
        project_scope: Some(project),
    };
    let new = NewTrigger {
        protocol_id: protocol.id,
        says: says.clone(),
    };
    let written: TriggerSeen = screens.writes("/api/event-triggers", new).await;
    let all = format!("/api/event-triggers?workspace_slug={slug}");
    let read: Vec<TriggerSeen> = screens.reads(&all).await;
    let [read] = &read[..] else {
        panic!("{read:?}")
    };
    assert_eq!(read.protocol_name.as_deref(), Some("Release"));
    assert_eq!((read.id, read.enabled), (written.id, true));
    assert_eq!(read.waits_for, says.waits_for);
    assert_eq!(
        (read.cooldown_secs, read.project_scope),
        (60, Some(project))
    );
    assert_eq!(read.waits_for.conditions().count(), 1);

    // What one takes away is gone, and it can be turned off.
    let one = format!("/api/event-triggers/{}", read.id);
    let wider = TriggerSays {
        waits_for: WaitsFor {
            entity_type_pattern: Some("plan".into()),
            ..Default::default()
        },
        cooldown_secs: 0,
        project_scope: None,
        ..says
    };
    screens.changes("PUT", &one, sent(&wider)).await;
    screens
        .changes("POST", &format!("{one}/disable"), None)
        .await;
    let read: Vec<TriggerSeen> = screens.reads(&all).await;
    assert_eq!(read[0].waits_for, wider.waits_for);
    assert_eq!((read[0].enabled, read[0].project_scope), (false, None));

    // One whose protocol is gone says so: it has no name for it.
    graph.delete_protocol(protocol.id).await.unwrap();
    let read: Vec<TriggerSeen> = screens.reads(&all).await;
    assert_eq!(read[0].protocol_name, None);
    screens.changes("DELETE", &one, None).await;
    assert!(screens.reads::<Vec<TriggerSeen>>(&all).await.is_empty());
}

#[tokio::test]
async fn the_runs_of_every_plan_are_read_as_the_screen_does() {
    let graph = Arc::new(MockGraphStore::new());
    let (slug, project) = here(&graph).await;
    let mut plan = test_plan();
    plan.title = "Move the base".into();
    plan.project_id = Some(project);
    graph.create_plan(&plan).await.unwrap();
    let run = RunnerState::new(Uuid::new_v4(), plan.id, 2, TriggerSource::Manual);
    graph.create_plan_run(&run).await.unwrap();
    let screens = Screens::on(graph).await;
    let runs = |also: &str| format!("/api/runs?workspace_slug={slug}&limit=51&offset=0{also}");
    let read: Vec<PlanRunSeen> = screens.reads(&runs("")).await;
    let [read] = &read[..] else {
        panic!("{read:?}")
    };
    assert_eq!(
        (read.run_id, &*read.plan_title),
        (run.run_id, "Move the base")
    );
    assert_eq!((read.started_by(), read.is_running()), ("manual", true));
    let found: Vec<PlanRunSeen> = screens.reads(&runs("&status=running&search=BASE")).await;
    assert_eq!(found.len(), 1);
    let found: Vec<PlanRunSeen> = screens.reads(&runs("&search=other")).await;
    assert!(found.is_empty());
}
