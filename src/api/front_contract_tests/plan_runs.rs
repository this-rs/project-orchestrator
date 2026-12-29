//! The runs of a plan, as their screen reads them.

use po_contract::conversations::Execution;
use po_contract::plan_runs::{PlanRunSeen, RunNow, Waves};
use po_contract::tasks::TaskStatus as Seen;
use uuid::Uuid;

use super::*;
use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};
use crate::runner::{PlanRunStatus, RunnerState, TriggerSource};
use crate::test_helpers::{test_plan, test_task_titled};

#[tokio::test]
async fn the_runs_of_a_plan_are_read_as_the_screen_does() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("alpha");
    graph.create_project(&project).await.unwrap();
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let [first, then] = ["Copy the base", "Check the copy"].map(test_task_titled);
    for task in [&first, &then] {
        graph.create_task(plan.id, task).await.unwrap();
    }
    let depends = graph.add_task_dependency(then.id, first.id);
    depends.await.unwrap();

    let session = Uuid::new_v4();
    let asked_in = TriggerSource::Chat {
        session_id: Some(session.to_string()),
    };
    let mut run = RunnerState::new(Uuid::new_v4(), plan.id, 2, asked_in);
    run.current_wave = 2;
    run.tokens_used = 1_234;
    run.cwd = Some("/work".into());
    run.mark_task_completed(first.id);
    run.mark_task_failed(then.id);
    run.failed_because(then.id, "no such model");
    run.stopped_because = Some("the machine went away".into());
    run.finalize(PlanRunStatus::CompletedWithErrors);
    graph.create_plan_run(&run).await.unwrap();
    let work = AgentExecutionNode {
        id: Uuid::new_v4(),
        run_id: run.run_id,
        task_id: first.id,
        session_id: Some(session),
        status: AgentExecutionStatus::Completed,
        completed_at: Some(chrono::Utc::now()),
        tools_used: r#"{"Bash": 2}"#.into(),
        files_modified: vec!["src/a.rs".into()],
        report_json: Some(r#"{"last_error": null}"#.into()),
        ..Default::default()
    };
    graph.create_agent_execution(&work).await.unwrap();

    let screens = Screens::on(graph).await;
    let at = |what: &str| format!("/api/plans/{}/{what}", plan.id);
    let all: Vec<PlanRunSeen> = screens.reads(&at("runs?limit=20")).await;
    let one: PlanRunSeen = screens.reads(&format!("/api/runs/{}", run.run_id)).await;
    assert_eq!(all, std::slice::from_ref(&one));
    assert_eq!((one.run_id, one.plan_id), (run.run_id, plan.id));
    assert_eq!(
        (&*one.status, one.is_running()),
        ("completed_with_errors", false)
    );
    assert_eq!((one.current_wave, one.total_tasks), (2, 2));
    assert_eq!(
        (&one.completed_tasks, &one.failed_tasks),
        (&vec![first.id], &vec![then.id])
    );
    assert_eq!(one.failures[&then.id], "no such model");
    assert_eq!(
        one.stopped_because.as_deref(),
        Some("the machine went away")
    );
    assert_eq!(
        (one.tokens_used, one.cwd.as_deref()),
        (1_234, Some("/work"))
    );
    assert_eq!((one.started_by(), one.asked_in()), ("chat", Some(session)));
    assert!(one.completed_at.is_some());

    let order: Waves = screens.reads(&at("waves")).await;
    let order: Vec<_> = order
        .waves
        .iter()
        .map(|wave| {
            let tasks = wave.tasks.iter();
            let tasks = tasks.map(|it| (it.title.as_deref(), it.status.clone()));
            (wave.wave_number, tasks.collect::<Vec<_>>())
        })
        .collect();
    assert_eq!(
        order,
        [
            (1, vec![(Some("Copy the base"), Seen::Pending)]),
            (2, vec![(Some("Check the copy"), Seen::Pending)]),
        ]
    );

    let done: Vec<Execution> = screens
        .reads(&format!("/api/runs/{}/agent-executions", run.run_id))
        .await;
    let [done] = &done[..] else {
        panic!("{done:?}")
    };
    assert_eq!((done.task_id, done.session_id), (first.id, Some(session)));
    assert_eq!((&*done.status, done.attempt), ("completed", 1));
    assert_eq!(done.files_modified, ["src/a.rs"]);
    assert!(done.report_json.is_some());

    // Nothing of this plan is under way on this server.
    let now: RunNow = screens.reads(&at("run/status")).await;
    assert_eq!((now.running, now.active_agents.len()), (false, 0));
}
