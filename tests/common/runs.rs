//! What was run, on any backend: the runs of a plan, and the protocols with their runs. And what a project
//! plans, as its graph shows it.
//!
//! A store shared by several tests holds the runs of the others: a list of all of them is read for those
//! of the check.

use chrono::{DateTime, TimeZone, Utc};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{NoteStatus, NoteType};
use project_orchestrator::protocol::{
    Holds, Protocol, ProtocolCategory, ProtocolRun, ProtocolState, ProtocolTransition,
    ProtocolsWanted, RunStatus, RuntimeState, TriggerMode,
};
use project_orchestrator::runner::{PlanRunStatus, RunnerState, TriggerSource};
use serde_json::json;
use uuid::Uuid;

use super::triggers::a_plan;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

fn json_of<T: serde::Serialize>(it: &T) -> serde_json::Value {
    serde_json::to_value(it).unwrap()
}

async fn a_project(store: &dyn GraphStore, workspace: Option<Uuid>) -> ProjectNode {
    let id = Uuid::new_v4();
    let project: ProjectNode = serde_json::from_value(json!({
        "id": id, "name": format!("runs {id}"), "slug": format!("runs-{id}"),
        "root_path": "", "created_at": at(0),
    }))
    .unwrap();
    store.create_project(&project).await.unwrap();
    if let Some(workspace) = workspace {
        let added = store.add_project_to_workspace(workspace, id);
        added.await.unwrap();
    }
    project
}

async fn a_workspace(store: &dyn GraphStore) -> WorkspaceNode {
    let id = Uuid::new_v4();
    let workspace = WorkspaceNode {
        id,
        name: format!("runs {id}"),
        slug: format!("runs-{id}"),
        description: None,
        created_at: at(0),
        updated_at: None,
        metadata: json!({}),
    };
    store.create_workspace(&workspace).await.unwrap();
    workspace
}

/// The runs of a plan are told as they were last written, the last started first; those of every plan,
/// by status and by workspace.
pub async fn check_the_runs_of_a_plan(store: &dyn GraphStore) {
    let workspace = a_workspace(store).await;
    let project = a_project(store, Some(workspace.id)).await;
    let [plan, other] = [super::analysis::a_plan(project.id), a_plan()];
    for plan in [&plan, &other] {
        store.create_plan(plan).await.unwrap();
    }
    let started = |plan: Uuid, seconds| {
        let source = TriggerSource::Chat {
            session_id: Some("a conversation".to_string()),
        };
        let mut run = RunnerState::new(Uuid::new_v4(), plan, 3, source);
        run.started_at = at(seconds);
        run
    };
    let mut twins = [started(plan.id, 5), started(plan.id, 5)];
    twins.sort_by_key(|r| r.run_id.to_string());
    let [low, high] = twins;
    let first = started(plan.id, 1);
    let elsewhere = started(other.id, 9);
    for run in [&low, &elsewhere, &first, &high] {
        store.create_plan_run(run).await.unwrap();
        let read = store.get_plan_run(run.run_id).await.unwrap().unwrap();
        assert_eq!(json_of(&read), json_of(run));
    }
    assert!(store.get_plan_run(Uuid::new_v4()).await.unwrap().is_none());

    // Everything that a run says is kept, what it no longer says too.
    let mut ended = first;
    ended.current_task_id = Some(Uuid::new_v4());
    ended.current_task_title = Some("working".to_string());
    ended.current_wave = 2;
    ended.git_branch = "run/x".to_string();
    ended.completed_tasks = vec![Uuid::new_v4(), Uuid::new_v4()];
    ended.failed_tasks = vec![Uuid::new_v4()];
    ended.retry_counts = [(Uuid::new_v4(), 2)].into();
    ended.failures = [(ended.failed_tasks[0], "no such model".to_string())].into();
    ended.stopped_because = Some("the machine went away".to_string());
    (ended.cost_usd, ended.notional_usd) = (1.0, 0.25);
    (ended.tokens_used, ended.unknown_cost_attempts) = (12_345_678_901, 1);
    ended.cwd = Some("/work".to_string());
    store.update_plan_run(&ended).await.unwrap();
    let read = store.get_plan_run(ended.run_id).await.unwrap().unwrap();
    assert_eq!(json_of(&read), json_of(&ended));
    ended.finalize(PlanRunStatus::CompletedWithErrors);
    ended.completed_at = Some(at(100));
    store.update_plan_run(&ended).await.unwrap();

    let of_the_plan = |limit| store.list_plan_runs(plan.id, limit);
    let runs = of_the_plan(10).await.unwrap();
    assert_eq!(json_of(&runs), json!([high, low, ended]));
    assert_eq!(of_the_plan(1).await.unwrap()[0].run_id, high.run_id);
    let ids = [low.run_id, high.run_id, ended.run_id, elsewhere.run_id];
    let mine = |runs: Vec<RunnerState>| -> Vec<Uuid> {
        let runs = runs.into_iter().map(|r| r.run_id);
        runs.filter(|id| ids.contains(id)).collect()
    };
    let (l, h, d, e) = (low.run_id, high.run_id, ended.run_id, elsewhere.run_id);
    let active = store.list_active_plan_runs().await.unwrap();
    assert_eq!(mine(active), [e, h, l]);
    let here = Some(workspace.slug.as_str());
    let all = |limit, offset, status, workspace| async move {
        let wanted = RunsWanted {
            status,
            workspace,
            words: "",
        };
        let runs = store.list_all_plan_runs(&wanted, limit, offset);
        mine(runs.await.unwrap())
    };
    assert_eq!(all(100_000, 0, None, None).await, [e, h, l, d]);
    assert_eq!(all(10, 0, None, here).await, [h, l, d]);
    assert_eq!(all(10, 1, None, here).await, [l, d]);
    assert_eq!(all(1, 1, None, here).await, [l]);
    assert_eq!(all(10, 0, Some("running"), here).await, [h, l]);
    let status = Some("completed_with_errors");
    assert_eq!(all(10, 0, status, here).await, [d]);
    assert!(all(10, 0, None, Some("no workspace")).await.is_empty());
    // The words are of the title of the plan, or of the branch; the status and the workspace hold with them.
    let title = plan.title.to_uppercase();
    let said = |words: String, status, workspace| async move {
        let wanted = RunsWanted {
            status,
            workspace,
            words: &words,
        };
        let runs = store.list_all_plan_runs(&wanted, 100_000, 0);
        mine(runs.await.unwrap())
    };
    assert_eq!(said(title.clone(), None, here).await, [h, l, d]);
    assert_eq!(said(title, status, here).await, [d]);
    assert_eq!(said("RUN/x".to_string(), None, None).await, [d]);
    let unsaid = Uuid::new_v4().to_string();
    assert!(said(unsaid, None, None).await.is_empty());

    for plan in [plan.id, other.id] {
        store.delete_plan(plan).await.unwrap();
    }
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
    store.delete_workspace(workspace.id).await.unwrap();
}

/// The states and the transitions of a protocol, in their order, counted for a project with those of every
/// project. A protocol is found by its name in its project only.
pub async fn check_what_makes_a_protocol(store: &dyn GraphStore) {
    let project = a_project(store, None).await;
    let before = store.count_protocol_states_transitions(project.id).await;
    let before = before.unwrap();
    let protocol = Protocol::new(Some(project.id), "made", Uuid::new_v4());
    store.upsert_protocol(&protocol).await.unwrap();
    let named = |name: &'static str, project| store.get_protocol_by_name_and_project(name, project);
    let found = named("made", project.id).await.unwrap();
    assert_eq!(found, Some(protocol.id));
    assert_eq!(named("Made", project.id).await.unwrap(), None);
    assert_eq!(named("made", Uuid::new_v4()).await.unwrap(), None);

    let start = ProtocolState::start(protocol.id, "b start");
    let end = ProtocolState::terminal(protocol.id, "a end");
    let middle = ProtocolState {
        description: "why".to_string(),
        action: Some("act".to_string()),
        sub_protocol_id: Some(Uuid::new_v4()),
        prompt_fragment: Some("do".to_string()),
        available_tools: Some(vec!["note".to_string()]),
        forbidden_actions: Some(vec!["push".to_string()]),
        state_timeout_secs: Some(60),
        ..ProtocolState::new(protocol.id, "c middle")
    };
    for state in [&end, &start, &middle] {
        store.upsert_protocol_state(state).await.unwrap();
    }
    let states = store.get_protocol_states(protocol.id).await.unwrap();
    assert_eq!(json_of(&states), json!([middle, start, end]));

    let guarded: ProtocolTransition = serde_json::from_value(json!({
        "id": Uuid::new_v4(), "protocol_id": protocol.id, "from_state": middle.id,
        "to_state": end.id, "trigger": "done", "guard": "all is done",
        "guard_expr": {"kind": "visits_at_most", "state": "c middle", "max": 3},
    }))
    .unwrap();
    let mut begin = ProtocolTransition::new(protocol.id, start.id, end.id, "begin");
    for transition in [&guarded, &begin] {
        store.upsert_protocol_transition(transition).await.unwrap();
    }
    begin.to_state = middle.id;
    store.upsert_protocol_transition(&begin).await.unwrap();
    let transitions = |of| store.get_protocol_transitions(of);
    let told = transitions(protocol.id).await.unwrap();
    assert_eq!(json_of(&told), json!([begin, guarded]));
    let counted = store.count_protocol_states_transitions(project.id).await;
    let (states, transitions_counted) = counted.unwrap();
    // The protocols of every project count too, and other tests write some.
    assert!(states >= 3 && transitions_counted >= 2, "after {before:?}");

    let delete = |id| store.delete_protocol_transition(id);
    assert!(delete(guarded.id).await.unwrap());
    assert!(!delete(guarded.id).await.unwrap());
    assert_eq!(transitions(protocol.id).await.unwrap().len(), 1);
    assert!(store.delete_protocol(protocol.id).await.unwrap());
    assert!(transitions(protocol.id).await.unwrap().is_empty());
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
}

/// The runs of every protocol, the last started first, by status, by project and by workspace. What a run
/// says of its project wins over what its protocol says of it.
pub async fn check_the_runs_of_every_protocol(store: &dyn GraphStore) {
    let workspace = a_workspace(store).await;
    let project = a_project(store, Some(workspace.id)).await;
    let other = a_project(store, None).await;
    let own = Protocol::new(Some(project.id), "own", Uuid::new_v4());
    let everyones = Protocol::new(None, "everyone's", Uuid::new_v4());
    let others = Protocol::new(Some(other.id), "others'", Uuid::new_v4());
    let run = |of: &Protocol, project_id, seconds, status, ended: Option<i64>| {
        let mut run = ProtocolRun::new(of.id, of.entry_state, "start");
        run.project_id = project_id;
        (run.started_at, run.status) = (at(seconds), status);
        run.completed_at = ended.map(at);
        run
    };
    let mine = Some(project.id);
    use RunStatus::*;
    let runs = [
        run(&own, mine, 1, Completed, Some(50)),
        run(&own, None, 2, Completed, Some(60)),
        run(&own, mine, 3, Running, None),
        run(&everyones, mine, 4, Completed, Some(40)),
        run(&everyones, mine, 6, Running, None),
        // Of another project, by a protocol of this one, and the other way round.
        run(&own, Some(other.id), 5, Completed, Some(70)),
        run(&others, mine, 7, Failed, Some(80)),
        // It is over, and does not say when.
        run(&others, mine, 8, Completed, None),
    ];
    for protocol in [&own, &everyones, &others] {
        store.upsert_protocol(protocol).await.unwrap();
    }
    // Last, those that are running: a protocol takes no other run while one of its own is.
    for running in [false, true] {
        for run in runs.iter().filter(|r| (r.status == Running) == running) {
            store.create_protocol_run(run).await.unwrap();
        }
    }
    let ids = [0, 1, 2, 3, 4, 5, 6, 7].map(|n| runs[n].id);
    let place = |id: Uuid| ids.iter().position(|mine| *mine == id);
    let list = |status, project, workspace, limit, offset| async move {
        let listed = store.list_all_protocol_runs(status, project, workspace, limit, offset);
        let (runs, total) = listed.await.unwrap();
        let runs = runs.iter().filter_map(|r| place(r.id));
        (runs.collect::<Vec<_>>(), total)
    };
    // By the project of the run, or that of its protocol when it says none: one that is everyone's runs in each.
    let of_mine = vec![7, 6, 4, 3, 2, 1, 0];
    assert_eq!(list(None, mine, None, 10, 0).await, (of_mine, 7));
    assert_eq!(list(None, mine, None, 2, 1).await, (vec![6, 4], 7));
    let done = Some(Completed);
    assert_eq!(list(done, mine, None, 10, 0).await, (vec![7, 3, 1, 0], 4));
    let here = Some(workspace.slug.as_str());
    assert_eq!(list(done, None, here, 10, 0).await, (vec![7, 3, 1, 0], 4));
    let theirs = Some(other.id);
    assert_eq!(list(None, theirs, here, 10, 0).await, (vec![5], 1));
    let nowhere = Some("no workspace");
    assert_eq!(list(None, None, nowhere, 10, 0).await, (vec![], 0));
    let (all, _) = list(None, None, None, 100_000, 0).await;
    assert_eq!(all, [7, 6, 4, 5, 3, 2, 1, 0]);

    // By the project of the run, or that of its protocol when it says none.
    let active = |project| store.find_active_run_for_project(project);
    assert_eq!(active(project.id).await.unwrap(), Some(ids[4]));
    assert_eq!(active(other.id).await.unwrap(), None);
    let ended = |project, limit| async move {
        let ended = store.list_completed_runs_for_project(project, limit).await;
        let ended = ended.unwrap();
        ended.iter().filter_map(|r| place(r.id)).collect::<Vec<_>>()
    };
    assert_eq!(ended(project.id, 10).await, [1, 0, 3, 7]);
    assert_eq!(ended(project.id, 2).await, [1, 0]);
    assert_eq!(ended(other.id, 10).await, [5]);

    for id in ids {
        assert!(store.delete_protocol_run(id).await.unwrap());
    }
    for protocol in [&own, &everyones, &others] {
        assert!(store.delete_protocol(protocol.id).await.unwrap());
    }
    for project in [&project, &other] {
        let deleted = store.delete_project(project.id, &project.name);
        deleted.await.unwrap();
    }
    store.delete_workspace(workspace.id).await.unwrap();
}

/// A list holds the protocols of some projects and those of none, the last changed first, by what they are, by whether they
/// start by themselves and by what they say; each with what it is made of, and how it went last.
pub async fn check_a_list_of_protocols_is_the_one_asked(store: &dyn GraphStore) {
    let project = a_project(store, None).await;
    let other = a_project(store, None).await;
    let word = Uuid::new_v4().simple().to_string();
    let make = |project: Option<Uuid>, name: &str, seconds: i64, how: TriggerMode| {
        let mut it = Protocol::new(project, format!("{name} {word}"), Uuid::new_v4());
        (it.trigger_mode, it.updated_at) = (how, at(seconds));
        it.description = format!("What {name} DOES");
        it
    };
    let review = make(Some(project.id), "review", 1, TriggerMode::Manual);
    let mut nightly = make(Some(other.id), "nightly", 2, TriggerMode::Scheduled);
    nightly.protocol_category = ProtocolCategory::System;
    let everyones = make(None, "everyones", 3, TriggerMode::Event);
    let all = [&review, &nightly, &everyones];
    for protocol in all {
        store.upsert_protocol(protocol).await.unwrap();
    }
    let word: &'static str = word.leak();
    let both: &'static [Uuid] = vec![project.id, other.id].leak();
    let list = |wanted: ProtocolsWanted<'static>, limit, offset| async move {
        let listed = store.list_protocols_among(&wanted, limit, offset).await;
        let (page, total) = listed.unwrap();
        let first = |p: &Protocol| p.name.split(' ').next().unwrap().to_string();
        (page.iter().map(first).collect::<Vec<_>>(), total)
    };
    let names = |all: &[&str]| all.iter().map(|it| it.to_string()).collect::<Vec<_>>();
    // The other tests have some that are of no project: this word is of these alone.
    let wanted = ProtocolsWanted {
        projects: both,
        words: word,
        ..Default::default()
    };
    let last_changed = names(&["everyones", "nightly", "review"]);
    assert_eq!(list(wanted, 10, 0).await, (last_changed, 3));
    assert_eq!(list(wanted, 1, 1).await, (names(&["nightly"]), 3));
    let of_one = ProtocolsWanted {
        projects: &both[..1],
        ..wanted
    };
    assert_eq!(
        list(of_one, 10, 0).await,
        (names(&["everyones", "review"]), 2)
    );
    let system = ProtocolsWanted {
        category: Some(ProtocolCategory::System),
        ..wanted
    };
    assert_eq!(list(system, 10, 0).await, (names(&["nightly"]), 1));
    let by_itself = ProtocolsWanted {
        by_itself: true,
        ..wanted
    };
    assert_eq!(list(by_itself, 10, 0).await.0, ["everyones", "nightly"]);
    let said = ProtocolsWanted {
        words: "what REVIEW does",
        ..of_one
    };
    assert_eq!(list(said, 10, 0).await, (names(&["review"]), 1));

    let start = ProtocolState::start(review.id, "start");
    let mut inside = ProtocolState::new(review.id, "inside");
    inside.sub_protocol_id = Some(everyones.id);
    for state in [&start, &inside] {
        store.upsert_protocol_state(state).await.unwrap();
    }
    let goes = ProtocolTransition::new(review.id, start.id, inside.id, "goes");
    store.upsert_protocol_transition(&goes).await.unwrap();
    let run = |seconds: i64| {
        let mut run = ProtocolRun::new(review.id, start.id, "start");
        (run.started_at, run.status) = (at(seconds), RunStatus::Failed);
        run.completed_at = Some(at(seconds + 1));
        run
    };
    let (last, first) = (run(20), run(10));
    for run in [&last, &first] {
        store.create_protocol_run(run).await.unwrap();
    }
    let asked = [review.id, nightly.id, Uuid::new_v4()];
    let held = store.what_protocols_hold(&asked).await.unwrap();
    assert_eq!(held.len(), 2, "one that is not there is not told");
    let holds = Holds {
        states: 2,
        transitions: 1,
        sub_protocols: 1,
        last_run: Some(last.in_short()),
    };
    assert_eq!(held[&review.id], holds);
    assert_eq!(held[&nightly.id], Holds::default());
    let called = store.protocol_names(&asked).await.unwrap();
    assert_eq!(called.len(), 2);
    assert_eq!(called[&review.id], review.name);

    for protocol in all {
        assert!(store.delete_protocol(protocol.id).await.unwrap());
    }
    for project in [&project, &other] {
        let deleted = store.delete_project(project.id, &project.name);
        deleted.await.unwrap();
    }
}

/// The states that a generator made for a run, in their order.
pub async fn check_the_states_made_for_a_run(store: &dyn GraphStore) {
    let project = a_project(store, None).await;
    let protocol = Protocol::new(Some(project.id), "makes", Uuid::new_v4());
    store.upsert_protocol(&protocol).await.unwrap();
    let maker = ProtocolState::start(protocol.id, "maker");
    store.upsert_protocol_state(&maker).await.unwrap();
    let run = ProtocolRun::new(protocol.id, maker.id, "maker");
    store.create_protocol_run(&run).await.unwrap();
    let mut made = [2, 0, 1].map(|n| RuntimeState::new(run.id, maker.id, format!("n{n}"), n));
    made[1].next_runtime_state_id = Some(made[2].id);
    made[1].sub_protocol_id = Some(Uuid::new_v4());
    made[1].action = Some("act".to_string());
    made[1].status = "running".to_string();
    for state in &made {
        store.create_runtime_state(state).await.unwrap();
    }
    made.sort_by_key(|s| s.index);
    let states = |of| store.get_runtime_states(of);
    assert_eq!(json_of(&states(run.id).await.unwrap()), json_of(&made));
    assert!(states(Uuid::new_v4()).await.unwrap().is_empty());
    store.delete_runtime_states(run.id).await.unwrap();
    assert!(states(run.id).await.unwrap().is_empty());
    store.delete_protocol_run(run.id).await.unwrap();
    store.delete_protocol(protocol.id).await.unwrap();
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
}

/// A project says when its last deep maintenance began.
pub async fn check_when_a_project_was_maintained(store: &dyn GraphStore) {
    let project = a_project(store, None).await;
    let last = || async {
        let times = store.get_deep_maintenance_times().await.unwrap();
        let mut mine = times.into_iter().filter(|(id, _)| *id == project.id);
        mine.next().map(|(_, at)| at)
    };
    assert_eq!(last().await, None);
    let begun = Utc::now() - chrono::Duration::minutes(1);
    for id in [project.id, Uuid::new_v4()] {
        store.mark_deep_maintenance(id).await.unwrap();
    }
    assert!(last().await.unwrap() > begun);
    let deleted = store.delete_project(project.id, &project.name);
    deleted.await.unwrap();
}

/// What a project plans, as its graph shows it: each thing with what it is, linked to what it is part of.
/// And what its plans are bound to.
pub async fn check_what_a_project_plans(store: &dyn GraphStore) {
    let [project, other] = [a_project(store, None).await, a_project(store, None).await];
    let plan = |project: Uuid, title: &str, priority| PlanNode {
        title: title.to_string(),
        priority,
        ..super::analysis::a_plan(project)
    };
    let first = plan(project.id, &"é".repeat(90), 9);
    let second = plan(project.id, "second", 1);
    let theirs = plan(other.id, "theirs", 5);
    for plan in [&second, &first, &theirs] {
        store.create_plan(plan).await.unwrap();
    }
    let [before, after, elsewhere] = ["before", "after", "elsewhere"].map(|title| {
        let mut task = TaskNode::new("what to do".to_string());
        task.title = Some(title.to_string());
        task
    });
    let after = TaskNode {
        priority: Some(3),
        status: TaskStatus::InProgress,
        ..after
    };
    let step = StepNode {
        id: Uuid::new_v4(),
        order: 2,
        description: "a step".to_string(),
        status: StepStatus::Pending,
        verification: None,
        created_at: at(0),
        updated_at: None,
        completed_at: None,
        execution_context: None,
        persona: None,
    };
    for (plan, task) in [(&first, &before), (&first, &after), (&theirs, &elsewhere)] {
        store.create_task(plan.id, task).await.unwrap();
    }
    store.create_step(before.id, &step).await.unwrap();
    store
        .add_task_dependency(after.id, before.id)
        .await
        .unwrap();
    let constraint = |description: &str| ConstraintNode {
        id: Uuid::new_v4(),
        constraint_type: ConstraintType::Security,
        description: description.to_string(),
        enforced_by: Some("ci".to_string()),
    };
    let mut bound = [
        (constraint("a"), first.id),
        (constraint("b"), first.id),
        (constraint("c"), second.id),
    ];
    bound.sort_by_key(|(c, _)| c.id.to_string());
    for (constraint, plan) in &bound {
        store.create_constraint(*plan, constraint).await.unwrap();
    }
    let of_theirs = constraint("theirs");
    let created = store.create_constraint(theirs.id, &of_theirs);
    created.await.unwrap();

    // For when, and what came of it: a commit of a plan and of its task is one.
    let due = MilestoneNode {
        id: Uuid::new_v4(),
        project_id: project.id,
        title: "due".to_string(),
        description: None,
        status: MilestoneStatus::Open,
        target_date: Some(at(60)),
        closed_at: None,
        created_at: at(0),
    };
    store.create_milestone(&due).await.unwrap();
    let targets = store.link_plan_to_milestone(first.id, due.id);
    targets.await.unwrap();
    let file = format!("/{}/lib.rs", project.slug);
    let read_there = super::code_graph::a_file(&file, "rust", project.id);
    store.batch_upsert_files(&[read_there]).await.unwrap();
    let [old, new, abroad] = [1, 2, 3].map(|n| CommitNode {
        hash: format!("{:032x}{n:08x}", project.id.as_u128()),
        message: format!("commit {n}\n\nwhy"),
        author: "someone".to_string(),
        timestamp: at(n),
    });
    for commit in [&old, &new, &abroad] {
        store.create_commit(commit).await.unwrap();
        let touched = [file.clone().into()];
        let touches = store.create_commit_touches(&commit.hash, &touched);
        touches.await.unwrap();
    }
    for (commit, plan) in [(&old, &first), (&abroad, &theirs)] {
        let led = store.link_commit_to_plan(&commit.hash, plan.id);
        led.await.unwrap();
    }
    for (commit, task) in [(&old, &before), (&new, &after)] {
        let led = store.link_commit_to_task(&commit.hash, task.id);
        led.await.unwrap();
    }

    let (nodes, edges) = store.get_pm_graph_data(project.id, 100).await.unwrap();
    let told = |id: Uuid, kind, label: &str, status, priority: Option<i32>, order: Option<u32>| {
        let attributes = json!({"status": status, "priority": priority, "order": order,
                                "target_date": null, "version": null});
        json!({"id": id, "node_type": kind, "label": label, "attributes": attributes})
    };
    let short = format!("{}…", "é".repeat(79));
    let mut wanted = vec![
        told(first.id, "plan", &short, "InProgress", Some(9), None),
        told(second.id, "plan", "second", "InProgress", Some(1), None),
        told(before.id, "task", "before", "Pending", Some(0), None),
        told(after.id, "task", "after", "InProgress", Some(3), None),
        told(step.id, "step", "a step", "Pending", None, Some(2)),
        told(due.id, "milestone", "due", "open", None, None),
    ];
    wanted[5]["attributes"]["target_date"] = json!(at(60).to_rfc3339());
    for (commit, n) in [(&new, 2), (&old, 1)] {
        let attributes = json!({"status": null, "priority": null, "order": null, "target_date": null,
                                "version": null, "created_at": at(n).to_rfc3339()});
        wanted.push(
            json!({"id": commit.hash, "node_type": "commit", "label": format!("commit {n}"),
                           "attributes": attributes}),
        );
    }
    let mut read: Vec<_> = nodes.iter().map(json_of).collect();
    assert_eq!(read[..2], wanted[..2], "the plans, the most pressing first");
    let commits: Vec<_> = read.iter().filter(|n| n["node_type"] == "commit").collect();
    let latest: Vec<_> = wanted[6..].iter().collect();
    assert_eq!(commits, latest, "the commits, the latest first");
    for told in [&mut read, &mut wanted] {
        told.sort_by_key(|n| n["id"].to_string());
    }
    assert_eq!(read, wanted);
    let mut links: Vec<_> = edges
        .iter()
        .map(|e| (&*e.rel_type, e.source.clone(), e.target.clone()))
        .collect();
    links.sort();
    let link = |kind, from: Uuid, to: Uuid| (kind, from.to_string(), to.to_string());
    let mut wanted = vec![
        link("DEPENDS_ON", after.id, before.id),
        link("HAS_STEP", before.id, step.id),
        link("HAS_TASK", first.id, before.id),
        link("HAS_TASK", first.id, after.id),
        link("TARGETS_MILESTONE", first.id, due.id),
        ("RESULTED_IN", first.id.to_string(), old.hash.clone()),
        ("RESOLVED_BY", before.id.to_string(), old.hash.clone()),
        ("RESOLVED_BY", after.id.to_string(), new.hash.clone()),
        ("TOUCHES", old.hash.clone(), file.clone()),
        ("TOUCHES", new.hash.clone(), file.clone()),
    ];
    wanted.sort();
    assert_eq!(links, wanted);
    // Of the commits that are shown only, what they touched.
    let (_, links) = store.get_pm_graph_data(project.id, 1).await.unwrap();
    let touched = links.iter().filter(|e| e.rel_type == "TOUCHES");
    let touched: Vec<_> = touched.map(|e| e.source.as_str()).collect();
    assert_eq!(touched, [new.hash.as_str()]);
    let (none, links) = store.get_pm_graph_data(Uuid::new_v4(), 100).await.unwrap();
    assert!(none.is_empty() && links.is_empty());

    let told = store.get_project_constraints(project.id).await.unwrap();
    assert_eq!(json_of(&told), json_of(&bound));
    let none = store.get_project_constraints(Uuid::new_v4()).await.unwrap();
    assert!(none.is_empty());

    for plan in [first.id, second.id, theirs.id] {
        store.delete_plan(plan).await.unwrap();
    }
    for commit in [&old, &new, &abroad] {
        store.delete_commit(&commit.hash).await.unwrap();
    }
    for project in [&project, &other] {
        let deleted = store.delete_project(project.id, &project.name);
        deleted.await.unwrap();
    }
}

/// What a project holds, in numbers: each thing once, and nothing of what another holds.
pub async fn check_a_project_is_counted(store: &dyn GraphStore) {
    let [project, other] = [a_project(store, None).await, a_project(store, None).await];
    let count = |project: Uuid| async move { store.count_project(project).await.unwrap() };
    let nothing = count(project.id).await;
    assert_eq!(nothing, ProjectCounts::default());
    assert!(nothing.cost_usd.is_sign_positive(), "and not `-0.0`");

    let path = |project: &ProjectNode, file: &str| format!("/{}/{file}", project.slug);
    let [read, quiet, theirs] = [
        path(&project, "read.rs"),
        path(&project, "quiet.rs"),
        path(&other, "theirs.rs"),
    ];
    for (file, project) in [(&read, &project), (&quiet, &project), (&theirs, &other)] {
        let file = super::code_graph::a_file(file, "rust", project.id);
        store.batch_upsert_files(&[file]).await.unwrap();
    }
    let functions = [(&read, "one"), (&read, "two"), (&theirs, "three")];
    let functions = functions.map(|(file, name)| super::code_graph::a_function(file, name, (1, 2)));
    store.batch_upsert_functions(&functions).await.unwrap();

    let note = |project: &ProjectNode, kind, status| {
        let mut note = super::knowledge::a_full_note(project.id, "a note");
        (note.note_type, note.status) = (kind, status);
        note
    };
    let notes = [
        note(&project, NoteType::Gotcha, NoteStatus::Active),
        note(&project, NoteType::Gotcha, NoteStatus::Archived),
        note(&project, NoteType::Tip, NoteStatus::NeedsReview),
        note(&project, NoteType::Tip, NoteStatus::Stale),
        note(&other, NoteType::Rfc, NoteStatus::Active),
    ];
    for note in &notes {
        store.create_note(note).await.unwrap();
    }

    let step = |description: &str| StepNode {
        id: Uuid::new_v4(),
        order: 0,
        description: description.to_string(),
        status: StepStatus::Pending,
        verification: None,
        created_at: at(0),
        updated_at: None,
        completed_at: None,
        execution_context: None,
        persona: None,
    };
    let decided = |what: &str| super::knowledge::a_dated_decision(what, 1);
    let [first, second, abroad] =
        [&project, &project, &other].map(|project| super::analysis::a_plan(project.id));
    let status = [
        (&first, TaskStatus::Completed),
        (&first, TaskStatus::InProgress),
        (&second, TaskStatus::Pending),
        (&abroad, TaskStatus::Completed),
    ];
    for plan in [&first, &second, &abroad] {
        store.create_plan(plan).await.unwrap();
    }
    for (plan, status) in status {
        let mut task = TaskNode::new("what to do".to_string());
        task.status = status;
        store.create_task(plan.id, &task).await.unwrap();
        for description in ["a step", "another"] {
            let step = step(description);
            store.create_step(task.id, &step).await.unwrap();
        }
        let decision = decided("on a task");
        store.create_decision(task.id, &decision).await.unwrap();
    }
    let its_own = decided("of the project");
    let created = store.create_decision_global(&its_own, Some(project.id));
    created.await.unwrap();
    let mut dated = Vec::new();
    for (project, count) in [(&project, 2), (&other, 1)] {
        for n in 0..count {
            let milestone = MilestoneNode {
                id: Uuid::new_v4(),
                project_id: project.id,
                title: "due".to_string(),
                description: None,
                status: MilestoneStatus::Open,
                target_date: None,
                closed_at: None,
                created_at: at(n),
            };
            store.create_milestone(&milestone).await.unwrap();
            dated.push(milestone.id);
        }
    }
    let release = ReleaseNode {
        id: Uuid::new_v4(),
        version: "1.0".to_string(),
        title: None,
        description: None,
        status: ReleaseStatus::Planned,
        target_date: None,
        released_at: None,
        created_at: at(0),
        project_id: project.id,
    };
    store.create_release(&release).await.unwrap();

    // Two conversations about one file; one of them cost nothing yet.
    let mut sessions = Vec::new();
    for (project, messages, cost, about) in [
        (&project, 3, Some(1.5), &read),
        (&project, 4, None, &read),
        (&other, 5, Some(2.0), &theirs),
    ] {
        let session = super::knowledge::a_session(Some(&project.slug), "a talk", messages);
        store.create_chat_session(&session).await.unwrap();
        let (id, said) = (session.id, Some(messages));
        let updated = store.update_chat_session(id, None, None, said, cost, None, None);
        updated.await.unwrap();
        let about = [("File".to_string(), about.clone())];
        assert_eq!(store.add_discussed(id, &about).await.unwrap(), 1);
        sessions.push(id);
    }

    let counted = count(project.id).await;
    let expected = json!({
        "files": 2, "functions": 2, "notes": {"gotcha": 2, "tip": 2}, "to_review": 2, "decisions": 4,
        "plans": 2, "steps": 6, "milestones": 2, "releases": 1,
        "tasks": {"total": 3, "completed": 1, "in_progress": 1, "blocked": 0, "pending": 1,
                  "failed": 0, "interrupted": 0},
        "conversations": 2, "messages": 7, "cost_usd": 1.5, "discussed": 1,
    });
    assert_eq!(json_of(&counted), expected);
    let theirs = count(other.id).await;
    assert_eq!(
        (theirs.files, theirs.functions, theirs.decisions),
        (1, 1, 1)
    );
    assert_eq!((theirs.tasks.total, theirs.conversations), (1, 1));
    assert_eq!(count(Uuid::new_v4()).await, ProjectCounts::default());

    for session in sessions {
        store.delete_chat_session(session).await.unwrap();
    }
    for note in &notes {
        store.delete_note(note.id).await.unwrap();
    }
    for plan in [first.id, second.id, abroad.id] {
        store.delete_plan(plan).await.unwrap();
    }
    for milestone in dated {
        store.delete_milestone(milestone).await.unwrap();
    }
    store.delete_release(release.id).await.unwrap();
    store.delete_decision(its_own.id).await.unwrap();
    for project in [&project, &other] {
        let deleted = store.delete_project(project.id, &project.name);
        deleted.await.unwrap();
    }
}
