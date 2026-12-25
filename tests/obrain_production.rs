//! What the work on a task leaves, on obrain: its decisions (`src/obrain/decision.rs`), its
//! commits (`commit.rs`), the executions of its agents (`planrun.rs`) and the skills they used
//! (`skill.rs`), what a protocol run produced (`protocolrun.rs`). What only this backend does:
//! a write cut at any of its engine writes, once reopened, is wholly done or not done at all, or
//! is finished by the same call; what could not be read at open refuses by name instead of
//! leaving a hole in an answer; the decisions of a deleted task stay in its projects.
//!
//! The behaviour shared with Neo4j and the mock is in `tests/store_conformance.rs`
//! (`production_checks!`).
#![cfg(feature = "obrain-backend")]

use std::path::Path;

use chrono::{DateTime, TimeZone, Utc};
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::episodes::distill_models::SharingConsent;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::neo4j::{AgentExecutionNode, AgentExecutionStatus};
use project_orchestrator::notes::{Note, NoteType};
use project_orchestrator::obrain::{
    etiquettes, Creation, Interruption, ObrainGraphStore, ValeurBrute, MARQUEUR_PO, SCHEMA_PO,
};
use project_orchestrator::protocol::{Protocol, ProtocolRun, ProtocolState, RuntimeState};
use project_orchestrator::runner::{PlanContent, RunnerState, TriggerSource};
use project_orchestrator::skills::SkillNode;
use serde_json::json;
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

/// Work straight on a closed base, as a migration or a killed process would.
async fn on_the_engine<T: Send + 'static>(
    base: &Path,
    f: impl FnOnce(&ObrainDB) -> T + Send + 'static,
) -> T {
    let base = base.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = ObrainDB::open(&base).unwrap();
        let seen = f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
        seen
    })
    .await
    .unwrap()
}

/// The node of `label` whose `key` is `value`.
fn node_of(db: &ObrainDB, label: &str, key: &str, value: &str) -> NodeId {
    let is = |n: &NodeId| {
        db.get_node(*n)
            .and_then(|n| n.get_property(key).cloned())
            .and_then(|v| v.as_str().map(str::to_string))
            == Some(value.to_string())
    };
    let mut nodes = etiquettes::noeuds(db, label).into_iter();
    nodes.find(is).expect("the node is on disk")
}

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

fn a_project(name: &str) -> ProjectNode {
    ProjectNode {
        id: Uuid::new_v4(),
        name: name.into(),
        slug: format!("{name}-{}", Uuid::new_v4().simple()),
        root_path: String::new(),
        description: Some(String::new()),
        created_at: at(0),
        last_synced: None,
        analytics_computed_at: None,
        last_co_change_computed_at: None,
        default_note_energy: None,
        scaffolding_override: None,
        sharing_policy: None,
        watch_enabled: false,
        profile: Default::default(),
    }
}

fn a_task(title: &str, age: i64) -> TaskNode {
    TaskNode {
        id: Uuid::new_v4(),
        title: Some(title.into()),
        description: "d".into(),
        status: TaskStatus::Pending,
        assigned_to: None,
        interrupted_at: None,
        interrupted_reason: None,
        priority: Some(1),
        tags: vec![],
        acceptance_criteria: vec![],
        affected_files: vec![],
        estimated_complexity: None,
        actual_complexity: None,
        due_date: None,
        estimated_minutes: None,
        created_at: at(age),
        updated_at: None,
        started_at: None,
        completed_at: None,
        frustration_score: 0.0,
        execution_context: None,
        persona: None,
        prompt_cache: None,
    }
}

fn a_decision(text: &str, age: i64) -> DecisionNode {
    DecisionNode {
        id: Uuid::new_v4(),
        description: text.into(),
        rationale: "why".into(),
        alternatives: vec!["other".into()],
        chosen_option: Some("this".into()),
        decided_by: "test".into(),
        decided_at: at(age),
        status: DecisionStatus::Accepted,
        embedding: None,
        embedding_model: None,
        scar_intensity: 0.0,
        sharing_consent: Default::default(),
    }
}

fn a_commit(message: &str, age: i64) -> CommitNode {
    CommitNode {
        hash: format!("{message}-{}", Uuid::new_v4().simple()),
        message: message.into(),
        author: "a".into(),
        timestamp: at(age),
    }
}

/// A plan of two projects, a task that produced one of everything, and what is not linked yet.
#[derive(Clone)]
struct World {
    /// The project a list shows for a decision of the plan: the smallest id of the two.
    project: ProjectNode,
    /// Holds the plan too.
    second: ProjectNode,
    plan: PlanNode,
    /// Informed by `asked`, resolved by `commit`, executed by `execution`; it has a step.
    worked: TaskNode,
    free: TaskNode,
    step: StepNode,
    constraint: ConstraintNode,
    asked: DecisionNode,
    /// Held by the first project; it superseded `replaced`.
    direct: DecisionNode,
    replaced: DecisionNode,
    commit: CommitNode,
    free_commit: CommitNode,
    run: RunnerState,
    execution: AgentExecutionNode,
    skill: SkillNode,
    protocol: Protocol,
    entry: ProtocolState,
    /// It produced `asked` and `note`, and has one runtime state.
    protocol_run: ProtocolRun,
    runtime: RuntimeState,
    note: Note,
    new_decision: DecisionNode,
    new_execution: AgentExecutionNode,
}

impl World {
    fn new() -> Self {
        let mut projects = [a_project("p"), a_project("q")];
        projects.sort_by_key(|p| p.id);
        let [project, second] = projects;
        let (worked, free) = (a_task("worked", 0), a_task("free", 1));
        let plan = PlanNode {
            id: Uuid::new_v4(),
            title: "plan".into(),
            description: "d".into(),
            status: PlanStatus::Draft,
            created_at: at(0),
            created_by: "test".into(),
            priority: 0,
            project_id: Some(project.id),
            execution_context: None,
            persona: None,
        };
        let mut run = RunnerState::new(Uuid::new_v4(), plan.id, 2, TriggerSource::Manual);
        run.started_at = at(0);
        let execution = |task: &TaskNode, age: i64| AgentExecutionNode {
            started_at: at(age),
            task_class: Some("simple".into()),
            ..AgentExecutionNode::new(run.run_id, task.id)
        };
        let protocol = Protocol::new(Some(project.id), "protocol", Uuid::new_v4());
        let mut entry = ProtocolState::start(protocol.id, "start");
        entry.id = protocol.entry_state;
        let mut protocol_run = ProtocolRun::new(protocol.id, entry.id, "start");
        protocol_run.started_at = at(0);
        let mut note = Note::new(
            Some(project.id),
            NoteType::Observation,
            "produced".into(),
            "test".into(),
        );
        note.created_at = at(0);
        Self {
            step: StepNode {
                id: Uuid::new_v4(),
                order: 0,
                description: "s".into(),
                status: StepStatus::Pending,
                verification: None,
                created_at: at(0),
                updated_at: None,
                completed_at: None,
                execution_context: None,
                persona: None,
            },
            constraint: ConstraintNode {
                id: Uuid::new_v4(),
                constraint_type: ConstraintType::Style,
                description: "c".into(),
                enforced_by: None,
            },
            asked: a_decision("asked", 10),
            direct: a_decision("direct", 20),
            replaced: a_decision("replaced", 1),
            commit: a_commit("linked", 0),
            free_commit: a_commit("free", 1),
            execution: execution(&worked, 5),
            skill: SkillNode::new(Some(project.id), "skill"),
            new_decision: a_decision("new", 30),
            new_execution: execution(&free, 6),
            runtime: RuntimeState::new(protocol_run.id, entry.id, "runtime", 0),
            run,
            protocol,
            entry,
            protocol_run,
            note,
            plan,
            worked,
            free,
            project,
            second,
        }
    }

    /// Writes this world, always the same, into a fresh base.
    async fn write(&self, s: &ObrainGraphStore) {
        for project in [&self.project, &self.second] {
            s.create_project(project).await.unwrap();
        }
        s.create_plan(&self.plan).await.unwrap();
        s.link_plan_to_project(self.plan.id, self.second.id)
            .await
            .unwrap();
        for task in [&self.worked, &self.free] {
            s.create_task(self.plan.id, task).await.unwrap();
        }
        s.create_step(self.worked.id, &self.step).await.unwrap();
        s.create_constraint(self.plan.id, &self.constraint)
            .await
            .unwrap();
        s.create_decision(self.worked.id, &self.asked)
            .await
            .unwrap();
        for decision in [&self.replaced, &self.direct] {
            s.create_decision_global(decision, Some(self.project.id))
                .await
                .unwrap();
        }
        s.supersede_decision(self.direct.id, self.replaced.id)
            .await
            .unwrap();
        for commit in [&self.commit, &self.free_commit] {
            s.create_commit(commit).await.unwrap();
        }
        s.link_commit_to_task(&self.commit.hash, self.worked.id)
            .await
            .unwrap();
        s.create_plan_run(&self.run).await.unwrap();
        s.create_agent_execution(&self.execution).await.unwrap();
        s.create_skill(&self.skill).await.unwrap();
        s.upsert_protocol(&self.protocol).await.unwrap();
        s.upsert_protocol_state(&self.entry).await.unwrap();
        s.create_protocol_run(&self.protocol_run).await.unwrap();
        s.create_runtime_state(&self.runtime).await.unwrap();
        s.create_note(&self.note).await.unwrap();
        for (kind, id) in [("Note", self.note.id), ("Decision", self.asked.id)] {
            let linked = s.create_produced_during(kind, id, self.protocol_run.id);
            assert!(linked.await.unwrap(), "{kind}");
        }
    }

    /// Everything a reader sees of what the tasks and the run produced.
    async fn seen(&self, s: &ObrainGraphStore) -> serde_json::Value {
        let accepted = |project: Uuid| {
            s.list_decisions_by_status(DecisionStatus::Accepted, Some(project), None, 10, 0)
        };
        let decisions = [self.asked.id, self.direct.id, self.new_decision.id];
        let outcomes = s.get_run_outcomes(self.protocol_run.id).await.unwrap();
        let mut produced: Vec<Uuid> = outcomes.iter().map(|a| a.entity_id).collect();
        // The date of a link is the time of the write: two worlds differ in it.
        produced.sort();
        json!({
            "plan": s.get_plan(self.plan.id).await.unwrap(),
            "constraint": s.get_constraint(self.constraint.id).await.unwrap(),
            "worked": s.get_task_with_full_details(self.worked.id).await.unwrap(),
            "free": s.get_task_with_full_details(self.free.id).await.unwrap(),
            "of the project": accepted(self.project.id).await.unwrap(),
            "of the second": accepted(self.second.id).await.unwrap(),
            "with their task": s.list_every_decision().await.unwrap(),
            "timeline": s.get_decision_timeline(None, None, None).await.unwrap(),
            "projects": s.get_decision_project_ids(&decisions).await.unwrap(),
            "commits": s.get_task_commits(self.worked.id).await.unwrap(),
            "commits of the free": s.get_task_commits(self.free.id).await.unwrap(),
            "executions": s.get_agent_executions_for_run(self.run.run_id).await.unwrap(),
            "still running": s.list_running_agent_executions().await.unwrap(),
            "produced": produced,
            "runtime": s.get_runtime_states(self.protocol_run.id).await.unwrap(),
            "marked": s.plan_third_party_written_at(self.plan.id).await.unwrap().is_some(),
        })
    }
}

/// Closed, or dropped without a close: the next open reads the same thing.
#[tokio::test]
async fn what_a_task_produced_survives_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let before = {
        let store = open(&base).await;
        world.write(&store).await;
        let seen = world.seen(&store).await;
        store.close().await.unwrap();
        seen
    };
    assert_eq!(
        before["worked"]["decisions"][0]["id"],
        json!(world.asked.id)
    );
    assert_eq!(before["of the project"][1], 2);
    let shown = &before["projects"][world.asked.id.to_string()];
    assert_eq!(shown, &json!(world.project.id));
    let replaced = &before["timeline"][2];
    assert_eq!(replaced["superseded_by"], json!(world.direct.id));
    assert_eq!(before["commits"][0]["hash"], json!(world.commit.hash));
    assert_eq!(before["executions"][0]["task_id"], json!(world.worked.id));
    assert_eq!(before["produced"].as_array().unwrap().len(), 2);

    let store = open(&base).await;
    let report = store.rapport_d_ouverture();
    assert!(report.en_quarantaine.is_empty(), "{report:?}");
    assert_eq!(world.seen(&store).await, before);
    store.delete_task(world.worked.id).await.unwrap();
    let after = world.seen(&store).await;
    assert_ne!(after, before);
    drop(store);
    let store = open(&base).await;
    assert_eq!(world.seen(&store).await, after);
}

/// One write of this domain, or a deletion that takes links with it.
#[derive(Debug, Clone, Copy)]
enum Act {
    Decide,
    LinkCommit,
    Launch,
    Produce,
    Consent,
    Mark,
    DeleteTask,
    DeletePlan,
    DeleteConstraint,
    DeleteDecision,
    DeleteCommit,
    DeleteNote,
    DeleteRun,
}

impl Act {
    async fn run(self, s: &ObrainGraphStore, w: &World) -> anyhow::Result<()> {
        match self {
            Self::Decide => s.create_decision(w.free.id, &w.new_decision).await,
            Self::LinkCommit => {
                s.link_commit_to_task_from(&w.free_commit.hash, w.free.id, "merged")
                    .await
            }
            Self::Launch => s.create_agent_execution(&w.new_execution).await,
            Self::Produce => {
                let linked = s
                    .create_produced_during("decision", w.direct.id, w.protocol_run.id)
                    .await?;
                assert!(linked);
                Ok(())
            }
            Self::Consent => {
                s.update_decision_sharing_consent(w.asked.id, &SharingConsent::ExplicitDeny)
                    .await
            }
            Self::Mark => {
                let marked = s
                    .mark_third_party_write(PlanContent::Decision(w.asked.id))
                    .await?;
                assert_eq!(marked, Some(w.plan.id));
                Ok(())
            }
            Self::DeleteTask => s.delete_task(w.worked.id).await.map(|_| ()),
            Self::DeletePlan => s.delete_plan(w.plan.id).await,
            Self::DeleteConstraint => s.delete_constraint(w.constraint.id).await,
            Self::DeleteDecision => s.delete_decision(w.asked.id).await,
            Self::DeleteCommit => s.delete_commit(&w.commit.hash).await,
            Self::DeleteNote => s.delete_note(w.note.id).await.map(|_| ()),
            Self::DeleteRun => s.delete_protocol_run(w.protocol_run.id).await.map(|_| ()),
        }
    }
}

/// Each write of the domain, cut before each of its engine writes. Reopened, the base holds the
/// state before the call or the one it was meant to leave, never one in between, and nothing is
/// quarantined; the same call then succeeds.
#[tokio::test]
async fn a_write_cut_at_any_engine_write_is_wholly_done_or_not_done() {
    let world = World::new();
    // The engine writes of each, and after how many of them it is done.
    for (act, writes, done_after) in [
        // The marker, nine properties, the edge from the task, the marker taken off.
        (Act::Decide, 12, 12),
        // The edge, and who drew it.
        (Act::LinkCommit, 2, 1),
        // The node, the marker, eleven properties and its class, five figures, the marker off.
        (Act::Launch, 20, 20),
        // The edge, and its date.
        (Act::Produce, 2, 1),
        (Act::Consent, 1, 1),
        (Act::Mark, 1, 1),
        // The marker; the decision left to the two projects; the step, marked, detached and
        // deleted; the plan, the decision, the commit; the task.
        (Act::DeleteTask, 10, 1),
        // Its marker, those of its two tasks; the decision left to the two projects; the step,
        // as above; the task and its three edges, the other and its one; the constraint, marked,
        // detached and deleted; the two projects; the plan.
        (Act::DeletePlan, 20, 1),
        // The marker; the plan; the constraint.
        (Act::DeleteConstraint, 3, 1),
        // The marker; the task, the run; the decision.
        (Act::DeleteDecision, 4, 1),
        // The marker; the task; the commit.
        (Act::DeleteCommit, 3, 1),
        // The marker; the project; the run; the note.
        (Act::DeleteNote, 4, 1),
        // The marker; its runtime state; what it produced, the note and the decision; the run.
        (Act::DeleteRun, 5, 1),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let whole = open(&dir.path().join("whole")).await;
        world.write(&whole).await;
        let before = world.seen(&whole).await;
        act.run(&whole, &world).await.unwrap();
        let wanted = world.seen(&whole).await;
        assert_ne!(before, wanted, "{act:?} changes what is read");

        let mut reached = 0;
        for k in 1.. {
            let base = dir.path().join(format!("cut-{k}"));
            let store = open(&base).await;
            world.write(&store).await;
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            if act.run(&store, &world).await.is_ok() {
                break;
            }
            reached = k;
            drop(store);
            let store = open(&base).await;
            let report = store.rapport_d_ouverture().clone();
            assert!(
                report.en_quarantaine.is_empty(),
                "{act:?} k={k}: {report:?}"
            );
            let expected = if k > done_after { &wanted } else { &before };
            assert_eq!(&world.seen(&store).await, expected, "{act:?} k={k}");
            act.run(&store, &world).await.unwrap();
            assert_eq!(world.seen(&store).await, wanted, "{act:?} k={k}, replayed");
        }
        assert_eq!(reached, writes, "{act:?}: its engine writes");
    }
}

/// Closing an execution is several writes, its status the last one: cut before it, the
/// execution is still running, and the same update finishes.
#[tokio::test]
async fn an_execution_is_closed_by_the_last_write_of_its_update() {
    let world = World::new();
    let closed = AgentExecutionNode {
        status: AgentExecutionStatus::Completed,
        completed_at: Some(at(60)),
        cost_usd: 1.5,
        duration_secs: 55.0,
        tools_used: r#"{"Bash":2}"#.into(),
        files_modified: vec!["src/é.rs".into()],
        commits: vec![world.commit.hash.clone()],
        vector_json: Some("{}".into()),
        report_json: Some(r#"{"ok":true}"#.into()),
        model: Some("ran".into()),
        tokens_in: Some(100),
        verification_passed: Some(true),
        ..world.execution.clone()
    };
    let dir = tempfile::tempdir().unwrap();
    let mut reached = 0;
    for k in 1.. {
        let base = dir.path().join(format!("cut-{k}"));
        let store = open(&base).await;
        world.write(&store).await;
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let whole = store.update_agent_execution(&closed).await.is_ok();
        drop(store);
        let store = open(&base).await;
        let running = store.list_running_agent_executions().await.unwrap();
        assert_eq!(running.len(), usize::from(!whole), "k={k}");
        store.update_agent_execution(&closed).await.unwrap();
        let read = store.get_agent_executions_for_run(world.run.run_id).await;
        assert_eq!(json!(read.unwrap()), json!([closed]), "k={k}, replayed");
        if whole {
            break;
        }
        reached = k;
    }
    // Five figures, a model and a count of tokens, the date, two reports, the verdict, the status.
    assert_eq!(reached, 12);
}

/// The skill an execution used, with how it ended, and the commit of a task, with who said so,
/// are one edge each, that says the last thing it was told, however many times it is drawn and
/// wherever a write was cut. No method reads what they say: it is looked for on the engine.
#[tokio::test]
async fn a_link_that_says_something_is_one_edge_with_the_last_word() {
    let world = World::new();
    let dir = tempfile::tempdir().unwrap();
    let (execution, skill) = (world.execution.id, world.skill.id);
    let (commit, task) = (&world.free_commit.hash, world.free.id);
    for k in 1..=3 {
        let base = dir.path().join(format!("cut-{k}"));
        let store = open(&base).await;
        world.write(&store).await;
        // One of the two ends does not exist: nothing is linked.
        for (execution, skill) in [(Uuid::new_v4(), skill), (execution, Uuid::new_v4())] {
            store
                .create_used_skill_relation(execution, skill, "success")
                .await
                .unwrap();
        }
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let cut = store.create_used_skill_relation(execution, skill, "success");
        assert!(cut.await.is_err(), "k={k}");
        drop(store);
        let store = open(&base).await;
        // The third time, the point still armed is not reached: two engine writes.
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let linked = store.link_commit_to_task(commit, task).await;
        assert_eq!(linked.is_err(), k < 3, "k={k}");
        drop(store);
        let store = open(&base).await;
        for word in ["success", "failure"] {
            store
                .create_used_skill_relation(execution, skill, word)
                .await
                .unwrap();
        }
        for word in ["declared", "git_window"] {
            store
                .link_commit_to_task_from(commit, task, word)
                .await
                .unwrap();
        }
        store.close().await.unwrap();
        let said = on_the_engine(&base, move |db| {
            let said = |label: &str, id: Uuid, kind: &str, key: &str| -> Vec<Option<String>> {
                let node = node_of(db, label, "id", &id.to_string());
                let edges = db.store().edges_from(node, Direction::Outgoing);
                let edges = edges.into_iter().filter_map(|(_, e)| db.get_edge(e));
                edges
                    .filter(|e| &*e.edge_type == kind)
                    .map(|e| Some(e.get_property(key)?.as_str()?.to_string()))
                    .collect()
            };
            [
                said("AgentExecution", execution, "USED_SKILL", "result"),
                said("Task", task, "RESOLVED_BY", "source"),
            ]
        })
        .await;
        let one = |word: &str| vec![Some(word.to_string())];
        assert_eq!(said, [one("failure"), one("git_window")], "k={k}");
    }
}

fn refused<T: std::fmt::Debug>(r: anyhow::Result<T>, word: &str) {
    let err = r.expect_err("this must refuse, not answer without what it could not read");
    assert!(format!("{err:#}").contains(word), "{err:#}");
}

/// The accepted decisions that a list shows for this project, or for all of them.
async fn accepted(
    store: &ObrainGraphStore,
    project: Option<Uuid>,
) -> anyhow::Result<Vec<DecisionListItem>> {
    let page = store.list_decisions_by_status(DecisionStatus::Accepted, project, None, 10, 0);
    page.await.map(|(items, _)| items)
}

/// The world, with one property of one node changed: quarantined, and named.
async fn damaged(
    base: &Path,
    world: &World,
    label: &'static str,
    (key, value): (&'static str, String),
    (property, unreadable): (&'static str, Option<&'static str>),
) -> ObrainGraphStore {
    let store = open(base).await;
    world.write(&store).await;
    store.close().await.unwrap();
    on_the_engine(base, move |db| {
        let node = node_of(db, label, key, &value);
        match unreadable {
            Some(v) => db.set_node_property(node, property, Value::from(v)),
            None => {
                db.remove_node_property(node, property);
            }
        }
    })
    .await;
    let store = open(base).await;
    let report = store.rapport_d_ouverture();
    let named = |q: &String| q.contains(property);
    assert!(
        report.en_quarantaine.iter().any(named),
        "{label}: {report:?}"
    );
    store
}

/// A decision that could not be read: the lists it would be in refuse by name, its task too, and
/// that task is not deleted. The others still answer.
#[tokio::test]
async fn an_unreadable_decision_is_missed_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let world = World::new();
    let id = ("id", world.asked.id.to_string());
    let gone = ("description", None);
    let base = dir.path().join("base");
    let store = damaged(&base, &world, "Decision", id, gone).await;
    let list = |status: DecisionStatus, project: Option<Uuid>| {
        let store = &store;
        async move {
            let page = store.list_decisions_by_status(status, project, None, 10, 0);
            page.await.map(|(items, _)| items.len())
        }
    };
    let elsewhere = a_project("elsewhere");
    store.create_project(&elsewhere).await.unwrap();
    for project in [None, Some(world.project.id)] {
        refused(list(DecisionStatus::Accepted, project).await, "description");
        assert_eq!(list(DecisionStatus::Proposed, project).await.unwrap(), 0);
    }
    let of_another = list(DecisionStatus::Accepted, Some(elsewhere.id)).await;
    assert_eq!(of_another.unwrap(), 0, "it is not one of this project");

    let task = world.worked.id;
    refused(store.get_task_with_full_details(task).await, "description");
    refused(store.delete_task(task).await, "description");
    assert!(store.get_task(task).await.unwrap().is_some());
    refused(
        store
            .mark_third_party_write(PlanContent::Decision(world.asked.id))
            .await,
        "quarantaine",
    );
    refused(
        store.create_decision(world.free.id, &world.asked).await,
        "réservé",
    );
    refused(
        store.get_run_outcomes(world.protocol_run.id).await,
        "quarantaine",
    );
    refused(
        store
            .create_produced_during("decision", world.asked.id, world.protocol_run.id)
            .await,
        "quarantaine",
    );
    refused(
        store
            .update_decision_sharing_consent(world.asked.id, &SharingConsent::ExplicitDeny)
            .await,
        "quarantaine",
    );

    // Without it, and said in the log, as Neo4j does with a node that does not decode.
    let timeline = store.get_decision_timeline(None, None, None).await;
    let ids: Vec<Uuid> = timeline.unwrap().iter().map(|e| e.decision.id).collect();
    assert_eq!(ids, [world.direct.id, world.replaced.id]);
    let every = store.list_every_decision().await.unwrap();
    let every: Vec<_> = every.iter().map(|(d, task)| (d.id, *task)).collect();
    assert_eq!(every, [(world.direct.id, None), (world.replaced.id, None)]);
    let free = store.get_task_with_full_details(world.free.id).await;
    assert!(free.unwrap().unwrap().decisions.is_empty());
    store.delete_task(world.free.id).await.unwrap();
}

/// The same for what a decision, a commit or a run hangs on.
#[tokio::test]
async fn an_end_that_could_not_be_read_refuses_the_lists_it_is_in() {
    let dir = tempfile::tempdir().unwrap();
    let world = World::new();
    let (worked, free) = (world.worked.id, world.free.id);

    // The task: its decision could be in either of the projects of the plan.
    let id = ("id", worked.to_string());
    let base = dir.path().join("task");
    let store = damaged(&base, &world, "Task", id, ("description", None)).await;
    for project in [None, Some(world.project.id), Some(world.second.id)] {
        refused(accepted(&store, project).await, "INFORMED_BY");
    }
    let elsewhere = a_project("elsewhere");
    store.create_project(&elsewhere).await.unwrap();
    let of_another = accepted(&store, Some(elsewhere.id)).await.unwrap();
    assert!(of_another.is_empty(), "its task is in no plan of this one");
    let proposed = store.list_decisions_by_status(DecisionStatus::Proposed, None, None, 10, 0);
    assert_eq!(proposed.await.unwrap().1, 0);
    refused(store.get_task_commits(worked).await, "quarantaine");
    refused(
        store.get_decision_timeline(Some(worked), None, None).await,
        "quarantaine",
    );
    refused(
        store.create_decision(worked, &world.new_decision).await,
        "quarantaine",
    );
    refused(
        store
            .link_commit_to_task(&world.free_commit.hash, worked)
            .await,
        "quarantaine",
    );
    let again = AgentExecutionNode::new(world.run.run_id, worked);
    refused(store.create_agent_execution(&again).await, "quarantaine");
    refused(
        store
            .mark_third_party_write(PlanContent::Decision(world.asked.id))
            .await,
        "quarantaine",
    );
    // Its executions are read by their run.
    let executions = store.get_agent_executions_for_run(world.run.run_id).await;
    assert_eq!(executions.unwrap().len(), 1);

    // The commit.
    let hash = ("hash", world.commit.hash.clone());
    let base = dir.path().join("commit");
    let store = damaged(&base, &world, "Commit", hash, ("timestamp", Some("soon"))).await;
    refused(store.get_task_commits(worked).await, "RESOLVED_BY");
    assert!(store.get_task_commits(free).await.unwrap().is_empty());
    refused(
        store.link_commit_to_task(&world.commit.hash, free).await,
        "réservé",
    );
    // The task goes all the same, and the link with it.
    store.delete_task(worked).await.unwrap();
    assert!(store.get_task_commits(worked).await.unwrap().is_empty());

    // The note, then the run.
    let id = ("id", world.note.id.to_string());
    let base = dir.path().join("note");
    let store = damaged(&base, &world, "Note", id, ("content", None)).await;
    refused(
        store.get_run_outcomes(world.protocol_run.id).await,
        "quarantaine",
    );
    let id = ("id", world.protocol_run.id.to_string());
    let base = dir.path().join("run");
    let store = damaged(&base, &world, "ProtocolRun", id, ("status", Some("lost"))).await;
    refused(
        store.get_run_outcomes(world.protocol_run.id).await,
        "quarantaine",
    );
    refused(
        store
            .create_produced_during("decision", world.direct.id, world.protocol_run.id)
            .await,
        "quarantaine",
    );

    // An execution: a status nobody writes is not « running ».
    let id = ("id", world.execution.id.to_string());
    let base = dir.path().join("execution");
    let unknown = ("status", Some("exploded"));
    let store = damaged(&base, &world, "AgentExecution", id, unknown).await;
    let running = store.list_running_agent_executions().await.unwrap();
    assert!(running.is_empty(), "{running:?}");
    refused(
        store.update_agent_execution(&world.execution).await,
        "illisible",
    );
    refused(
        store.create_agent_execution(&world.execution).await,
        "illisible",
    );
}

/// What hangs on a plan and could not be read, or is of a domain that is not ported, would be left
/// hanging from nothing: the plan is not deleted, and neither is anything it holds.
#[tokio::test]
async fn a_plan_is_not_deleted_without_all_it_holds() {
    let dir = tempfile::tempdir().unwrap();
    let world = World::new();
    let id = |id: Uuid| ("id", id.to_string());
    for (label, key, property, word) in [
        (
            "Constraint",
            id(world.constraint.id),
            "description",
            "contraintes",
        ),
        ("Step", id(world.step.id), "description", "partie"),
        ("Task", id(world.free.id), "description", "partie"),
        ("Decision", id(world.asked.id), "description", "quarantaine"),
    ] {
        let base = dir.path().join(label);
        let store = damaged(&base, &world, label, key, (property, None)).await;
        refused(store.delete_plan(world.plan.id).await, word);
        assert!(store.get_plan(world.plan.id).await.unwrap().is_some());
        assert!(store.get_task(world.worked.id).await.unwrap().is_some());
        assert_eq!(store.noeuds_de_label_pour_test("Constraint"), 1, "{label}");
    }
    let id = id(world.plan.id);
    let base = dir.path().join("Plan");
    let store = damaged(&base, &world, "Plan", id, ("title", None)).await;
    refused(store.delete_plan(world.plan.id).await, "quarantaine");

    // An edge that no ported domain draws, on the plan, then on one of its tasks.
    for from in [("Plan", world.plan.id), ("Task", world.free.id)] {
        let base = dir.path().join(format!("foreign-{}", from.0));
        let store = open(&base).await;
        world.write(&store).await;
        let to = ("Skill", world.skill.id);
        assert!(store.creer_arete_brute_pour_test(from, to, "REQUIRES"));
        store.close().await.unwrap();
        let store = open(&base).await;
        refused(store.delete_plan(world.plan.id).await, "REQUIRES");
        assert!(store.get_plan(world.plan.id).await.unwrap().is_some());
        assert!(store.get_task(world.worked.id).await.unwrap().is_some());
    }
}

/// Neo4j writes nothing for these, and does not say so.
#[tokio::test]
async fn an_execution_of_nothing_is_refused() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let world = World::new();
    world.write(&store).await;
    let unknown = Uuid::new_v4();
    for (run, task, named) in [
        (unknown, world.free.id, "son exécution de plan"),
        (world.run.run_id, unknown, "sa tâche"),
    ] {
        let execution = AgentExecutionNode::new(run, task);
        refused(store.create_agent_execution(&execution).await, named);
    }
    refused(
        store.create_agent_execution(&world.execution).await,
        "existe déjà",
    );
    let executions = store.get_agent_executions_for_run(world.run.run_id).await;
    assert_eq!(executions.unwrap().len(), 1);
}

/// The deletion of a task, or of its plan, that a kill cut is finished at open, its decision left
/// to the projects of the plan, even when the plan itself does not read. When one of the projects
/// does not, what was to go is kept and named, the decision still refuses the lists; once the
/// project reads again, opening finishes the deletion.
#[tokio::test]
async fn a_cut_deletion_leaves_the_decision_to_its_projects_or_waits() {
    for (act, label, property, waits) in [
        (Act::DeleteTask, "Plan", "title", false),
        (Act::DeleteTask, "Project", "name", true),
        (Act::DeletePlan, "Plan", "title", false),
        (Act::DeletePlan, "Project", "name", true),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let world = World::new();
        let store = open(&base).await;
        world.write(&store).await;
        // Cut after the marker.
        store.interrompre_au_prochain(Interruption::AvantEtape(2));
        assert!(act.run(&store, &world).await.is_err());
        drop(store);
        let id = match label {
            "Plan" => world.plan.id.to_string(),
            _ => world.second.id.to_string(),
        };
        let set = |value: Option<&'static str>| {
            let id = id.clone();
            on_the_engine(&base, move |db| {
                let node = node_of(db, label, "id", &id);
                match value {
                    Some(value) => db.set_node_property(node, property, Value::from(value)),
                    None => {
                        db.remove_node_property(node, property);
                    }
                }
            })
        };
        set(None).await;
        let twice = if waits { 2 } else { 0 };
        for _ in 0..twice {
            let store = open(&base).await;
            let report = store.rapport_d_ouverture();
            let cut = |q: &String| q.contains("suppression commencée");
            assert!(report.en_quarantaine.iter().any(cut), "{report:?}");
            refused(accepted(&store, None).await, "INFORMED_BY");
            refused(store.get_task(world.worked.id).await, "quarantaine");
            drop(store);
        }
        if waits {
            set(Some("read again")).await;
        }
        let store = open(&base).await;
        assert!(store.get_task(world.worked.id).await.unwrap().is_none());
        if matches!(act, Act::DeletePlan) {
            assert!(store.get_plan(world.plan.id).await.unwrap().is_none());
            assert!(store.get_task(world.free.id).await.unwrap().is_none());
        }
        let items = accepted(&store, None).await.unwrap();
        let asked = items.iter().find(|i| i.decision.id == world.asked.id);
        assert_eq!(asked.expect("the decision is there").task_id, None);
        store.close().await.unwrap();
        let asked = world.asked.id.to_string();
        let held = on_the_engine(&base, move |db| {
            let asked = node_of(db, "Decision", "id", &asked);
            let edges = db.store().edges_from(asked, Direction::Incoming);
            let edges = edges.into_iter().filter_map(|(_, e)| db.get_edge(e));
            edges.filter(|e| &*e.edge_type == "HAS_DECISION").count()
        })
        .await;
        assert_eq!(held, 2, "{act:?}, {label}: both projects hold it");
    }
}

/// A base written elsewhere may hold the same link twice: it counts once. A link of a run without
/// its date, as cut between its two writes, is dated by what it links.
#[tokio::test]
async fn a_base_written_elsewhere_may_link_twice() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.write(&store).await;
    let before = world.seen(&store).await;
    let (task, run) = (
        ("Task", world.worked.id),
        ("ProtocolRun", world.protocol_run.id),
    );
    let asked = ("Decision", world.asked.id);
    assert!(store.creer_arete_brute_pour_test(task, asked, "INFORMED_BY"));
    store.close().await.unwrap();
    let hash = world.commit.hash.clone();
    on_the_engine(&base, move |db| {
        let task = node_of(db, "Task", "id", &task.1.to_string());
        let commit = node_of(db, "Commit", "hash", &hash);
        db.create_edge(task, commit, "RESOLVED_BY");
        let run = node_of(db, "ProtocolRun", "id", &run.1.to_string());
        for (_, edge) in db.store().edges_from(run, Direction::Incoming) {
            if &*db.get_edge(edge).unwrap().edge_type == "PRODUCED_DURING" {
                db.remove_edge_property(edge, "produced_at");
            }
        }
    })
    .await;
    let store = open(&base).await;
    assert_eq!(world.seen(&store).await, before);
    let outcomes = store.get_run_outcomes(world.protocol_run.id).await.unwrap();
    let dated: Vec<_> = outcomes
        .iter()
        .map(|a| (a.entity_id, a.produced_at))
        .collect();
    assert_eq!(
        dated,
        [(world.note.id, at(0)), (world.asked.id, at(10))],
        "dated by what they link"
    );
    let commit = &world.commit.hash;
    store
        .link_commit_to_task_from(commit, world.worked.id, "merged")
        .await
        .unwrap();
    assert_eq!(world.seen(&store).await, before);
    let report = store.delete_task(world.worked.id).await.unwrap();
    assert_eq!(report.detached_decision_ids, [world.asked.id]);
    drop(store);
    let store = open(&base).await;
    let timeline = store.get_decision_timeline(Some(world.worked.id), None, None);
    assert!(timeline.await.unwrap().is_empty());
}

/// Neo4j leaves the decisions of a deleted project `archived`, a status the model does not name:
/// read alone, such a decision decodes as accepted, there as here, and it is not listed among the
/// accepted ones.
#[tokio::test]
async fn an_archived_decision_is_not_among_the_accepted_ones() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let world = World::new();
    world.write(&store).await;
    let archived = Some(ValeurBrute::Texte("archived"));
    assert!(store.ecrire_propriete_brute_pour_test(
        "Decision",
        world.direct.id,
        "status",
        archived
    ));
    // This write reads the node again.
    store
        .update_decision(
            world.direct.id,
            Some("still direct".into()),
            None,
            None,
            None,
        )
        .await
        .unwrap();
    let read = store.get_decision(world.direct.id).await.unwrap().unwrap();
    assert_eq!(read.status, DecisionStatus::Accepted, "as Neo4j decodes it");
    let items = accepted(&store, Some(world.project.id)).await.unwrap();
    assert!(items.iter().all(|i| i.decision.id != world.direct.id));
}
