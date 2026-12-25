//! What links a chat session to the tasks, the plans and the runs, on obrain
//! (`src/obrain/conversations.rs`). What only this backend does: a link cut at any of its engine
//! writes, once reopened, is whole or absent, and so is the deletion of a session with all it
//! holds; what could not be read at open refuses by name instead of leaving a hole in an answer.
//!
//! The behaviour shared with Neo4j is in `tests/store_conformance.rs` (`session_link_checks!`).
#![cfg(feature = "obrain-backend")]

use std::path::Path;

use chrono::{DateTime, TimeZone, Utc};
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::chat::anchor::{AnchorActor, AnchorRole, AnchorTargetType, NewAnchor};
use project_orchestrator::chat::effort::{EffortStallRow, TurnEffort};
use project_orchestrator::episodes::models::Episode;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::neo4j::AgentExecutionNode;
use project_orchestrator::notes::{Note, NoteType};
use project_orchestrator::obrain::{
    etiquettes, Creation, Interruption, ObrainGraphStore, RapportOuverture, MARQUEUR_PO, SCHEMA_PO,
};
use project_orchestrator::runner::{RunnerState, TriggerSource};
use serde_json::json;
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

/// Work straight on a closed base, as a migration would.
async fn on_the_engine(base: &Path, f: impl FnOnce(&ObrainDB) + Send + 'static) {
    let base = base.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = ObrainDB::open(&base).unwrap();
        f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
    })
    .await
    .unwrap()
}

/// The node of `label` whose `key` is this id.
fn node_of(db: &ObrainDB, label: &str, key: &str, id: Uuid) -> NodeId {
    let wanted = id.to_string();
    let is = |n: &NodeId| {
        let value = db.get_node(*n).and_then(|n| n.get_property(key).cloned());
        value.is_some_and(|v| v.as_str() == Some(&wanted))
    };
    let mut nodes = etiquettes::noeuds(db, label).into_iter();
    nodes.find(is).expect("the node is on disk")
}

fn refused<T: std::fmt::Debug>(r: anyhow::Result<T>, word: &str) {
    let err = r.expect_err("this must refuse, not answer without what it could not read");
    assert!(format!("{err:#}").contains(word), "{err:#}");
}

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

fn a_plan(title: &str, project: Uuid, age: i64) -> PlanNode {
    PlanNode {
        id: Uuid::new_v4(),
        title: title.into(),
        description: "d".into(),
        status: PlanStatus::Draft,
        created_at: at(age),
        created_by: "test".into(),
        priority: 0,
        project_id: Some(project),
        execution_context: None,
        persona: None,
    }
}

fn a_task(title: &str, age: i64) -> TaskNode {
    TaskNode {
        title: Some(title.into()),
        created_at: at(age),
        ..TaskNode::new("d".into())
    }
}

fn a_session(title: &str, age: i64) -> ChatSessionNode {
    serde_json::from_value(json!({
        "id": Uuid::new_v4(),
        "cwd": "/tmp",
        "title": title,
        "model": "m",
        "created_at": at(age),
        "updated_at": at(age),
    }))
    .unwrap()
}

fn a_turn(effort: &str, tool_calls: i64) -> TurnEffort {
    TurnEffort {
        effort: effort.into(),
        source: "auto".into(),
        model: "m".into(),
        tool_calls,
        stalled: tool_calls == 0,
    }
}

/// Two plans, and three sessions: one that has a link of each kind and holds an anchor, a message, the
/// ends of two turns, what the first one ran at, and an episode; the child it started; and one that is
/// linked to nothing.
struct World {
    project: ProjectNode,
    plan: PlanNode,
    /// The session is associated with it, and with no task of it: it has none.
    direct: PlanNode,
    /// The runner executed it in the session, which is associated with it too.
    worked: TaskNode,
    /// The session is associated with it.
    chosen: TaskNode,
    quiet: TaskNode,
    run: RunnerState,
    execution: AgentExecutionNode,
    session: ChatSessionNode,
    child: ChatSessionNode,
    alone: ChatSessionNode,
    events: Vec<ChatEventRecord>,
    episode: Episode,
}

impl World {
    fn new() -> Self {
        let project = ProjectNode {
            id: Uuid::new_v4(),
            name: "p".into(),
            slug: "p".into(),
            root_path: String::new(),
            description: None,
            created_at: at(0),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: false,
            profile: Default::default(),
        };
        let plan = a_plan("plan", project.id, 0);
        let session = a_session("session", 1);
        let worked = a_task("worked", 0);
        let run = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
        Self {
            direct: a_plan("direct", project.id, 1),
            chosen: a_task("chosen", 1),
            quiet: a_task("quiet", 2),
            execution: AgentExecutionNode {
                session_id: Some(session.id),
                started_at: at(0),
                ..AgentExecutionNode::new(run.run_id, worked.id)
            },
            child: a_session("child", 2),
            alone: a_session("alone", 3),
            events: (1..)
                .zip(["user_message", "result", "result"])
                .map(|(seq, event_type)| ChatEventRecord {
                    id: Uuid::new_v4(),
                    session_id: session.id,
                    seq,
                    event_type: event_type.into(),
                    data: "{}".into(),
                    created_at: at(1),
                })
                .collect(),
            episode: serde_json::from_value(json!({
                "id": Uuid::new_v4(),
                "project_id": project.id,
                "stimulus": {"request": "r", "trigger": "user_request", "timestamp": at(1)},
                "process": {"reasoning_tree_id": null, "states_visited": [], "duration_ms": null},
                "outcome": {
                    "note_ids": [], "decision_ids": [], "commit_shas": [], "files_modified": 0
                },
                "validation": {"feedback_type": "none", "score": null, "evidence_count": 0},
                "collected_at": at(2),
                "session": {
                    "session_id": session.id, "message_count": 1, "close_reason": "closed"
                },
            }))
            .unwrap(),
            project,
            plan,
            worked,
            run,
            session,
        }
    }

    /// Writes this world, always the same, into a fresh base.
    async fn write(&self, s: &ObrainGraphStore) {
        s.create_project(&self.project).await.unwrap();
        for plan in [&self.plan, &self.direct] {
            s.create_plan(plan).await.unwrap();
        }
        for task in [&self.worked, &self.chosen, &self.quiet] {
            s.create_task(self.plan.id, task).await.unwrap();
        }
        s.create_plan_run(&self.run).await.unwrap();
        for session in [&self.session, &self.child, &self.alone] {
            s.create_chat_session(session).await.unwrap();
        }
        s.create_agent_execution(&self.execution).await.unwrap();
        let id = self.session.id;
        for (kind, entity, source) in [
            ("Task", self.worked.id, "auto"),
            ("Task", self.chosen.id, "chat"),
            ("Plan", self.direct.id, "manual"),
        ] {
            let linked = s.create_associated_with(id, kind, entity, source);
            assert!(linked.await.unwrap(), "{kind}");
        }
        let (child, parent) = (self.child.id.to_string(), id.to_string());
        let task = Some(self.worked.id);
        let linked = s.link_session_to_run(&parent, self.run.run_id, None, task);
        assert!(linked.await.unwrap());
        s.create_spawned_by_relation(&child, &parent, "delegate", None, None)
            .await
            .unwrap();
        let target = self.project.id.to_string();
        let roles = [AnchorRole::Origin];
        let by = AnchorActor::User;
        let anchor = NewAnchor::new(AnchorTargetType::Project, target, roles, by, "test");
        s.add_anchor(id, anchor).await.unwrap();
        s.store_chat_events(id, self.events.clone()).await.unwrap();
        s.record_turn_effort(id, 2, &a_turn("low", 0))
            .await
            .unwrap();
        assert!(s.save_session_episode(&self.episode).await.unwrap());
    }

    /// Everything a reader sees of the sessions and of their links.
    async fn seen(&self, s: &ObrainGraphStore) -> serde_json::Value {
        let sessions = [self.session.id, self.child.id, self.alone.id];
        let mut read = vec![];
        for id in sessions {
            read.push(s.get_chat_session(id).await.unwrap());
        }
        let id = self.session.id;
        let project = self.project.id;
        json!({
            "sessions": read,
            "links": s.get_session_links_batch(&sessions).await.unwrap(),
            "rows": s.get_session_link_rows(&sessions).await.unwrap(),
            "of the worked": s.get_sessions_for_task(self.worked.id).await.unwrap(),
            "of the chosen": s.get_sessions_for_task(self.chosen.id).await.unwrap(),
            "of the quiet": s.get_sessions_for_task(self.quiet.id).await.unwrap(),
            "of the plan": s.get_sessions_for_plan(self.plan.id).await.unwrap(),
            "of the direct": s.get_sessions_for_plan(self.direct.id).await.unwrap(),
            "tree": s.get_session_tree(&id.to_string()).await.unwrap(),
            "events": s.get_chat_events(id, 0, 10).await.unwrap(),
            "turns": s.turn_effort_stalls().await.unwrap(),
            "episodes": s.list_session_episodes(project, 10).await.unwrap(),
            // They are dated by the store: two worlds differ in it.
            "anchors": s.list_session_anchors(id).await.unwrap().len(),
            "journal": s.list_anchor_events(id).await.unwrap().len(),
        })
    }
}

/// Closed, or dropped without a close: the next open reads the same thing.
#[tokio::test]
async fn the_links_of_a_session_survive_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.write(&store).await;
    let before = world.seen(&store).await;
    assert_eq!(before["rows"].as_array().unwrap().len(), 5);
    assert_eq!(before["of the plan"].as_array().unwrap().len(), 3);
    assert_eq!(before["journal"], 1);
    store.close().await.unwrap();
    for _ in 0..2 {
        let store = open(&base).await;
        let report = store.rapport_d_ouverture();
        assert_eq!(report.mises_a_jour_achevees, 0);
        assert!(report.en_quarantaine.is_empty(), "{report:?}");
        assert_eq!(world.seen(&store).await, before);
        drop(store);
    }
}

/// One write of this domain, or a deletion that takes links with it.
#[derive(Debug, Clone, Copy)]
enum Act {
    AssociateTask,
    AssociatePlan,
    LinkRun,
    LinkRunAgain,
    RecordTurn,
    RecordTurnAgain,
    DeleteSession,
    DeleteTask,
    DeletePlan,
}

impl Act {
    async fn run(self, s: &ObrainGraphStore, w: &World) -> anyhow::Result<()> {
        let alone = w.alone.id;
        let (session, run) = (w.session.id.to_string(), w.run.run_id);
        let linked = match self {
            Self::AssociateTask => {
                s.create_associated_with(alone, "Task", w.quiet.id, "auto")
                    .await?
            }
            Self::AssociatePlan => {
                s.create_associated_with(alone, "Plan", w.direct.id, "chat")
                    .await?
            }
            Self::LinkRun => {
                let (plan, task) = (Some(w.direct.id), Some(w.quiet.id));
                s.link_session_to_run(&alone.to_string(), run, plan, task)
                    .await?
            }
            Self::LinkRunAgain => {
                s.link_session_to_run(&session, run, Some(w.direct.id), None)
                    .await?
            }
            Self::RecordTurn | Self::RecordTurnAgain => {
                let seq = if matches!(self, Self::RecordTurn) {
                    3
                } else {
                    2
                };
                let turn = a_turn("high", 4);
                s.record_turn_effort(w.session.id, seq, &turn).await?;
                true
            }
            // The second time, there is nothing left to delete.
            Self::DeleteSession => s.delete_chat_session(w.session.id).await.map(|_| true)?,
            Self::DeleteTask => s.delete_task(w.chosen.id).await.map(|_| true)?,
            Self::DeletePlan => s.delete_plan(w.direct.id).await.map(|_| true)?,
        };
        assert!(linked, "{self:?}");
        Ok(())
    }
}

/// Each write, cut before each of its engine writes. Reopened, the base holds the state before the
/// call or the one it was meant to leave, never one in between, and nothing is quarantined; the
/// same call then succeeds.
#[tokio::test]
async fn a_link_cut_at_any_engine_write_is_whole_or_absent() {
    let world = World::new();
    // All of them are done once their first engine write is: it says what is to be finished.
    for (act, writes) in [
        // The link on the session, the edge, its two properties, the link off the session.
        (Act::AssociateTask, 5),
        (Act::AssociatePlan, 5),
        // The same with four properties; then with two, on the edge that is there.
        (Act::LinkRun, 7),
        (Act::LinkRunAgain, 4),
        // All that follows in one, on the session; the five properties of the event, the count of the
        // session, and the first one off.
        (Act::RecordTurn, 8),
        (Act::RecordTurnAgain, 8),
        // The marker; the anchor, its journal, the episode, the three events and their edges; the task, the
        // other task, the plan, the run, the child; the session.
        (Act::DeleteSession, 16),
        // The marker; the plan, the session; the task.
        (Act::DeleteTask, 4),
        // The marker; the session; the plan, which names its project by a property.
        (Act::DeletePlan, 3),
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
            // `task.rs` counts the deletion of a task with the drafts.
            let finished = report.mises_a_jour_achevees
                + report.suppressions_achevees
                + report.brouillons_supprimes;
            assert_eq!(finished, usize::from(k > 1), "{act:?} k={k}: {report:?}");
            let expected = if k > 1 { &wanted } else { &before };
            assert_eq!(&world.seen(&store).await, expected, "{act:?} k={k}");
            act.run(&store, &world).await.unwrap();
            assert_eq!(world.seen(&store).await, wanted, "{act:?} k={k}, replayed");
            drop(store);
            let store = open(&base).await;
            let report = store.rapport_d_ouverture();
            assert_eq!(report, &RapportOuverture::default(), "{act:?} k={k}: done");
            assert_eq!(world.seen(&store).await, wanted, "{act:?} k={k}, reopened");
        }
        assert_eq!(reached, writes, "{act:?}: its engine writes");
    }
}

/// The world, with one property of one node removed, or made unreadable: quarantined, and named.
async fn damaged(
    base: &Path,
    world: &World,
    label: &'static str,
    (key, id): (&'static str, Uuid),
    (property, unreadable): (&'static str, Option<&'static str>),
) -> ObrainGraphStore {
    let store = open(base).await;
    world.write(&store).await;
    store.close().await.unwrap();
    on_the_engine(base, move |db| {
        let node = node_of(db, label, key, id);
        match unreadable {
            Some(value) => db.set_node_property(node, property, Value::from(value)),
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

/// The report on the turns counts those of the events that are there: the ones that go leave it. A
/// record that could not be read refuses it, and leaves its event readable.
#[tokio::test]
async fn the_report_on_the_turns_counts_what_is_there_or_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let world = World::new();
    let store = open(&dir.path().join("whole")).await;
    world.write(&store).await;
    let session = world.session.id;
    let turns = async || {
        let turns = store.turn_effort_stalls().await.unwrap();
        let say = |row: EffortStallRow| {
            let counts = (row.turns, row.turns_without_tools, row.stalled);
            (row.effort, row.source, row.model, counts)
        };
        turns.into_iter().map(say).collect::<Vec<_>>()
    };
    let row = |effort: &str, counts| {
        (
            effort.to_string(),
            "auto".to_string(),
            "m".to_string(),
            counts,
        )
    };
    assert_eq!(turns().await, [row("low", (1, 1, 1))]);
    // A message is not the end of a turn, and there is no fourth event.
    for seq in [1, 4] {
        let turn = a_turn("max", 1);
        store.record_turn_effort(session, seq, &turn).await.unwrap();
    }
    assert_eq!(turns().await, [row("low", (1, 1, 1))]);
    let turn = a_turn("low", 3);
    store.record_turn_effort(session, 3, &turn).await.unwrap();
    assert_eq!(turns().await, [row("low", (2, 1, 1))]);
    let turn = a_turn("high", 3);
    store.record_turn_effort(session, 2, &turn).await.unwrap();
    let both = [row("high", (1, 0, 0)), row("low", (1, 0, 0))];
    assert_eq!(turns().await, both);
    store.delete_chat_events(session).await.unwrap();
    assert_eq!(turns().await, []);

    // The session holds the count. An event whose record does not read cannot leave it for another.
    let result = world.events[1].id;
    for property in ["turn_model", "turn_stalled"] {
        let base = dir.path().join(property);
        let store = open(&base).await;
        world.write(&store).await;
        store.close().await.unwrap();
        on_the_engine(&base, move |db| {
            db.remove_node_property(node_of(db, "ChatEvent", "id", result), property);
        })
        .await;
        let store = open(&base).await;
        let high = a_turn("high", 3);
        refused(store.record_turn_effort(session, 2, &high).await, property);
        assert_eq!(store.turn_effort_stalls().await.unwrap().len(), 1);
        let events = store.get_chat_events(session, 0, 10).await.unwrap();
        assert_eq!(events.len(), 3, "{property}");
    }
}

/// What could not be read makes the reads that would miss it refuse, from the session as from the
/// task and the plan; the others still answer.
#[tokio::test]
async fn an_end_that_could_not_be_read_is_missed_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let world = World::new();
    let (session, alone, run) = (world.session.id, world.alone.id, world.run.run_id);
    let (worked, chosen, quiet) = (world.worked.id, world.chosen.id, world.quiet.id);
    let (plan, direct) = (world.plan.id, world.direct.id);
    let associate = |store: ObrainGraphStore, kind: &'static str, id: Uuid| async move {
        store.create_associated_with(alone, kind, id, "auto").await
    };

    // The session, which its links reach, and its child.
    let base = dir.path().join("session");
    let store = damaged(&base, &world, "ChatSession", ("id", session), ("cwd", None)).await;
    refused(store.get_session_links(session).await, "quarantaine");
    refused(
        store.get_session_links_batch(&[session]).await,
        "quarantaine",
    );
    refused(store.get_session_link_rows(&[session]).await, "quarantaine");
    for task in [worked, chosen] {
        refused(store.get_sessions_for_task(task).await, "quarantaine");
    }
    for plan in [plan, direct] {
        refused(store.get_sessions_for_plan(plan).await, "quarantaine");
    }
    assert!(store.get_sessions_for_task(quiet).await.unwrap().is_empty());
    let links = store.get_session_links(alone).await.unwrap();
    assert!(links.linked_tasks.is_empty());
    refused(
        store
            .create_associated_with(session, "Task", quiet, "auto")
            .await,
        "quarantaine",
    );
    let named = session.to_string();
    let linked = store.link_session_to_run(&named, run, None, None);
    refused(linked.await, "quarantaine");
    // Its links go with the task all the same.
    store.delete_task(chosen).await.unwrap();
    assert!(store
        .get_sessions_for_task(chosen)
        .await
        .unwrap()
        .is_empty());

    // The task, the plan that it is associated with, then its run.
    for (label, id, property, relation) in [
        ("Task", chosen, ("description", None), "ASSOCIATED_WITH"),
        ("Plan", direct, ("title", None), "ASSOCIATED_WITH"),
        ("PlanRun", run, ("state_json", Some("{")), "SPAWNED_BY_RUN"),
    ] {
        let base = dir.path().join(label);
        let key = if label == "PlanRun" { "run_id" } else { "id" };
        let store = damaged(&base, &world, label, (key, id), property).await;
        refused(store.get_session_links(session).await, relation);
        refused(store.get_session_link_rows(&[session]).await, relation);
        // The child takes its plan from the links of its parent.
        refused(
            store.get_session_link_rows(&[world.child.id]).await,
            relation,
        );
        assert!(store
            .get_session_link_rows(&[alone])
            .await
            .unwrap()
            .is_empty());
        match label {
            "Task" => {
                refused(store.get_sessions_for_task(chosen).await, "quarantaine");
                refused(store.get_sessions_for_plan(plan).await, "partie");
                refused(store.get_plans_task_graph(&[plan]).await, "partie");
                refused(store.get_plan_id_for_task(chosen).await, "quarantaine");
                refused(associate(store, "Task", chosen).await, "quarantaine");
            }
            "Plan" => {
                refused(store.get_sessions_for_plan(direct).await, "quarantaine");
                refused(store.get_plans_task_graph(&[direct]).await, "quarantaine");
                refused(associate(store, "Plan", direct).await, "quarantaine");
            }
            _ => {
                let named = alone.to_string();
                let linked = store.link_session_to_run(&named, run, None, None);
                refused(linked.await, "illisible");
            }
        }
    }
}

/// A second session under an id that is taken is not served: the task it is linked to refuses, for
/// it cannot say by whom it is.
#[tokio::test]
async fn a_task_linked_to_a_session_that_is_not_served_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.write(&store).await;
    store.close().await.unwrap();
    let (alone, quiet) = (world.alone.id, world.quiet.id);
    on_the_engine(&base, move |db| {
        let twin = db.create_node(&["ChatSession"]);
        for (key, value) in [
            ("id", alone.to_string()),
            ("cwd", "/".into()),
            ("model", "m".into()),
        ] {
            db.set_node_property(twin, key, Value::from(value));
        }
        db.create_edge(twin, node_of(db, "Task", "id", quiet), "ASSOCIATED_WITH");
    })
    .await;
    let store = open(&base).await;
    refused(store.get_sessions_for_task(quiet).await, "quarantaine");
    let served = store.get_chat_session(alone).await.unwrap().unwrap();
    assert_eq!(served.title, world.alone.title, "the first one");
}

/// A base written elsewhere: a link without a source is a manual one, the same link drawn twice is
/// an entry per source, and the RFCs linked to the plans of a session come with them. A link under
/// way that does not read is named, and the session still answers; one whose other end is gone is
/// given up.
#[tokio::test]
async fn a_base_written_elsewhere_keeps_its_links() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.write(&store).await;
    let note = |kind: NoteType, content: &str, age: i64| {
        let mut note = Note::new(Some(world.project.id), kind, content.into(), "t".into());
        note.created_at = at(age);
        note
    };
    let rfc = note(NoteType::Rfc, "\n  \n## First RFC\nbody", 1);
    let later = note(NoteType::Rfc, "É".repeat(120).as_str(), 2);
    let plain = note(NoteType::Context, "not an RFC", 0);
    for note in [&rfc, &later, &plain] {
        store.create_note(note).await.unwrap();
    }
    for (note, plan) in [
        (&rfc, &world.plan),
        (&rfc, &world.direct),
        (&later, &world.direct),
        (&plain, &world.direct),
    ] {
        let (note, plan) = (("Note", note.id), ("Plan", plan.id));
        assert!(store.creer_arete_brute_pour_test(note, plan, "LINKED_TO"));
    }
    store.close().await.unwrap();
    let (session, worked, chosen) = (world.session.id, world.worked.id, world.chosen.id);
    let alone = world.alone.id;
    on_the_engine(&base, move |db| {
        let from = node_of(db, "ChatSession", "id", session);
        let to = node_of(db, "Task", "id", chosen);
        for (target, edge) in db.store().edges_from(from, Direction::Outgoing) {
            if target == to {
                db.remove_edge_property(edge, "source");
            }
        }
        let again = db.create_edge(from, node_of(db, "Task", "id", worked), "ASSOCIATED_WITH");
        db.set_edge_property(again, "source", Value::from("migrated"));
        db.set_node_property(from, "_lien", Value::from("not a link"));
        let gone = db.create_node(&["Task"]);
        assert!(db.delete_node(gone));
        let link = json!({"relation": "ASSOCIATED_WITH", "vers": gone.as_u64(), "proprietes": []});
        let alone = node_of(db, "ChatSession", "id", alone);
        db.set_node_property(alone, "_lien", Value::from(link.to_string()));
    })
    .await;

    let store = open(&base).await;
    let named = |q: &String| q.contains("_lien");
    let report = store.rapport_d_ouverture();
    assert!(report.en_quarantaine.iter().any(named), "{report:?}");
    assert_eq!(report.mises_a_jour_achevees, 1);
    let links = store.get_session_links(alone).await.unwrap();
    assert!(links.linked_tasks.is_empty());
    let links = store.get_session_links(session).await.unwrap();
    let tasks = links.linked_tasks.iter();
    let tasks: Vec<(Uuid, &str)> = tasks.map(|t| (t.id, t.source.as_str())).collect();
    assert_eq!(
        tasks,
        [
            (worked, "runner"),
            (worked, "auto"),
            (worked, "migrated"),
            (chosen, "manual"),
        ],
        "what the runner executed first, then by date"
    );
    let rfcs = links.linked_rfcs.iter().map(|r| (r.id, r.title.as_str()));
    let cut = "É".repeat(100);
    assert_eq!(
        rfcs.collect::<Vec<_>>(),
        [(rfc.id, "First RFC"), (later.id, cut.as_str())]
    );
    let of_task = store.get_sessions_for_task(worked).await.unwrap();
    let sources: Vec<&str> = of_task.iter().map(|s| s.source.as_str()).collect();
    assert_eq!(sources, ["auto", "migrated", "runner"]);
    let rows = store.get_session_link_rows(&[session, session]).await;
    let rows = rows.unwrap();
    assert_eq!(rows.len(), 4, "one row per link, whatever its sources");
    // An association is no edge of a domain that is not ported: the task can go.
    store.delete_task(worked).await.unwrap();
    store.close().await.unwrap();

    // One of the notes does not read any more: it may have been an RFC.
    let plain = plain.id;
    on_the_engine(&base, move |db| {
        db.remove_node_property(node_of(db, "Note", "id", plain), "content");
    })
    .await;
    let store = open(&base).await;
    refused(store.get_session_links(session).await, "note liée");
    let alone = store.get_session_links(world.alone.id).await;
    assert!(alone.unwrap().linked_rfcs.is_empty());
}

/// What is deleted takes its links with it: created again under the same id, it is linked to
/// nothing, before a reopen as after.
#[tokio::test]
async fn an_entity_created_again_does_not_find_its_old_links() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.write(&store).await;
    let (session, chosen, direct) = (world.session.id, world.chosen.id, world.direct.id);
    store.delete_task(chosen).await.unwrap();
    store
        .create_task(world.plan.id, &world.chosen)
        .await
        .unwrap();
    store.delete_plan(direct).await.unwrap();
    store.create_plan(&world.direct).await.unwrap();
    let mut store = store;
    for reopened in [false, true] {
        if reopened {
            store.close().await.unwrap();
            store = open(&base).await;
        }
        assert!(store
            .get_sessions_for_task(chosen)
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .get_sessions_for_plan(direct)
            .await
            .unwrap()
            .is_empty());
        let links = store.get_session_links(session).await.unwrap();
        assert!(links.linked_tasks.iter().all(|t| t.id == world.worked.id));
        assert!(links.linked_plans.iter().all(|p| p.id == world.plan.id));
    }
    store.delete_chat_session(session).await.unwrap();
    store.create_chat_session(&world.session).await.unwrap();
    let rows = store.get_session_link_rows(&[session]).await.unwrap();
    assert!(rows.is_empty(), "{rows:?}");
    let again = store.create_associated_with(session, "Task", world.worked.id, "again");
    assert!(again.await.unwrap());
    for reopened in [false, true] {
        if reopened {
            store.close().await.unwrap();
            store = open(&base).await;
        }
        let rows = store.get_session_link_rows(&[session]).await.unwrap();
        assert_eq!(rows.len(), 1, "{rows:?}");
        let found = store.get_sessions_for_task(world.worked.id).await.unwrap();
        // Its execution still says which session it ran in.
        let sources: Vec<&str> = found.iter().map(|s| s.source.as_str()).collect();
        assert_eq!(sources, ["again", "runner"]);
    }
}
