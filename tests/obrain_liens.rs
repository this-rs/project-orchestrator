//! The links of the planning domain on obrain (`src/obrain/liens.rs`): what only this backend
//! does. What is read through them survives a close and a reopen; a write cut at any of its
//! engine writes is, once reopened, wholly done or not done at all; two parallel edges are one
//! link; what could not be read at open refuses by name instead of leaving a hole in an answer;
//! an entity that is deleted takes its links with it.
//!
//! The behaviour shared with Neo4j and the mock is in `tests/store_conformance.rs`
//! (`link_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::path::Path;

use chrono::{DateTime, TimeZone, Utc};
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::graph::links::HandLink;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{
    etiquettes, Creation, Interruption, ObrainGraphStore, ValeurBrute, MARQUEUR_PO, SCHEMA_PO,
};
use serde_json::json;
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

/// Write straight into a closed base, as a migration or a killed process would leave it.
async fn write_foreign(base: &Path, f: impl FnOnce(&ObrainDB) + Send + 'static) {
    let base = base.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = ObrainDB::open(&base).unwrap();
        f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
    })
    .await
    .unwrap();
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

fn a_plan(project: Uuid, title: &str, age: i64) -> PlanNode {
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

fn a_task(title: &str, status: TaskStatus, age: i64) -> TaskNode {
    TaskNode {
        id: Uuid::new_v4(),
        title: Some(title.into()),
        description: "d".into(),
        status,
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

fn a_commit(hash: &str, age: i64) -> CommitNode {
    CommitNode {
        hash: format!("{hash}-{}", Uuid::new_v4().simple()),
        message: "m".into(),
        author: "a".into(),
        timestamp: at(age),
    }
}

/// A release, a milestone of the project and one of its workspace, with every kind of link;
/// and what is linked to none of them.
#[derive(Clone)]
struct World {
    project: ProjectNode,
    workspace: WorkspaceNode,
    /// Targets both milestones and holds `planned`.
    targeting: PlanNode,
    /// Targets both milestones and holds nothing: it can be deleted.
    empty: PlanNode,
    /// Targets nothing; holds `included` and `free`.
    other: PlanNode,
    planned: TaskNode,
    /// Included in the release and in both milestones.
    included: TaskNode,
    free: TaskNode,
    step: StepNode,
    /// In the release.
    commit: CommitNode,
    free_commit: CommitNode,
    release: ReleaseNode,
    milestone: MilestoneNode,
    shared: WorkspaceMilestoneNode,
}

impl World {
    fn new() -> Self {
        let project = ProjectNode {
            id: Uuid::new_v4(),
            name: "p".into(),
            slug: format!("p-{}", Uuid::new_v4().simple()),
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
        };
        let workspace = WorkspaceNode {
            id: Uuid::new_v4(),
            name: "w".into(),
            slug: format!("w-{}", Uuid::new_v4().simple()),
            description: None,
            created_at: at(0),
            updated_at: None,
            metadata: json!({}),
        };
        Self {
            targeting: a_plan(project.id, "targeting", 0),
            empty: a_plan(project.id, "empty", 1),
            other: a_plan(project.id, "other", 2),
            planned: a_task("planned", TaskStatus::Pending, 0),
            included: a_task("included", TaskStatus::Completed, 1),
            free: a_task("free", TaskStatus::InProgress, 2),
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
            commit: a_commit("linked", 0),
            free_commit: a_commit("free", 1),
            release: ReleaseNode {
                id: Uuid::new_v4(),
                version: "1.0.0".into(),
                title: None,
                description: None,
                status: ReleaseStatus::Planned,
                target_date: None,
                released_at: None,
                created_at: at(0),
                project_id: project.id,
            },
            milestone: MilestoneNode {
                id: Uuid::new_v4(),
                title: "m".into(),
                description: None,
                status: MilestoneStatus::Open,
                target_date: None,
                closed_at: None,
                created_at: at(0),
                project_id: project.id,
            },
            shared: WorkspaceMilestoneNode {
                id: Uuid::new_v4(),
                workspace_id: workspace.id,
                title: "wm".into(),
                description: None,
                status: MilestoneStatus::Open,
                target_date: None,
                closed_at: None,
                created_at: at(0),
                tags: vec![],
            },
            project,
            workspace,
        }
    }

    /// Writes this world, always the same, into a fresh base.
    async fn write(&self, s: &ObrainGraphStore) {
        s.create_project(&self.project).await.unwrap();
        s.create_workspace(&self.workspace).await.unwrap();
        s.add_project_to_workspace(self.workspace.id, self.project.id)
            .await
            .unwrap();
        for plan in [&self.targeting, &self.empty, &self.other] {
            s.create_plan(plan).await.unwrap();
        }
        for (plan, task) in [
            (&self.targeting, &self.planned),
            (&self.other, &self.included),
            (&self.other, &self.free),
        ] {
            s.create_task(plan.id, task).await.unwrap();
        }
        s.add_task_dependency(self.included.id, self.planned.id)
            .await
            .unwrap();
        s.create_step(self.included.id, &self.step).await.unwrap();
        for commit in [&self.commit, &self.free_commit] {
            s.create_commit(commit).await.unwrap();
        }
        s.create_release(&self.release).await.unwrap();
        s.create_milestone(&self.milestone).await.unwrap();
        s.create_workspace_milestone(&self.shared).await.unwrap();

        let (release, own, shared) = (self.release.id, self.milestone.id, self.shared.id);
        let task = self.included.id;
        s.add_task_to_release(release, task).await.unwrap();
        s.add_commit_to_release(release, &self.commit.hash)
            .await
            .unwrap();
        s.add_task_to_milestone(own, task).await.unwrap();
        s.add_task_to_workspace_milestone(shared, task)
            .await
            .unwrap();
        for plan in [self.targeting.id, self.empty.id] {
            s.link_plan_to_milestone(plan, own).await.unwrap();
            s.link_plan_to_workspace_milestone(plan, shared)
                .await
                .unwrap();
        }
    }

    /// Everything a reader sees through the links, and in the lists over several plans.
    async fn seen(&self, s: &ObrainGraphStore) -> serde_json::Value {
        let (release, own, shared) = (self.release.id, self.milestone.id, self.shared.id);
        let project = self.project.id;
        let (plans, plan_total) = s
            .list_plans_filtered(
                Some(project),
                None,
                None,
                None,
                None,
                None,
                10,
                0,
                None,
                "asc",
            )
            .await
            .unwrap();
        let (tasks, task_total) = s
            .list_all_tasks_filtered(
                None,
                None,
                Some(&self.workspace.slug),
                None,
                None,
                None,
                None,
                None,
                10,
                0,
                None,
                "asc",
            )
            .await
            .unwrap();
        json!({
            "release": s.get_release_details(release).await.unwrap(),
            "release tasks": s.get_release_tasks(release).await.unwrap(),
            "milestone": s.get_milestone_details(own).await.unwrap(),
            "milestone progress": s.get_milestone_progress(own).await.unwrap(),
            "milestone tasks": s.get_milestone_tasks_with_plans(own).await.unwrap(),
            "milestone steps": s.get_milestone_steps_batch(own).await.unwrap(),
            "shared progress": s.get_workspace_milestone_progress(shared).await.unwrap(),
            "shared tasks": s.get_workspace_milestone_tasks(shared).await.unwrap(),
            "shared steps": s.get_workspace_milestone_steps(shared).await.unwrap(),
            "shared milestones": s
                .list_all_workspace_milestones_filtered(None, None, 10, 0)
                .await
                .unwrap(),
            "progress": s.get_project_progress(project).await.unwrap(),
            "tasks": s.get_project_tasks(project).await.unwrap(),
            "dependencies": s.get_project_task_dependencies(project).await.unwrap(),
            "batch": s.get_progress_batch(ProgressKind::Milestone, &[own]).await.unwrap(),
            "listed plans": (plans, plan_total),
            "listed tasks": (tasks, task_total),
        })
    }
}

/// Closed, or dropped without a close: the next open reads the same thing.
#[tokio::test]
async fn what_is_read_through_the_links_survives_a_reopen() {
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
    assert_eq!(before["milestone progress"], json!([2, 1, 0, 1]));
    assert_eq!(before["shared progress"], json!([2, 1, 0, 1]));
    assert_eq!(before["release"][2][0]["hash"], json!(world.commit.hash));
    assert_eq!(
        before["dependencies"],
        json!([[world.included.id, world.planned.id]])
    );

    let store = open(&base).await;
    let report = store.rapport_d_ouverture();
    assert!(report.en_quarantaine.is_empty(), "{report:?}");
    assert_eq!(world.seen(&store).await, before);

    store
        .unlink_plan_from_milestone(world.targeting.id, world.milestone.id)
        .await
        .unwrap();
    store
        .unlink(&HandLink::WorkspaceMilestoneTask {
            milestone: world.shared.id,
            task: world.included.id,
        })
        .await
        .unwrap();
    let after = world.seen(&store).await;
    assert_eq!(after["milestone progress"], json!([1, 1, 0, 0]));
    assert_eq!(after["shared progress"], json!([1, 0, 0, 1]));
    drop(store);
    let store = open(&base).await;
    assert_eq!(world.seen(&store).await, after);
}

/// One write of this domain, or a deletion that takes links with it.
#[derive(Debug, Clone, Copy)]
enum Act {
    LinkTask,
    LinkCommit,
    LinkPlan,
    LinkSharedTask,
    LinkSharedPlan,
    UnlinkCommit,
    UnlinkPlan,
    UnlinkSharedTask,
    UnlinkOwnTask,
    UnlinkTask,
    UnlinkSharedPlan,
    DeleteRelease,
    DeleteMilestone,
    DeleteSharedMilestone,
    DeleteWorkspace,
    DeletePlan,
    DeleteTask,
    DeleteCommit,
}

impl Act {
    async fn run(self, s: &ObrainGraphStore, w: &World) -> anyhow::Result<()> {
        let (release, own, shared) = (w.release.id, w.milestone.id, w.shared.id);
        match self {
            Self::LinkTask => s.add_task_to_release(release, w.free.id).await,
            Self::LinkCommit => s.add_commit_to_release(release, &w.free_commit.hash).await,
            Self::LinkPlan => s.link_plan_to_milestone(w.other.id, own).await,
            Self::LinkSharedTask => s.add_task_to_workspace_milestone(shared, w.free.id).await,
            Self::LinkSharedPlan => s.link_plan_to_workspace_milestone(w.other.id, shared).await,
            Self::UnlinkCommit => s.remove_commit_from_release(release, &w.commit.hash).await,
            Self::UnlinkPlan => s.unlink_plan_from_milestone(w.targeting.id, own).await,
            Self::UnlinkSharedTask => {
                let (milestone, task) = (shared, w.included.id);
                let link = HandLink::WorkspaceMilestoneTask { milestone, task };
                s.unlink(&link).await.map(|_| ())
            }
            Self::UnlinkOwnTask => {
                let (milestone, task) = (own, w.included.id);
                let link = HandLink::MilestoneTask { milestone, task };
                s.unlink(&link).await.map(|_| ())
            }
            Self::UnlinkTask => {
                let task = w.included.id;
                let link = HandLink::ReleaseTask { release, task };
                s.unlink(&link).await.map(|_| ())
            }
            Self::UnlinkSharedPlan => {
                s.unlink_plan_from_workspace_milestone(w.targeting.id, shared)
                    .await
            }
            Self::DeleteRelease => s.delete_release(release).await,
            Self::DeleteMilestone => s.delete_milestone(own).await,
            Self::DeleteSharedMilestone => s.delete_workspace_milestone(shared).await,
            Self::DeleteWorkspace => s.delete_workspace(w.workspace.id).await,
            Self::DeletePlan => s.delete_plan(w.empty.id).await,
            Self::DeleteTask => s.delete_task(w.included.id).await.map(|_| ()),
            Self::DeleteCommit => s.delete_commit(&w.commit.hash).await,
        }
    }
}

/// Each write of the domain, cut before each of its engine writes: the store refuses everything
/// until a restart; reopened, the base holds the state before the call or the one it was meant
/// to leave, never one in between, and nothing is quarantined; the same call then succeeds.
#[tokio::test]
async fn a_write_cut_at_any_engine_write_is_wholly_done_or_not_done() {
    let world = World::new();
    // The engine writes of each: one edge; or the marker, the edges, the node.
    for (act, writes) in [
        (Act::LinkTask, 1),
        (Act::LinkCommit, 1),
        (Act::LinkPlan, 1),
        (Act::LinkSharedTask, 1),
        (Act::LinkSharedPlan, 1),
        (Act::UnlinkCommit, 1),
        (Act::UnlinkPlan, 1),
        (Act::UnlinkSharedTask, 1),
        (Act::UnlinkOwnTask, 1),
        (Act::UnlinkTask, 1),
        (Act::UnlinkSharedPlan, 1),
        // The task and the commit it includes.
        (Act::DeleteRelease, 4),
        // The task it includes, the two plans that target it.
        (Act::DeleteMilestone, 5),
        // The same, and its workspace.
        (Act::DeleteSharedMilestone, 6),
        // Counted after each write: the marker, the milestone, the workspace.
        (Act::DeleteWorkspace, 3),
        // The two milestones it targets.
        (Act::DeletePlan, 4),
        // The release.
        (Act::DeleteCommit, 3),
        // Its marker; its step, marked, detached and deleted; its plan, its dependency, the
        // release and the two milestones; itself.
        (Act::DeleteTask, 10),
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
            assert!(
                store.get_release_tasks(world.release.id).await.is_err(),
                "{act:?} k={k}: nothing is read until a restart"
            );
            drop(store);
            let store = open(&base).await;
            let report = store.rapport_d_ouverture().clone();
            assert!(
                report.en_quarantaine.is_empty(),
                "{act:?} k={k}: {report:?}"
            );
            // The points of a workspace's deletion come after each write, the others before.
            let made = if matches!(act, Act::DeleteWorkspace) {
                k
            } else {
                k - 1
            };
            let expected = if made > 0 { &wanted } else { &before };
            assert_eq!(&world.seen(&store).await, expected, "{act:?} k={k}");
            // From its marker to its last write, a deletion is finished at open. That of a task
            // counts its step too.
            let finished = report.suppressions_achevees + report.brouillons_supprimes;
            let most = if matches!(act, Act::DeleteTask) { 2 } else { 1 };
            assert_eq!(
                finished > 0,
                (1..writes).contains(&made),
                "{act:?} k={k}: {report:?}"
            );
            assert!(finished <= most, "{act:?} k={k}: {report:?}");
            act.run(&store, &world).await.unwrap();
            assert_eq!(world.seen(&store).await, wanted, "{act:?} k={k}, replayed");
        }
        assert_eq!(reached, writes, "{act:?}: its engine writes");
    }
}

/// The engine deletes the edges of a node, then the node. A process killed inside the deletion
/// of a child of a workspace leaves it without its edge to the workspace, marked: opening
/// finishes the deletion all the same, as one.
#[tokio::test]
async fn a_child_that_lost_its_workspace_first_goes_with_the_cut_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let resource = ResourceNode {
        id: Uuid::new_v4(),
        workspace_id: Some(world.workspace.id),
        project_id: None,
        name: "r".into(),
        resource_type: ResourceType::ApiContract,
        file_path: "r.yaml".into(),
        url: None,
        format: None,
        version: None,
        description: None,
        created_at: at(0),
        updated_at: None,
        metadata: json!({}),
    };
    {
        let store = open(&base).await;
        world.write(&store).await;
        store.create_resource(&resource).await.unwrap();
        store
            .link_project_uses_resource(world.project.id, resource.id)
            .await
            .unwrap();
        // Cut after the markers and the deletion of the first child.
        store.interrompre_au_prochain(Interruption::AvantEtape(2));
        assert!(store.delete_workspace(world.workspace.id).await.is_err());
        drop(store);
    }
    let (workspace, shared, other) = (
        world.workspace.id.to_string(),
        world.shared.id.to_string(),
        resource.id.to_string(),
    );
    write_foreign(&base, move |db| {
        let workspace = node_of(db, "Workspace", "id", &workspace);
        // Whichever child is left, its edge to the workspace goes first.
        let mut left = 0;
        for (label, id) in [("WorkspaceMilestone", &shared), ("Resource", &other)] {
            for node in etiquettes::noeuds(db, label) {
                assert_eq!(node, node_of(db, label, "id", id));
                assert!(db
                    .get_node(node)
                    .unwrap()
                    .get_property("_suppression")
                    .is_some());
                for (from, edge) in db.store().edges_from(node, Direction::Incoming) {
                    if from == workspace {
                        assert!(db.delete_edge(edge));
                    }
                }
                left += 1;
            }
        }
        assert_eq!(left, 1, "one child deleted, one left");
    })
    .await;

    let store = open(&base).await;
    let report = store.rapport_d_ouverture();
    assert!(report.en_quarantaine.is_empty(), "{report:?}");
    assert_eq!(report.suppressions_achevees, 1, "one deletion");
    assert!(store
        .get_workspace(world.workspace.id)
        .await
        .unwrap()
        .is_none());
    for label in ["Workspace", "WorkspaceMilestone", "Resource"] {
        assert_eq!(store.noeuds_de_label_pour_test(label), 0, "{label}");
    }
    // What it linked is still there, and the milestone of the project with it.
    assert_eq!(
        store
            .get_milestone_progress(world.milestone.id)
            .await
            .unwrap(),
        (2, 1, 0, 1)
    );
}

/// A base written elsewhere may hold the same link twice: it reads as one, linking again
/// writes nothing, and taking it off takes both edges. Cut between the two, the link is still
/// there.
#[tokio::test]
async fn two_parallel_edges_are_one_link() {
    let world = World::new();
    let (plan, own) = (world.targeting.id, world.milestone.id);
    for cut in [None, Some(1), Some(2)] {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = open(&base).await;
        world.write(&store).await;
        let before = world.seen(&store).await;
        let included = ("Task", world.included.id);
        for (from, to, kind) in [
            (("Plan", plan), ("Milestone", own), "TARGETS_MILESTONE"),
            (("Milestone", own), included, "INCLUDES_TASK"),
            (("Release", world.release.id), included, "INCLUDES_TASK"),
        ] {
            assert!(store.creer_arete_brute_pour_test(from, to, kind));
        }
        store.close().await.unwrap();

        let store = open(&base).await;
        assert_eq!(world.seen(&store).await, before, "each one read once");
        // The first engine write would stop: there is none.
        store.interrompre_au_prochain(Interruption::AvantEtape(1));
        store.link_plan_to_milestone(plan, own).await.unwrap();
        store
            .add_task_to_milestone(own, world.included.id)
            .await
            .unwrap();
        // The point still armed is that of the unlinking.
        store.interrompre_au_prochain(Interruption::AvantEtape(cut.unwrap_or(3)));
        let unlinked = store.unlink_plan_from_milestone(plan, own).await;
        assert_eq!(unlinked.is_err(), cut.is_some(), "two engine writes");
        drop(store);
        let store = open(&base).await;
        if cut.is_some() {
            assert_eq!(world.seen(&store).await, before, "{cut:?}: still linked");
            store.unlink_plan_from_milestone(plan, own).await.unwrap();
            store.close().await.unwrap();
            let store = open(&base).await;
            assert_eq!(
                store.get_milestone_progress(own).await.unwrap(),
                (1, 1, 0, 0)
            );
        } else {
            assert_eq!(
                store.get_milestone_progress(own).await.unwrap(),
                (1, 1, 0, 0),
                "neither edge is left"
            );
        }
    }
}

fn refused<T: std::fmt::Debug>(r: anyhow::Result<T>, word: &str) {
    let err = r.expect_err("this must refuse, not answer without what it could not read");
    assert!(format!("{err:#}").contains(word), "{err:#}");
}

/// An end of a link quarantined at open: the reads of the holder refuse by name. A step refuses
/// the steps alone. The holders without such a link still answer, and nothing is linked to what
/// could not be read.
#[tokio::test]
async fn an_end_that_could_not_be_read_refuses_its_holder() {
    let world = World::new();
    let (release, own, shared) = (world.release.id, world.milestone.id, world.shared.id);

    /// The world, with one property of one node gone: quarantined, and named.
    async fn damaged(
        dir: &Path,
        world: &World,
        label: &str,
        id: Uuid,
        property: &str,
    ) -> ObrainGraphStore {
        let base = dir.join(label);
        let store = open(&base).await;
        world.write(&store).await;
        assert!(store.ecrire_propriete_brute_pour_test(label, id, property, None));
        store.close().await.unwrap();
        let store = open(&base).await;
        let report = store.rapport_d_ouverture();
        let named = |q: &String| q.contains(label) && q.contains(property);
        assert!(report.en_quarantaine.iter().any(named), "{report:?}");
        store
    }
    let dir = tempfile::tempdir().unwrap();

    // A task the release and both milestones include.
    let store = damaged(dir.path(), &world, "Task", world.included.id, "description").await;
    refused(store.get_release_details(release).await, "INCLUDES_TASK");
    refused(store.get_release_tasks(release).await, "INCLUDES_TASK");
    refused(store.get_milestone_details(own).await, "INCLUDES_TASK");
    refused(store.get_milestone_progress(own).await, "INCLUDES_TASK");
    refused(store.get_milestone_steps_batch(own).await, "INCLUDES_TASK");
    refused(
        store.get_workspace_milestone_tasks(shared).await,
        "INCLUDES_TASK",
    );
    refused(
        store
            .get_progress_batch(ProgressKind::Milestone, &[own])
            .await,
        "INCLUDES_TASK",
    );
    refused(
        store.add_task_to_release(release, world.included.id).await,
        "quarantaine",
    );
    // Its plan and its project are partial too; a plan without such a task is whole.
    refused(store.get_project_progress(world.project.id).await, "partie");
    refused(store.get_project_tasks(world.project.id).await, "partie");
    let counts = store
        .get_progress_batch(ProgressKind::Plan, &[world.empty.id])
        .await
        .unwrap();
    assert_eq!(counts[&world.empty.id], TaskCounts::default());

    // A plan that targets both milestones.
    let store = damaged(dir.path(), &world, "Plan", world.targeting.id, "title").await;
    refused(store.get_milestone_tasks(own).await, "TARGETS_MILESTONE");
    refused(
        store.get_workspace_milestone_progress(shared).await,
        "TARGETS_MILESTONE",
    );
    assert_eq!(store.get_release_tasks(release).await.unwrap().len(), 1);
    refused(
        store.link_plan_to_milestone(world.targeting.id, own).await,
        "quarantaine",
    );
    let lists = |project: Option<Uuid>, slug: Option<String>| {
        let store = &store;
        async move {
            let (none, any) = (None, None);
            let plans = store
                .list_plans_filtered(
                    project,
                    slug.as_deref(),
                    none.clone(),
                    any,
                    any,
                    None,
                    10,
                    0,
                    None,
                    "asc",
                )
                .await
                .map(|(plans, _)| plans.len());
            let tasks = store
                .list_all_tasks_filtered(
                    None,
                    project,
                    slug.as_deref(),
                    none,
                    any,
                    any,
                    None,
                    None,
                    10,
                    0,
                    None,
                    "asc",
                )
                .await
                .map(|(tasks, _)| tasks.len());
            [plans, tasks]
        }
    };
    for list in lists(Some(world.project.id), None).await {
        refused(list, "quarantaine");
    }
    for list in lists(None, Some(world.workspace.slug.clone())).await {
        refused(list, "quarantaine");
    }
    for list in lists(None, None).await {
        refused(list, "quarantaine");
    }
    let elsewhere = ProjectNode {
        id: Uuid::new_v4(),
        name: "elsewhere".into(),
        slug: "elsewhere".into(),
        ..world.project.clone()
    };
    store.create_project(&elsewhere).await.unwrap();
    for list in lists(Some(elsewhere.id), None).await {
        assert_eq!(list.unwrap(), 0, "a project without an unreadable plan");
    }

    // A step of a task the milestones include.
    let store = damaged(dir.path(), &world, "Step", world.step.id, "description").await;
    refused(store.get_milestone_steps_batch(own).await, "partie");
    refused(store.get_workspace_milestone_steps(shared).await, "partie");
    assert_eq!(
        store.get_milestone_progress(own).await.unwrap(),
        (2, 1, 0, 1)
    );

    // The holders themselves: not « none », as for an id the base never had.
    let store = damaged(dir.path(), &world, "Release", release, "status").await;
    refused(store.get_release_details(release).await, "quarantaine");
    refused(store.get_release_tasks(release).await, "quarantaine");
    refused(
        store.add_task_to_release(release, world.free.id).await,
        "quarantaine",
    );
    let unknown = Uuid::new_v4();
    assert!(store.get_release_details(unknown).await.unwrap().is_none());
    store
        .add_task_to_release(unknown, world.free.id)
        .await
        .unwrap();
    let store = damaged(dir.path(), &world, "Milestone", own, "status").await;
    refused(store.get_milestone_progress(own).await, "quarantaine");
    refused(
        store
            .get_progress_batch(ProgressKind::Milestone, &[own])
            .await,
        "quarantaine",
    );
    let store = damaged(dir.path(), &world, "WorkspaceMilestone", shared, "title").await;
    refused(
        store.get_workspace_milestone_tasks(shared).await,
        "quarantaine",
    );
    assert_eq!(
        store.get_milestone_progress(own).await.unwrap(),
        (2, 1, 0, 1)
    );
    let store = damaged(dir.path(), &world, "Project", world.project.id, "slug").await;
    refused(
        store.get_project_progress(world.project.id).await,
        "quarantaine",
    );
}

/// A commit whose node could not be read: the release refuses, and nothing links it.
#[tokio::test]
async fn an_unreadable_commit_refuses_its_release() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    {
        let store = open(&base).await;
        world.write(&store).await;
        store.close().await.unwrap();
    }
    let hash = world.commit.hash.clone();
    write_foreign(&base, move |db| {
        let commit = node_of(db, "Commit", "hash", &hash);
        db.set_node_property(commit, "timestamp", Value::from("not a date"));
    })
    .await;
    let store = open(&base).await;
    let release = world.release.id;
    refused(store.get_release_details(release).await, "INCLUDES_COMMIT");
    refused(
        store
            .add_commit_to_release(release, &world.commit.hash)
            .await,
        "réservé",
    );
    refused(
        store
            .remove_commit_from_release(release, &world.commit.hash)
            .await,
        "réservé",
    );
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
    let (release, own, shared) = (world.release.id, world.milestone.id, world.shared.id);

    store.delete_task(world.included.id).await.unwrap();
    store
        .create_task(world.other.id, &world.included)
        .await
        .unwrap();
    store.delete_commit(&world.commit.hash).await.unwrap();
    store.create_commit(&world.commit).await.unwrap();
    store.delete_plan(world.empty.id).await.unwrap();
    store.create_plan(&world.empty).await.unwrap();
    store
        .create_task(world.empty.id, &a_task("new", TaskStatus::Blocked, 9))
        .await
        .unwrap();
    let check = |store: ObrainGraphStore| async move {
        let (_, tasks, commits) = store.get_release_details(release).await.unwrap().unwrap();
        assert!(tasks.is_empty() && commits.is_empty());
        // The plan that still targets both.
        for progress in [
            store.get_milestone_progress(own).await.unwrap(),
            store
                .get_workspace_milestone_progress(shared)
                .await
                .unwrap(),
        ] {
            assert_eq!(progress, (1, 0, 0, 1));
        }
        store
    };
    let store = check(store).await;
    store.close().await.unwrap();
    let store = check(open(&base).await).await;

    // The holders, then: they come back empty.
    store.delete_milestone(own).await.unwrap();
    store.create_milestone(&world.milestone).await.unwrap();
    store.delete_workspace_milestone(shared).await.unwrap();
    store
        .create_workspace_milestone(&world.shared)
        .await
        .unwrap();
    store
        .add_task_to_release(release, world.free.id)
        .await
        .unwrap();
    store.delete_release(release).await.unwrap();
    store.create_release(&world.release).await.unwrap();
    for _ in 0..2 {
        assert!(store.get_release_tasks(release).await.unwrap().is_empty());
        assert!(store.get_milestone_tasks(own).await.unwrap().is_empty());
        assert!(store
            .get_workspace_milestone_tasks(shared)
            .await
            .unwrap()
            .is_empty());
    }
    // Linked again, the same pair is one link.
    store
        .link_plan_to_milestone(world.targeting.id, own)
        .await
        .unwrap();
    assert_eq!(
        store.get_milestone_progress(own).await.unwrap(),
        (1, 0, 0, 1)
    );
}

/// The graph of a project draws a plan to each project milestone it targets, once, and to no
/// workspace milestone. A target that could not be read refuses the graph.
#[tokio::test]
async fn the_project_graph_draws_the_milestones_its_plans_target() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let elsewhere = ProjectNode {
        id: Uuid::new_v4(),
        name: "elsewhere".into(),
        slug: "elsewhere".into(),
        ..world.project.clone()
    };
    let abroad = MilestoneNode {
        id: Uuid::new_v4(),
        project_id: elsewhere.id,
        ..world.milestone.clone()
    };
    let store = open(&base).await;
    world.write(&store).await;
    store.create_project(&elsewhere).await.unwrap();
    store.create_milestone(&abroad).await.unwrap();
    store
        .link_plan_to_milestone(world.other.id, abroad.id)
        .await
        .unwrap();
    let (_, edges) = store
        .get_pm_graph_data(world.project.id, 100)
        .await
        .unwrap();
    let mut drawn: Vec<(String, String)> = edges
        .into_iter()
        .filter(|e| e.rel_type == "TARGETS_MILESTONE")
        .map(|e| (e.source, e.target))
        .collect();
    drawn.sort();
    let mut wanted = [
        (world.targeting.id, world.milestone.id),
        (world.empty.id, world.milestone.id),
        (world.other.id, abroad.id),
    ]
    .map(|(plan, milestone)| (plan.to_string(), milestone.to_string()));
    wanted.sort();
    assert_eq!(drawn, wanted);

    assert!(store.ecrire_propriete_brute_pour_test("Milestone", abroad.id, "title", None));
    store.close().await.unwrap();
    let store = open(&base).await;
    refused(
        store.get_pm_graph_data(world.project.id, 100).await,
        "TARGETS_MILESTONE",
    );
}

/// A status of a milestone stored in the other spelling (a migrated base) passes the filters
/// under both.
#[tokio::test]
async fn a_status_in_the_other_spelling_passes_the_filters() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    {
        let store = open(&base).await;
        world.write(&store).await;
        assert!(store.ecrire_propriete_brute_pour_test(
            "WorkspaceMilestone",
            world.shared.id,
            "status",
            Some(ValeurBrute::Texte("InProgress"))
        ));
        store.close().await.unwrap();
    }
    let store = open(&base).await;
    for spelling in ["in_progress", "InProgress"] {
        assert_eq!(
            store
                .count_all_workspace_milestones(None, Some(spelling))
                .await
                .unwrap(),
            1,
            "{spelling}"
        );
    }
    assert_eq!(
        store
            .count_all_workspace_milestones(None, Some("open"))
            .await
            .unwrap(),
        0
    );
}

/// A task without `updated_at` (a migrated base) sorts after every date, as a null of Neo4j:
/// last when ascending, first when descending.
#[tokio::test]
async fn a_task_never_updated_sorts_after_every_date() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    {
        let store = open(&base).await;
        world.write(&store).await;
        assert!(store.ecrire_propriete_brute_pour_test(
            "Task",
            world.planned.id,
            "updated_at",
            None
        ));
        store.close().await.unwrap();
    }
    let store = open(&base).await;
    let (planned, included, free) = (world.planned.id, world.included.id, world.free.id);
    for (order, expected) in [
        ("asc", [included, free, planned]),
        ("desc", [planned, free, included]),
    ] {
        let (tasks, _) = store
            .list_all_tasks_filtered(
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                10,
                0,
                Some("updated_at"),
                order,
            )
            .await
            .unwrap();
        let ids: Vec<Uuid> = tasks.iter().map(|t| t.task.id).collect();
        assert_eq!(ids, expected, "{order}");
    }
}

/// What is taken away does not come back with the next opening; cut before it is, it is still there, and goes when it is
/// asked again.
#[tokio::test]
async fn a_link_that_is_taken_away_stays_away_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let store = open(&base).await;
    let world = common::hand_links::World::new(&store).await;
    let bare = world.seen(&store).await;
    let links = [world.links(0), world.links(1)].concat();
    for link in &links {
        world.set(&store, link).await;
    }
    let linked = world.seen(&store).await;
    drop(store);

    let mut store = open(&base).await;
    assert_eq!(world.seen(&store).await, linked);
    for link in &links {
        store.interrompre_au_prochain(Interruption::AvantEtape(1));
        assert!(store.unlink(link).await.is_err(), "{link:?} is cut");
        drop(store);
        store = open(&base).await;
        let before = world.seen(&store).await;
        assert!(store.unlink(link).await.unwrap(), "{link:?} was there");
        assert_ne!(world.seen(&store).await, before, "{link:?}");
    }
    assert_eq!(world.seen(&store).await, bare);
    drop(store);

    let store = open(&base).await;
    let report = store.rapport_d_ouverture();
    assert!(report.en_quarantaine.is_empty(), "{report:?}");
    assert_eq!(world.seen(&store).await, bare);
    for link in &links {
        assert!(!store.unlink(link).await.unwrap(), "{link:?} is gone");
    }
}

/// A component that changes project is in one at least, wherever it is cut; asked again, it is in the new one only.
#[tokio::test]
async fn a_component_cut_while_it_changes_project_is_not_lost() {
    // Before the first write, it is where it was; before the second, in both.
    for (cut, held) in [(1, 1), (2, 2)] {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = open(&base).await;
        let world = common::hand_links::World::new(&store).await;
        let ([former, new], component) = (world.projects, world.components[0]);
        store
            .map_component_to_project(component, former)
            .await
            .unwrap();
        store.interrompre_au_prochain(Interruption::AvantEtape(cut));
        let moved = store.map_component_to_project(component, new).await;
        assert!(moved.is_err(), "cut before write {cut}");
        drop(store);

        let mut store = open(&base).await;
        let named = |of: Vec<(ComponentNode, Option<String>, Vec<ComponentDependency>)>| {
            let its = of.into_iter().filter(|(it, _, _)| it.id == component);
            its.filter_map(|(_, project, _)| project)
                .collect::<Vec<_>>()
        };
        let seen = store.get_workspace_topology(world.workspace).await;
        assert_eq!(named(seen.unwrap()).len(), held, "cut before write {cut}");
        store
            .map_component_to_project(component, new)
            .await
            .unwrap();
        let its = store.get_project(new).await.unwrap().unwrap().name;
        for _ in 0..2 {
            let seen = store.get_workspace_topology(world.workspace).await;
            assert_eq!(named(seen.unwrap()), [its.clone()], "cut {cut}");
            drop(store);
            store = open(&base).await;
        }
    }
}
