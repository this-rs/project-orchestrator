//! The deletion of a project, on obrain (`src/obrain/suppression.rs`). What only this backend does: cut at any
//! of its engine writes, the next call finishes it and leaves the same base; what the base says after a close
//! is what it said before; and what could not be read refuses, by name, before the first write.
//!
//! The behaviour shared with Neo4j is in `tests/common/project_deletion.rs`.
#![cfg(feature = "obrain-backend")]
mod common;

use std::path::Path;

use common::code_graph::CodeBase;
use common::linked_entities::{LinkedEntities, KINDS};
use common::on_obrain::{hurt, node_of, nothing_unread, open, refused, reopened};
use common::project_deletion::{held, TAKEN};
use obrain_common::types::Value;
use obrain_engine::ObrainDB;
use project_orchestrator::neo4j::models::{MilestoneNode, ProjectNode};
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::{EntityType, Note, NoteStatus, NoteType};
use project_orchestrator::obrain::{etiquettes, Interruption, ObrainGraphStore};
use uuid::Uuid;

/// A project with one entity of each kind, a decision of its task, a note, and the code of another base
/// under its own files.
struct World {
    entities: LinkedEntities,
    code: CodeBase,
    note: Note,
}

impl World {
    async fn write(path: &Path) -> (ObrainGraphStore, Self) {
        let store = open(path).await;
        let mut code = CodeBase::new();
        let entities = LinkedEntities::new("deleted");
        entities.create(&store).await;
        code.project = ProjectNode {
            root_path: code.project.root_path.clone(),
            ..entities.project.clone()
        };
        let root = Some(code.project.root_path.clone());
        let project = entities.project.id;
        store
            .update_project(project, None, None, root, None)
            .await
            .unwrap();
        store.create_project(&code.other).await.unwrap();
        code.parsed().sync(&store).await.unwrap();
        code.parsed_elsewhere().sync(&store).await.unwrap();
        let mut decision = entities.decision.clone();
        decision.id = Uuid::new_v4();
        let task = entities.task.id;
        store
            .link_commit_to_task(&entities.commit.hash, task)
            .await
            .unwrap();
        store.create_decision(task, &decision).await.unwrap();
        let author = "somebody".to_string();
        let note = Note::new(Some(project), NoteType::Tip, "kept".into(), author);
        store.create_note(&note).await.unwrap();
        store
            .link_note_to_entity(note.id, &EntityType::File, &code.engine, None, None)
            .await
            .unwrap();
        let workspace = entities.workspace.id;
        store
            .add_project_to_workspace(workspace, project)
            .await
            .unwrap();
        let world = Self {
            entities,
            code,
            note,
        };
        (store, world)
    }

    async fn delete(&self, store: &ObrainGraphStore) -> anyhow::Result<()> {
        let project = &self.entities.project;
        store.delete_project(project.id, &project.name).await
    }

    /// What can be asked of the base once the project is gone.
    async fn check_gone(&self, store: &ObrainGraphStore) {
        let project = self.entities.project.id;
        assert!(store.get_project(project).await.unwrap().is_none());
        assert_eq!(held(store, &self.entities, &TAKEN).await, []);
        let note = store.get_note(self.note.id).await.unwrap().unwrap();
        assert_eq!((note.status, note.project_id), (NoteStatus::Archived, None));
        assert!(store.get_note_anchors(note.id).await.unwrap().is_empty());
        assert!(store.get_file(&self.code.engine).await.unwrap().is_none());
        let elsewhere = &self.code.elsewhere;
        assert!(store.get_file(elsewhere).await.unwrap().is_some());
        let workspace = self.entities.workspace.id;
        let members = store.list_workspace_projects(workspace).await.unwrap();
        assert!(members.is_empty());
        let workspace = store.get_project_workspace(project).await.unwrap();
        assert!(workspace.is_none());
    }
}

/// How many nodes of each label the base has.
fn labels(db: &ObrainDB) -> Vec<(String, usize)> {
    let labels = db.store().all_labels().into_iter();
    let counted = labels.map(|label| (label.clone(), etiquettes::noeuds(db, &label).len()));
    let mut counted: Vec<_> = counted.filter(|(_, n)| *n > 0).collect();
    counted.sort();
    counted
}

#[tokio::test]
async fn what_a_deletion_leaves_is_what_the_base_says_after_a_close() {
    let dir = tempfile::tempdir().unwrap();
    let (store, world) = World::write(dir.path()).await;
    world.delete(&store).await.unwrap();
    world.check_gone(&store).await;
    let left = store.noeuds_pour_mesure();
    let store = reopened(store, dir.path()).await;
    nothing_unread(&store);
    assert_eq!(store.noeuds_pour_mesure(), left);
    world.check_gone(&store).await;
    // A project of the same slug can be created again.
    let mut again = world.entities.project.clone();
    again.id = Uuid::new_v4();
    store.create_project(&again).await.unwrap();
    // The rest can go, one by one.
    for kind in &KINDS {
        world.entities.delete_one(&store, kind).await.unwrap();
    }
    store.close().await.unwrap();
}

/// Deletes the project of a new world, cut before its k-th engine write: whether it was cut. Once reopened, the
/// project is there with its place, or gone; the next call finishes it, and leaves the base that an uncut one
/// leaves.
async fn cut_before(k: usize, whole: &[(String, usize)]) -> bool {
    let dir = tempfile::tempdir().unwrap();
    let (store, world) = World::write(dir.path()).await;
    store.interrompre_au_prochain(Interruption::AvantEcriture(k));
    let cut = world.delete(&store).await.is_err();
    let store = reopened(store, dir.path()).await;
    nothing_unread(&store);
    let project = store.get_project(world.entities.project.id).await;
    let workspace = world.entities.workspace.id;
    let members = store.list_workspace_projects(workspace).await.unwrap();
    assert_eq!(
        members.len(),
        usize::from(project.unwrap().is_some()),
        "cut at {k}"
    );
    world.delete(&store).await.unwrap();
    world.check_gone(&store).await;
    let expected = whole.to_vec();
    let check = move |db: &ObrainDB| assert_eq!(labels(db), expected, "cut at {k}");
    let store = hurt(store, dir.path(), check).await;
    store.close().await.unwrap();
    cut
}

/// Cut anywhere, the deletion is finished by the next call.
#[tokio::test]
async fn a_deletion_that_is_cut_is_finished_by_the_next() {
    let dir = tempfile::tempdir().unwrap();
    let (store, world) = World::write(dir.path()).await;
    world.delete(&store).await.unwrap();
    let whole = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = whole.clone();
    let store = hurt(store, dir.path(), move |db| {
        *seen.lock().unwrap() = labels(db)
    })
    .await;
    store.close().await.unwrap();
    let whole = whole.lock().unwrap().clone();

    let mut k = 1;
    while cut_before(k, &whole).await {
        k += 1;
    }
    assert!(k > 100, "{k}");
}

/// What is written in a project while it goes keeps it there: the deletion says so, and the next one takes the
/// rest.
#[tokio::test]
async fn what_arrives_meanwhile_keeps_the_project() {
    let dir = tempfile::tempdir().unwrap();
    let (store, world) = World::write(dir.path()).await;
    let over = std::cell::Cell::new(false);
    let delete = async {
        let deleted = world.delete(&store).await;
        over.set(true);
        deleted
    };
    let write = async {
        let mut written = Vec::new();
        while !over.get() {
            let milestone = MilestoneNode {
                id: Uuid::new_v4(),
                ..world.entities.milestone.clone()
            };
            store.create_milestone(&milestone).await.unwrap();
            written.push(milestone.id);
        }
        written
    };
    let (deleted, written) = tokio::join!(delete, write);
    refused(deleted, "pendant sa suppression");
    let project = store.get_project(world.entities.project.id).await;
    assert!(project.unwrap().is_some());
    world.delete(&store).await.unwrap();
    world.check_gone(&store).await;
    for milestone in written {
        assert!(store.get_milestone(milestone).await.unwrap().is_none());
    }
    store.close().await.unwrap();
}

/// A plan that says a project that is gone has no other project: it goes with the one that has it.
#[tokio::test]
async fn a_plan_of_a_project_that_is_gone_is_not_shared() {
    let dir = tempfile::tempdir().unwrap();
    let (store, world) = World::write(dir.path()).await;
    let [project, plan] = [world.entities.project.id, world.entities.plan.id];
    let store = hurt(store, dir.path(), move |db| {
        let project = node_of(db, "Project", "id", &project.to_string());
        let plan = node_of(db, "Plan", "id", &plan.to_string());
        let gone = Value::from(Uuid::new_v4().to_string());
        db.set_node_property(plan, "project_id", gone);
        db.create_edge(project, plan, "HAS_PLAN");
    })
    .await;
    nothing_unread(&store);
    world.delete(&store).await.unwrap();
    world.check_gone(&store).await;
    store.close().await.unwrap();
}

/// Something of the project that opening could not read: the deletion refuses, and takes nothing.
#[tokio::test]
async fn a_project_with_something_unread_is_not_deleted() {
    let unread = [
        ("Milestone", "id", "created_at"),
        ("Commit", "hash", "message"),
        ("Task", "id", "status"),
        ("Note", "id", "content"),
        ("File", "path", "hash"),
    ];
    for (label, key, property) in unread {
        let dir = tempfile::tempdir().unwrap();
        let (store, world) = World::write(dir.path()).await;
        let id = match label {
            "Milestone" => world.entities.milestone.id.to_string(),
            "Commit" => world.entities.commit.hash.clone(),
            "Task" => world.entities.task.id.to_string(),
            "File" => world.code.engine.clone(),
            _ => world.note.id.to_string(),
        };
        let store = hurt(store, dir.path(), move |db| {
            let node = node_of(db, label, key, &id);
            db.remove_node_property(node, property);
        })
        .await;
        let unread = &store.rapport_d_ouverture().en_quarantaine;
        assert!(!unread.is_empty(), "{label}");
        let before = store.noeuds_pour_mesure();
        refused(world.delete(&store).await, "ouverture");
        assert_eq!(store.noeuds_pour_mesure(), before, "{label}");
        let project = store.get_project(world.entities.project.id).await;
        assert!(project.unwrap().is_some());
        store.close().await.unwrap();
    }
}
