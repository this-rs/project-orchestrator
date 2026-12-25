//! What a note is linked to, on obrain (`src/obrain/note/ancres.rs`), what the graph of a plan shows
//! of its tasks (`src/obrain/enrichissement.rs`), and the context of a task, which asks for its notes.
//! What only this backend does: a link, the deletion of an end of it, or a pass over the notes, cut
//! at any of its engine writes, is once reopened whole or absent; what could not be read at open
//! refuses by name instead of leaving a hole in an answer.
//!
//! The behaviour shared with Neo4j is in `tests/store_conformance.rs` (`note_link_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use chrono::{Duration, Utc};
use common::linked_entities::{LinkedEntities, KINDS};
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::meilisearch::mock::MockSearchStore;
use project_orchestrator::meilisearch::traits::SearchStore;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::{EntityType, Note, NoteManager, NoteStatus, NoteType};
use project_orchestrator::obrain::{
    etiquettes, Creation, Interruption, NonPorte, ObrainGraphStore, MARQUEUR_PO, SCHEMA_PO,
};
use project_orchestrator::orchestrator::ContextBuilder;
use project_orchestrator::plan::{AgentContext, ContextNote, PlanManager};
use project_orchestrator::protocol::{ProtocolTransition, RuntimeState};
use project_orchestrator::runner::{RunnerState, TriggerSource};
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

/// Closes the store and opens its base again.
async fn reopened(store: ObrainGraphStore, path: &Path) -> ObrainGraphStore {
    store.close().await.unwrap();
    drop(store);
    open(path).await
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

/// The node of `label` whose `key` is this identifier.
fn node_of(db: &ObrainDB, label: &str, key: &str, id: &str) -> NodeId {
    let is = |n: &NodeId| {
        let value = db.get_node(*n).and_then(|n| n.get_property(key).cloned());
        value.is_some_and(|v| v.as_str() == Some(id))
    };
    let mut nodes = etiquettes::noeuds(db, label).into_iter();
    nodes.find(is).expect("the node is on disk")
}

fn refused<T: std::fmt::Debug>(r: anyhow::Result<T>, word: &str) {
    let err = r.expect_err("this must refuse, not answer without what it could not read");
    assert!(format!("{err:#}").contains(word), "{err:#}");
}

fn not_ported<T: std::fmt::Debug>(r: anyhow::Result<T>) -> NonPorte {
    let err = r.expect_err("this must refuse");
    *err.downcast_ref::<NonPorte>()
        .unwrap_or_else(|| panic!("not a refusal by name: {err:#}"))
}

fn a_note(project: Option<Uuid>, content: &str) -> Note {
    Note::new(project, NoteType::Tip, content.into(), "alice".into())
}

/// The kinds of what this note is linked to.
async fn linked(s: &ObrainGraphStore, note: Uuid) -> Vec<String> {
    let anchors = s.get_note_anchors(note).await.unwrap();
    anchors.iter().map(|a| a.entity_type.to_string()).collect()
}

/// A base with one entity of every kind, and three notes linked to each of them.
struct World {
    e: LinkedEntities,
    notes: [Note; 3],
}

impl World {
    fn new() -> Self {
        let e = LinkedEntities::new("note-links");
        let project = Some(e.project.id);
        let notes = ["one", "two", "three"].map(|content| a_note(project, content));
        Self { e, notes }
    }

    /// A transition of the protocol, from its state to the same one.
    fn again(&self) -> ProtocolTransition {
        let state = self.e.state.id;
        ProtocolTransition::new(self.e.protocol.id, state, state, "again")
    }

    async fn write(&self, s: &ObrainGraphStore) {
        self.e.create(s).await;
        for note in &self.notes {
            s.create_note(note).await.unwrap();
            for kind in &KINDS {
                assert!(self.link(s, note, kind).await.unwrap(), "{kind}");
            }
        }
    }

    async fn link(
        &self,
        s: &ObrainGraphStore,
        note: &Note,
        kind: &EntityType,
    ) -> anyhow::Result<bool> {
        let id = self.e.id(kind);
        s.link_note_to_entity(note.id, kind, &id, Some("sig"), Some("body"))
            .await
    }

    /// How many notes each kind of entity has, for those that are still there.
    async fn seen(&self, s: &ObrainGraphStore) -> Vec<(String, usize)> {
        let mut seen = vec![];
        for kind in &KINDS {
            let notes = s.get_notes_for_entity(kind, &self.e.id(kind)).await;
            seen.push((kind.to_string(), notes.unwrap().len()));
        }
        seen
    }
}

/// The links, their hashes and their dates are what they were. One drawn again without hashes has
/// none.
#[tokio::test]
async fn the_links_of_a_note_survive_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = open(&base).await;
    let w = World::new();
    w.write(&s).await;
    let step = w.e.id(&EntityType::Step);
    s.link_note_to_entity(w.notes[0].id, &EntityType::Step, &step, None, None)
        .await
        .unwrap();
    let anchors = |v: Vec<project_orchestrator::notes::NoteAnchor>| {
        v.into_iter()
            .map(|a| {
                let hashes = (a.signature_hash, a.body_hash);
                (
                    a.entity_type.to_string(),
                    a.entity_id,
                    hashes,
                    a.last_verified,
                )
            })
            .collect::<Vec<_>>()
    };
    let before = anchors(s.get_note_anchors(w.notes[0].id).await.unwrap());
    assert_eq!(before.len(), KINDS.len());
    let bare = before
        .iter()
        .filter(|(_, _, hashes, _)| *hashes == (None, None));
    assert_eq!(bare.map(|a| a.0.as_str()).collect::<Vec<_>>(), ["step"]);
    let seen = w.seen(&s).await;
    assert!(seen.iter().all(|(_, n)| *n == 3), "{seen:?}");

    let s = reopened(s, &base).await;
    assert!(s.rapport_d_ouverture().en_quarantaine.is_empty());
    let after = anchors(s.get_note_anchors(w.notes[0].id).await.unwrap());
    assert_eq!(after, before);
    assert_eq!(w.seen(&s).await, seen);
}

/// A link cut at any of its engine writes is, once reopened, whole or absent: never an edge
/// without its hashes. A link drawn again keeps its edge, and has the old hashes or the new.
#[tokio::test]
async fn a_link_cut_at_any_engine_write_is_whole_or_absent() {
    let mut cuts = 0;
    for again in [false, true] {
        for k in 1.. {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().join("base");
            let s = open(&base).await;
            let e = LinkedEntities::new("cut");
            e.create(&s).await;
            let note = a_note(None, "n");
            s.create_note(&note).await.unwrap();
            let task = (EntityType::Task, e.id(&EntityType::Task));
            let link = |hash: &'static str| {
                s.link_note_to_entity(note.id, &task.0, &task.1, Some(hash), Some(hash))
            };
            if again {
                link("old").await.unwrap();
            }
            s.interrompre_au_prochain(Interruption::AvantEtape(k));
            if link("new").await.is_ok() {
                break;
            }
            cuts += 1;
            // The base says it is indeterminate until it is opened again.
            if k > 1 {
                assert!(s.get_note_anchors(note.id).await.is_err(), "{again} {k}");
            }
            let s = reopened(s, &base).await;
            assert!(s.rapport_d_ouverture().en_quarantaine.is_empty());
            let anchors = s.get_note_anchors(note.id).await.unwrap();
            let hashes: Vec<_> = anchors
                .iter()
                .map(|a| (a.signature_hash.as_deref(), a.body_hash.as_deref()))
                .collect();
            let before = if again {
                vec![(Some("old"), Some("old"))]
            } else {
                vec![]
            };
            let after = vec![(Some("new"), Some("new"))];
            assert_eq!(hashes, if k == 1 { before } else { after }, "{again} {k}");
            // Opening finished it for good.
            let s = reopened(s, &base).await;
            assert_eq!(s.rapport_d_ouverture().mises_a_jour_achevees, 0);
        }
    }
    // The whole link on the note, the edge, its three properties, the end; no edge to draw again.
    assert_eq!(cuts, 6 + 5);
}

/// The deletion of an entity cut at any of its engine writes: once reopened, the entity is there
/// with every note linked to it, or it is gone, and no note names it.
#[tokio::test]
async fn an_entity_deleted_half_way_keeps_all_its_notes_or_is_gone() {
    for (i, kind) in KINDS.iter().enumerate() {
        let mut gone = 0;
        for k in 1.. {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().join("base");
            let s = open(&base).await;
            let w = World::new();
            w.write(&s).await;
            // What hangs from it is deleted before.
            for before in &KINDS[..i] {
                w.e.delete_one(&s, before).await.unwrap();
            }
            s.interrompre_au_prochain(Interruption::AvantEtape(k));
            if w.e.delete_one(&s, kind).await.is_ok() {
                assert!(k > 2, "{kind}: a node with edges goes in several writes");
                break;
            }
            let s = reopened(s, &base).await;
            assert!(s.rapport_d_ouverture().en_quarantaine.is_empty(), "{kind}");
            let id = w.e.id(kind);
            let notes = s.get_notes_for_entity(kind, &id).await.unwrap().len();
            assert!(notes == 3 || notes == 0, "{kind} cut at {k}: {notes} notes");
            let named = linked(&s, w.notes[0].id).await.contains(&kind.to_string());
            assert_eq!(named, notes == 3, "{kind} cut at {k}");
            gone += usize::from(notes == 0);
            // Its deletion can be asked for again, and the entity created again has no note.
            w.e.delete_one(&s, kind).await.unwrap();
            w.e.create_one(&s, kind).await;
            let again = s.get_notes_for_entity(kind, &id).await.unwrap();
            assert!(again.is_empty(), "{kind} cut at {k}");
        }
        assert!(gone > 0, "{kind}: opening finishes a deletion");
    }
}

/// A transition of a protocol cut in the middle of its deletion is there, or it is gone. Neo4j
/// draws an edge to it from its protocol, that a base written here does not have.
#[tokio::test]
async fn a_transition_deleted_half_way_is_there_or_gone() {
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let s = open(&base).await;
        let w = World::new();
        w.write(&s).await;
        let transition = w.again();
        s.upsert_protocol_transition(&transition).await.unwrap();
        s.close().await.unwrap();
        drop(s);
        let ends = (w.e.id(&EntityType::Protocol), transition.id.to_string());
        on_the_engine(&base, move |db| {
            let protocol = node_of(db, "Protocol", "id", &ends.0);
            let transition = node_of(db, "ProtocolTransition", "id", &ends.1);
            db.create_edge(protocol, transition, "HAS_TRANSITION");
        })
        .await;
        let s = open(&base).await;
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        if s.delete_protocol_transition(transition.id).await.is_ok() {
            assert_eq!(
                k,
                1 + 1 + 1 + 1,
                "the marker, the edge of the protocol, the node"
            );
            break;
        }
        let s = reopened(s, &base).await;
        assert!(s.rapport_d_ouverture().en_quarantaine.is_empty(), "{k}");
        let there = usize::from(k == 1);
        let served = s.get_protocol_transitions(w.e.protocol.id).await.unwrap();
        let on_disk = s.noeuds_de_label_pour_test("ProtocolTransition");
        assert_eq!((served.len(), on_disk), (there, there), "{k}");
        assert_eq!(w.seen(&s).await.len(), KINDS.len());
    }
}

/// A protocol cut in the middle of its deletion goes with its states, its transitions, its runs and
/// what these generated, and with the state and the run that only an edge says to be its own.
#[tokio::test]
async fn a_protocol_deleted_half_way_goes_whole() {
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let s = open(&base).await;
        let w = World::new();
        w.write(&s).await;
        let runtime = RuntimeState::new(w.e.run.id, w.e.state.id, "generated", 0);
        s.create_runtime_state(&runtime).await.unwrap();
        s.upsert_protocol_transition(&w.again()).await.unwrap();
        s.close().await.unwrap();
        drop(s);
        let protocol = w.e.id(&EntityType::Protocol);
        on_the_engine(&base, move |db| {
            let protocol = node_of(db, "Protocol", "id", &protocol);
            for (label, relation) in [
                ("ProtocolState", "HAS_STATE"),
                ("ProtocolRun", "INSTANCE_OF"),
            ] {
                let stray = etiquettes::creer(db, label);
                db.set_node_property(stray, "name", Value::from("stray"));
                match relation {
                    "HAS_STATE" => db.create_edge(protocol, stray, relation),
                    _ => db.create_edge(stray, protocol, relation),
                };
            }
        })
        .await;
        let s = open(&base).await;
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        if w.e.delete_one(&s, &EntityType::Protocol).await.is_ok() {
            assert!(
                k > 12,
                "the run, the state and the protocol have three links each"
            );
            break;
        }
        let s = reopened(s, &base).await;
        let there = k == 1;
        let unread = s.rapport_d_ouverture().en_quarantaine.len();
        assert_eq!(unread, if there { 2 } else { 0 }, "{k}: the two strays");
        let id = w.e.protocol.id;
        assert_eq!(s.get_protocol(id).await.unwrap().is_some(), there, "{k}");
        let states = s.get_protocol_states(id).await.unwrap();
        assert_eq!(states.len(), usize::from(there), "{k}");
        let run = s.get_protocol_run(w.e.run.id).await.unwrap();
        assert_eq!(run.is_some(), there, "{k}");
        for (label, nodes) in [
            ("Protocol", 1),
            ("ProtocolState", 2),
            ("ProtocolTransition", 1),
            ("ProtocolRun", 2),
            ("RuntimeState", 1),
        ] {
            let on_disk = s.noeuds_de_label_pour_test(label);
            assert_eq!(on_disk, if there { nodes } else { 0 }, "{k} {label}");
        }
    }
}

/// An end that opening could not read is not an end that does not exist: it is named, whichever
/// side is asked. So is a link to what this backend does not serve.
#[tokio::test]
async fn what_could_not_be_read_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = open(&base).await;
    let w = World::new();
    w.write(&s).await;
    let free = a_note(Some(w.e.project.id), "free");
    s.create_note(&free).await.unwrap();
    let (lost_note, task) = (w.notes[2].id, w.e.id(&EntityType::Task));
    let (skill, plan) = (w.e.id(&EntityType::Skill), w.e.id(&EntityType::Plan));
    s.unlink_note_from_entity(lost_note, &EntityType::Plan, &plan)
        .await
        .unwrap();
    s.close().await.unwrap();
    drop(s);
    let lost_skill = skill.clone();
    on_the_engine(&base, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        let note = node_of(db, "Note", "id", &lost_note.to_string());
        db.remove_node_property(note, "created_at");
        let skill = node_of(db, "Skill", "id", &lost_skill);
        db.set_node_property(skill, "energy", Value::from("not a number"));
    })
    .await;
    let s = open(&base).await;

    // The note.
    let to_task = |note| s.link_note_to_entity(note, &EntityType::Task, &task, None, None);
    refused(to_task(lost_note).await, "quarantaine");
    refused(s.get_note_anchors(lost_note).await, "quarantaine");
    let from_task = s.unlink_note_from_entity(lost_note, &EntityType::Task, &task);
    refused(from_task.await, "quarantaine");
    // What it is linked to. What it is not linked to answers.
    let of_task = s.get_notes_for_entity(&EntityType::Task, &task).await;
    refused(of_task, "partielle");
    let reached = s.get_propagated_notes(&EntityType::Task, &task, 2, 0.0, None, None, false);
    refused(reached.await, "partielle");
    let ids = [task.clone()];
    refused(s.get_task_enrichment_counts(&ids).await, "partielle");
    refused(s.get_task_enrichment_data(&ids).await, "partielle");
    let of_plan = s.get_notes_for_entity(&EntityType::Plan, &plan).await;
    assert_eq!(of_plan.unwrap().len(), 2);
    // The passes over every note.
    let project = w.e.project.id;
    refused(
        s.anchor_orphan_notes_to_project(project).await,
        "quarantaine",
    );
    refused(s.update_staleness_scores().await, "quarantaine");
    // The entity.
    let to_skill = s.link_note_to_entity(free.id, &EntityType::Skill, &skill, None, None);
    refused(to_skill.await, "quarantaine");
    let of_skill = s.get_notes_for_entity(&EntityType::Skill, &skill).await;
    refused(of_skill, "quarantaine");
    let anchors = not_ported(s.get_note_anchors(w.notes[0].id).await);
    assert_eq!(anchors, NonPorte("NoteStore::get_note_anchors"));
    assert!(linked(&s, free.id).await.is_empty());
}

/// Two edges from a note to one entity, that a migration could write: every read that Neo4j would
/// answer twice refuses, and so does what would write one of the two.
#[tokio::test]
async fn a_link_drawn_twice_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = open(&base).await;
    let w = World::new();
    w.write(&s).await;
    s.close().await.unwrap();
    drop(s);
    let (note, task) = (w.notes[0].id, w.e.id(&EntityType::Task));
    let id = task.clone();
    on_the_engine(&base, move |db| {
        let from = node_of(db, "Note", "id", &note.to_string());
        db.create_edge(from, node_of(db, "Task", "id", &id), "LINKED_TO");
    })
    .await;
    let s = open(&base).await;
    let ids = [task.clone()];
    for (refusal, name) in [
        (
            not_ported(s.get_notes_for_entity(&EntityType::Task, &task).await),
            "NoteStore::get_notes_for_entity",
        ),
        (
            not_ported(
                s.link_note_to_entity(note, &EntityType::Task, &task, None, None)
                    .await,
            ),
            "NoteStore::link_note_to_entity",
        ),
        (
            not_ported(
                s.unlink_note_from_entity(note, &EntityType::Task, &task)
                    .await,
            ),
            "NoteStore::unlink_note_from_entity",
        ),
        (
            not_ported(s.get_note_anchors(note).await),
            "NoteStore::get_note_anchors",
        ),
        (
            not_ported(s.get_task_enrichment_counts(&ids).await),
            "PlanStore::get_task_enrichment_counts",
        ),
        (
            not_ported(s.get_task_enrichment_data(&ids).await),
            "PlanStore::get_task_enrichment_data",
        ),
    ] {
        assert_eq!(refusal, NonPorte(name));
    }
    // The other notes of the task, and the other entities of the note, are not concerned.
    assert_eq!(linked(&s, w.notes[1].id).await.len(), KINDS.len());
    let step = w.e.id(&EntityType::Step);
    let of_step = s.get_notes_for_entity(&EntityType::Step, &step).await;
    assert_eq!(of_step.unwrap().len(), 3);
}

/// A run is named by its `run_id`: the note is linked to it, where the Neo4j queries look for an
/// `id` and link nothing.
#[tokio::test]
async fn a_note_links_to_a_run_of_a_plan() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = open(&base).await;
    let e = LinkedEntities::new("run");
    e.create(&s).await;
    let note = a_note(None, "n");
    s.create_note(&note).await.unwrap();
    let run = RunnerState::new(Uuid::new_v4(), e.plan.id, 1, TriggerSource::Manual);
    s.create_plan_run(&run).await.unwrap();
    let id = run.run_id.to_string();
    s.link_note_to_entity(note.id, &EntityType::PlanRun, &id, None, None)
        .await
        .unwrap();
    let s = reopened(s, &base).await;
    let anchors = s.get_note_anchors(note.id).await.unwrap();
    assert_eq!(
        (anchors[0].entity_type.clone(), &anchors[0].entity_id),
        (EntityType::PlanRun, &id)
    );
    let of_run = s.get_notes_for_entity(&EntityType::PlanRun, &id).await;
    assert_eq!(of_run.unwrap().len(), 1);
}

/// A commit is named by its hash in what reaches it.
#[tokio::test]
async fn a_note_reaches_a_commit_under_its_hash() {
    let dir = tempfile::tempdir().unwrap();
    let s = open(&dir.path().join("base")).await;
    let w = World::new();
    w.write(&s).await;
    let hash = w.e.id(&EntityType::Commit);
    let reached = s
        .get_propagated_notes(&EntityType::Commit, &hash, 2, 0.0, None, None, false)
        .await
        .unwrap();
    assert_eq!(reached.len(), 3);
    assert_eq!(reached[0].source_entity, hash);
}

/// A relation that leads to nothing gives the notes of the entity itself. The walk across projects is
/// not ported.
#[tokio::test]
async fn a_walk_that_leads_nowhere_gives_the_notes_of_the_entity() {
    let dir = tempfile::tempdir().unwrap();
    let s = open(&dir.path().join("base")).await;
    let w = World::new();
    w.write(&s).await;
    let asked = |kind: EntityType, relations: &'static [&'static str], widen: bool| {
        let relations: Vec<String> = relations.iter().map(|r| r.to_string()).collect();
        let (id, project, s) = (w.e.id(&kind), w.e.project.id, &s);
        async move {
            let relations = Some(relations.as_slice());
            s.get_propagated_notes(&kind, &id, 2, 0.0, relations, Some(project), widen)
                .await
        }
    };
    for (kind, relations) in [
        (EntityType::Task, &["AFFECTS"][..]),
        (EntityType::Note, &["synapse"][..]),
        (EntityType::Decision, &["CONTAINS", "SYNAPSE"][..]),
    ] {
        let own = asked(kind.clone(), relations, false).await;
        assert_eq!(own.unwrap().len(), 3, "{kind}");
    }
    let widened = not_ported(asked(EntityType::Task, &[], true).await);
    assert_eq!(widened, NonPorte("NoteStore::get_propagated_notes"));
    for relations in [
        &["SYNAPSE"][..],
        &["CONTAINS", "TOUCHES"],
        &["unknown"],
        &[],
    ] {
        let served = asked(EntityType::Task, relations, false).await;
        assert_eq!(served.unwrap().len(), 3, "{relations:?}");
    }
}

/// The notes grow old, and the pass that says so is cut at any of its engine writes: a note is
/// never left with the score of a stale one and still active, for no later pass would see it.
#[tokio::test]
async fn the_staleness_pass_cut_anywhere_leaves_no_note_half_way() {
    let confirmed = |note_type: NoteType, days: i64| {
        let content = format!("{note_type}, confirmed {days} days ago");
        let mut note = Note::new(None, note_type, content, "alice".into());
        note.last_confirmed_at = Some(Utc::now() - Duration::days(days));
        note
    };
    let faded = |days: f64, over: f64| 1.0 - (-days / over).exp();
    // The pass is for the active notes that are not assertions: these two keep their score.
    let mut assertion = confirmed(NoteType::Assertion, 100);
    assertion.staleness_score = 0.5;
    let mut review = confirmed(NoteType::Context, 100);
    review.status = NoteStatus::NeedsReview;
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let s = open(&base).await;
        let rows = [
            (confirmed(NoteType::Tip, 0), 0.0, NoteStatus::Active),
            (
                confirmed(NoteType::Tip, 100),
                faded(100.0, 90.0),
                NoteStatus::Active,
            ),
            (
                confirmed(NoteType::Context, 100),
                faded(100.0, 30.0),
                NoteStatus::Stale,
            ),
            (assertion.clone(), 0.5, NoteStatus::Active),
            (review.clone(), 0.0, NoteStatus::NeedsReview),
        ];
        for (note, _, _) in &rows {
            s.create_note(note).await.unwrap();
        }
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let pass = s.update_staleness_scores().await;
        let done = pass.is_ok();
        let s = if let Ok(updated) = pass {
            assert_eq!(
                updated, 2,
                "the note of today and the assertion do not move"
            );
            s
        } else {
            let s = reopened(s, &base).await;
            for (note, _, _) in &rows {
                let seen = s.get_note(note.id).await.unwrap().unwrap();
                let stale = seen.staleness_score > 0.8;
                assert_eq!(stale, seen.status == NoteStatus::Stale, "{k}");
            }
            s.update_staleness_scores().await.unwrap();
            s
        };
        for (note, score, status) in &rows {
            let seen = s.get_note(note.id).await.unwrap().unwrap();
            assert!(
                (seen.staleness_score - score).abs() < 0.02,
                "{k} {}: {}",
                note.content,
                seen.staleness_score
            );
            assert_eq!(seen.status, *status, "{k} {}", note.content);
        }
        assert_eq!(s.update_staleness_scores().await.unwrap(), 0);
        if done {
            // The score of the first, and four writes under the marker for the second.
            assert_eq!(k, 1 + 4 + 1);
            break;
        }
    }
}

/// A pass over the orphan notes cut anywhere: each note is linked whole or not at all, and the
/// next pass takes the others. Its links say that they are its own.
#[tokio::test]
async fn the_orphan_pass_cut_anywhere_is_taken_up_by_the_next() {
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let s = open(&base).await;
        let e = LinkedEntities::new("orphans");
        s.create_project(&e.project).await.unwrap();
        let notes = ["one", "two"].map(|content| a_note(Some(e.project.id), content));
        for note in &notes {
            s.create_note(note).await.unwrap();
        }
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        if s.anchor_orphan_notes_to_project(e.project.id).await.is_ok() {
            assert_eq!(k, 2 * 6 + 1);
            s.close().await.unwrap();
            drop(s);
            let ids = notes.each_ref().map(|n| n.id.to_string());
            on_the_engine(&base, move |db| {
                for id in ids {
                    let note = node_of(db, "Note", "id", &id);
                    let links = db.store().edges_from(note, Direction::Outgoing).into_iter();
                    let links: Vec<_> = links.filter_map(|(_, e)| db.get_edge(e)).collect();
                    assert_eq!(links.len(), 1);
                    let said = |key: &str| links[0].get_property(key).cloned();
                    assert_eq!(said("propagated"), Some(Value::from(true)));
                    let source = Some(Value::from("project_fallback"));
                    assert_eq!(said("propagation_source"), source);
                }
            })
            .await;
            break;
        }
        let s = reopened(s, &base).await;
        let mut held = 0;
        for note in &notes {
            held += linked(&s, note.id).await.len();
        }
        // The first is linked as soon as its first write is made, the second after six more.
        assert_eq!(held, (k > 1) as usize + (k > 7) as usize, "{k}");
        let left = s.anchor_orphan_notes_to_project(e.project.id).await;
        assert_eq!(left.unwrap(), 2 - held, "{k}");
        for note in &notes {
            assert_eq!(linked(&s, note.id).await, ["project"], "{k}");
        }
    }
}

/// A note written by an agent is given to it: its author is a node, and the edge is drawn at the
/// write. An author this store does not know does not hold the note back.
#[tokio::test]
async fn a_note_written_by_an_agent_is_given_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = open(&base).await;
    let root = s.agent_identity_namespace().await.unwrap();
    let by = |agent: Uuid| Note::new(None, NoteType::Tip, "n".into(), format!("agent:{agent}"));
    let (own, foreign) = (by(root), by(Uuid::new_v4()));
    for note in [&own, &foreign] {
        s.create_note(note).await.unwrap();
        assert!(s.get_note(note.id).await.unwrap().is_some());
    }
    // Drawn already: linking again draws nothing.
    assert!(!s.link_agent_authored(root, own.id).await.unwrap());
    s.close().await.unwrap();
    drop(s);
    on_the_engine(&base, move |db| {
        let authored = |note: Uuid| {
            let node = node_of(db, "Note", "id", &note.to_string());
            let edges = db.store().edges_from(node, Direction::Incoming).into_iter();
            let authored = |(_, e)| db.get_edge(e).is_some_and(|e| &*e.edge_type == "AUTHORED");
            edges.filter(|e| authored(*e)).count()
        };
        assert_eq!((authored(own.id), authored(foreign.id)), (1, 0));
    })
    .await;
}

/// What the agent that takes this task is given.
async fn context_of(s: &Arc<ObrainGraphStore>, e: &LinkedEntities) -> anyhow::Result<AgentContext> {
    let graph: Arc<dyn GraphStore> = s.clone();
    let search: Arc<dyn SearchStore> = Arc::new(MockSearchStore::new());
    let plans = Arc::new(PlanManager::new(graph.clone(), search.clone()));
    let notes = Arc::new(NoteManager::new(graph.clone(), search.clone()));
    let builder = ContextBuilder::new(graph, search, plans, notes);
    builder.build_context(e.task.id, e.plan.id).await
}

/// The context of a task is read whole: its steps, what its plan requires, its decisions, the notes
/// of the task and of the plan, each of them once, and the files it is linked to with their notes.
#[tokio::test]
async fn the_context_of_a_task_is_read_on_this_backend() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = Arc::new(open(&base).await);
    let w = World::new();
    w.write(&s).await;
    let decision = DecisionNode {
        id: Uuid::new_v4(),
        ..w.e.decision.clone()
    };
    s.create_decision(w.e.task.id, &decision).await.unwrap();
    let of_plan = a_note(Some(w.e.project.id), "of the plan only");
    s.create_note(&of_plan).await.unwrap();
    w.link(&s, &of_plan, &EntityType::Plan).await.unwrap();
    let file = FileNode {
        path: "/src/lib.rs".into(),
        language: "rust".into(),
        hash: "h".into(),
        last_parsed: Utc::now(),
        project_id: Some(w.e.project.id),
    };
    s.upsert_file(&file).await.unwrap();
    let of_file = a_note(Some(w.e.project.id), "of the file only");
    s.create_note(&of_file).await.unwrap();
    s.link_note_to_entity(of_file.id, &EntityType::File, &file.path, None, None)
        .await
        .unwrap();
    let ids = |notes: &[ContextNote]| -> BTreeSet<Uuid> { notes.iter().map(|n| n.id).collect() };

    let given = context_of(&s, &w.e).await.unwrap();
    assert_eq!(given.task.id, w.e.task.id);
    let steps: Vec<Uuid> = given.steps.iter().map(|x| x.id).collect();
    assert_eq!(steps, [w.e.step.id]);
    let constraints: Vec<Uuid> = given.constraints.iter().map(|x| x.id).collect();
    assert_eq!(constraints, [w.e.constraint.id]);
    let decisions: Vec<Uuid> = given.decisions.iter().map(|x| x.id).collect();
    assert_eq!(decisions, [decision.id]);
    let expected: BTreeSet<Uuid> = w.notes.iter().chain([&of_plan]).map(|n| n.id).collect();
    assert_eq!(given.notes.len(), expected.len());
    assert_eq!(ids(&given.notes), expected);

    assert!(given.target_files.is_empty());

    let files = [file.path];
    s.link_task_to_files(w.e.task.id, &files).await.unwrap();
    let given = context_of(&s, &w.e).await.unwrap();
    let [shown] = &given.target_files[..] else {
        panic!("one file: {:?}", given.target_files)
    };
    assert_eq!(shown.path, files[0]);
    assert_eq!(ids(&shown.notes), BTreeSet::from([of_file.id]));
    assert_eq!(ids(&given.notes), expected);
}

/// What could not be read of the sessions started for a task is named, and so is a file that one of
/// them discussed.
#[tokio::test]
async fn the_sessions_of_a_task_that_could_not_be_read_are_named() {
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Damage {
        Started,
        Parent,
        Child,
        Discussed,
        Step,
    }
    for damage in [
        Damage::Started,
        Damage::Parent,
        Damage::Child,
        Damage::Discussed,
        Damage::Step,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let s = open(&base).await;
        let e = LinkedEntities::new("sessions");
        e.create(&s).await;
        let sessions = [0, 2, 3, 1].map(|age| ChatSessionNode {
            id: Uuid::new_v4(),
            created_at: e.session.created_at + Duration::seconds(age),
            ..e.session.clone()
        });
        for session in &sessions {
            s.create_chat_session(session).await.unwrap();
        }
        let [parent, started, child, before] = sessions.each_ref().map(|x| x.id.to_string());
        for (from, to, task) in [
            (&started, &parent, Some(e.task.id)),
            (&child, &started, None),
            (&before, &child, Some(e.task.id)),
            (&e.session.id.to_string(), &started, None),
        ] {
            s.create_spawned_by_relation(from, to, "delegate", None, task)
                .await
                .unwrap();
        }
        s.close().await.unwrap();
        drop(s);
        let hurt = match damage {
            Damage::Started | Damage::Discussed => started.clone(),
            Damage::Parent => parent,
            Damage::Child => e.session.id.to_string(),
            Damage::Step => e.id(&EntityType::Step),
        };
        on_the_engine(&base, move |db| {
            if damage == Damage::Step {
                let step = node_of(db, "Step", "id", &hurt);
                db.remove_node_property(step, "description");
                return;
            }
            let session = node_of(db, "ChatSession", "id", &hurt);
            if damage == Damage::Discussed {
                let file = db.create_node(&["File"]);
                db.set_node_property(file, "path", Value::from("/src/lib.rs"));
                db.create_edge(session, file, "DISCUSSED");
            } else {
                db.remove_node_property(session, "cwd");
            }
        })
        .await;
        let s = open(&base).await;
        let ids = [e.id(&EntityType::Task)];
        let data = s.get_task_enrichment_data(&ids).await;
        let counts = s.get_task_enrichment_counts(&ids).await;
        if damage == Damage::Step {
            refused(data, "partielle");
            refused(counts, "partielle");
            continue;
        }
        match damage {
            Damage::Started | Damage::Parent | Damage::Discussed => refused(data, "partielle"),
            // The oldest first; the child that does not read counts for one all the same.
            Damage::Child => {
                let shown = &data.unwrap()[&ids[0]].sessions;
                let shown = shown.iter().map(|x| (&x.session_id, x.child_count));
                assert_eq!(shown.collect::<Vec<_>>(), [(&before, 0), (&started, 2)]);
            }
            Damage::Step => unreachable!(),
        }
        // The counts say nothing of the sessions. Another spelling names no task.
        assert_eq!(counts.unwrap().len(), 1);
        let shouted = [ids[0].to_uppercase()];
        let none = s.get_task_enrichment_counts(&shouted).await.unwrap();
        assert!(none.is_empty() || shouted == ids);
    }
}

/// A workspace that could not be read has notes of its own, that its projects would miss.
#[tokio::test]
async fn an_unreadable_workspace_is_missed_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = open(&base).await;
    let w = World::new();
    w.write(&s).await;
    let (project, workspace) = (w.e.project.id, w.e.workspace.id);
    s.add_project_to_workspace(workspace, project)
        .await
        .unwrap();
    let notes = s.get_workspace_notes_for_project(project, 0.8).await;
    assert_eq!(notes.unwrap().len(), 3);
    s.close().await.unwrap();
    drop(s);
    on_the_engine(&base, move |db| {
        let node = node_of(db, "Workspace", "id", &workspace.to_string());
        db.remove_node_property(node, "name");
    })
    .await;
    let s = open(&base).await;
    let notes = s.get_workspace_notes_for_project(project, 0.8).await;
    refused(notes, "illisible");
}

/// What a base written elsewhere holds: a note linked to a file only is no orphan, and a note that
/// was never confirmed has no age.
#[tokio::test]
async fn a_note_written_elsewhere_is_neither_an_orphan_nor_stale() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = open(&base).await;
    let e = LinkedEntities::new("elsewhere");
    s.create_project(&e.project).await.unwrap();
    let mut note = a_note(Some(e.project.id), "of a file");
    note.created_at = Utc::now() - Duration::days(400);
    s.create_note(&note).await.unwrap();
    s.close().await.unwrap();
    drop(s);
    let id = note.id.to_string();
    on_the_engine(&base, move |db| {
        let node = node_of(db, "Note", "id", &id);
        db.remove_node_property(node, "last_confirmed_at");
        let file = db.create_node(&["File"]);
        db.set_node_property(file, "path", Value::from("/src/lib.rs"));
        db.create_edge(node, file, "LINKED_TO");
    })
    .await;
    let s = open(&base).await;
    // The file does not read: it is all that the report names.
    let report = &s.rapport_d_ouverture().en_quarantaine;
    assert_eq!(report.len(), 1, "{report:?}");
    assert!(report[0].contains("File"), "{report:?}");
    let links = s.get_project_note_entity_links(e.project.id).await;
    refused(links, "incomplète");
    let anchored = s.anchor_orphan_notes_to_project(e.project.id).await;
    assert_eq!(anchored.unwrap(), 0);
    assert_eq!(s.update_staleness_scores().await.unwrap(), 0);
}
