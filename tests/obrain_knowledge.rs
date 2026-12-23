//! What the knowledge says of the code, on obrain (`src/obrain/note/`, `src/obrain/decision/effets.rs`,
//! `src/obrain/discussions.rs`, `src/obrain/entites.rs`): what only this backend does. A link, or a pass
//! that draws many, cut at any of its engine writes is once reopened whole or absent; what could not be
//! read at open refuses by name; what is said of a symbol follows it when it moves.
//!
//! The behaviour shared with Neo4j is in `tests/common/knowledge.rs` (`knowledge_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::path::Path;
use std::slice::from_ref;

use chrono::{TimeZone, Utc};
use common::code_graph::{id_of, CodeBase};
use common::knowledge::{a_dated_decision, a_full_note, a_session};
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::{EntityType, Note, PropagatedNote};
use project_orchestrator::obrain::{
    Creation, Interruption, NonPorte, ObrainGraphStore, MARQUEUR_PO, SCHEMA_PO,
};
use uuid::Uuid;

const FILE: EntityType = EntityType::File;
const FUNCTION: EntityType = EntityType::Function;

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

/// Work straight on the base of a store, as a migration would, then opens it again.
async fn hurt(
    store: ObrainGraphStore,
    path: &Path,
    f: impl FnOnce(&ObrainDB) + Send + 'static,
) -> ObrainGraphStore {
    store.close().await.unwrap();
    drop(store);
    let base = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = ObrainDB::open(&base).unwrap();
        f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
    })
    .await
    .unwrap();
    open(path).await
}

/// The node of `label` whose `key` is this identifier.
fn node_of(db: &ObrainDB, label: &str, key: &str, id: &str) -> NodeId {
    let is = |n: &NodeId| {
        let value = db.get_node(*n).and_then(|n| n.get_property(key).cloned());
        value.is_some_and(|v| v.as_str() == Some(id))
    };
    let mut nodes = db.store().nodes_by_label(label).into_iter();
    nodes.find(is).expect("the node is on disk")
}

fn refused<T: std::fmt::Debug>(r: anyhow::Result<T>, word: &str) {
    let err = r.expect_err("this must refuse, not answer without what it could not read");
    assert!(format!("{err:#}").contains(word), "{err:#}");
}

fn nothing_unread(s: &ObrainGraphStore) {
    let report = &s.rapport_d_ouverture().en_quarantaine;
    assert!(report.is_empty(), "{report:?}");
}

async fn written(path: &Path) -> (ObrainGraphStore, CodeBase) {
    let store = open(path).await;
    let base = CodeBase::new();
    base.write(&store).await.unwrap();
    (store, base)
}

async fn link(s: &ObrainGraphStore, note: &Note, kind: EntityType, id: &str) {
    s.link_note_to_entity(note.id, &kind, id, None, None)
        .await
        .unwrap();
}

async fn linked(s: &ObrainGraphStore, note: &Note) -> Vec<String> {
    let anchors = s.get_note_anchors(note.id).await.unwrap();
    let mut linked: Vec<String> = anchors.into_iter().map(|a| a.entity_id).collect();
    linked.sort();
    linked
}

fn said(kind: &str, id: &str) -> (String, String) {
    (kind.to_string(), id.to_string())
}

fn ids(notes: &[Note]) -> Vec<Uuid> {
    let mut ids: Vec<Uuid> = notes.iter().map(|n| n.id).collect();
    ids.sort();
    ids
}

/// What is said of a function follows it to its new lines, and says its new identifier: the notes, the
/// decisions, the conversations. As before a stop, so after.
#[tokio::test]
async fn what_is_said_of_a_symbol_follows_it_when_it_moves() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let start = c.start();
    let was = id_of(&start);
    let note = a_full_note(c.project.id, "of the function");
    s.create_note(&note).await.unwrap();
    link(&s, &note, FUNCTION, &was).await;
    let decision = a_dated_decision("of the function", 1);
    s.create_decision_global(&decision, None).await.unwrap();
    s.add_decision_affects(decision.id, "Function", &was, None)
        .await
        .unwrap();
    let session = a_session(Some(&c.project.slug), "of the function", 1);
    s.create_chat_session(&session).await.unwrap();
    let name = said("Function", &c.name("start"));
    s.add_discussed(session.id, &[name]).await.unwrap();

    let moved = FunctionNode {
        line_start: 162,
        line_end: 170,
        ..start
    };
    s.batch_upsert_functions(from_ref(&moved)).await.unwrap();
    let is = id_of(&moved);
    let mut s = s;
    for _ in 0..2 {
        assert_eq!(linked(&s, &note).await, from_ref(&is));
        let of = |id: String| {
            let s = &s;
            async move { s.get_notes_for_entity(&FUNCTION, &id).await.unwrap().len() }
        };
        assert_eq!((of(was.clone()).await, of(is.clone()).await), (0, 1));
        let affects = s.list_decision_affects(decision.id).await.unwrap();
        assert_eq!(affects[0].entity_id, is);
        let decisions = s.get_decisions_affecting("Function", &is, None).await;
        assert_eq!(decisions.unwrap().len(), 1);
        let entities = s.get_session_entities(session.id, None).await.unwrap();
        assert_eq!(entities[0].entity_id, c.name("start"));
        s = reopened(s, &path).await;
        nothing_unread(&s);
    }
    // Gone from its file, it takes along what was said of it.
    s.delete_file(&c.engine).await.unwrap();
    assert!(linked(&s, &note).await.is_empty());
    assert!(s
        .list_decision_affects(decision.id)
        .await
        .unwrap()
        .is_empty());
    let entities = s.get_session_entities(session.id, None).await;
    assert!(entities.unwrap().is_empty());
}

/// The end of a path that both projects have names the file of the one who says it, when it has one;
/// else both. A conversation that could mean either says neither.
#[tokio::test]
async fn the_end_of_a_path_names_the_files_of_those_who_say_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let end = "src/engine.rs";
    let (one, two) = (c.engine.clone(), c.elsewhere.clone());
    let mut both = vec![one.clone(), two.clone()];
    both.sort();
    let of_one = a_full_note(c.project.id, "one");
    let of_two = a_full_note(c.other.id, "two");
    let of_none = Note {
        project_id: None,
        ..a_full_note(c.project.id, "none")
    };
    for note in [&of_one, &of_two, &of_none] {
        s.create_note(note).await.unwrap();
        link(&s, note, FILE, end).await;
    }
    assert_eq!(linked(&s, &of_one).await, from_ref(&one));
    assert_eq!(linked(&s, &of_two).await, from_ref(&two));
    assert_eq!(linked(&s, &of_none).await, both);
    let of_none_on_one = Note {
        project_id: None,
        ..a_full_note(c.project.id, "none, on one")
    };
    s.create_note(&of_none_on_one).await.unwrap();
    link(&s, &of_none_on_one, FILE, &one).await;
    // Asked by nobody in particular: of every file it names, each note once.
    let named = s.get_notes_for_entity(&FILE, end).await.unwrap();
    let mut all = vec![of_one.id, of_two.id, of_none.id, of_none_on_one.id];
    all.sort();
    assert_eq!(ids(&named), all);
    let reach =
        |scope: Option<Uuid>| s.get_propagated_notes(&FILE, end, 0, 0.0, None, scope, false);
    let mut in_two = vec![of_two.id, of_none.id];
    in_two.sort();
    let reached = reach(Some(c.other.id)).await.unwrap();
    let mut reached: Vec<Uuid> = reached.iter().map(|n| n.note.id).collect();
    reached.sort();
    assert_eq!(
        reached, in_two,
        "the end names the file of the project that asks"
    );
    assert_eq!(reach(None).await.unwrap().len(), 4);
    // Unlinking takes every link that it names.
    s.unlink_note_from_entity(of_none.id, &FILE, end)
        .await
        .unwrap();
    assert!(linked(&s, &of_none).await.is_empty());

    for (project, expected) in [
        (Some(c.project.id), vec![one.clone()]),
        (Some(c.other.id), vec![two.clone()]),
        (None, both.clone()),
    ] {
        let decision = a_dated_decision("d", 1);
        s.create_decision_global(&decision, project).await.unwrap();
        s.add_decision_affects(decision.id, "File", end, None)
            .await
            .unwrap();
        let affects = s.list_decision_affects(decision.id).await.unwrap();
        let affects: Vec<String> = affects.into_iter().map(|a| a.entity_id).collect();
        assert_eq!(affects, expected);
    }

    let workspace = WorkspaceNode {
        id: Uuid::new_v4(),
        name: "w".into(),
        slug: "w".into(),
        description: None,
        created_at: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
        updated_at: None,
        metadata: serde_json::json!({}),
    };
    s.create_workspace(&workspace).await.unwrap();
    s.add_project_to_workspace(workspace.id, c.other.id)
        .await
        .unwrap();
    let mut of_workspace = a_session(None, "of the workspace", 1);
    of_workspace.workspace_slug = Some("w".into());
    for (session, expected) in [
        (a_session(Some(&c.project.slug), "one", 1), Some(&one)),
        (a_session(Some(&c.other.slug), "two", 1), Some(&two)),
        (of_workspace, Some(&two)),
        (a_session(None, "none", 1), None),
    ] {
        s.create_chat_session(&session).await.unwrap();
        // The function as well is the one of the project.
        let named = [said("File", end), said("Function", &c.name("start"))];
        let found = s.add_discussed(session.id, &named).await.unwrap();
        assert_eq!(found, 1 + usize::from(expected.is_some()));
        let entities = s.get_session_entities(session.id, None).await.unwrap();
        let file = entities.iter().find(|e| e.entity_type == "File");
        assert_eq!(file.map(|e| &e.entity_id), expected, "{:?}", session.title);
        if let Some(file) = expected {
            let function = entities.iter().find(|e| e.entity_type == "Function");
            assert_eq!(function.unwrap().file_path.as_ref(), Some(file));
        }
    }
}

/// What a decision affects, cut anywhere: once reopened the link is there with what was said, or it is
/// not there, and saying it again ends the same.
#[tokio::test]
async fn what_a_decision_affects_is_written_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let long = "why ".repeat(5_000);
    for k in 1.. {
        let decision = a_dated_decision("d", k as i64);
        s.create_decision_global(&decision, None).await.unwrap();
        let id = decision.id;
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let drawn = s.add_decision_affects(id, "File", &c.engine, Some(&long));
        if drawn.await.is_ok() {
            assert_eq!(k, 1 + 1 + 2 + 1 + 1, "the marker, the edge, its two words");
            break;
        }
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let affects = s.list_decision_affects(id).await.unwrap();
        assert_eq!(affects.len(), usize::from(k > 1), "{k}");
        for a in &affects {
            assert_eq!(a.impact_description.as_deref(), Some(&*long), "{k}");
        }
        // Another word on the same link, cut as well: the old one, or the new one.
        for j in 1.. {
            let said = format!("again {j}");
            let before = s.list_decision_affects(id).await.unwrap();
            s.interrompre_au_prochain(Interruption::AvantEtape(j));
            let done = s.add_decision_affects(id, "File", &c.engine, Some(&said));
            let done = done.await.is_ok();
            s = reopened(s, &path).await;
            let after = s.list_decision_affects(id).await.unwrap();
            assert!(after.len() <= 1, "{k} {j}");
            let word = |a: &[AffectsRelation]| a.first().and_then(|a| a.impact_description.clone());
            let kept = word(&after) == word(&before) || word(&after) == Some(said);
            assert!(kept, "{k} {j}: {after:?}");
            if done {
                break;
            }
        }
        let removed = s.remove_decision_affects(id, "File", &c.engine).await;
        removed.unwrap();
        assert!(s.list_decision_affects(id).await.unwrap().is_empty());
    }
}

/// What a conversation discussed, cut anywhere: each mention is counted or it is not.
#[tokio::test]
async fn what_a_conversation_discussed_is_written_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let entities = [
        said("File", &c.engine),
        said("Function", &c.name("start")),
        said("File", &c.engine),
    ];
    for k in 1.. {
        let session = a_session(Some(&c.project.slug), "s", k as i64);
        s.create_chat_session(&session).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.add_discussed(session.id, &entities).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let found = s.get_session_entities(session.id, None).await.unwrap();
        assert!(found.iter().all(|e| e.last_mentioned_at.is_some()), "{k}");
        let counts: Vec<i64> = found.iter().map(|e| e.mention_count).collect();
        // Two edges of three words, then one of two, each with its marker.
        let first = 1 + 1 + 3 + 1;
        let expected: &[i64] = match k - 1 {
            0 => &[],
            n if n <= first => &[1],
            n if n <= 2 * first => &[1, 1],
            _ => &[2, 1],
        };
        assert_eq!(counts, expected, "{k}");
        if done {
            assert_eq!(k, 2 * first + 1 + 2 + 1 + 1);
            break;
        }
    }
}

/// A propagation cut anywhere: each link it drew is whole, says where it comes from and leads no
/// further; the next one draws the others.
#[tokio::test]
async fn a_propagation_cut_anywhere_is_taken_up_by_the_next() {
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base");
        let (s, c) = written(&path).await;
        let notes = ["one", "two"].map(|content| a_full_note(c.project.id, content));
        for note in &notes {
            s.create_note(note).await.unwrap();
            link(&s, note, FILE, &c.usage).await;
        }
        // The engine imports the model: a second step, that nothing takes.
        s.create_import_relationship(&c.engine, &c.readme, "readme")
            .await
            .unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let drawn = s.propagate_structural_links(c.project.id).await;
        let done = drawn.is_ok();
        let s = reopened(s, &path).await;
        nothing_unread(&s);
        let mut held = 0;
        for note in &notes {
            held += linked(&s, note).await.len() - 1;
        }
        let steps = 1 + 1 + 4 + 1;
        assert_eq!(held, usize::from(k > 1) + usize::from(k > 1 + steps), "{k}");
        let left = s.propagate_structural_links(c.project.id).await.unwrap();
        assert_eq!(left, 2 - held, "{k}");
        let mut both = vec![c.engine.clone(), c.usage.clone()];
        both.sort();
        for note in &notes {
            assert_eq!(linked(&s, note).await, both, "{k}");
        }
        if done {
            assert_eq!((drawn.unwrap(), k), (2, 2 * steps + 1));
            let note = notes[0].id.to_string();
            let engine = c.engine.clone();
            hurt(s, &path, move |db| {
                let (note, engine) = (
                    node_of(db, "Note", "id", &note),
                    node_of(db, "File", "path", &engine),
                );
                let edges = db.store().edges_from(note, Direction::Outgoing);
                let edge = edges.into_iter().find(|(to, _)| *to == engine).unwrap();
                let edge = db.get_edge(edge.1).unwrap();
                let word = |key: &str| edge.get_property(key).cloned();
                assert_eq!(word("propagated"), Some(Value::from(true)));
                let source = word("propagation_source");
                assert_eq!(source, Some(Value::from("structural")));
                assert_eq!(word("propagation_depth"), Some(Value::from(1_i64)));
            })
            .await;
            break;
        }
    }
}

/// A feature graph gathers the files that it includes, and nothing else of it.
#[tokio::test]
async fn a_note_of_a_feature_graph_is_linked_to_its_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let graph = FeatureGraphNode {
        id: Uuid::new_v4(),
        name: "feature".into(),
        description: None,
        project_id: c.project.id,
        created_at: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
        updated_at: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
        entity_count: None,
        entry_function: None,
        build_depth: None,
        include_relations: None,
    };
    s.create_feature_graph(&graph).await.unwrap();
    let id = graph.id.to_string();
    let (linked_by_someone, asked_for) = (
        a_full_note(c.other.id, "linked"),
        a_full_note(c.project.id, "asked for"),
    );
    for note in [&linked_by_someone, &asked_for] {
        s.create_note(note).await.unwrap();
    }
    link(&s, &linked_by_someone, EntityType::FeatureGraph, &id).await;
    let (node, files, start) = (
        id.clone(),
        [c.engine.clone(), c.usage.clone()],
        id_of(&c.start()),
    );
    let s = hurt(s, &path, move |db| {
        let graph = node_of(db, "FeatureGraph", "id", &node);
        for file in &files {
            db.create_edge(graph, node_of(db, "File", "path", file), "INCLUDES_ENTITY");
        }
        let start = node_of(db, "Function", "id", &start);
        db.create_edge(graph, start, "INCLUDES_ENTITY");
    })
    .await;
    // Whatever the project of the note: the graph is of this one.
    let drawn = s.propagate_high_level_links(c.project.id).await;
    assert_eq!(drawn.unwrap(), 2);
    let expected = [&c.engine, &c.usage, &id].map(String::clone);
    assert_eq!(linked(&s, &linked_by_someone).await, expected);
    let drawn = s.propagate_note_via_feature_graph(asked_for.id, &id).await;
    assert_eq!(drawn.unwrap(), 2);
    assert_eq!(linked(&s, &asked_for).await, expected[..2]);
}

/// What could not be read at open is named wherever it would be missed; what it does not touch answers.
#[tokio::test]
async fn what_could_not_be_read_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let project = c.project.id;
    let [of_usage, of_decision, whole] =
        ["usage", "decision", "whole"].map(|content| a_full_note(project, content));
    for note in [&of_usage, &of_decision, &whole] {
        s.create_note(note).await.unwrap();
    }
    link(&s, &of_usage, FILE, &c.usage).await;
    link(&s, &whole, FILE, &c.readme).await;
    let decision = a_dated_decision("lost", 1);
    s.create_decision_global(&decision, Some(project))
        .await
        .unwrap();
    s.add_decision_affects(decision.id, "File", &c.engine, None)
        .await
        .unwrap();
    link(
        &s,
        &of_decision,
        EntityType::Decision,
        &decision.id.to_string(),
    )
    .await;
    // This one reads; the file that it affects will not.
    let on_model = a_dated_decision("on the model", 2);
    s.create_decision_global(&on_model, Some(project))
        .await
        .unwrap();
    s.add_decision_affects(on_model.id, "File", &c.model, None)
        .await
        .unwrap();
    let [lost, hears] = ["lost", "hears"].map(|title| a_session(Some(&c.project.slug), title, 1));
    for session in [&lost, &hears] {
        s.create_chat_session(session).await.unwrap();
        let file = [said("File", &c.model)];
        s.add_discussed(session.id, &file).await.unwrap();
    }

    let (n, d, lost_id, model) = (
        of_usage.id.to_string(),
        decision.id.to_string(),
        lost.id.to_string(),
        c.model.clone(),
    );
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Note", "id", &n), "created_at");
        db.remove_node_property(node_of(db, "Decision", "id", &d), "rationale");
        db.remove_node_property(node_of(db, "ChatSession", "id", &lost_id), "cwd");
        db.remove_node_property(node_of(db, "File", "path", &model), "language");
    })
    .await;
    assert_eq!(s.rapport_d_ouverture().en_quarantaine.len(), 4);

    // The note.
    refused(s.get_notes_for_entity(&FILE, &c.usage).await, "partielle");
    let reach = |path: &str, relations: &'static [&'static str]| {
        let relations: Vec<String> = relations.iter().map(|r| r.to_string()).collect();
        let (s, path) = (&s, path.to_string());
        async move {
            let relations = Some(relations.as_slice());
            s.get_propagated_notes(&FILE, &path, 2, 0.0, relations, None, false)
                .await
        }
    };
    refused(reach(&c.engine, &[]).await, "partielle");
    let pinged = s.ping_freshness_for_files(from_ref(&c.usage));
    refused(pinged.await, "partielle");
    refused(s.propagate_structural_links(project).await, "quarantaine");
    let of_other = s.propagate_structural_links(c.other.id).await;
    assert_eq!(
        of_other.unwrap(),
        0,
        "that note is linked to none of its files"
    );
    refused(s.propagate_high_level_links(project).await, "quarantaine");
    let of_readme = reach(&c.readme, &[]).await.unwrap();
    assert_eq!(of_readme.len(), 1);

    // The decision, and the note linked to it.
    let entity = c.engine.clone();
    refused(
        s.get_decisions_affecting("File", &entity, None).await,
        "quarantaine",
    );
    refused(
        s.get_decisions_for_entity("File", &entity, 5).await,
        "quarantaine",
    );
    refused(s.list_decision_affects(decision.id).await, "quarantaine");
    refused(s.list_decision_affects(on_model.id).await, "partielle");
    let again = s.add_decision_affects(decision.id, "File", &entity, None);
    refused(again.await, "quarantaine");
    let removed = s.remove_decision_affects(decision.id, "File", &entity);
    refused(removed.await, "quarantaine");
    refused(reach(&c.engine, &["AFFECTS"]).await, "partielle");
    let elsewhere = s.get_decisions_affecting("File", &c.usage, None).await;
    assert!(elsewhere.unwrap().is_empty());

    // The conversation, and the file that another one discussed.
    let file = [said("File", &c.engine)];
    refused(s.add_discussed(lost.id, &file).await, "quarantaine");
    refused(s.get_session_entities(lost.id, None).await, "quarantaine");
    refused(s.get_session_entities(hears.id, None).await, "quarantaine");
    refused(s.get_chat_graph_data(project, 10).await, "quarantaine");
    let end = c.model.trim_start_matches('/').to_string();
    for path in [&c.model, &end] {
        let linked = s.link_note_to_entity(whole.id, &FILE, path, None, None);
        refused(linked.await, "quarantaine");
        let discussed = s.add_discussed(hears.id, &[said("File", path)]).await;
        refused(discussed, "quarantaine");
    }
}

/// Edges that a base written elsewhere drew twice: each is told once, and unsaid with the other.
#[tokio::test]
async fn what_is_said_twice_is_told_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let note = a_full_note(c.project.id, "twice");
    s.create_note(&note).await.unwrap();
    link(&s, &note, FILE, &c.engine).await;
    let decision = a_dated_decision("twice", 1);
    s.create_decision_global(&decision, None).await.unwrap();
    s.add_decision_affects(decision.id, "File", &c.engine, None)
        .await
        .unwrap();
    let session = a_session(Some(&c.project.slug), "twice", 1);
    s.create_chat_session(&session).await.unwrap();
    s.add_discussed(session.id, &[said("File", &c.engine)])
        .await
        .unwrap();
    let engine = c.engine.clone();
    let from = [
        ("Note", note.id, "LINKED_TO"),
        ("Decision", decision.id, "AFFECTS"),
        ("ChatSession", session.id, "DISCUSSED"),
    ];
    let s = hurt(s, &path, move |db| {
        let engine = node_of(db, "File", "path", &engine);
        for (label, id, relation) in from {
            let from = node_of(db, label, "id", &id.to_string());
            db.create_edge(from, engine, relation);
        }
    })
    .await;
    let reached = s.get_propagated_notes(&FILE, &c.engine, 2, 0.0, None, None, false);
    assert_eq!(reached.await.unwrap().len(), 1);
    let affecting = || s.get_decisions_affecting("File", &c.engine, None);
    assert_eq!(affecting().await.unwrap().len(), 1);
    let affects = || s.list_decision_affects(decision.id);
    assert_eq!(affects().await.unwrap().len(), 1);
    let entities = s.get_session_entities(session.id, None).await.unwrap();
    assert_eq!(entities.len(), 1);
    s.remove_decision_affects(decision.id, "File", &c.engine)
        .await
        .unwrap();
    assert!(affects().await.unwrap().is_empty());
    assert!(affecting().await.unwrap().is_empty());
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// Sets the page rank of files, that no method of this backend writes yet.
fn rank(db: &ObrainDB, file: &str, rank: f64) {
    // hors-poser: what the analytics of the code will write.
    let file = node_of(db, "File", "path", file);
    db.set_node_property(file, "pagerank", Value::from(rank));
}

/// The path of a note is the one that is worth the most to it, whatever its length: a longer one of
/// stronger relations, or one through files that count more. Of two that lead to the same file, the one
/// that is the best there is not always the best further on.
#[tokio::test]
async fn a_note_comes_by_the_path_that_is_worth_the_most() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let project = c.project.id;
    let file = |name: &str| FileNode {
        path: format!("{}/{name}", c.project.root_path),
        language: "rust".into(),
        hash: "h".into(),
        last_parsed: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
        project_id: Some(project),
    };
    let files = ["target", "a", "b", "near", "far"].map(file);
    s.batch_upsert_files(&files).await.unwrap();
    let [target, a, b, near, far] = files.map(|f| f.path);
    let imports = [
        (&a, &target),
        (&near, &a),
        (&near, &b),
        (&far, &near),
        // A loop.
        (&target, &far),
        (&a, &near),
    ];
    for (from, to) in imports {
        s.create_import_relationship(from, to, "x").await.unwrap();
    }
    // `b` changes with the target.
    c.commit(&s, 1, &[&[&target, &b], &[&target, &b]])
        .await
        .unwrap();
    s.compute_co_changed(project, None, 2, 100).await.unwrap();
    let [on_b, on_near, on_far] = ["b", "near", "far"].map(|content| a_full_note(project, content));
    for (note, path) in [(&on_b, &b), (&on_near, &near), (&on_far, &far)] {
        s.create_note(note).await.unwrap();
        link(&s, note, FILE, path).await;
    }
    let ranks = (a.clone(), b.clone());
    let s = hurt(s, &path, move |db| {
        rank(db, &ranks.0, 0.0);
        rank(db, &ranks.1, 0.65);
    })
    .await;
    let relations = ["IMPORTS", "CO_CHANGED"].map(str::to_string);
    let reach = |depth: u32| {
        let (s, relations, target) = (&s, &relations, &target);
        async move {
            let relations = Some(&relations[..]);
            let found = s.get_propagated_notes(&FILE, target, depth, 0.0, relations, None, false);
            found.await.unwrap()
        }
    };
    let found = reach(3).await;
    let of = |note: &Note| -> PropagatedNote {
        let mut found = found.iter().filter(|n| n.note.id == note.id);
        let one = found.next().unwrap().clone();
        assert!(found.next().is_none(), "{}: once", note.content);
        one
    };
    // (note, b, target): their ranks are worth 0.05, 0.65, 0.05.
    let (of_b, of_near, of_far) = (of(&on_b), of(&on_near), of(&on_far));
    assert!(close(of_b.relevance_score, 0.6 * (1.0 + 5.0 * 0.25) / 2.0));
    // Through `b`, 0.6 × 2 / 3, more than through `a`, 1 × 1.1875 / 3.
    assert_eq!(
        of_near.propagation_path[1..],
        [near.clone(), b, target.clone()]
    );
    assert!(
        close(of_near.relevance_score, 0.6 * 2.0 / 3.0),
        "{of_near:?}"
    );
    // One step further, through `a`: 1.2 / 4, more than 0.6 × 1.85 / 4.
    let names = [far.clone(), near.clone(), a, target.clone()];
    assert_eq!(of_far.propagation_path[1..], names);
    assert!(close(of_far.relevance_score, 1.2 / 4.0), "{of_far:?}");
    let further = reach(12).await;
    let scores = |found: &[PropagatedNote]| -> Vec<(Uuid, u32)> {
        found.iter().map(|n| (n.note.id, n.distance)).collect()
    };
    assert_eq!(scores(&further), scores(&found), "a loop leads nowhere");

    // A longer path of stronger relations: a conversation about the target is worth half an import.
    let session = a_session(None, "s", 1);
    s.create_chat_session(&session).await.unwrap();
    s.add_discussed(session.id, &[said("File", &target)])
        .await
        .unwrap();
    link(
        &s,
        &on_near,
        EntityType::ChatSession,
        &session.id.to_string(),
    )
    .await;
    let relations = ["DISCUSSED", "IMPORTS"].map(str::to_string);
    let found = s
        .get_propagated_notes(&FILE, &target, 2, 0.0, Some(&relations), None, false)
        .await
        .unwrap();
    let of_near = found.iter().find(|n| n.note.id == on_near.id).unwrap();
    assert_eq!(of_near.distance, 2);
    assert!(close(of_near.relevance_score, 1.1875 / 3.0), "{of_near:?}");
}

/// Twenty notes are told, the most relevant ones, however many are linked to what leads there; of those
/// that are worth the same, the greatest identifiers.
#[tokio::test]
async fn the_best_of_many_notes_are_told() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let mut expected: Vec<(u32, Uuid)> = vec![];
    for n in 0..60_u32 {
        let mut note = a_full_note(c.project.id, "of the project");
        // Three notes of each of twenty energies, one of the three archived.
        note.energy = f64::from(n % 20) / 20.0;
        if n < 20 {
            note.status = project_orchestrator::notes::NoteStatus::Archived;
        } else {
            expected.push((n % 20, note.id));
        }
        s.create_note(&note).await.unwrap();
        link(&s, &note, EntityType::Project, &c.project.id.to_string()).await;
    }
    expected.sort_by(|a, b| b.cmp(a));
    let reach = || s.get_propagated_notes(&FILE, &c.readme, 2, 0.0, None, None, false);
    let told = |found: Vec<PropagatedNote>| -> Vec<Uuid> {
        found.into_iter().map(|n| n.note.id).collect()
    };
    let best: Vec<Uuid> = expected[..20].iter().map(|(_, id)| *id).collect();
    assert_eq!(told(reach().await.unwrap()), best);
    // The least of them becomes the first: its place follows what it is worth.
    let last = expected.last().unwrap().1;
    for _ in 0..4 {
        s.confirm_note(last, "test").await.unwrap();
    }
    s.delete_note(best[0]).await.unwrap();
    let mut now = vec![last];
    now.extend(&best[1..]);
    assert_eq!(told(reach().await.unwrap()), now);
    let s = reopened(s, &path).await;
    let reach = || s.get_propagated_notes(&FILE, &c.readme, 2, 0.0, None, None, false);
    assert_eq!(told(reach().await.unwrap()), now);
    // As many when they come from two places: those of the file itself first.
    let mut of_file = vec![];
    for _ in 0..5 {
        let note = a_full_note(c.project.id, "of the file");
        s.create_note(&note).await.unwrap();
        link(&s, &note, FILE, &c.readme).await;
        of_file.push(note.id);
    }
    of_file.sort_by(|a, b| b.cmp(a));
    of_file.extend(&now[..15]);
    assert_eq!(told(reach().await.unwrap()), of_file);
}

/// Of two files that change together, a note on either reaches the other: one edge says it of both.
#[tokio::test]
async fn a_note_goes_both_ways_between_files_that_change_together() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let together: &[&String] = &[&c.readme, &c.model];
    c.commit(&s, 1, &[together; 2]).await.unwrap();
    s.compute_co_changed(c.project.id, None, 2, 100)
        .await
        .unwrap();
    let relations = ["CO_CHANGED".to_string()];
    for (from, to) in [(&c.readme, &c.model), (&c.model, &c.readme)] {
        let note = a_full_note(c.project.id, from);
        s.create_note(&note).await.unwrap();
        link(&s, &note, FILE, from).await;
        let found = s.get_propagated_notes(&FILE, to, 1, 0.0, Some(&relations), None, false);
        let found: Vec<_> = found.await.unwrap().iter().map(|n| n.note.id).collect();
        assert_eq!(found, [note.id], "from {from}");
        s.delete_note(note.id).await.unwrap();
    }
}

/// A path goes once through a file, whatever that file is worth: a loop through the centre of the graph
/// would else be the best way for every note.
#[tokio::test]
async fn a_path_goes_once_through_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let (target, centre, near) = (&c.readme, &c.model, &c.usage);
    for (from, to) in [(centre, target), (target, centre), (near, target)] {
        s.create_import_relationship(from, to, "x").await.unwrap();
    }
    let note = a_full_note(c.project.id, "near");
    s.create_note(&note).await.unwrap();
    link(&s, &note, FILE, near).await;
    let of_centre = centre.clone();
    let s = hurt(s, &path, move |db| rank(db, &of_centre, 10.0)).await;
    let relations = ["IMPORTS".to_string()];
    let found = s.get_propagated_notes(&FILE, target, 4, 0.0, Some(&relations), None, false);
    let found = found.await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(
        found[0].propagation_path[1..],
        [near.clone(), target.clone()]
    );
}

/// The messages of the conversations are read again, for a base older than what links them to the code.
#[tokio::test]
async fn the_messages_are_read_again() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let [speaks, works] = ["speaks", "works"].map(|t| a_session(Some(&c.project.slug), t, 1));
    let event =
        |session: &ChatSessionNode, seq: i64, kind: &str, content: String| ChatEventRecord {
            id: Uuid::new_v4(),
            session_id: session.id,
            seq,
            event_type: kind.to_string(),
            data: serde_json::json!({ "content": content }).to_string(),
            created_at: Utc.timestamp_opt(1_700_000_000 + seq, 0).unwrap(),
        };
    let start = c.name("start");
    for (session, events) in [
        (
            &speaks,
            vec![
                event(&speaks, 1, "user_message", format!("Look at {}", c.engine)),
                event(&speaks, 2, "assistant_text", format!("It is `fn {start}`.")),
                event(&speaks, 3, "assistant_text", format!("In {} too", c.engine)),
            ],
        ),
        (
            &works,
            vec![event(&works, 1, "tool_use", format!("fn {start}"))],
        ),
    ] {
        s.create_chat_session(session).await.unwrap();
        s.store_chat_events(session.id, events).await.unwrap();
    }
    let (sessions, entities, relations) = s.backfill_discussed().await.unwrap();
    assert_eq!(sessions, 1, "the other one says nothing");
    let found = s.get_session_entities(speaks.id, None).await.unwrap();
    assert_eq!(found.len(), relations);
    assert!(entities >= relations && relations >= 1);
    assert!(found.iter().any(|e| e.entity_id == start), "{found:?}");
    let silent = s.get_session_entities(works.id, None).await.unwrap();
    assert!(silent.is_empty());
}

/// Another spelling of an identifier would make two links of one: refused, wherever one is given.
#[tokio::test]
async fn an_identifier_is_spelled_in_one_way() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let note = a_full_note(c.project.id, "n");
    s.create_note(&note).await.unwrap();
    let decision = a_dated_decision("d", 1);
    s.create_decision_global(&decision, None).await.unwrap();
    let project = EntityType::Project;
    let id = c.project.id.to_string();
    for spelled in [id.to_uppercase(), id.replace('-', "")] {
        let linked = s.link_note_to_entity(note.id, &project, &spelled, None, None);
        refused(linked.await, "non canonique");
        let of_project = s.get_notes_for_entity(&project, &spelled).await;
        refused(of_project, "non canonique");
        let affected = s.add_decision_affects(decision.id, "Project", &spelled, None);
        refused(affected.await, "non canonique");
    }
    link(&s, &note, project, &id).await;
    assert_eq!(linked(&s, &note).await, [id]);
}

/// Between projects, the notes are weighed by what couples them: not on this backend yet, by name.
#[tokio::test]
async fn a_walk_across_projects_refuses_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let scope = Some(c.project.id);
    let across = s.get_propagated_notes(&FILE, &c.engine, 2, 0.0, None, scope, true);
    let refusal = across.await.unwrap_err();
    let refusal = refusal.downcast_ref::<NonPorte>();
    assert_eq!(refusal, Some(&NonPorte("NoteStore::get_propagated_notes")));
    for kind in [
        EntityType::Module,
        EntityType::Process,
        EntityType::Document,
    ] {
        let id = Uuid::new_v4().to_string();
        let notes = s.get_notes_for_entity(&kind, &id).await.unwrap_err();
        let refusal = notes.downcast_ref::<NonPorte>();
        assert_eq!(refusal, Some(&NonPorte("NoteStore::get_notes_for_entity")));
    }
}
