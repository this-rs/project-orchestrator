//! What the vectors tell on obrain (`src/obrain/code/vecteurs.rs`, `note/propagation.rs`, `chat.rs`): what
//! only this backend does. A vector, or a link that it draws, cut at any engine write, is once reopened whole or absent; one that does
//! not read refuses the search that would miss it; a base that comes from Neo4j reads.
//!
//! The behaviour shared with Neo4j is in `tests/common/code_vectors.rs` (`vector_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use common::code_vectors::{a_trace, an_episode, many_files};
use common::knowledge::{a_full_note, a_session};
use common::on_obrain::{hurt, node_of, nothing_unread, refused, reopened, written};
use common::vectors::{close, Around, DIM};
use obrain_common::types::{PropertyKey, Value};
use obrain_core::graph::Direction;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::neo4j::AgentExecutionNode;
use project_orchestrator::notes::{EntityType, Note, NoteStatus};
use project_orchestrator::obrain::Interruption;
use project_orchestrator::runner::{RunnerState, TriggerSource};
use uuid::Uuid;

/// Once reopened, the vectors answer the same; cut before its one write, a vector is not there.
#[tokio::test]
async fn a_vector_is_whole_or_absent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let around = Around::new();
    let (project, name) = (Some(c.project.id), c.run().name);
    let session = a_session(Some(&c.project.slug), "s", 1);
    s.create_chat_session(&session).await.unwrap();
    let episode = an_episode(c.project.id, session.id, Some(around.at(0.7)));

    for kind in ["file", "function", "episode"] {
        for k in 1.. {
            s.interrompre_au_prochain(Interruption::AvantEtape(k));
            let vector = around.at(0.7);
            let done = match kind {
                "file" => s.set_file_embedding(&c.engine, &vector, "m").await.is_ok(),
                "function" => {
                    let given = s.set_function_embedding(&name, &c.usage, &vector, "m");
                    given.await.is_ok()
                }
                _ => s.save_session_episode(&episode).await.is_ok(),
            };
            s = reopened(s, &path).await;
            nothing_unread(&s);
            let question = &around.question;
            let scores: Vec<f64> = match kind {
                "file" => {
                    let found = s.vector_search_files(question, 5, project).await;
                    found.unwrap().into_iter().map(|(_, s)| s).collect()
                }
                "function" => {
                    let found = s.vector_search_functions(question, 5, project).await;
                    found.unwrap().into_iter().map(|(.., s)| s).collect()
                }
                _ => {
                    let found = s.search_episodes_by_embedding(c.project.id, question, 5);
                    found.await.unwrap().into_iter().map(|(_, s)| s).collect()
                }
            };
            assert_eq!(scores.len(), usize::from(done), "{kind} {k}");
            assert!(scores.iter().all(|s| close(*s, 0.7)));
            if done {
                break;
            }
        }
    }
}

/// The links that the vectors draw, cut anywhere: each one is whole or absent, and asked again, the rest
/// is drawn. Each says how near the two were.
#[tokio::test]
async fn a_link_that_vectors_draw_is_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let around = Around::new();
    let given = s.set_file_embedding(&c.engine, &around.question, "m").await;
    given.unwrap();
    let notes = ["one", "two"].map(|n| a_full_note(c.project.id, n));
    for note in &notes {
        s.create_note(note).await.unwrap();
        let given = s.set_note_embedding(note.id, &around.at(0.8), "m").await;
        given.unwrap();
    }
    let mut seen = std::collections::BTreeSet::new();
    for k in 1.. {
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let drawn = s.propagate_semantic_links(c.project.id, 0.85).await;
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let found = s.get_notes_for_entity(&EntityType::File, &c.engine);
        let found = found.await.unwrap().len();
        seen.insert(found);
        if let Ok(drawn) = drawn {
            assert_eq!((found, drawn), (2, 0));
            break;
        }
        assert!(k < 30, "it ends");
    }
    assert!(seen.contains(&1), "one, then the other: {seen:?}");

    let (engine, first) = (c.engine.clone(), notes[0].id.to_string());
    let (told, links) = std::sync::mpsc::channel();
    let s = hurt(s, &path, move |db| {
        let note = node_of(db, "Note", "id", &first);
        let file = node_of(db, "File", "path", &engine);
        let store = db.store();
        for (target, edge) in store.edges_from(note, Direction::Outgoing) {
            if target == file {
                let read = |key: &str| store.get_edge_property(edge, &PropertyKey::new(key));
                let source = read("propagation_source");
                told.send((
                    read("propagated").and_then(|v| v.as_bool()),
                    source.and_then(|v| v.as_str().map(str::to_string)),
                    read("similarity_score").and_then(|v| v.as_float64()),
                    read("propagation_depth"),
                ))
                .unwrap();
            }
        }
    })
    .await;
    let link = links.recv().unwrap();
    assert_eq!(link.0, Some(true));
    assert_eq!(link.1.as_deref(), Some("semantic"));
    assert!(close(link.2.unwrap(), 0.8) && link.3.is_none());
    // Drawn by a pass, it leads no further.
    let further = s.propagate_structural_links(c.project.id).await;
    assert_eq!(further.unwrap(), 0);
}

/// More files than a section holds, and more notes than a file takes.
#[tokio::test]
async fn a_pass_goes_through_every_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let files = many_files(&s, c.project.id, 230).await;
    let mut notes = Vec::new();
    for n in [0, 99, 100, 199, 200, 229] {
        let around = Around::new();
        let given = s.set_file_embedding(&files[n], &around.question, "m").await;
        given.unwrap();
        let note = a_full_note(c.project.id, "n");
        // One out of use is nearer: it goes nowhere, and takes the place of no other.
        let archived = Note {
            status: NoteStatus::Archived,
            ..a_full_note(c.project.id, "n")
        };
        for (note, cos) in [(&note, 0.9), (&archived, 1.0)] {
            s.create_note(note).await.unwrap();
            let given = s.set_note_embedding(note.id, &around.at(cos), "m").await;
            given.unwrap();
        }
        notes.push((note.id, files[n].clone()));
    }
    let drawn = s.propagate_semantic_links(c.project.id, 0.8).await;
    assert_eq!(drawn.unwrap(), notes.len());
    for (note, file) in notes {
        let anchors = s.get_note_anchors(note).await.unwrap();
        let anchors: Vec<_> = anchors.iter().map(|a| &a.entity_id).collect();
        assert_eq!(anchors, [&file]);
    }
}

/// Of two files that are as near, the greatest path comes first, whatever the order they were written in.
#[tokio::test]
async fn as_near_files_have_an_order() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let around = Around::new();
    let mut paths = [&c.usage, &c.engine, &c.model].map(String::as_str);
    for path in paths {
        let given = s.set_file_embedding(path, &around.question, "m").await;
        given.unwrap();
    }
    paths.sort_by(|a, b| b.cmp(a));
    for limit in 1..=3 {
        let found = s.vector_search_files(&around.question, limit, Some(c.project.id));
        let found: Vec<String> = found.await.unwrap().into_iter().map(|(p, _)| p).collect();
        assert_eq!(found, paths[..limit]);
    }

    // A note goes to those of the project that is asked for alone.
    let given = s.set_file_embedding(&c.elsewhere, &around.question, "m");
    given.await.unwrap();
    let note = a_full_note(c.project.id, "n");
    s.create_note(&note).await.unwrap();
    let given = s.set_note_embedding(note.id, &around.question, "m").await;
    given.unwrap();
    let anchored = s.semantic_anchor_note(note.id, c.other.id, 0.5).await;
    assert_eq!(anchored.unwrap(), 1);
    let anchors = s.get_note_anchors(note.id).await.unwrap();
    assert_eq!(anchors[0].entity_id, c.elsewhere);
}

/// A pass that would miss a note, that opening could not read, does nothing.
#[tokio::test]
async fn a_pass_misses_no_note() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let note = a_full_note(c.project.id, "lost");
    s.create_note(&note).await.unwrap();
    let id = note.id.to_string();
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Note", "id", &id), "created_at");
    })
    .await;
    let pass = s.propagate_semantic_links(c.project.id, 0.5).await;
    refused(pass, "quarantaine");
}

/// Of the functions of one name in a file, the first one is given the vector.
#[tokio::test]
async fn the_first_function_of_a_name_has_the_vector() {
    use common::code_graph::{a_file, a_function};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let file = format!("{}.twice", c.engine);
    let node = a_file(&file, "rust", c.project.id);
    s.upsert_file(&node).await.unwrap();
    s.link_file_to_project(&file, c.project.id).await.unwrap();
    // Two types of the file have one each.
    for (owner, lines) in [("Second", (20, 30)), ("First", (3, 10))] {
        let new = FunctionNode {
            owner: Some(SymbolOwner::new(owner, None::<&str>)),
            ..a_function(&file, "new", lines)
        };
        s.upsert_function(&new).await.unwrap();
    }
    let both = s.get_file_functions_summary(&file).await.unwrap();
    assert_eq!(both.len(), 2);
    let around = Around::new();
    let given = s.set_function_embedding("new", &file, &around.question, "m");
    given.await.unwrap();
    let found = s.vector_search_functions(&around.question, 5, Some(c.project.id));
    assert_eq!(found.await.unwrap().len(), 1);
    let (told, lines) = std::sync::mpsc::channel();
    hurt(s, &path, move |db| {
        for n in db.store().nodes_by_label("Function") {
            let n = db.get_node(n).unwrap();
            if n.get_property("_po_code_embedding_v1").is_some() {
                let line = n.get_property("line_start").and_then(|v| v.as_int64());
                told.send(line).unwrap();
            }
        }
    })
    .await;
    assert_eq!(lines.iter().collect::<Vec<_>>(), [Some(3)]);
}

/// What is not a direction is refused, and nothing is written; what does not read is named by the search that
/// would miss it, in its project alone.
#[tokio::test]
async fn what_is_no_vector_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let (project, name) = (c.project.id, c.run().name);
    let session = a_session(Some(&c.project.slug), "s", 1);
    s.create_chat_session(&session).await.unwrap();
    for wrong in [vec![0.0; 3], vec![f32::NAN, 1.0]] {
        const WORD: &str = "le vecteur doit être fini";
        refused(s.set_file_embedding(&c.engine, &wrong, "m").await, WORD);
        let given = s.set_function_embedding(&name, &c.engine, &wrong, "m");
        refused(given.await, WORD);
        refused(s.vector_search_files(&wrong, 5, None).await, WORD);
        refused(s.vector_search_functions(&wrong, 5, None).await, WORD);
        let found = s.search_episodes_by_embedding(project, &wrong, 5);
        refused(found.await, WORD);
        let episode = an_episode(project, session.id, Some(wrong));
        refused(s.save_session_episode(&episode).await, WORD);
        let episodes = s.list_session_episodes(project, 5).await.unwrap();
        assert!(episodes.is_empty());
    }
    // One of another size is about something else: it is near to nothing.
    let given = s.set_file_embedding(&c.engine, &[1.0, 0.0], "m").await;
    given.unwrap();
    let question = Around::new().question;
    assert_eq!(question.len(), DIM);
    let found = s.vector_search_files(&question, 5, None).await;
    assert!(found.unwrap().is_empty());

    let episode = an_episode(project, session.id, Some(question.clone()));
    assert!(s.save_session_episode(&episode).await.unwrap());
    let note = a_full_note(project, "n");
    s.create_note(&note).await.unwrap();
    s.set_note_embedding(note.id, &question, "m").await.unwrap();
    let (engine, function) = (c.engine.clone(), common::code_graph::id_of(&c.run()));
    let id = episode.id.to_string();
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        let wrong = || Value::from("not a vector");
        for (node, key) in [
            (
                node_of(db, "File", "path", &engine),
                "_po_code_embedding_v1",
            ),
            (
                node_of(db, "Function", "id", &function),
                "_po_code_embedding_v1",
            ),
            (
                node_of(db, "SessionEpisode", "id", &id),
                "_po_episode_embedding_v1",
            ),
        ] {
            db.set_node_property(node, key, wrong());
        }
    })
    .await;
    nothing_unread(&s);
    let (mine, theirs) = (Some(project), Some(c.other.id));
    refused(s.vector_search_files(&question, 5, mine).await, &c.engine);
    let found = s.vector_search_functions(&question, 5, mine).await;
    refused(found, "illisible");
    let found = s.search_episodes_by_embedding(project, &question, 5).await;
    refused(found, "illisible");
    refused(s.propagate_semantic_links(project, 0.5).await, "illisible");
    let anchored = s.semantic_anchor_note(note.id, project, 0.5).await;
    refused(anchored, "illisible");
    let found = s.vector_search_files(&question, 5, theirs).await;
    assert!(found.unwrap().is_empty());
    let found = s.vector_search_functions(&question, 5, theirs).await;
    assert!(found.unwrap().is_empty());
    // Written again, it reads.
    let given = s.set_file_embedding(&c.engine, &question, "m").await;
    given.unwrap();
    let anchored = s.semantic_anchor_note(note.id, project, 0.5).await;
    assert_eq!(anchored.unwrap(), 1);
}

/// A base that comes from Neo4j has its vectors in lists of numbers.
#[tokio::test]
async fn the_vectors_of_neo4j_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let session = a_session(Some(&c.project.slug), "s", 1);
    s.create_chat_session(&session).await.unwrap();
    let episode = an_episode(c.project.id, session.id, None);
    assert!(s.save_session_episode(&episode).await.unwrap());
    let (engine, function) = (c.engine.clone(), common::code_graph::id_of(&c.run()));
    let id = episode.id.to_string();
    let s = hurt(s, &path, move |db| {
        // hors-poser: what a migration writes.
        let list = || Value::List(vec![Value::from(1.0), Value::from(0.0)].into());
        for node in [
            node_of(db, "File", "path", &engine),
            node_of(db, "Function", "id", &function),
            node_of(db, "SessionEpisode", "id", &id),
        ] {
            db.set_node_property(node, "embedding", list());
        }
    })
    .await;
    let (question, mine) = ([1.0, 0.0], Some(c.project.id));
    let files = s.vector_search_files(&question, 5, mine).await.unwrap();
    assert_eq!(files, [(c.engine.clone(), 1.0)]);
    let functions = s.vector_search_functions(&question, 5, mine).await;
    assert_eq!(functions.unwrap(), [(c.run().name, c.usage.clone(), 1.0)]);
    let found = s.search_episodes_by_embedding(c.project.id, &question, 5);
    assert_eq!(found.await.unwrap()[0].1, 1.0);
    // The new one takes the place of the one that came.
    let given = s.set_file_embedding(&c.engine, &[0.0, 1.0], "m").await;
    given.unwrap();
    let s = reopened(s, &path).await;
    let files = s.vector_search_files(&question, 5, mine).await.unwrap();
    assert_eq!(files, [(c.engine, 0.5)]);
}

/// An episode is given to the agent that lived it; without one, it is written all the same.
#[tokio::test]
async fn an_episode_goes_to_its_agent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let agent = s.agent_identity_namespace().await.unwrap();
    for (who, already) in [(Some(agent), true), (None, false)] {
        let session = a_session(Some(&c.project.slug), "s", 1);
        s.create_chat_session(&session).await.unwrap();
        let mut episode = an_episode(c.project.id, session.id, None);
        episode.session.as_mut().unwrap().agent_id = who;
        assert!(s.save_session_episode(&episode).await.unwrap());
        let episodes = s.list_session_episodes(c.project.id, 9).await.unwrap();
        assert!(episodes.iter().any(|e| e.id == episode.id));
        // Drawn now, unless it was.
        let drawn = s.link_agent_lived(agent, episode.id).await.unwrap();
        assert_eq!(drawn, !already);
    }
}

/// A task that opening could not read judges nothing: its trace waits.
#[tokio::test]
async fn a_task_that_does_not_read_judges_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let plan = common::analysis::a_plan(c.project.id);
    s.create_plan(&plan).await.unwrap();
    let run = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
    s.create_plan_run(&run).await.unwrap();
    let mut traces = Vec::new();
    let mut tasks = Vec::new();
    for n in 0..2 {
        let task = TaskNode {
            status: TaskStatus::Completed,
            ..TaskNode::new("t".into())
        };
        s.create_task(plan.id, &task).await.unwrap();
        let session = Uuid::new_v4();
        let launched = AgentExecutionNode {
            session_id: Some(session),
            ..AgentExecutionNode::new(run.run_id, task.id)
        };
        s.create_agent_execution(&launched).await.unwrap();
        let closed = AgentExecutionNode {
            completed_at: Some(launched.started_at),
            ..launched
        };
        s.update_agent_execution(&closed).await.unwrap();
        let trace = a_trace(session, c.project.id, n);
        s.record_synapse_shadow_trace(&trace, 50).await.unwrap();
        traces.push(trace.id);
        tasks.push(task.id);
    }
    let later = chrono::Utc::now() + chrono::Duration::hours(1);
    let both = s.shadow_trace_closures(later, 5).await.unwrap();
    assert_eq!(both.iter().map(|(id, _)| *id).collect::<Vec<_>>(), traces);
    assert_eq!(s.shadow_trace_closures(later, 1).await.unwrap().len(), 1);
    let id = tasks[0].to_string();
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Task", "id", &id), "created_at");
    })
    .await;
    assert_eq!(s.rapport_d_ouverture().en_quarantaine.len(), 1);
    let left = s.shadow_trace_closures(later, 5).await.unwrap();
    assert_eq!(
        left.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        traces[1..]
    );
}
