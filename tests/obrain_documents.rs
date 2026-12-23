//! The documents on obrain (`src/obrain/document.rs`): what only this backend does. A document, its pieces
//! or its links, cut at any engine write, are once reopened whole or absent; what could not be read at open
//! refuses by name; a base that comes from Neo4j reads.
//!
//! The behaviour shared with Neo4j is in `tests/common/documents.rs` (`document_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use common::analysis::a_plan;
use common::code_graph::CodeBase;
use common::documents::{a_document, a_piece};
use common::on_obrain::{hurt, node_of, nothing_unread, refused, reopened, written};
use obrain_common::types::Value;
use obrain_core::graph::Direction;
use project_orchestrator::neo4j::document::{Document, DocumentChunk};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::EntityType;
use project_orchestrator::obrain::{etiquettes, Interruption, ObrainGraphStore};
use uuid::Uuid;

/// How many documents and pieces the base holds, whatever the index says of them.
async fn on_disk(s: ObrainGraphStore, path: &Path) -> (ObrainGraphStore, [usize; 2]) {
    let (told, counts) = std::sync::mpsc::channel();
    let s = hurt(s, path, move |db| {
        let of = |label: &str| etiquettes::noeuds(db, label).len();
        told.send(["Document", "DocumentChunk"].map(of)).unwrap();
    })
    .await;
    (s, counts.recv().unwrap())
}

/// The text of the last whole version of each piece: what has to be served once reopened. And how many nodes
/// the pieces took before that.
async fn last_whole(
    s: ObrainGraphStore,
    path: &Path,
) -> (ObrainGraphStore, (BTreeMap<String, String>, usize)) {
    let (told, texts) = std::sync::mpsc::channel();
    let s = hurt(s, path, move |db| {
        let mut nodes = db.store().nodes_by_label("DocumentChunk");
        nodes.sort();
        let text = |node, key: &str| {
            let node = db.get_node(node)?;
            Some(node.get_property(key)?.as_str()?.to_string())
        };
        let whole = |node: &_| Some((text(*node, "id")?, text(*node, "text")?));
        let texts: BTreeMap<_, _> = nodes.iter().filter_map(whole).collect();
        told.send((texts, nodes.len())).unwrap();
    })
    .await;
    (s, texts.recv().unwrap())
}

fn pieces() -> [DocumentChunk; 2] {
    let with_vector = DocumentChunk {
        embedding: Some(vec![0.5, 0.25]),
        ..a_piece("one", 0)
    };
    [with_vector, a_piece("two", 1)]
}

/// Written, written again, deleted: cut anywhere, a document is whole or is not there, and so is each of its
/// pieces. Nothing else stays in the base.
#[tokio::test]
async fn a_document_is_whole_or_absent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let project = c.project.id;
    let document = a_document(Some(project), "d.pdf", 1);
    let old = pieces();
    for k in 1.. {
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.create_document(&document, &old).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let read = s.get_document(document.id).await.unwrap();
        let listed = s.list_project_documents(project).await.unwrap().len();
        let count;
        (s, count) = on_disk(s, &path).await;
        if done {
            assert_eq!((read.as_ref(), listed), (Some(&document), 1));
            assert_eq!(count, [1, 2]);
            assert!(k > 25, "{k}");
            break;
        }
        assert_eq!((read, listed, count), (None, 0, [0, 0]), "{k}");
    }

    let new = [0, 1].map(|n| DocumentChunk {
        text: format!("new {n}"),
        ordinal: 5 - n,
        // The first one had a vector, which it keeps; the second gets one.
        embedding: (n == 1).then(|| vec![1.0, 0.0]),
        ..old[n].clone()
    });
    let kept = DocumentChunk {
        embedding: old[0].embedding.clone(),
        ..new[0].clone()
    };
    let new_read = [&new[1], &kept];
    for k in 1.. {
        s.upsert_document_chunks(document.id, &old).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.upsert_document_chunks(document.id, &new).await.is_ok();
        let (last, nodes);
        (s, (last, nodes)) = last_whole(s, &path).await;
        nothing_unread(&s);
        let read = s.get_document_chunks(document.id).await.unwrap();
        let served = read.iter().map(|p| (p.id.to_string(), p.text.clone()));
        assert_eq!(served.collect::<BTreeMap<_, _>>(), last, "{k}");
        if done {
            assert_eq!(read.iter().collect::<Vec<_>>(), new_read);
            assert_eq!(nodes, 2);
            break;
        }
        assert_eq!(read.len(), 2, "{k}");
        for piece in &read {
            let same = |other: &DocumentChunk| {
                // `old[1]` had no vector the first time, and keeps the one that a later pass gave it.
                (&piece.text, piece.ordinal) == (&other.text, other.ordinal)
            };
            assert!(old.iter().chain(new_read).any(same), "{k}: {piece:?}");
        }
        let count;
        (s, count) = on_disk(s, &path).await;
        assert_eq!(count, [1, 2], "{k}");
    }

    for k in 1.. {
        s.create_document(&document, &old).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let deleted = s.delete_document(document.id).await;
        s = reopened(s, &path).await;
        nothing_unread(&s);
        // Its first write says that it goes.
        let left = if k == 1 { [1, 2] } else { [0, 0] };
        let count;
        (s, count) = on_disk(s, &path).await;
        assert_eq!(count, left, "{k}");
        if deleted.is_ok() {
            break;
        }
    }
    assert!(s.get_document(document.id).await.unwrap().is_none());
}

/// Given again, a document is what it was last given to be, cut anywhere: its texts, its lists, what it does
/// not say any more, the project that holds it.
#[tokio::test]
async fn a_document_given_again_is_the_old_one_or_the_new_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let old = a_document(Some(c.project.id), "old.pdf", 1);
    let new = Document {
        filename: "new.pdf".into(),
        warnings: vec!["one".into(), "two".into(), "three".into()],
        mime_type: None,
        extracted: false,
        project_id: Some(c.other.id),
        ..old.clone()
    };
    for k in 1.. {
        s.create_document(&old, &[]).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.create_document(&new, &[]).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let read = s.get_document(old.id).await.unwrap().unwrap();
        // Its first write says what it is to become.
        assert_eq!(read, if k == 1 { old.clone() } else { new.clone() }, "{k}");
        if done {
            break;
        }
    }
    let listed = s.list_project_documents(c.project.id).await.unwrap();
    assert!(listed.is_empty());
    // Once more, for the project that has it already.
    s.create_document(&new, &[]).await.unwrap();
    let (told, holders) = std::sync::mpsc::channel();
    let id = old.id.to_string();
    hurt(s, &path, move |db| {
        let node = node_of(db, "Document", "id", &id);
        let held = db.store().edges_from(node, Direction::Incoming).len();
        told.send(held).unwrap();
    })
    .await;
    assert_eq!(holders.recv().unwrap(), 1);
}

/// Given again elsewhere, with other bytes, a document leaves what it was found by.
#[tokio::test]
async fn a_document_given_again_is_not_found_where_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let old = a_document(Some(c.project.id), "d.pdf", 1);
    let new = Document {
        sha256: "other".into(),
        project_id: Some(c.other.id),
        ..old.clone()
    };
    for document in [&old, &new] {
        s.create_document(document, &[]).await.unwrap();
    }
    let listed = s.list_project_documents(c.project.id).await.unwrap();
    assert!(listed.is_empty());
    let found = s.find_document_by_sha256(&old.sha256, None).await.unwrap();
    assert!(found.is_none());
}

/// A link cut anywhere is there or is not; what it is drawn to goes without it, and keeps nothing of it.
#[tokio::test]
async fn a_link_is_whole_and_goes_with_its_ends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let project = c.project.id;
    let document = a_document(Some(project), "d.pdf", 1);
    s.create_document(&document, &[]).await.unwrap();
    let of = |s: &ObrainGraphStore, kind: EntityType, id: String| {
        let found = s.get_documents_for_entity(&kind, &id);
        let found = futures::executor::block_on(found).unwrap();
        found.iter().map(|d| d.id).collect::<Vec<_>>()
    };
    let mut cut = 0;
    for k in 1.. {
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let link = s.link_document_to_entity(document.id, &EntityType::File, &c.engine);
        let done = link.await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let linked = of(&s, EntityType::File, c.engine.clone());
        if done {
            assert_eq!(linked, [document.id]);
            break;
        }
        assert!(linked.is_empty() || linked == [document.id], "{k}");
        cut += usize::from(linked.is_empty());
    }
    assert_eq!(cut, 1, "from its second write on, it is finished");
    // It was there when it was drawn for the last time.
    let (told, links) = std::sync::mpsc::channel();
    let (id, usage) = (document.id.to_string(), c.usage.clone());
    s = hurt(s, &path, move |db| {
        let node = node_of(db, "Document", "id", &id);
        let links = db.store().edges_from(node, Direction::Outgoing).len();
        told.send(links).unwrap();
        // One that was drawn from the other end.
        db.create_edge(node_of(db, "File", "path", &usage), node, "LINKED_TO");
    })
    .await;
    assert_eq!(links.recv().unwrap(), 1);
    assert_eq!(of(&s, EntityType::File, c.usage.clone()), [document.id]);
    let gone = s.unlink_document_from_entity(document.id, &EntityType::File, &c.usage);
    gone.await.unwrap();
    assert!(of(&s, EntityType::File, c.usage.clone()).is_empty());

    let plan = a_plan(project);
    s.create_plan(&plan).await.unwrap();
    let (task, step) = (TaskNode::new("d".into()), a_step());
    s.create_task(plan.id, &task).await.unwrap();
    s.create_step(task.id, &step).await.unwrap();
    for (kind, id) in [(EntityType::Task, task.id), (EntityType::Step, step.id)] {
        let id = id.to_string();
        s.link_document_to_entity(document.id, &kind, &id)
            .await
            .unwrap();
        assert_eq!(of(&s, kind, id), [document.id]);
    }
    // After a stop as before: a link from a document stops no deletion.
    s = reopened(s, &path).await;
    s.delete_plan(plan.id).await.unwrap();
    assert!(of(&s, EntityType::Task, task.id.to_string()).is_empty());
    s.delete_file(&c.engine).await.unwrap();
    assert!(of(&s, EntityType::File, c.engine.clone()).is_empty());
    let read = s.get_document(document.id).await.unwrap();
    assert_eq!(read, Some(document));
}

fn a_step() -> StepNode {
    StepNode {
        id: Uuid::new_v4(),
        order: 0,
        description: "step".into(),
        status: StepStatus::Pending,
        verification: None,
        created_at: chrono::Utc::now(),
        updated_at: None,
        completed_at: None,
        execution_context: None,
        persona: None,
    }
}

/// What would be written where nothing reads it is refused, before the first write.
#[tokio::test]
async fn what_has_no_place_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let document = a_document(Some(c.project.id), "d.pdf", 1);
    let old = pieces();
    s.create_document(&document, &old).await.unwrap();
    let of_nobody = a_document(Some(Uuid::new_v4()), "nobody.pdf", 2);
    refused(s.create_document(&of_nobody, &[]).await, "le projet");
    let of_no_session = Document {
        session_id: Some(Uuid::new_v4()),
        ..a_document(None, "nobody.pdf", 2)
    };
    refused(
        s.create_document(&of_no_session, &[]).await,
        "la conversation",
    );
    let other = a_document(Some(c.project.id), "other.pdf", 3);
    let theirs = s.create_document(&other, &old[1..]).await;
    refused(theirs, "est du document");
    let missing = s.upsert_document_chunks(other.id, &pieces()).await;
    refused(missing, "introuvable");
    for wrong in [vec![0.0, 0.0], vec![f32::NAN, 1.0]] {
        let piece = DocumentChunk {
            embedding: Some(wrong.clone()),
            ..a_piece("wrong", 0)
        };
        refused(
            s.create_document(&other, &[a_piece("right", 1), piece])
                .await,
            "le vecteur doit être fini",
        );
        let vectors = [(old[0].id, vec![1.0, 1.0]), (old[1].id, wrong)];
        let given = s.set_document_chunk_embeddings(&vectors, "m").await;
        refused(given, "le vecteur doit être fini");
    }
    let (s, count) = on_disk(s, &path).await;
    assert_eq!(count, [1, 2]);
    let read = s.get_document_chunks(document.id).await.unwrap();
    assert_eq!(read, old);
    // Those that it does not know are not counted.
    let vectors = [
        (old[1].id, vec![1.0, 1.0]),
        (Uuid::new_v4(), vec![1.0, 1.0]),
    ];
    let given = s.set_document_chunk_embeddings(&vectors, "m").await;
    assert_eq!(given.unwrap(), 1);
}

/// What opening could not read is named wherever it would be missed: in its project, and nowhere else.
#[tokio::test]
async fn what_could_not_be_read_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let (mine, theirs) = (Some(c.project.id), Some(c.other.id));
    let lost = a_document(mine, "lost.pdf", 1);
    let blind = a_document(theirs, "blind.pdf", 2);
    let (of_lost, of_blind) = (pieces(), pieces());
    s.create_document(&lost, &of_lost).await.unwrap();
    s.create_document(&blind, &of_blind).await.unwrap();
    s.link_document_to_entity(lost.id, &EntityType::File, &c.engine)
        .await
        .unwrap();
    let (id, piece) = (lost.id.to_string(), of_blind[0].id.to_string());
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Document", "id", &id), "created_at");
        let piece = node_of(db, "DocumentChunk", "id", &piece);
        db.set_node_property(piece, "_po_chunk_embedding_v1", Value::from("not a vector"));
    })
    .await;
    assert_eq!(s.rapport_d_ouverture().en_quarantaine.len(), 1);
    let query = [1.0, 0.5];
    refused(s.get_document(lost.id).await, "quarantaine");
    refused(s.list_project_documents(c.project.id).await, "partielle");
    refused(s.find_document_by_sha256("x", None).await, "partielle");
    refused(s.find_document_by_sha256("x", mine).await, "partielle");
    let found = s.vector_search_document_chunks(&query, 5, mine, None);
    refused(found.await, "partielle");
    let of_file = s.get_documents_for_entity(&EntityType::File, &c.engine);
    refused(of_file.await, "partielle");
    refused(s.delete_document(lost.id).await, "quarantaine");
    refused(s.create_document(&lost, &[]).await, "quarantaine");
    refused(
        s.link_document_to_entity(lost.id, &EntityType::File, &c.usage)
            .await,
        "quarantaine",
    );

    // The other project answers, but for the vector that does not read.
    let listed = s.list_project_documents(c.other.id).await.unwrap();
    assert_eq!(listed, std::slice::from_ref(&blind));
    let texts = s.get_document_chunks(blind.id).await.unwrap();
    let texts: Vec<_> = texts.iter().map(|p| (&*p.text, &p.embedding)).collect();
    assert_eq!(texts, [("one", &None), ("two", &None)]);
    let found = s.vector_search_document_chunks(&query, 5, theirs, None);
    refused(found.await, "illisible");
    let again = [(of_blind[0].id, vec![1.0, 0.5])];
    s.set_document_chunk_embeddings(&again, "m").await.unwrap();
    let found = s.vector_search_document_chunks(&query, 5, theirs, None);
    let found = found.await.unwrap();
    assert_eq!(found.len(), 1);
    // As near as asked is near enough; what was read once is read again when it changes.
    let floor = Some(found[0].score);
    let found = s.vector_search_document_chunks(&query, 5, theirs, floor);
    assert_eq!(found.await.unwrap().len(), 1);
    let more = [(of_blind[1].id, vec![0.0, 1.0])];
    s.set_document_chunk_embeddings(&more, "m").await.unwrap();
    let found = s.vector_search_document_chunks(&query, 5, theirs, None);
    assert_eq!(found.await.unwrap().len(), 2);

    // One that does not say its project may be of any.
    let id = lost.id.to_string();
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Document", "id", &id), "project_id");
    })
    .await;
    refused(s.list_project_documents(c.other.id).await, "partielle");
}

/// A base that comes from Neo4j: its dates are dates, its vectors are lists, and the first documents do not
/// say whether they were read.
#[tokio::test]
async fn a_base_from_neo4j_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let expected = a_document(Some(c.project.id), "d.pdf", 1);
    let [first, second] = pieces();
    let (document, project) = (expected.clone(), c.project.id.to_string());
    let ids = [first.id, second.id].map(|id| id.to_string());
    let s = hurt(s, &path, move |db| {
        // hors-poser: what a migration writes.
        let node = etiquettes::creer(db, "Document");
        let set = |node, key: &str, value: Value| db.set_node_property(node, key, value);
        set(node, "id", Value::from(document.id.to_string()));
        set(node, "filename", Value::from(document.filename));
        set(node, "format", Value::from("pdf"));
        set(node, "sha256", Value::from(document.sha256));
        set(node, "size_bytes", Value::from(document.size_bytes as i64));
        set(node, "page_count", Value::from(4_i64));
        set(node, "chunk_count", Value::from(3_i64));
        let warnings = document.warnings.into_iter().map(Value::from);
        set(
            node,
            "warnings",
            Value::List(warnings.collect::<Vec<_>>().into()),
        );
        let micros = document.created_at.timestamp_micros();
        let created_at = obrain_common::types::Timestamp::from_micros(micros);
        set(node, "created_at", Value::Timestamp(created_at));
        set(node, "project_id", Value::from(project.clone()));
        set(node, "mime_type", Value::from("application/pdf"));
        db.create_edge(node_of(db, "Project", "id", &project), node, "HAS_DOCUMENT");
        for (n, id) in ids.into_iter().enumerate() {
            let piece = db.create_node(&["DocumentChunk"]);
            set(piece, "id", Value::from(id));
            set(piece, "text", Value::from(["one", "two"][n]));
            set(piece, "start_byte", Value::from(n as i64 * 100));
            set(piece, "end_byte", Value::from(n as i64 * 100 + 100));
            set(piece, "ordinal", Value::from(n as i64));
            if n == 0 {
                let vector = vec![Value::from(0.5), Value::from(0.25)];
                set(piece, "embedding", Value::List(vector.into()));
                // What says that it has none.
                set(piece, "page", Value::from(0_i64));
            } else {
                set(piece, "page", Value::from(1_i64));
            }
            db.create_edge(node, piece, "HAS_CHUNK");
        }
        // A piece of no document: nobody can read it, and nobody wrote it here.
        let orphan = db.create_node(&["DocumentChunk"]);
        set(orphan, "id", Value::from(Uuid::new_v4().to_string()));
    })
    .await;
    nothing_unread(&s);
    assert_eq!(s.rapport_d_ouverture().brouillons_supprimes, 0);
    let read = s.get_document(expected.id).await.unwrap();
    assert_eq!(read.as_ref(), Some(&expected));
    let read = s.get_document_chunks(expected.id).await.unwrap();
    assert_eq!(read, [first.clone(), second.clone()]);
    let found = s.vector_search_document_chunks(&[1.0, 0.5], 5, None, None);
    let found = found.await.unwrap();
    assert_eq!((found.len(), &found[0].chunk), (1, &first));
    // Written again, it keeps the vector that came with it.
    let moved = DocumentChunk {
        text: "moved".into(),
        embedding: None,
        ..first.clone()
    };
    s.upsert_document_chunks(expected.id, &[moved])
        .await
        .unwrap();
    let read = s.get_document_chunks(expected.id).await.unwrap();
    assert_eq!(
        (&*read[0].text, &read[0].embedding),
        ("moved", &first.embedding)
    );
}

/// A note is linked to a document or to a process by its identifier, and an analysis that deletes the process
/// takes the link along.
#[tokio::test]
async fn a_note_is_linked_to_a_process() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let note = common::knowledge::a_full_note(c.project.id, "n");
    s.create_note(&note).await.unwrap();
    let process = ProcessNode {
        id: "process-run-0".into(),
        label: "Process: run".into(),
        process_type: "intra_community".into(),
        step_count: 0,
        entry_point_id: String::new(),
        terminal_id: String::new(),
        communities: vec![],
        project_id: Some(c.project.id),
    };
    s.batch_upsert_processes(std::slice::from_ref(&process))
        .await
        .unwrap();
    s.link_note_to_entity(note.id, &EntityType::Process, &process.id, None, None)
        .await
        .unwrap();
    let s = reopened(s, &path).await;
    nothing_unread(&s);
    let of_process = |s: &ObrainGraphStore| {
        let found = s.get_notes_for_entity(&EntityType::Process, &process.id);
        futures::executor::block_on(found).unwrap().len()
    };
    assert_eq!(of_process(&s), 1);
    s.delete_project_processes(c.project.id).await.unwrap();
    assert_eq!(of_process(&s), 0);
    assert!(s.get_note_anchors(note.id).await.unwrap().is_empty());
    // The next analysis writes it again: it is another one.
    let again = s.batch_upsert_processes(std::slice::from_ref(&process));
    again.await.unwrap();
    assert_eq!(of_process(&s), 0);
}

/// The decisions of a skill are those that the base still holds; one that could not be read is named.
#[tokio::test]
async fn a_skill_names_the_decision_that_it_cannot_read() {
    use project_orchestrator::skills::SkillNode;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c): (ObrainGraphStore, CodeBase) = written(&path).await;
    let skill = SkillNode::new(Some(c.project.id), "s");
    s.create_skill(&skill).await.unwrap();
    let [kept, lost] = ["kept", "lost"].map(|d| common::knowledge::a_dated_decision(d, 1));
    for decision in [&kept, &lost] {
        s.create_decision_global(decision, None).await.unwrap();
    }
    for k in 1.. {
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let added = s.add_skill_member(skill.id, "decision", kept.id).await;
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let held = s.get_skill_members(skill.id).await.unwrap().1.len();
        assert_eq!(held, usize::from(k > 1), "{k}");
        if added.is_ok() {
            let skill = s.get_skill(skill.id).await.unwrap().unwrap();
            assert_eq!(skill.decision_count, 1);
            break;
        }
    }
    s.add_skill_member(skill.id, "decision", lost.id)
        .await
        .unwrap();
    let id = lost.id.to_string();
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Decision", "id", &id), "rationale");
    })
    .await;
    refused(s.get_skill_members(skill.id).await, "membre(s)");
    refused(s.activate_skill(skill.id, "q").await, "membre(s)");
    // Emptied, it answers again.
    assert_eq!(s.remove_all_skill_members(skill.id).await.unwrap(), 2);
    let (notes, decisions) = s.get_skill_members(skill.id).await.unwrap();
    assert!(notes.is_empty() && decisions.is_empty());
}
