//! The documents, on any backend: a file that was read, the pieces of its text, what they are linked to,
//! what a search finds in them. And the decisions that a skill holds, the tags that a published one is
//! found by.

use chrono::{DateTime, TimeZone, Utc};
use project_orchestrator::documents::DocumentFormat;
use project_orchestrator::neo4j::document::{Document, DocumentChunk, DocumentChunkHit};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::EntityType;
use project_orchestrator::skills::registry::PublishedSkill;
use project_orchestrator::skills::{SkillNode, SkillStatus};
use uuid::Uuid;

use super::code_graph::CodeBase;
use super::knowledge::{a_dated_decision, a_full_note, a_session};
use super::vectors::{mix, orthogonalise, random_orthonormal_pair, DIM};

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

/// A document of its own bytes, created `seconds` after the first.
pub fn a_document(project: Option<Uuid>, name: &str, seconds: i64) -> Document {
    Document {
        id: Uuid::new_v4(),
        filename: name.to_string(),
        format: DocumentFormat::Pdf,
        sha256: format!("{:064x}", Uuid::new_v4().as_u128()),
        size_bytes: 12_345,
        page_count: 4,
        chunk_count: 3,
        warnings: vec!["page 3 « illisible »".to_string(), "\"two\"".to_string()],
        created_at: at(seconds),
        project_id: project,
        session_id: None,
        extracted: true,
        mime_type: Some("application/pdf".to_string()),
    }
}

/// A piece of a hundred bytes, at this place.
pub fn a_piece(text: &str, ordinal: usize) -> DocumentChunk {
    DocumentChunk {
        id: Uuid::new_v4(),
        text: text.to_string(),
        start_byte: ordinal * 100,
        end_byte: ordinal * 100 + 100,
        page: (ordinal > 0).then_some(ordinal),
        ordinal,
        embedding: None,
    }
}

fn ids(documents: &[Document]) -> Vec<Uuid> {
    documents.iter().map(|d| d.id).collect()
}

/// A document is read back as it was given, with its pieces in their order. Given again, it changes, and is
/// not doubled.
pub async fn check_a_document_is_kept(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let project = Some(c.project.id);
    let session = a_session(Some(&c.project.slug), "s", 1);
    store.create_chat_session(&session).await.unwrap();
    let first = Document {
        session_id: Some(session.id),
        ..a_document(project, "first.pdf", 5)
    };
    let pieces = [
        a_piece("the last", 2),
        a_piece("the \"first\"\nof all", 0),
        a_piece("l'été « au milieu »", 1),
    ];
    store.create_document(&first, &pieces).await.unwrap();
    // Nothing could be read of it.
    let opaque = Document {
        format: DocumentFormat::Binary,
        extracted: false,
        mime_type: None,
        page_count: 0,
        chunk_count: 0,
        warnings: vec![],
        ..a_document(None, "archive.zip", 6)
    };
    store.create_document(&opaque, &[]).await.unwrap();
    for document in [&first, &opaque] {
        let read = store.get_document(document.id).await.unwrap();
        assert_eq!(read.as_ref(), Some(document));
    }
    let in_order = [1, 2, 0].map(|n| pieces[n].clone());
    assert_eq!(store.get_document_chunks(first.id).await.unwrap(), in_order);
    let none = store.get_document_chunks(opaque.id).await.unwrap();
    assert!(none.is_empty());
    assert!(store.get_document(Uuid::new_v4()).await.unwrap().is_none());

    // The same bytes, in another project before, in this one after.
    let same = |project, seconds| Document {
        sha256: first.sha256.clone(),
        ..a_document(project, "same.pdf", seconds)
    };
    let (elsewhere, later) = (same(Some(c.other.id), 2), same(project, 9));
    for document in [&later, &elsewhere] {
        store.create_document(document, &[]).await.unwrap();
    }
    let found = |project| {
        let sha256 = &first.sha256;
        async move {
            store
                .find_document_by_sha256(sha256, project)
                .await
                .unwrap()
        }
    };
    let found_id = |found: Option<Document>| found.map(|d| d.id);
    assert_eq!(found_id(found(project).await), Some(first.id));
    assert_eq!(found_id(found(None).await), Some(elsewhere.id));
    assert_eq!(found_id(found(Some(Uuid::new_v4())).await), None);
    let of =
        |project: Uuid| async move { ids(&store.list_project_documents(project).await.unwrap()) };
    assert_eq!(of(c.project.id).await, [later.id, first.id]);
    assert_eq!(of(c.other.id).await, [elsewhere.id]);

    let renamed = Document {
        filename: "renamed.pdf".to_string(),
        ..first.clone()
    };
    let mut again = pieces.clone();
    again[1].text = "rewritten".to_string();
    store.create_document(&renamed, &again[1..]).await.unwrap();
    let read = store.get_document(first.id).await.unwrap();
    assert_eq!(read.as_ref(), Some(&renamed));
    let in_order = [1, 2, 0].map(|n| again[n].clone());
    assert_eq!(store.get_document_chunks(first.id).await.unwrap(), in_order);
    assert_eq!(of(c.project.id).await, [later.id, first.id]);
    let more = [a_piece("one more", 3), again[0].clone()];
    let written = store.upsert_document_chunks(first.id, &more).await;
    assert_eq!(written.unwrap(), 2);
    let read = store.get_document_chunks(first.id).await.unwrap();
    assert_eq!((read.len(), &read[3]), (4, &more[0]));

    assert!(store.delete_document(first.id).await.unwrap());
    assert!(!store.delete_document(first.id).await.unwrap());
    assert!(store.get_document(first.id).await.unwrap().is_none());
    let gone = store.get_document_chunks(first.id).await.unwrap();
    assert!(gone.is_empty());
    assert_eq!(of(c.project.id).await, [later.id]);
    for document in [&opaque, &elsewhere, &later] {
        assert!(store.delete_document(document.id).await.unwrap());
    }
    store.delete_chat_session(session.id).await.unwrap();
}

/// A document and an entity find each other, whichever of them the link was drawn from.
pub async fn check_a_document_is_linked(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = Some(c.project.id);
    let session = a_session(Some(&c.project.slug), "s", 1);
    store.create_chat_session(&session).await.unwrap();
    let decision = a_dated_decision("d", 1);
    store.create_decision_global(&decision, None).await.unwrap();
    let note = a_full_note(c.project.id, "n");
    store.create_note(&note).await.unwrap();
    let (old, new) = (a_document(project, "old", 1), a_document(project, "new", 2));
    for document in [&old, &new] {
        store.create_document(document, &[]).await.unwrap();
    }
    let entities = [
        (EntityType::File, c.engine.clone()),
        (EntityType::ChatSession, session.id.to_string()),
        (EntityType::Decision, decision.id.to_string()),
        (EntityType::Note, note.id.to_string()),
    ];
    let of = |kind: &EntityType, id: &str| {
        let (kind, id) = (kind.clone(), id.to_string());
        async move {
            let found = store.get_documents_for_entity(&kind, &id).await;
            ids(&found.unwrap())
        }
    };
    for (kind, id) in &entities {
        assert!(of(kind, id).await.is_empty(), "{kind}");
        for document in [&old, &new, &old] {
            let link = store.link_document_to_entity(document.id, kind, id);
            assert!(link.await.unwrap(), "{kind}");
        }
        assert_eq!(of(kind, id).await, [new.id, old.id], "{kind}");
        store
            .unlink_document_from_entity(new.id, kind, id)
            .await
            .unwrap();
        assert_eq!(of(kind, id).await, [old.id], "{kind}");
    }
    assert!(of(&EntityType::File, &c.usage).await.is_empty());
    // An end that is not there links nothing, and says so.
    let nowhere = Uuid::new_v4().to_string();
    let link = store.link_document_to_entity(old.id, &EntityType::Decision, &nowhere);
    assert!(!link.await.unwrap());
    let link = store.link_document_to_entity(Uuid::new_v4(), &entities[0].0, &entities[0].1);
    assert!(!link.await.unwrap());
    assert!(of(&EntityType::Decision, &nowhere).await.is_empty());

    // Drawn from the note this time, for the one that it is linked to as for the other.
    let (note_kind, note_id) = (EntityType::Note, note.id.to_string());
    for document in [&old, &new] {
        store
            .link_note_to_document(note.id, document.id)
            .await
            .unwrap();
    }
    assert_eq!(of(&note_kind, &note_id).await, [new.id, old.id]);
    let anchors = || async {
        let anchors = store.get_note_anchors(note.id).await.unwrap();
        let anchors = anchors.into_iter().map(|a| (a.entity_type, a.entity_id));
        let mut anchors: Vec<_> = anchors.map(|(kind, id)| (kind.to_string(), id)).collect();
        anchors.sort();
        anchors
    };
    let anchor = |d: &Document| ("document".to_string(), d.id.to_string());
    let mut both = vec![anchor(&old), anchor(&new)];
    both.sort();
    assert_eq!(anchors().await, both);
    let id = old.id.to_string();
    let notes = store.get_notes_for_entity(&EntityType::Document, &id);
    let notes: Vec<Uuid> = notes.await.unwrap().iter().map(|n| n.id).collect();
    assert_eq!(notes, [note.id]);
    store
        .unlink_document_from_entity(old.id, &note_kind, &note_id)
        .await
        .unwrap();
    assert_eq!(of(&note_kind, &note_id).await, [new.id]);
    assert_eq!(anchors().await, [anchor(&new)]);
    store.delete_document(new.id).await.unwrap();
    assert!(anchors().await.is_empty());

    store.delete_document(old.id).await.unwrap();
    store.delete_note(note.id).await.unwrap();
    store.delete_decision(decision.id).await.unwrap();
    store.delete_chat_session(session.id).await.unwrap();
}

/// The pieces that have a vector are found by it, the nearest first, in a project or in all of them.
pub async fn check_the_pieces_are_searched(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let (query, _) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64);
    let (_, u) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64 ^ 0x9e37);
    let u = orthogonalise(&u, &query);
    let mine = a_document(Some(c.project.id), "mine.pdf", 1);
    let theirs = a_document(Some(c.other.id), "theirs.pdf", 2);
    let near = DocumentChunk {
        embedding: Some(mix(&query, &u, 0.9)),
        ..a_piece("near", 0)
    };
    let (far, without) = (a_piece("far", 1), a_piece("without a vector", 2));
    let same = DocumentChunk {
        embedding: Some(query.clone()),
        ..a_piece("the same", 0)
    };
    let pieces = [near.clone(), far.clone(), without.clone()];
    store.create_document(&mine, &pieces).await.unwrap();
    store
        .create_document(&theirs, std::slice::from_ref(&same))
        .await
        .unwrap();
    let later = [(far.id, mix(&query, &u, 0.5))];
    let given = store.set_document_chunk_embeddings(&later, "m").await;
    assert_eq!(given.unwrap(), 1);

    let query = &query;
    let search = |limit: usize, project: Option<Uuid>, floor: Option<f64>| async move {
        let found = store.vector_search_document_chunks(query, limit, project, floor);
        let found = found.await.unwrap();
        for hit in &found {
            let expected = match hit.chunk.text.as_str() {
                "the same" => 1.0,
                "far" => 0.75,
                _ => 0.95,
            };
            // Neo4j computes in single precision.
            assert!((hit.score - expected).abs() < 1e-2, "{hit:?}");
        }
        let told = |h: DocumentChunkHit| (h.document_id, h.filename, h.chunk.text);
        found.into_iter().map(told).collect::<Vec<_>>()
    };
    let hit = |d: &Document, text: &str| (d.id, d.filename.clone(), text.to_string());
    let (first, second) = (hit(&mine, "near"), hit(&mine, "far"));
    let project = Some(c.project.id);
    assert_eq!(
        search(10, project, None).await,
        [first.clone(), second.clone()]
    );
    assert_eq!(search(1, project, None).await, std::slice::from_ref(&first));
    assert_eq!(
        search(10, project, Some(0.9)).await,
        std::slice::from_ref(&first)
    );
    let all = [hit(&theirs, "the same"), first, second];
    assert_eq!(search(3, None, None).await, all);

    // A piece that is written again keeps its vector.
    let moved = DocumentChunk {
        text: "near, moved".to_string(),
        embedding: None,
        ..near.clone()
    };
    store
        .upsert_document_chunks(mine.id, std::slice::from_ref(&moved))
        .await
        .unwrap();
    assert_eq!(search(1, project, None).await[0].2, "near, moved");
    let read = store.get_document_chunks(mine.id).await.unwrap();
    let sizes: Vec<_> = read
        .iter()
        .map(|p| p.embedding.as_ref().map(Vec::len))
        .collect();
    assert_eq!(sizes, [Some(DIM), Some(DIM), None]);
    store.delete_document(mine.id).await.unwrap();
    assert!(search(10, project, None).await.is_empty());
    store.delete_document(theirs.id).await.unwrap();
}

/// A skill holds decisions as it holds notes: counted, listed, and given with its context while they stand.
pub async fn check_a_skill_holds_decisions(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let skill = SkillNode {
        status: SkillStatus::Active,
        ..SkillNode::new(Some(c.project.id), c.name("skill"))
    };
    store.create_skill(&skill).await.unwrap();
    let decided = |description: &str, seconds, status| DecisionNode {
        status,
        chosen_option: (seconds == 3).then(|| "obrain".to_string()),
        ..a_dated_decision(description, seconds)
    };
    let decisions = [
        decided("first", 1, DecisionStatus::Accepted),
        decided("replaced", 2, DecisionStatus::Superseded),
        decided("last", 3, DecisionStatus::Proposed),
    ];
    for decision in &decisions {
        store.create_decision_global(decision, None).await.unwrap();
        for _ in 0..2 {
            store
                .add_skill_member(skill.id, "decision", decision.id)
                .await
                .unwrap();
        }
    }
    let counted = || async {
        let skill = store.get_skill(skill.id).await.unwrap().unwrap();
        (skill.note_count, skill.decision_count)
    };
    assert_eq!(counted().await, (0, 3));
    let held = || async {
        let (notes, decisions) = store.get_skill_members(skill.id).await.unwrap();
        assert!(notes.is_empty());
        let told = decisions.into_iter().map(|d| d.description);
        told.collect::<Vec<_>>()
    };
    assert_eq!(held().await, ["last", "replaced", "first"]);
    let context = store.activate_skill(skill.id, "q").await.unwrap();
    let relevant = context.relevant_decisions.iter().map(|d| &d.description);
    assert_eq!(relevant.collect::<Vec<_>>(), ["last", "first"]);
    let told = "### Decisions\n- **last**: why (chose: obrain)\n- **first**: why (chose: N/A)";
    assert!(
        context.context_text.contains(told),
        "{}",
        context.context_text
    );

    let remove = |id: Uuid| async move {
        let removed = store.remove_skill_member(skill.id, "decision", id).await;
        removed.unwrap()
    };
    assert!(remove(decisions[0].id).await);
    assert!(!remove(decisions[0].id).await);
    assert_eq!(counted().await, (0, 2));
    store.delete_decision(decisions[1].id).await.unwrap();
    assert_eq!(held().await, ["last"]);
    let missing = store.add_skill_member(skill.id, "decision", Uuid::new_v4());
    assert!(missing.await.is_err());
    let emptied = store.remove_all_skill_members(skill.id).await.unwrap();
    assert_eq!(emptied, 1);
    assert_eq!(counted().await, (0, 0));
    assert!(held().await.is_empty());
    store.delete_skill(skill.id).await.unwrap();
    for decision in [&decisions[0], &decisions[2]] {
        store.delete_decision(decision.id).await.unwrap();
    }
}

pub fn a_published_skill(source: Uuid, name: &str, tags: &[String]) -> PublishedSkill {
    serde_json::from_value(serde_json::json!({
        "id": Uuid::new_v4(),
        "name": name,
        "description": "of the registry",
        "tags": tags,
        "package": {
            "schema_version": 3,
            "metadata": {"format": "po-skill/v3", "exported_at": "2026-01-01T00:00:00Z",
                "source_project": "p",
                "stats": {"note_count": 0, "decision_count": 0, "trigger_count": 0,
                    "activation_count": 0}},
            "skill": {"name": name, "description": "", "trigger_patterns": [],
                "context_template": null, "tags": [], "cohesion": 0.5},
            "notes": [], "decisions": []
        },
        "trust_score": 0.5,
        "trust_components": {"energy": 0.1, "cohesion": 0.2, "activation": 0.3,
            "success_rate": 0.4, "source_projects": 0.5},
        "trust_level": "medium",
        "source_project_id": source,
        "source_project_name": "p",
        "published_by": "agent",
        "published_at": "2026-01-01T00:00:00Z",
        "import_count": 0
    }))
    .unwrap()
}

/// The published skills that have all these tags, each whole: `graph` is not in `graphics`.
pub async fn check_published_skills_are_found_by_their_tags(store: &dyn GraphStore) {
    let c = CodeBase::new();
    let tag = |name: &str| format!("{} \"{name}\"", c.name("tag"));
    let [graph, graphics, index] = ["graph", "graphics", "index"].map(tag);
    let one = [graph.clone(), index.clone()];
    let published = [
        a_published_skill(c.project.id, "one", &one),
        a_published_skill(c.project.id, "two", std::slice::from_ref(&graphics)),
    ];
    for skill in &published {
        store.upsert_published_skill(skill).await.unwrap();
    }
    let read = store.get_published_skill(published[0].id).await.unwrap();
    assert_eq!(read.unwrap().tags, one);
    let found = |tags: Vec<String>| async move {
        let found = store.search_published_skills(None, None, Some(&tags), 10, 0);
        let (found, total) = found.await.unwrap();
        let names: Vec<String> = found.into_iter().map(|p| p.name).collect();
        assert_eq!(names.len(), total);
        names
    };
    assert_eq!(found(vec![graph.clone()]).await, ["one"]);
    assert_eq!(found(vec![index, graph.clone()]).await, ["one"]);
    assert_eq!(found(vec![graphics.clone()]).await, ["two"]);
    assert!(found(vec![graph, graphics]).await.is_empty());
    // The word alone, without the rest of the tag.
    assert!(found(vec![c.name("tag")]).await.is_empty());
}
