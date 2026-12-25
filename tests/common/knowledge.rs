//! What the knowledge says of the code, on any backend: the notes linked to a file or to a symbol and
//! those that reach it through the graph, what a decision affects, what a conversation discussed.
//!
//! On the small code base of `code_graph.rs`. A store shared by several tests holds many of them: a
//! relative path is given from the word that is its own.

use chrono::{DateTime, TimeZone, Utc};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{
    AssertionResult, EntityType, Note, NoteAnchor, NoteImportance, NoteStatus, NoteType,
    PropagatedNote,
};
use project_orchestrator::protocol::{Protocol, ProtocolState};
use project_orchestrator::skills::SkillNode;
use uuid::Uuid;

use super::code_graph::{a_file, id_of, CodeBase};
use super::linked_entities::LinkedEntities;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

/// A note that is worth 1 wherever it is: critical, never contradicted, just written.
pub fn a_full_note(project: Uuid, content: &str) -> Note {
    let mut note = Note::new(
        Some(project),
        NoteType::Tip,
        content.to_string(),
        "test".to_string(),
    );
    note.importance = NoteImportance::Critical;
    note.energy = 1.0;
    note
}

pub fn a_dated_decision(description: &str, seconds: i64) -> DecisionNode {
    DecisionNode {
        id: Uuid::new_v4(),
        description: description.to_string(),
        rationale: "why".to_string(),
        alternatives: vec![],
        chosen_option: None,
        decided_by: "test".to_string(),
        decided_at: at(seconds),
        status: DecisionStatus::Accepted,
        embedding: None,
        embedding_model: None,
        scar_intensity: 0.0,
        sharing_consent: Default::default(),
    }
}

pub fn a_session(project: Option<&str>, title: &str, seconds: i64) -> ChatSessionNode {
    serde_json::from_value(serde_json::json!({
        "id": Uuid::new_v4(),
        "project_slug": project,
        "cwd": "/tmp",
        "title": title,
        "model": "m",
        "created_at": at(seconds),
        "updated_at": at(seconds),
    }))
    .unwrap()
}

/// The end of this path, from the word that no other code base has.
pub fn relative(path: &str) -> String {
    let path = path.strip_prefix("/code-graph/");
    path.expect("a path of the code base").to_string()
}

async fn linked_to(store: &dyn GraphStore, note: &Note, kind: EntityType, id: &str) {
    store.create_note(note).await.unwrap();
    store
        .link_note_to_entity(note.id, &kind, id, None, None)
        .await
        .unwrap();
}

async fn anchors_of(store: &dyn GraphStore, note: &Note) -> Vec<(String, String)> {
    let anchors = store.get_note_anchors(note.id).await.unwrap();
    let mut anchors: Vec<_> = anchors
        .into_iter()
        .map(|a| (a.entity_type.to_string(), a.entity_id))
        .collect();
    anchors.sort();
    anchors
}

fn ids(notes: &[Note]) -> Vec<Uuid> {
    notes.iter().map(|n| n.id).collect()
}

async fn delete(store: &dyn GraphStore, notes: &[&Note]) {
    for note in notes {
        store.delete_note(note.id).await.unwrap();
    }
}

/// A note links to a file, by its path or by the end of its path from a whole component on, and to a
/// symbol by its identifier. The link goes with the file.
pub async fn check_a_note_links_to_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let (engine, mode, pilot) = (c.name("Engine"), c.name("Mode"), c.name("Pilot"));
    let of_engine = [
        (EntityType::Enum, format!("{}:{mode}", c.engine)),
        (EntityType::Function, id_of(&c.start())),
        (
            EntityType::Impl,
            format!("{}:impl:{engine}:{pilot}", c.engine),
        ),
        (EntityType::Struct, format!("{}:{engine}", c.engine)),
        (EntityType::Trait, format!("{}:{pilot}", c.engine)),
    ];
    let note = a_full_note(c.project.id, "of the code");
    linked_to(store, &note, EntityType::File, &c.engine).await;
    let mut expected = vec![("file".to_string(), c.engine.clone())];
    for (kind, id) in &of_engine {
        for _ in 0..2 {
            store
                .link_note_to_entity(note.id, kind, id, None, None)
                .await
                .unwrap();
        }
        let of_symbol = store.get_notes_for_entity(kind, id).await.unwrap();
        assert_eq!(ids(&of_symbol), [note.id], "{kind}");
        expected.push((kind.to_string(), id.clone()));
    }
    let of_run = (EntityType::Function, id_of(&c.run()));
    for (kind, id) in [
        (EntityType::File, relative(&c.usage)),
        of_run.clone(),
        // Neither the end of a path that starts in the middle of a name, nor what is not there.
        (EntityType::File, relative(&c.model)[1..].to_string()),
        (EntityType::File, "/nowhere/at/all.rs".to_string()),
        (EntityType::Function, format!("{}:nothing:1", c.engine)),
    ] {
        store
            .link_note_to_entity(note.id, &kind, &id, None, None)
            .await
            .unwrap();
    }
    expected.push(("file".to_string(), c.usage.clone()));
    expected.push(("function".to_string(), of_run.1.clone()));
    expected.sort();
    assert_eq!(anchors_of(store, &note).await, expected);
    for path in [c.usage.clone(), relative(&c.usage)] {
        let of_file = store.get_notes_for_entity(&EntityType::File, &path).await;
        assert_eq!(ids(&of_file.unwrap()), [note.id], "{path}");
    }
    let of_none = store.get_notes_for_entity(&EntityType::File, &c.model);
    assert!(of_none.await.unwrap().is_empty());
    let links = store.get_project_note_entity_links(c.project.id).await;
    let mut kinds: Vec<String> = links.unwrap().into_iter().map(|(_, k, _)| k).collect();
    kinds.sort();
    let known = [
        "enum", "file", "file", "function", "function", "impl", "struct", "trait",
    ];
    assert_eq!(kinds, known);

    // Unlinking, by the end of the path as well.
    for _ in 0..2 {
        store
            .unlink_note_from_entity(note.id, &EntityType::File, &relative(&c.usage))
            .await
            .unwrap();
    }
    expected.retain(|(_, id)| *id != c.usage);
    assert_eq!(anchors_of(store, &note).await, expected);
    // The file goes, with its symbols and their links.
    store.delete_file(&c.engine).await.unwrap();
    let left = [("function".to_string(), of_run.1)];
    assert_eq!(anchors_of(store, &note).await, left);
    delete(store, &[&note]).await;
}

/// The notes that reach a target: `(note, distance)`, the best scored first.
fn reached(notes: &[PropagatedNote]) -> Vec<(Uuid, u32)> {
    notes.iter().map(|n| (n.note.id, n.distance)).collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// The score of a note worth 1, by this path: nothing on it has a page rank.
fn score(distance: u32, relations: f64) -> f64 {
    1.25 * relations / f64::from(distance + 1)
}

/// A note linked to what leads to a file or to a function reaches it: once, by its best path, with
/// what this path is worth.
pub async fn check_the_notes_that_reach_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let [on_engine, on_usage, on_both, on_project, on_run, on_report, elsewhere, old] = [
        "engine",
        "usage",
        "usage and model",
        "project",
        "run",
        "report",
        "of another project",
        "archived",
    ]
    .map(|content| a_full_note(project, content));
    let elsewhere = Note {
        project_id: Some(c.other.id),
        ..elsewhere
    };
    let old = Note {
        status: NoteStatus::Archived,
        ..old
    };
    let file = || EntityType::File;
    linked_to(store, &on_engine, file(), &c.engine).await;
    linked_to(store, &on_usage, file(), &c.usage).await;
    linked_to(store, &on_both, file(), &c.usage).await;
    linked_to(store, &elsewhere, file(), &c.usage).await;
    linked_to(store, &old, file(), &c.usage).await;
    let id = project.to_string();
    linked_to(store, &on_project, EntityType::Project, &id).await;
    linked_to(store, &on_run, EntityType::Function, &id_of(&c.run())).await;
    linked_to(store, &on_report, EntityType::Function, &id_of(&c.report())).await;
    store
        .link_note_to_entity(on_both.id, &file(), &c.model, None, None)
        .await
        .unwrap();

    let reach = |kind: EntityType, id: String, depth: u32, min: f64, scope: Option<Uuid>| async move {
        let notes = store.get_propagated_notes(&kind, &id, depth, min, None, scope, false);
        notes.await.unwrap()
    };
    let by_id = |mut notes: Vec<(Uuid, u32)>| {
        notes.sort_by_key(|(id, distance)| (*distance, std::cmp::Reverse(*id)));
        notes
    };
    let of_engine = reach(file(), c.engine.clone(), 3, 0.0, Some(project)).await;
    let expected = by_id(vec![
        (on_engine.id, 0),
        (on_usage.id, 1),
        (on_both.id, 1),
        (on_project.id, 1),
    ]);
    assert_eq!(reached(&of_engine), expected);
    for n in &of_engine {
        assert!(close(n.relevance_score, score(n.distance, 1.0)), "{n:?}");
        assert_eq!(n.path_rel_weight, Some(1.0));
        assert!(close(n.path_pagerank.unwrap(), 0.05), "{n:?}");
        let last = n.propagation_path.last();
        assert_eq!(last, Some(&c.engine), "{n:?}");
        assert_eq!(n.propagation_path[0], n.note.id.to_string());
    }
    let of_usage = of_engine.iter().find(|n| n.note.id == on_usage.id).unwrap();
    assert_eq!(of_usage.source_entity, c.usage);
    let relations = |n: &PropagatedNote| {
        let hops = n.relation_path.iter();
        hops.map(|h| h.rel_type.clone()).collect::<Vec<_>>()
    };
    assert_eq!(relations(of_usage), ["IMPORTS"]);
    let of_project = of_engine.iter().find(|n| n.note.id == on_project.id);
    assert_eq!(of_project.unwrap().source_entity, c.project.name);
    assert_eq!(relations(of_project.unwrap()), ["CONTAINS"]);

    // The scope, the score, the depth; the end of a path.
    let everywhere = reach(file(), c.engine.clone(), 3, 0.0, None).await;
    assert_eq!(everywhere.len(), 5, "with the one of the other project");
    let best = reach(file(), c.engine.clone(), 3, 0.7, Some(project)).await;
    assert_eq!(reached(&best), [(on_engine.id, 0)]);
    let near = reach(file(), relative(&c.engine), 0, 0.0, Some(project)).await;
    assert_eq!(reached(&near), [(on_engine.id, 0)]);

    // A function: `report` calls `run`, that calls `start`, that calls `helper`.
    let helper = (
        EntityType::Function,
        format!("{}:{}:72", c.engine, c.name("helper")),
    );
    let of_helper = reach(helper.0.clone(), helper.1.clone(), 3, 0.0, Some(project)).await;
    let expected = [
        // The file that contains it.
        (on_engine.id, 1, score(1, 1.0)),
        // What imports this file: one step less than by the calls.
        (on_usage.id, 2, score(2, 1.0)),
        (on_both.id, 2, score(2, 1.0)),
        (on_project.id, 2, score(2, 1.0)),
        (on_run.id, 2, score(2, 0.81)),
        (on_report.id, 3, score(3, 0.729)),
    ];
    assert_eq!(of_helper.len(), expected.len());
    for (id, distance, score) in expected {
        let n = of_helper.iter().find(|n| n.note.id == id).unwrap();
        assert_eq!(n.distance, distance, "{n:?}");
        assert!(close(n.relevance_score, score), "{n:?}");
    }
    let last = of_helper.last().unwrap();
    assert_eq!(last.note.id, on_report.id);
    let names = ["report", "run", "start", "helper"].map(|name| c.name(name));
    assert_eq!(last.propagation_path[1..], names);
    assert_eq!(relations(last), ["CALLS"; 3]);
    let of_file = of_helper.iter().find(|n| n.note.id == on_usage.id).unwrap();
    assert_eq!(relations(of_file), ["IMPORTS", "CONTAINS"]);
    let shorter = reach(helper.0, helper.1, 2, 0.0, Some(project)).await;
    assert_eq!(shorter.len(), 5, "`report` is one step further");

    let nowhere = "/nowhere/at/all.rs".to_string();
    assert!(reach(file(), nowhere, 3, 0.0, None).await.is_empty());
    let all = [
        &on_engine,
        &on_usage,
        &on_both,
        &on_project,
        &on_run,
        &on_report,
        &elsewhere,
        &old,
    ];
    delete(store, &all).await;
}

/// The relations that a walk follows when it is asked to: each leads to the target from what it leaves,
/// for what it is worth.
pub async fn check_the_relations_that_a_walk_follows(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("walked");
    e.create(store).await;
    let engine = c.engine.clone();
    let of_struct = format!("{engine}:{}", c.name("Engine"));
    let an_impl = format!("{engine}:impl:{}:{}", c.name("Engine"), c.name("Pilot"));
    c.commit(store, 1, &[&[&c.engine]]).await.unwrap();
    store
        .link_task_to_files(e.task.id, std::slice::from_ref(&engine))
        .await
        .unwrap();
    store
        .add_decision_affects(e.decision.id, "File", &engine, None)
        .await
        .unwrap();
    let said = [("File".to_string(), engine.clone())];
    store.add_discussed(e.session.id, &said).await.unwrap();
    let [target, close_to_it] =
        ["the target", "close to it"].map(|content| a_full_note(c.project.id, content));
    store.create_note(&target).await.unwrap();
    store.create_note(&close_to_it).await.unwrap();
    store
        .create_synapses(close_to_it.id, &[(target.id, 0.8)])
        .await
        .unwrap();
    let of_target = (EntityType::Note, target.id.to_string());
    let file = (EntityType::File, engine);
    let rows = [
        (
            "AFFECTS",
            EntityType::Decision,
            e.id(&EntityType::Decision),
            file.clone(),
            0.9,
        ),
        (
            "modifies",
            EntityType::Task,
            e.id(&EntityType::Task),
            file.clone(),
            0.7,
        ),
        (
            "TOUCHES",
            EntityType::Commit,
            c.a_commit(1).hash,
            file.clone(),
            0.6,
        ),
        (
            "DISCUSSED",
            EntityType::ChatSession,
            e.id(&EntityType::ChatSession),
            file,
            0.5,
        ),
        (
            "IMPLEMENTS_FOR",
            EntityType::Impl,
            an_impl.clone(),
            (EntityType::Struct, of_struct),
            0.85,
        ),
        (
            "SYNAPSE",
            EntityType::Note,
            close_to_it.id.to_string(),
            of_target,
            0.8,
        ),
    ];
    for (relation, kind, source, (target, id), weight) in rows {
        let note = a_full_note(c.project.id, relation);
        linked_to(store, &note, kind, &source).await;
        let asked = [relation.to_string()];
        let found = store
            .get_propagated_notes(&target, &id, 1, 0.0, Some(&asked), None, false)
            .await
            .unwrap();
        assert_eq!(reached(&found), [(note.id, 1)], "{relation}");
        let score = score(1, weight);
        assert!(close(found[0].relevance_score, score), "{relation}");
        assert_eq!(found[0].path_rel_weight, Some(weight), "{relation}");
        let hop = &found[0].relation_path[0];
        assert_eq!(hop.rel_type, relation.to_uppercase());
        assert_eq!(hop.weight, (relation == "SYNAPSE").then_some(weight));
        let by_default = store.get_propagated_notes(&target, &id, 1, 0.0, None, None, false);
        let by_default = by_default.await.unwrap();
        assert!(by_default.is_empty(), "{relation} is not followed unasked");
        delete(store, &[&note]).await;
    }
    delete(store, &[&target, &close_to_it]).await;
    e.remove(store).await;
}

/// A propagation links a note to the files that go with what someone linked it to, once, and goes no
/// further from there.
pub async fn check_a_propagation_links_the_notes_to_what_goes_with(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    // The readme and the model change together.
    let together: &[&String] = &[&c.readme, &c.model];
    c.commit(store, 1, &[together; 3]).await.unwrap();
    store
        .compute_co_changed(project, None, 2, 100)
        .await
        .unwrap();
    // The usage imports a file of the other project: that one is not told.
    store
        .create_import_relationship(&c.usage, &c.elsewhere, "crate::elsewhere")
        .await
        .unwrap();
    let [on_usage, on_readme, on_model] =
        ["usage", "readme", "model"].map(|content| a_full_note(project, content));
    let file = |path: &String| ("file".to_string(), path.clone());
    linked_to(store, &on_usage, EntityType::File, &c.usage).await;
    linked_to(store, &on_readme, EntityType::File, &c.readme).await;
    linked_to(store, &on_model, EntityType::File, &c.model).await;
    let drawn = store.propagate_structural_links(project).await.unwrap();
    assert_eq!(drawn, 4);
    let mut of_model = vec![file(&c.engine), file(&c.model), file(&c.readme)];
    of_model.sort();
    assert_eq!(anchors_of(store, &on_model).await, of_model);
    // By an import; the other way of a pair. The engine that the model imports is one step further.
    let mut of_usage = vec![file(&c.engine), file(&c.usage)];
    of_usage.sort();
    assert_eq!(anchors_of(store, &on_usage).await, of_usage);
    let mut of_readme = vec![file(&c.model), file(&c.readme)];
    of_readme.sort();
    assert_eq!(anchors_of(store, &on_readme).await, of_readme);
    assert_eq!(store.propagate_structural_links(project).await.unwrap(), 0);
    assert_eq!(anchors_of(store, &on_readme).await, of_readme);

    // A skill gathers the files of its notes, a protocol those of its skill.
    let skill = SkillNode::new(Some(project), c.name("skill"));
    store.create_skill(&skill).await.unwrap();
    for member in [&on_usage, &on_model] {
        store
            .add_skill_member(skill.id, "note", member.id)
            .await
            .unwrap();
    }
    let state = ProtocolState::new(Uuid::nil(), "start");
    let mut protocol = Protocol::new(Some(project), c.name("protocol"), state.id);
    protocol.skill_id = Some(skill.id);
    store.upsert_protocol(&protocol).await.unwrap();
    let mut gathered = vec![
        file(&c.engine),
        file(&c.model),
        file(&c.readme),
        file(&c.usage),
    ];
    gathered.sort();
    let of_skill = a_full_note(project, "of the skill");
    let of_protocol = a_full_note(project, "of the protocol");
    let (skill_id, protocol_id) = (skill.id.to_string(), protocol.id.to_string());
    store.create_note(&of_skill).await.unwrap();
    let drawn = store.propagate_note_via_skill(of_skill.id, &skill_id).await;
    assert_eq!(drawn.unwrap(), 4);
    assert_eq!(anchors_of(store, &of_skill).await, gathered);
    linked_to(store, &of_protocol, EntityType::Protocol, &protocol_id).await;
    // The files of the others, for a member: the readme and the model of `on_model`.
    store
        .link_note_to_entity(on_usage.id, &EntityType::Skill, &skill_id, None, None)
        .await
        .unwrap();
    let drawn = store.propagate_high_level_links(project).await.unwrap();
    assert_eq!(drawn, 6);
    gathered.insert(4, ("protocol".to_string(), protocol_id.clone()));
    assert_eq!(anchors_of(store, &of_protocol).await, gathered);
    assert_eq!(anchors_of(store, &on_usage).await.len(), 5);
    assert_eq!(store.propagate_high_level_links(project).await.unwrap(), 0);
    let again = store.propagate_note_via_protocol(of_protocol.id, &protocol_id);
    assert_eq!(again.await.unwrap(), 0);
    let nothing = Uuid::new_v4().to_string();
    let of_nothing = store.propagate_note_via_skill(of_skill.id, &nothing).await;
    assert_eq!(of_nothing.unwrap(), 0);

    store.delete_protocol(protocol.id).await.unwrap();
    store.delete_skill(skill.id).await.unwrap();
    let all = [&on_usage, &on_readme, &on_model, &of_skill, &of_protocol];
    delete(store, &all).await;
}

/// The notes of a skill come with the code they are anchored to: it says which of them matters for a file,
/// and which files wake the skill. An anchor is told as by the note itself, with the date of its link, the
/// same at every reading.
pub async fn check_the_notes_of_a_skill_come_with_their_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let skill = SkillNode::new(Some(project), c.name("skill"));
    store.create_skill(&skill).await.unwrap();
    let [alone, on_code] = ["alone", "of the code"].map(|content| a_full_note(project, content));
    for note in [&alone, &on_code] {
        store.create_note(note).await.unwrap();
        store
            .add_skill_member(skill.id, "note", note.id)
            .await
            .unwrap();
    }
    let since = Utc::now() - chrono::Duration::seconds(2);
    let of_engine = |name: &str| format!("{}:{}", c.engine, c.name(name));
    let block = format!("{}:impl:{}:{}", c.engine, c.name("Engine"), c.name("Pilot"));
    for (kind, id, hash) in [
        (EntityType::File, c.engine.clone(), Some("hash")),
        (EntityType::Function, id_of(&c.start()), Some("hash")),
        (EntityType::Struct, of_engine("Engine"), None),
        (EntityType::Trait, of_engine("Pilot"), None),
        (EntityType::Enum, of_engine("Mode"), None),
        // Not told by a skill: neither a block, nor what is not code.
        (EntityType::Impl, block, None),
        (EntityType::Project, project.to_string(), None),
    ] {
        let linked = store.link_note_to_entity(on_code.id, &kind, &id, hash, hash);
        linked.await.unwrap();
    }
    let told = |anchors: &[NoteAnchor]| {
        let told = anchors.iter().map(|a| serde_json::to_string(a).unwrap());
        let mut told: Vec<String> = told.collect();
        told.sort();
        told
    };
    let mut own = store.get_note_anchors(on_code.id).await.unwrap();
    assert_eq!(own.len(), 7);
    own.retain(|a| !matches!(a.entity_type, EntityType::Impl | EntityType::Project));
    assert!(own.iter().all(|a| a.last_verified >= since));
    for _ in 0..2 {
        let (notes, _) = store.get_skill_members(skill.id).await.unwrap();
        assert_eq!(notes.len(), 2);
        for note in &notes {
            let expected = if note.id == on_code.id { &own[..] } else { &[] };
            assert_eq!(told(&note.anchors), told(expected), "{}", note.content);
        }
    }
    store.delete_skill(skill.id).await.unwrap();
    delete(store, &[&alone, &on_code]).await;
}

/// The notes linked to a file say that something changed there, each once.
pub async fn check_the_notes_of_a_file_are_told_it_changed(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let [on_both, on_usage, on_model] =
        ["both", "usage", "model"].map(|content| a_full_note(c.project.id, content));
    linked_to(store, &on_both, EntityType::File, &c.engine).await;
    linked_to(store, &on_usage, EntityType::File, &c.usage).await;
    linked_to(store, &on_model, EntityType::File, &c.model).await;
    store
        .link_note_to_entity(on_both.id, &EntityType::File, &c.usage, None, None)
        .await
        .unwrap();
    let changed = [
        c.engine.clone(),
        c.usage.clone(),
        c.readme.clone(),
        "/nowhere/at/all.rs".to_string(),
    ];
    let before = Utc::now() - chrono::Duration::seconds(2);
    assert_eq!(store.ping_freshness_for_files(&changed).await.unwrap(), 2);
    assert_eq!(store.ping_freshness_for_files(&[]).await.unwrap(), 0);
    for (note, told) in [(&on_both, true), (&on_usage, true), (&on_model, false)] {
        let read = store.get_note(note.id).await.unwrap().unwrap();
        let when = read.freshness_pinged_at.filter(|when| *when >= before);
        assert_eq!(when.is_some(), told, "{}", note.content);
        delete(store, &[note]).await;
    }
}

/// A decision affects what it is said to, once per entity, with what was last said of it; neither what
/// is not there, nor by a decision that is not.
pub async fn check_what_a_decision_affects(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("affected");
    e.create(store).await;
    let decision = a_dated_decision("of the engine", 1);
    store
        .create_decision_global(&decision, Some(c.project.id))
        .await
        .unwrap();
    let id = decision.id;
    let start = id_of(&c.start());
    let task = e.id(&EntityType::Task);
    let commit = e.id(&EntityType::Commit);
    for (kind, entity, why) in [
        // The label, or the snake case.
        ("File", &c.engine, Some("first")),
        ("file", &c.engine, Some("last")),
        ("Function", &start, None),
        ("Task", &task, None),
        ("commit", &commit, Some("")),
    ] {
        store
            .add_decision_affects(id, kind, entity, why)
            .await
            .unwrap_or_else(|e| panic!("{kind}: {e:#}"));
    }
    let nothing = Uuid::new_v4();
    let middle = relative(&c.usage)[1..].to_string();
    for (decision, kind, entity) in [
        (id, "Galaxy", c.engine.clone()),
        (id, "File", "/nowhere/at/all.rs".to_string()),
        (id, "File", middle.clone()),
        (id, "Task", nothing.to_string()),
        (nothing, "File", c.engine.clone()),
    ] {
        let added = store.add_decision_affects(decision, kind, &entity, None);
        assert!(added.await.is_err(), "{kind} {entity}");
        let removed = store.remove_decision_affects(decision, kind, &entity);
        assert!(removed.await.is_err(), "{kind} {entity}");
    }
    let affects = store.list_decision_affects(id).await.unwrap();
    let said: Vec<_> = affects
        .iter()
        .map(|a| {
            let kind = a.entity_type.as_str();
            (kind, a.entity_id.as_str(), a.impact_description.as_deref())
        })
        .collect();
    let expected = [
        ("Commit", commit.as_str(), None),
        ("File", c.engine.as_str(), Some("last")),
        ("Function", start.as_str(), None),
        ("Task", task.as_str(), None),
    ];
    assert_eq!(said, expected);
    assert_eq!(affects[1].entity_name.as_ref(), Some(&c.engine));
    assert_eq!(affects[2].entity_name, Some(c.name("start")));
    let of_project = store.get_project_decisions_for_graph(c.project.id).await;
    let of_project = of_project.unwrap();
    assert_eq!(of_project.len(), 1);
    assert_eq!(of_project[0].1.len(), 4);

    // From the other end, with the status that it has.
    let affecting = |kind: &'static str, entity: String, status: Option<&'static str>| async move {
        let found = store.get_decisions_affecting(kind, &entity, status).await;
        found.unwrap().iter().map(|d| d.id).collect::<Vec<_>>()
    };
    let later = a_dated_decision("later", 2);
    store.create_decision_global(&later, None).await.unwrap();
    store
        .add_decision_affects(later.id, "File", &relative(&c.engine), None)
        .await
        .unwrap();
    for path in [c.engine.clone(), relative(&c.engine)] {
        assert_eq!(affecting("File", path, None).await, [later.id, id]);
    }
    assert_eq!(affecting("function", start.clone(), None).await, [id]);
    assert!(affecting("File", c.usage.clone(), None).await.is_empty());
    assert!(affecting("File", middle, None).await.is_empty());
    store
        .update_decision(later.id, None, None, None, Some(DecisionStatus::Deprecated))
        .await
        .unwrap();
    assert_eq!(affecting("File", c.engine.clone(), None).await, [id]);
    let deprecated = affecting("File", c.engine.clone(), Some("deprecated")).await;
    assert_eq!(deprecated, [later.id]);

    // One less, then the file goes with what was said of it.
    let remove = || store.remove_decision_affects(id, "Task", &task);
    remove().await.unwrap();
    assert!(remove().await.is_err(), "there is nothing left to remove");
    store.delete_file(&c.engine).await.unwrap();
    let left = store.list_decision_affects(id).await.unwrap();
    let left: Vec<&str> = left.iter().map(|a| a.entity_type.as_str()).collect();
    assert_eq!(left, ["Commit"]);
    let of_nothing = store.list_decision_affects(nothing).await.unwrap();
    assert!(of_nothing.is_empty());
    store.delete_decision(id).await.unwrap();
    store.delete_decision(later.id).await.unwrap();
    e.remove(store).await;
}

/// The decisions that concern an entity: those that affect it; for a task those it recorded, for a file
/// those of the tasks that name it. The latest first.
pub async fn check_the_decisions_of_an_entity(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let plan = PlanNode {
        id: Uuid::new_v4(),
        title: "plan".into(),
        description: "d".into(),
        status: PlanStatus::Draft,
        created_at: at(1),
        created_by: "test".into(),
        priority: 0,
        project_id: Some(c.project.id),
        execution_context: None,
        persona: None,
    };
    store.create_plan(&plan).await.unwrap();
    let a_task = |files: &[&str]| TaskNode {
        affected_files: files.iter().map(|f| f.to_string()).collect(),
        ..TaskNode::new("d".into())
    };
    let by_the_end = a_task(&["src/engine.rs", "docs/other.md"]);
    let by_the_path = a_task(&[&c.engine]);
    let of_another = a_task(&["engine.rs.bak", "bigengine.rs", "c/engine.rs"]);
    let mut decisions = vec![];
    for (task, seconds) in [(&by_the_end, 1), (&by_the_path, 2), (&of_another, 3)] {
        store.create_task(plan.id, task).await.unwrap();
        let decision = a_dated_decision("of a task", seconds);
        store.create_decision(task.id, &decision).await.unwrap();
        decisions.push(decision.id);
    }
    let of_none = a_dated_decision("of no task", 4);
    store.create_decision_global(&of_none, None).await.unwrap();
    store
        .add_decision_affects(of_none.id, "File", &c.engine, None)
        .await
        .unwrap();
    // This one concerns it twice.
    store
        .add_decision_affects(decisions[1], "File", &c.engine, None)
        .await
        .unwrap();
    let concern = |kind: &'static str, entity: String, limit: u32| async move {
        let found = store.get_decisions_for_entity(kind, &entity, limit).await;
        found.unwrap().iter().map(|d| d.id).collect::<Vec<_>>()
    };
    let all = [of_none.id, decisions[1], decisions[0]];
    assert_eq!(concern("File", c.engine.clone(), 10).await, all);
    assert_eq!(concern("File", c.engine.clone(), 2).await, all[..2]);
    let by_the_end_of_it = concern("File", relative(&c.engine), 10).await;
    assert_eq!(by_the_end_of_it, all[..2], "no task gives this end");
    let elsewhere = concern("File", c.elsewhere.clone(), 10).await;
    assert!(elsewhere.is_empty(), "the task names a file of its project");
    store
        .add_decision_affects(of_none.id, "Task", &by_the_end.id.to_string(), None)
        .await
        .unwrap();
    let of_task = concern("task", by_the_end.id.to_string(), 10).await;
    assert_eq!(of_task, [of_none.id, decisions[0]]);
    assert!(concern("Function", id_of(&c.start()), 10).await.is_empty());
    assert!(store
        .get_decisions_for_entity("Galaxy", "x", 10)
        .await
        .is_err());

    store.delete_plan(plan.id).await.unwrap();
    for id in decisions.into_iter().chain([of_none.id]) {
        store.delete_decision(id).await.unwrap();
    }
}

/// A conversation discusses files, symbols by their name, and what it cites; how many times is counted.
pub async fn check_what_a_conversation_discussed(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("discussed");
    e.create(store).await;
    let session = a_session(Some(&c.project.slug), "of the engine", 1);
    store.create_chat_session(&session).await.unwrap();
    let said = |kind: &str, id: &str| (kind.to_string(), id.to_string());
    let (start, run) = (c.name("start"), c.name("run"));
    let plan = e.id(&EntityType::Plan);
    let discuss = |entities: Vec<(String, String)>| async move {
        store.add_discussed(session.id, &entities).await.unwrap()
    };
    let found = discuss(vec![
        said("File", &c.engine),
        // Both projects have one: it is the one of the conversation.
        said("Function", &start),
        said("Function", &run),
        said("Struct", &c.name("Engine")),
        said("Plan", &plan),
        said("Galaxy", "x"),
        // Not the name of the kind.
        said("file", &c.model),
        said("File", "/nowhere/at/all.rs"),
        said("Function", &c.name("nothing")),
    ]);
    assert_eq!(found.await, 5);
    assert_eq!(discuss(vec![said("Function", &run)]).await, 1);
    let twice = vec![said("File", &c.engine), said("File", &c.engine)];
    assert_eq!(discuss(twice).await, 2);
    assert_eq!(discuss(vec![]).await, 0);

    let discussed = |project: Option<Uuid>| async move {
        let found = store.get_session_entities(session.id, project).await;
        found.unwrap()
    };
    let of_project = discussed(Some(c.project.id)).await;
    let rows: Vec<_> = of_project
        .iter()
        .map(|d| {
            (
                d.entity_type.as_str(),
                d.entity_id.as_str(),
                d.mention_count,
            )
        })
        .collect();
    let expected = [
        ("File", c.engine.as_str(), 3),
        ("Function", run.as_str(), 2),
        // By identifier, the greatest first: `…:start_…:62`, then `…:Engine_…`.
        ("Function", start.as_str(), 1),
        ("Struct", &c.name("Engine"), 1),
    ];
    assert_eq!(rows, expected);
    let files: Vec<_> = of_project.iter().map(|d| d.file_path.as_ref()).collect();
    let engine = Some(&c.engine);
    assert_eq!(files, [None, Some(&c.usage), engine, engine]);
    // As Neo4j tells a date, whatever base it was written in.
    let told = |at: &Option<String>| at.as_deref().is_some_and(|at| at.ends_with('Z'));
    assert!(of_project.iter().all(|d| told(&d.last_mentioned_at)));
    assert!(discussed(Some(c.other.id)).await.is_empty());
    let all = discussed(None).await;
    assert_eq!(all.len(), 5);
    let cited = all.iter().find(|d| d.entity_type == "Plan").unwrap();
    assert_eq!((&cited.entity_id, &cited.file_path), (&plan, &None));
    let of_nothing = store.get_session_entities(Uuid::new_v4(), None).await;
    assert!(of_nothing.unwrap().is_empty());
    let nobody = store
        .add_discussed(Uuid::new_v4(), &[said("File", &c.engine)])
        .await;
    assert_eq!(nobody.unwrap(), 0);

    // The file goes with its symbols.
    store.delete_file(&c.engine).await.unwrap();
    let left = discussed(Some(c.project.id)).await;
    assert_eq!(left.len(), 1);
    store.delete_chat_session(session.id).await.unwrap();
    e.remove(store).await;
}

/// The files that change with what the last conversations of a project discussed.
pub async fn check_what_changes_with_what_was_discussed(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    // The readme: three times with the model, twice with the usage, once with the engine.
    let lists: [&[&String]; 6] = [
        &[&c.readme, &c.model],
        &[&c.readme, &c.model],
        &[&c.readme, &c.model],
        &[&c.readme, &c.usage],
        &[&c.readme, &c.usage],
        &[&c.readme, &c.engine],
    ];
    c.commit(store, 1, &lists).await.unwrap();
    store
        .compute_co_changed(c.project.id, None, 1, 100)
        .await
        .unwrap();
    let said = |file: &String| [("File".to_string(), file.clone())];
    let mut sessions = vec![];
    for (n, file) in (1..).zip([&c.readme, &c.usage]) {
        let session = a_session(Some(&c.project.slug), "s", n);
        store.create_chat_session(&session).await.unwrap();
        let found = store.add_discussed(session.id, &said(file)).await;
        assert_eq!(found.unwrap(), 1);
        sessions.push(session.id);
    }
    let changers = |last: i64, limit: i64| {
        let project = c.project.id;
        async move {
            let found = store.get_discussed_co_changers(project, last, limit).await;
            let found = found.unwrap().into_iter();
            found.map(|x| (x.path, x.count)).collect::<Vec<_>>()
        }
    };
    let (readme, usage, model) = (&c.readme, &c.usage, &c.model);
    assert_eq!(changers(1, 5).await, [(readme.clone(), 2)]);
    let both = [(model.clone(), 3), (usage.clone(), 2), (readme.clone(), 2)];
    assert_eq!(changers(2, 5).await, both);
    assert_eq!(changers(2, 1).await, both[..1]);
    let of_nothing = store.get_discussed_co_changers(c.other.id, 5, 5).await;
    assert!(of_nothing.unwrap().is_empty());
    for id in sessions {
        store.delete_chat_session(id).await.unwrap();
    }
}

/// The graph shows the conversations of a project that discussed something, the last updated first, with
/// their family, and what each discussed the most; and a task the files that its conversations discussed.
pub async fn check_the_graph_of_the_conversations(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("conversations");
    e.create(store).await;
    let slug = Some(c.project.slug.as_str());
    let [first, last, silent, started, origin] = [
        (slug, "first", 1),
        (slug, "last", 2),
        (slug, "silent", 3),
        (None, "started from the last", 4),
        (None, "where the first comes from", 5),
    ]
    .map(|(project, title, n)| a_session(project, title, n));
    for session in [&first, &last, &silent, &started, &origin] {
        store.create_chat_session(session).await.unwrap();
    }
    for (from, to, task) in [(&started, &last, Some(e.task.id)), (&first, &origin, None)] {
        let (from, to) = (from.id.to_string(), to.id.to_string());
        store
            .create_spawned_by_relation(&from, &to, "runner", None, task)
            .await
            .unwrap();
    }
    let file = |path: &String| ("File".to_string(), path.clone());
    for (session, files) in [
        (&first, vec![file(&c.usage)]),
        (
            &last,
            vec![file(&c.engine), file(&c.engine), file(&c.usage)],
        ),
        (
            &started,
            vec![file(&c.model), file(&c.model), file(&c.engine)],
        ),
    ] {
        let found = store.add_discussed(session.id, &files).await.unwrap();
        assert_eq!(found, files.len());
    }
    let (shown, discussed) = store.get_chat_graph_data(c.project.id, 10).await.unwrap();
    let ids: Vec<_> = shown.iter().map(|s| s.id.clone()).collect();
    let expected = [&last, &first].map(|s| s.id.to_string());
    assert_eq!(ids[..2], expected);
    // Those that they started, and those that they come from: in no order that Neo4j says.
    let (mut family, mut others) = (
        [&started, &origin].map(|s| s.id.to_string()),
        ids[2..].to_vec(),
    );
    family.sort();
    others.sort();
    assert_eq!(others, family);
    let parent_of = |s: &ChatSessionNode| {
        let of = shown.iter().find(|shown| shown.id == s.id.to_string());
        of.unwrap().parent_session_id.clone()
    };
    assert_eq!(parent_of(&started), Some(expected[0].clone()));
    assert_eq!(parent_of(&first), Some(origin.id.to_string()));
    assert_eq!(
        (shown[0].title.as_str(), shown[0].message_count),
        ("last", 0)
    );
    let of_last: Vec<_> = discussed
        .iter()
        .filter(|d| d.session_id == expected[0])
        .map(|d| {
            (
                d.entity_type.as_str(),
                d.entity_id.as_str(),
                d.mention_count,
            )
        })
        .collect();
    let of_files = [
        ("File", c.engine.as_str(), 2),
        ("File", c.usage.as_str(), 1),
    ];
    assert_eq!(of_last, of_files);
    assert_eq!(discussed.len(), 5);
    let (one, _) = store.get_chat_graph_data(c.project.id, 1).await.unwrap();
    let one: Vec<_> = one.into_iter().map(|s| s.id).collect();
    assert_eq!(one, [&last, &started].map(|s| s.id.to_string()));
    let (none, _) = store.get_chat_graph_data(c.other.id, 10).await.unwrap();
    assert!(none.is_empty());

    let task = e.id(&EntityType::Task);
    let details = store.get_task_enrichment_data(std::slice::from_ref(&task));
    let details = details.await.unwrap();
    let files: Vec<_> = details[&task]
        .discussed_files
        .iter()
        .map(|f| (f.file_path.as_str(), f.mention_count))
        .collect();
    assert_eq!(files, [(c.model.as_str(), 2), (c.engine.as_str(), 1)]);

    // Of one that discussed a lot, the ten that it said the most.
    let more: Vec<TaskNode> = (0..10).map(|_| TaskNode::new("t".into())).collect();
    for task in &more {
        store.create_task(e.plan.id, task).await.unwrap();
    }
    let said = more.iter().map(|t| ("Task".to_string(), t.id.to_string()));
    let said: Vec<_> = said.chain([file(&c.readme), file(&c.readme)]).collect();
    store.add_discussed(first.id, &said).await.unwrap();
    let (_, discussed) = store.get_chat_graph_data(c.project.id, 10).await.unwrap();
    let of_first = discussed.iter().filter(|d| d.session_id == expected[1]);
    let of_first: Vec<_> = of_first.map(|d| d.mention_count).collect();
    assert_eq!(of_first, [2, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    for session in [&started, &first, &last, &silent, &origin] {
        store.delete_chat_session(session.id).await.unwrap();
    }
    e.remove(store).await;
}

/// The notes that assert something are checked in turn, the one that waited the longest first. The check
/// is kept, and what it changes when it says so.
pub async fn check_the_notes_that_assert_are_checked_in_turn(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let dated = |content: &str, seconds| Note {
        created_at: at(seconds),
        ..a_full_note(c.project.id, content)
    };
    let rule = serde_json::json!({"check_type": "exists", "target": "file:src/lib.rs"});
    let ruled = Note {
        assertion_rule: Some(serde_json::from_value(rule).unwrap()),
        ..dated("has a rule", 2)
    };
    let said = Note {
        note_type: NoteType::Assertion,
        ..dated("says that it asserts", 1)
    };
    let quiet = dated("asserts nothing", 0);
    let all = [&ruled, &said, &quiet];
    for note in all {
        store.create_note(note).await.unwrap();
    }
    let turns = || async {
        let turns = store.list_assertion_notes(1_000_000).await.unwrap();
        let turns = turns.into_iter().map(|n| n.id);
        let turns = turns.filter(|id| all.iter().any(|n| n.id == *id));
        turns.collect::<Vec<_>>()
    };
    assert_eq!(turns().await, [said.id, ruled.id]);

    let checked = |passed, message: &str| AssertionResult {
        passed,
        message: message.to_string(),
        details: Some(serde_json::json!({"seen": ["é", 1]})),
        checked_at: at(50),
    };
    let (kept, broken) = (checked(true, "there"), checked(false, "gone"));
    let record =
        |id, result, status, reason| store.record_assertion_check(id, result, status, reason);
    record(said.id, &kept, None, None).await.unwrap();
    assert_eq!(turns().await, [ruled.id, said.id]);
    let stale = Some(NoteStatus::NeedsReview);
    let recorded = record(ruled.id, &broken, stale, Some("« gone »"));
    recorded.await.unwrap();
    record(Uuid::new_v4(), &broken, stale, None).await.unwrap();
    assert_eq!(turns().await, [said.id, ruled.id]);
    for (note, result, status, reason) in [
        (&said, &kept, NoteStatus::Active, None),
        (&ruled, &broken, NoteStatus::NeedsReview, Some("« gone »")),
    ] {
        let read = store.get_note(note.id).await.unwrap().unwrap();
        let json = |r: &AssertionResult| serde_json::to_value(r).unwrap();
        assert_eq!(json(&read.last_assertion_result.unwrap()), json(result));
        assert_eq!(
            (read.status, read.revision_reason.as_deref()),
            (status, reason)
        );
    }
    delete(store, &all).await;
}

/// What nothing is linked to in a project: its notes, its decisions, the commits of its work, its skills.
pub async fn check_what_nothing_is_linked_to(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let project = c.project.id;
    let file = a_file(&c.engine, "rust", project);
    store.batch_upsert_files(&[file]).await.unwrap();
    let [alone, on_code, theirs] = [
        a_full_note(project, &"é".repeat(100)),
        a_full_note(project, "on the code"),
        a_full_note(c.other.id, "theirs"),
    ];
    store.create_note(&alone).await.unwrap();
    store.create_note(&theirs).await.unwrap();
    linked_to(store, &on_code, EntityType::File, &c.engine).await;
    let [made, empty] = ["made", "empty"].map(|name| SkillNode::new(Some(project), name));
    for skill in [&made, &empty] {
        store.create_skill(skill).await.unwrap();
    }
    let added = store.add_skill_member(made.id, "note", on_code.id);
    added.await.unwrap();

    // Of a task, and of the project itself; and what a task led to, through its plan too: it is there once.
    let plan = super::analysis::a_plan(project);
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode::new("what to do".to_string());
    store.create_task(plan.id, &task).await.unwrap();
    let decisions = ["of a task", "that affects", "of the project"].map(|d| a_dated_decision(d, 1));
    let [of_a_task, affecting, of_the_project] = &decisions;
    for decision in [of_a_task, affecting] {
        store.create_decision(task.id, decision).await.unwrap();
    }
    let created = store.create_decision_global(of_the_project, Some(project));
    created.await.unwrap();
    let affects = store.add_decision_affects(affecting.id, "File", &c.engine, None);
    affects.await.unwrap();
    let [led, touching, of_nobody] = [1, 2, 3].map(|n| c.a_commit(n));
    for commit in [&led, &touching, &of_nobody] {
        store.create_commit(commit).await.unwrap();
    }
    let linked = store.link_commit_to_plan(&led.hash, plan.id);
    linked.await.unwrap();
    for commit in [&led, &touching] {
        let linked = store.link_commit_to_task(&commit.hash, task.id);
        linked.await.unwrap();
    }
    let touches = [c.engine.clone().into()];
    let touches = store.create_commit_touches(&touching.hash, &touches);
    touches.await.unwrap();

    let told = store.audit_knowledge_gaps(project).await.unwrap();
    let line = |id: &str, text: &str| format!("{} — {text}", &id[..8]);
    let of = |id: Uuid, text: &str| line(&id.to_string(), text);
    assert_eq!(told.orphan_notes, [of(alone.id, &"é".repeat(80))]);
    let mut undecided = [
        of(of_a_task.id, "of a task"),
        of(of_the_project.id, "of the project"),
    ];
    undecided.sort();
    assert_eq!(told.decisions_without_affects, undecided);
    let commit = line(&led.hash, &led.message);
    assert_eq!(told.commits_without_touches, [commit]);
    assert_eq!(told.skills_without_members, [of(empty.id, "empty")]);
    let totals = [
        told.orphan_notes_total,
        told.decisions_without_affects_total,
        told.commits_without_touches_total,
        told.skills_without_members_total,
    ];
    assert_eq!((totals, told.total_gaps), ([1, 2, 1, 1], 5));
    let nowhere = store.audit_knowledge_gaps(Uuid::new_v4()).await.unwrap();
    assert_eq!(nowhere.total_gaps, 0);

    for skill in [&made, &empty] {
        store.delete_skill(skill.id).await.unwrap();
    }
    delete(store, &[&alone, &on_code, &theirs]).await;
    store.delete_plan(plan.id).await.unwrap();
    for decision in &decisions {
        store.delete_decision(decision.id).await.unwrap();
    }
    for commit in [&led, &touching, &of_nobody] {
        store.delete_commit(&commit.hash).await.unwrap();
    }
}

/// The relationships of the whole base, by type.
pub async fn check_the_relationships_are_counted(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let file = a_file(&c.engine, "rust", c.project.id);
    store.batch_upsert_files(&[file]).await.unwrap();
    let note = a_full_note(c.project.id, "on the code");
    linked_to(store, &note, EntityType::File, &c.engine).await;
    let counts = store.count_relationships().await.unwrap();
    let types: Vec<&str> = counts.iter().map(|c| c.rel_type.as_str()).collect();
    assert!(types.is_sorted(), "{types:?}");
    let linked = |t: &RelTypeCount| t.rel_type == "LINKED_TO" && t.count >= 1;
    assert_eq!(counts.iter().filter(|c| linked(c)).count(), 1);
    delete(store, &[&note]).await;
}
