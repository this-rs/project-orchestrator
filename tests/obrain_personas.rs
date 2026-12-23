//! The personas on obrain (`src/obrain/persona/`): what only this backend does. A link, a scope, a merge or
//! an upkeep, cut at any engine write, is once reopened whole or absent; what could not be read at open
//! refuses by name; what a persona knows follows the code; the communities that the analysis wrote give
//! scopes and proposals.
//!
//! The behaviour shared with Neo4j is in `tests/common/personas.rs` (`persona_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use common::code_graph::{a_file, id_of, CodeBase};
use common::feature_graphs::{a_feature_graph, included};
use common::knowledge::{a_dated_decision, a_full_note};
use common::on_obrain::{hurt, node_of, nothing_unread, refused, reopened, written};
use common::personas::{a_persona, told};
use obrain_common::types::Value;
use obrain_core::graph::Direction;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{etiquettes, Interruption, ObrainGraphStore};
use uuid::Uuid;

async fn created(s: &ObrainGraphStore, project: Uuid, name: &str) -> PersonaNode {
    let persona = a_persona(project, name);
    s.create_persona(&persona).await.unwrap();
    persona
}

/// How many edges of this relation leave a persona on disk.
async fn edges_of(
    s: ObrainGraphStore,
    path: &std::path::Path,
    persona: Uuid,
    relation: &'static str,
) -> (ObrainGraphStore, usize) {
    let (told, count) = std::sync::mpsc::channel();
    let s = hurt(s, path, move |db| {
        let persona = node_of(db, "Persona", "id", &persona.to_string());
        let edges = db.store().edges_from(persona, Direction::Outgoing);
        let edges = edges.into_iter();
        let of = edges.filter(|(_, e)| db.store().edge_type(*e).as_deref() == Some(relation));
        told.send(of.count()).unwrap();
    })
    .await;
    (s, count.recv().unwrap())
}

async fn files_of(s: &ObrainGraphStore, persona: Uuid) -> Vec<String> {
    told(&s.get_persona_subgraph(persona).await.unwrap().files)
}

/// A link cut anywhere is there with its weight or is not there; weighted again, it has the old weight or
/// the new one.
#[tokio::test]
async fn a_link_of_a_persona_is_written_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let p = created(&s, c.project.id, "p").await;
    let link = |weight: &str| vec![format!("file:{}={weight}", c.engine)];
    for (weight, shown, before) in [(0.5, "0.5", vec![]), (0.75, "0.75", link("0.5"))] {
        for k in 1.. {
            s.interrompre_au_prochain(Interruption::AvantEtape(k));
            let done = s.add_persona_file(p.id, &c.engine, weight).await.is_ok();
            s = reopened(s, &path).await;
            nothing_unread(&s);
            let after = files_of(&s, p.id).await;
            if done {
                assert_eq!(after, link(shown));
                assert!(k > 3, "the marker, the weight, the marker: {k}");
                break;
            }
            assert!(after == before || after == link(shown), "{k}: {after:?}");
            // Back to what it was.
            match before.is_empty() {
                true => s.remove_persona_file(p.id, &c.engine).await.unwrap(),
                false => s.add_persona_file(p.id, &c.engine, 0.5).await.unwrap(),
            }
        }
    }
}

/// What is said twice is drawn once, and not written again.
#[tokio::test]
async fn a_link_of_a_persona_is_drawn_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let [child, parent] = ["child", "parent"].map(|name| a_persona(c.project.id, name));
    for persona in [&child, &parent] {
        s.create_persona(persona).await.unwrap();
    }
    s.add_persona_file(child.id, &c.engine, 0.5).await.unwrap();
    s.add_persona_extends(child.id, parent.id).await.unwrap();
    s.interrompre_au_prochain(Interruption::AvantEtape(1));
    s.add_persona_file(child.id, &c.engine, 0.5).await.unwrap();
    s.add_persona_extends(child.id, parent.id).await.unwrap();
    let (s, known) = edges_of(s, &path, child.id, "KNOWS").await;
    let (_, extended) = edges_of(s, &path, child.id, "EXTENDS").await;
    assert_eq!((known, extended), (1, 1));
}

/// A persona has one scope, the old one or the new one, wherever the change is cut.
#[tokio::test]
async fn a_scope_is_replaced_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let p = created(&s, c.project.id, "p").await;
    let graphs = ["one", "two"].map(|name| a_feature_graph(c.project.id, name));
    for (graph, file) in graphs.iter().zip([&c.engine, &c.usage]) {
        s.create_feature_graph(graph).await.unwrap();
        s.add_entity_to_feature_graph(graph.id, "file", file, None, None)
            .await
            .unwrap();
    }
    s.set_persona_feature_graph(p.id, graphs[0].id)
        .await
        .unwrap();
    for k in 1.. {
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s
            .set_persona_feature_graph(p.id, graphs[1].id)
            .await
            .is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let scope = s.get_persona_subgraph(p.id).await.unwrap().feature_graph_id;
        let scope = scope.expect("it always has one");
        assert!(k > 1 || scope == graphs[0].id, "nothing was written yet");
        // Each of the two files says it as well: one of them alone leads to the persona.
        let mut led = Vec::new();
        for (graph, file) in graphs.iter().zip([&c.engine, &c.usage]) {
            let found = s.find_personas_for_file(file, c.project.id).await.unwrap();
            led.extend(found.iter().map(|_| graph.id));
        }
        assert_eq!(led, [scope], "{k}");
        if done {
            assert!(scope == graphs[1].id && k > 4, "{k}");
            break;
        }
        s.set_persona_feature_graph(p.id, graphs[0].id)
            .await
            .unwrap();
    }
    // The one that it has: nothing is written.
    s.interrompre_au_prochain(Interruption::AvantEtape(1));
    s.set_persona_feature_graph(p.id, graphs[1].id)
        .await
        .unwrap();
    // A base written elsewhere may give it two: one is left, which is not drawn again.
    let (persona, other) = (p.id.to_string(), graphs[0].id.to_string());
    let s = hurt(s, &path, move |db| {
        let persona = node_of(db, "Persona", "id", &persona);
        db.create_edge(
            persona,
            node_of(db, "FeatureGraph", "id", &other),
            "SCOPED_TO",
        );
    })
    .await;
    s.set_persona_feature_graph(p.id, graphs[1].id)
        .await
        .unwrap();
    let (s, edges) = edges_of(s, &path, p.id, "SCOPED_TO").await;
    assert_eq!(edges, 1);
    let scope = s.get_persona_subgraph(p.id).await.unwrap().feature_graph_id;
    assert_eq!(scope, Some(graphs[1].id));
    s.remove_persona_feature_graph(p.id).await.unwrap();
    let s = reopened(s, &path).await;
    let scope = s.get_persona_subgraph(p.id).await.unwrap().feature_graph_id;
    assert_eq!(scope, None);
}

/// A persona deleted, cut anywhere, is there with its links or is gone, and those who inherited from it know
/// it.
#[tokio::test]
async fn a_persona_is_deleted_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let child = created(&s, c.project.id, "child").await;
    for k in 1.. {
        let p = created(&s, c.project.id, "p").await;
        s.add_persona_file(p.id, &c.engine, 0.5).await.unwrap();
        s.add_persona_file(p.id, &c.usage, 0.5).await.unwrap();
        s.add_persona_extends(child.id, p.id).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.delete_persona(p.id).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let there = s.get_persona(p.id).await.unwrap().is_some();
        assert_eq!(there, k == 1, "{k}");
        let parents = s.get_persona_subgraph(child.id).await.unwrap().parents;
        assert_eq!(parents.len(), usize::from(there), "{k}");
        let known = s.find_personas_for_file(&c.engine, c.project.id).await;
        assert_eq!(known.unwrap().len(), usize::from(there), "{k}");
        if there {
            assert_eq!(files_of(&s, p.id).await.len(), 2);
            s.delete_persona(p.id).await.unwrap();
        }
        if done {
            assert!(k > 6, "the marker, four edges, the node: {k}");
            break;
        }
    }
}

/// A merge cut anywhere leaves both personas, or the one that has all that both had; asked again, it ends
/// the same.
#[tokio::test]
async fn a_merge_cut_anywhere_is_taken_up() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let note = a_full_note(c.project.id, "of the second");
    s.create_note(&note).await.unwrap();
    for k in 1.. {
        let kept = created(&s, c.project.id, "kept").await;
        let merged = created(&s, c.project.id, "merged").await;
        s.add_persona_file(kept.id, &c.engine, 0.25).await.unwrap();
        s.add_persona_file(merged.id, &c.engine, 0.5).await.unwrap();
        s.add_persona_file(merged.id, &c.usage, 0.75).await.unwrap();
        s.add_persona_note(merged.id, note.id, 1.0).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.merge_personas(kept.id, merged.id).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        if s.get_persona(merged.id).await.unwrap().is_some() {
            assert!(!done, "{k}");
            assert_eq!(files_of(&s, merged.id).await.len(), 2, "{k}");
            s.merge_personas(kept.id, merged.id).await.unwrap();
        }
        let all = s.get_persona_subgraph(kept.id).await.unwrap();
        let expected = [
            format!("file:{}=0.75", c.usage),
            format!("file:{}=0.5", c.engine),
        ];
        assert_eq!(told(&all.files), expected, "{k}");
        assert_eq!(told(&all.notes), [format!("note:{}=1", note.id)], "{k}");
        s.delete_persona(kept.id).await.unwrap();
        if done {
            assert!(k > 10, "{k}");
            break;
        }
    }
}

/// An upkeep cut anywhere leaves each link with its weight of before or of after, and each persona with
/// what it was or what it is: never a history without its status.
#[tokio::test]
async fn an_upkeep_cut_anywhere_leaves_whole_personas() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let project = c.project.id;
    for k in 1.. {
        let mut tired = a_persona(project, "tired");
        tired.energy = 0.1;
        tired.energy_history = vec![0.1; 4];
        tired.energy_boost_accumulated = 0.2;
        s.create_persona(&tired).await.unwrap();
        s.add_persona_file(tired.id, &c.engine, 1.0).await.unwrap();
        s.add_persona_file(tired.id, &c.usage, 0.05).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.maintain_personas(project).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        for link in files_of(&s, tired.id).await {
            let weight = link.rsplit_once('=').unwrap().1.to_string();
            assert!(["1", "0.95", "0.05"].contains(&&*weight), "{k}: {link}");
        }
        let now = s.get_persona(tired.id).await.unwrap().unwrap();
        let told = (
            now.energy_history.len(),
            now.status,
            now.energy_boost_accumulated,
        );
        let before = (4, PersonaStatus::Active, 0.2);
        let after = (5, PersonaStatus::Dormant, 0.0);
        assert!(told == before || told == after, "{k}: {told:?}");
        s.delete_persona(tired.id).await.unwrap();
        if done {
            assert!(told == after && k > 8, "{k}: {told:?}");
            break;
        }
    }
}

/// What a persona knows of a function follows it when it moves, and goes with it.
#[tokio::test]
async fn what_a_persona_knows_follows_the_code() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let p = created(&s, c.project.id, "p").await;
    let start = c.start();
    s.add_persona_function(p.id, &id_of(&start), 0.5)
        .await
        .unwrap();
    s.add_persona_file(p.id, &c.engine, 0.5).await.unwrap();
    let moved = FunctionNode {
        line_start: 162,
        line_end: 170,
        ..start
    };
    s.batch_upsert_functions(std::slice::from_ref(&moved))
        .await
        .unwrap();
    let s = reopened(s, &path).await;
    let known = s.get_persona_subgraph(p.id).await.unwrap();
    assert_eq!(
        told(&known.functions),
        [format!("function:{}=0.5", id_of(&moved))]
    );
    s.delete_file(&c.engine).await.unwrap();
    let known = s.get_persona_subgraph(p.id).await.unwrap();
    assert_eq!(known.stats.total_entities, 0);

    // What is not there is not linked, and says so.
    for (persona, file) in [(p.id, "/nowhere.rs"), (Uuid::new_v4(), c.usage.as_str())] {
        refused(s.add_persona_file(persona, file, 0.5).await, "introuvable");
    }
    refused(
        s.add_persona_skill(p.id, Uuid::new_v4()).await,
        "introuvable",
    );
    refused(
        s.set_persona_feature_graph(p.id, Uuid::new_v4()).await,
        "introuvable",
    );
    let weightless = s.add_persona_file(p.id, &c.usage, f64::NAN).await;
    refused(weightless, "non fini");
    refused(s.merge_personas(p.id, Uuid::new_v4()).await, "introuvable");
    assert!(files_of(&s, p.id).await.is_empty());
}

/// Of several files of one end of path, the one of the project, then the nearest to the root.
#[tokio::test]
async fn the_end_of_a_path_names_one_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let nested = c.engine.replace("/src/", "/crates/a/src/");
    s.batch_upsert_files(&[a_file(&nested, "rust", c.project.id)])
        .await
        .unwrap();
    for (project, expected) in [(c.project.id, &c.engine), (c.other.id, &c.elsewhere)] {
        let p = created(&s, project, "p").await;
        s.add_persona_file(p.id, "src/engine.rs", 0.5)
            .await
            .unwrap();
        assert_eq!(files_of(&s, p.id).await, [format!("file:{expected}=0.5")]);
        // To take out, every one of them; but not by the end of a name.
        s.add_persona_file(p.id, &nested, 0.5).await.unwrap();
        s.remove_persona_file(p.id, "ngine.rs").await.unwrap();
        assert_eq!(files_of(&s, p.id).await.len(), 2);
        s.remove_persona_file(p.id, "src/engine.rs").await.unwrap();
        assert!(files_of(&s, p.id).await.is_empty());
    }
}

/// What could not be read at open is named wherever it would be missed; what it does not touch answers.
#[tokio::test]
async fn what_could_not_be_read_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let project = c.project.id;
    let lost = created(&s, project, "lost").await;
    let heir = created(&s, project, "heir").await;
    let reads = created(&s, project, "reads").await;
    let fine = created(&s, project, "fine").await;
    let (note, decision) = (a_full_note(project, "n"), a_dated_decision("d", 1));
    s.create_note(&note).await.unwrap();
    s.create_decision_global(&decision, None).await.unwrap();
    s.add_persona_file(lost.id, &c.engine, 0.9).await.unwrap();
    s.add_persona_extends(heir.id, lost.id).await.unwrap();
    s.add_persona_note(reads.id, note.id, 0.5).await.unwrap();
    s.add_persona_file(fine.id, &c.usage, 0.9).await.unwrap();
    s.add_persona_decision(fine.id, decision.id, 0.5)
        .await
        .unwrap();
    let undecided = a_dated_decision("lost", 2);
    s.create_decision_global(&undecided, None).await.unwrap();
    let (l, n, d) = (
        lost.id.to_string(),
        note.id.to_string(),
        undecided.id.to_string(),
    );
    let (twin, model) = (fine.id.to_string(), c.model.clone());
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Persona", "id", &l), "name");
        db.remove_node_property(node_of(db, "Note", "id", &n), "created_at");
        db.remove_node_property(node_of(db, "Decision", "id", &d), "rationale");
        // Another node of the same identifier, that knows another file.
        let first = db.get_node(node_of(db, "Persona", "id", &twin)).unwrap();
        let second = etiquettes::creer(db, "Persona");
        for (key, value) in first.properties.iter() {
            db.set_node_property(second, key.as_str(), value.clone());
        }
        db.create_edge(second, node_of(db, "File", "path", &model), "KNOWS");
    })
    .await;
    assert_eq!(s.rapport_d_ouverture().en_quarantaine.len(), 4);
    refused(
        s.find_personas_for_file(&c.model, project).await,
        "partielle",
    );
    let of_decision = s.find_relevant_personas_for_decision(undecided.id, project);
    refused(of_decision.await, "quarantaine");

    refused(s.get_persona_subgraph(heir.id).await, "partielle");
    refused(s.get_persona_subgraph(reads.id).await, "partiel");
    let of_engine = s.find_personas_for_file(&c.engine, project).await;
    refused(of_engine, "partielle");
    refused(
        s.find_adjacent_personas(&c.usage, project).await,
        "partielle",
    );
    let of_text = s.find_relevant_personas_for_note(std::slice::from_ref(&c.engine), project);
    refused(of_text.await, "partielle");
    let again = PersonaNode {
        id: lost.id,
        ..a_persona(project, "again")
    };
    refused(s.create_persona(&again).await, "réservé");

    let known = s.get_persona_subgraph(fine.id).await.unwrap();
    assert_eq!((known.files.len(), known.decisions.len()), (1, 1));
    let of_usage = s.find_personas_for_file(&c.usage, project).await.unwrap();
    assert_eq!(of_usage.len(), 1);
    // The link to what does not read can be taken out.
    s.remove_persona_extends(heir.id, lost.id).await.unwrap();
    s.remove_persona_note(reads.id, note.id).await.unwrap();
    for persona in [&heir, &reads] {
        let nothing = s.get_persona_subgraph(persona.id).await.unwrap();
        assert_eq!(nothing.stats.total_entities, 0);
    }
}

/// The files of a project in the communities that the analysis found: `communities[n]` files in the `n`-th,
/// under a directory of its own.
async fn in_communities(
    s: ObrainGraphStore,
    path: &std::path::Path,
    c: &CodeBase,
    communities: &[(i64, usize, Option<&'static str>)],
) -> (ObrainGraphStore, Vec<Vec<String>>) {
    let root = c.engine.strip_suffix("/src/engine.rs").unwrap();
    let of = |(id, count, _): &(i64, usize, _)| {
        let file = |n| format!("{root}/zone{id}/file{n}.rs");
        (0..*count).map(file).collect::<Vec<_>>()
    };
    let files: Vec<Vec<String>> = communities.iter().map(of).collect();
    let nodes = files.iter().flatten();
    let nodes: Vec<FileNode> = nodes.map(|f| a_file(f, "rust", c.project.id)).collect();
    s.batch_upsert_files(&nodes).await.unwrap();
    let (all, communities) = (files.clone(), communities.to_vec());
    let s = hurt(s, path, move |db| {
        // hors-poser: as the analysis writes them, but one that has no label.
        for (files, (id, _, label)) in all.iter().zip(communities) {
            for file in files {
                let node = node_of(db, "File", "path", file);
                db.set_node_property(node, "fabric_community_id", Value::from(id));
                // The one of the calls alone counts less than that of all the layers.
                db.set_node_property(node, "community_id", Value::from(99_i64));
                if let Some(label) = label {
                    db.set_node_property(node, "fabric_community_label", Value::from(label));
                }
            }
        }
    })
    .await;
    (s, files)
}

/// The communities that no persona covers are proposed, the largest first. A persona gets for scope the
/// graph of the community that it knows best; one is made of its files when there is none.
#[tokio::test]
async fn the_communities_give_scopes_and_proposals() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let project = c.project.id;
    // A code that was never analysed has no community.
    assert!(s.detect_personas(project).await.unwrap().is_empty());
    assert_eq!(s.auto_scope_to_feature_graphs(project).await.unwrap(), 0);
    let zones = [
        (1, 3, Some("The Core! Zone")),
        (2, 5, None),
        (3, 2, Some("small")),
        (4, 3, Some("covered")),
    ];
    let (s, files) = in_communities(s, &path, &c, &zones).await;
    let covered = a_feature_graph(project, "of the fourth");
    s.create_feature_graph(&covered).await.unwrap();
    s.add_entity_to_feature_graph(covered.id, "file", &files[3][0], None, None)
        .await
        .unwrap();

    let proposals = s.detect_personas(project).await.unwrap();
    let proposed: Vec<_> = proposals
        .iter()
        .map(|p| (p.community_id, p.suggested_name.as_str(), p.file_count))
        .collect();
    assert_eq!(
        proposed,
        [
            (2, "zone2-expert", 5),
            (4, "covered-expert", 3),
            (1, "the-core-zone-expert", 3),
        ]
    );
    assert_eq!(proposals[0].sample_files, files[1]);
    assert_eq!(proposals[0].confidence, 0.25, "five of twenty files");

    let fourth = created(&s, project, "fourth").await;
    let first = created(&s, project, "first").await;
    let second = created(&s, project, "second").await;
    let kept = created(&s, project, "kept").await;
    let settled = created(&s, project, "settled").await;
    let mine = a_feature_graph(project, "mine");
    s.create_feature_graph(&mine).await.unwrap();
    for persona in [&kept, &settled] {
        s.set_persona_feature_graph(persona.id, mine.id)
            .await
            .unwrap();
    }
    let mut archived = a_persona(project, "archived");
    archived.status = PersonaStatus::Archived;
    s.create_persona(&archived).await.unwrap();
    for (persona, file, weight) in [
        (&fourth, &files[3][1], 0.5),
        // Two files of the first community weigh more than a heavy one of the second.
        (&first, &files[0][0], 0.1),
        (&first, &files[0][1], 0.1),
        (&first, &files[1][0], 1.0),
        (&second, &files[1][0], 0.5),
        // No graph includes the first community yet, nor the third: they keep the scope that they have.
        (&kept, &files[0][0], 0.5),
        (&settled, &files[2][0], 0.5),
        (&archived, &files[3][0], 0.5),
    ] {
        s.add_persona_file(persona.id, file, weight).await.unwrap();
    }
    // `kept` is looked at before or after `first`, whose graph then covers it.
    let scoped = s.auto_scope_to_feature_graphs(project).await.unwrap();
    assert!((3..=4).contains(&scoped), "{scoped}");
    let scope = |p: Uuid| {
        let s = &s;
        async move { s.get_persona_subgraph(p).await.unwrap().feature_graph_id }
    };
    assert_eq!(scope(fourth.id).await, Some(covered.id));
    assert_eq!(scope(archived.id).await, None);
    assert_eq!(scope(settled.id).await, Some(mine.id));
    for (persona, name, of) in [
        (first.id, "The Core! Zone", &files[0]),
        (second.id, "community-2", &files[1]),
    ] {
        let graph = scope(persona).await.expect("one was made");
        let graph = s.get_feature_graph_detail(graph).await.unwrap().unwrap();
        assert_eq!(
            (&*graph.graph.name, graph.graph.entry_function.as_ref()),
            (name, None)
        );
        let file = |f: &String| ("File".to_string(), f.clone(), "support".to_string());
        assert_eq!(included(&graph), of.iter().map(file).collect::<Vec<_>>());
    }

    // Again: every community has its graph, no other is made.
    let graphs = s.list_feature_graphs(Some(project)).await.unwrap().len();
    assert_eq!(s.auto_scope_to_feature_graphs(project).await.unwrap(), 4);
    let after = s.list_feature_graphs(Some(project)).await.unwrap().len();
    assert_eq!((graphs, after), (4, 4));
    // A graph that has the name of a community, and none of its files yet, is completed.
    let named = a_feature_graph(project, "small");
    s.create_feature_graph(&named).await.unwrap();
    s.add_entity_to_feature_graph(named.id, "file", &c.readme, None, None)
        .await
        .unwrap();
    let third = created(&s, project, "third").await;
    s.add_persona_file(third.id, &files[2][0], 0.5)
        .await
        .unwrap();
    s.auto_scope_to_feature_graphs(project).await.unwrap();
    assert_eq!(scope(third.id).await, Some(named.id));
    let completed = s.get_feature_graph_detail(named.id).await.unwrap().unwrap();
    assert_eq!(completed.entities.len(), 1 + files[2].len());
    s.delete_persona(third.id).await.unwrap();
    assert!(s.detect_personas(project).await.unwrap().is_empty());
    let thresholds = s.compute_adaptive_thresholds(project).await.unwrap();
    assert_eq!(
        (thresholds.sample_size, thresholds.confidence_p90),
        (8, 20.0)
    );
    // Of two graphs of a community, the one that includes the most of it, whatever their identifiers.
    let ids = std::iter::repeat_with(Uuid::new_v4);
    for id in [
        ids.clone().find(|id| *id > covered.id).unwrap(),
        ids.clone().find(|id| *id < covered.id).unwrap(),
    ] {
        let wider = FeatureGraphNode {
            id,
            ..a_feature_graph(project, "wider")
        };
        s.create_feature_graph(&wider).await.unwrap();
        for file in &files[3][..2] {
            s.add_entity_to_feature_graph(wider.id, "file", file, None, None)
                .await
                .unwrap();
        }
        s.auto_scope_to_feature_graphs(project).await.unwrap();
        assert_eq!(scope(fourth.id).await, Some(wider.id));
        s.delete_feature_graph(wider.id).await.unwrap();
    }
}

/// Of the links that fall far below the others, an upkeep keeps those that served lately, when the base says
/// when: this backend dates none.
#[tokio::test]
async fn a_link_that_served_lately_stays() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let p = created(&s, c.project.id, "p").await;
    for n in 0..12 {
        let note = a_full_note(c.project.id, &format!("n{n}"));
        s.create_note(&note).await.unwrap();
        s.add_persona_note(p.id, note.id, 0.9).await.unwrap();
    }
    // As far below, but a note: it stays.
    let note = a_full_note(c.project.id, "light");
    s.create_note(&note).await.unwrap();
    s.add_persona_note(p.id, note.id, 0.4).await.unwrap();
    for file in [&c.engine, &c.usage] {
        s.add_persona_file(p.id, file, 0.4).await.unwrap();
    }
    let (persona, engine) = (p.id.to_string(), c.engine.clone());
    let s = hurt(s, &path, move |db| {
        let (persona, engine) = (
            node_of(db, "Persona", "id", &persona),
            node_of(db, "File", "path", &engine),
        );
        let edges = db.store().edges_from(persona, Direction::Outgoing);
        let (_, edge) = edges.into_iter().find(|(n, _)| *n == engine).unwrap();
        // hors-poser: what another tool may have written.
        let now = chrono::Utc::now().to_rfc3339();
        db.set_edge_property(edge, "last_activated", Value::from(now));
    })
    .await;
    // As the reference: those that go for being far below the others are not told among the too weak.
    let (faded, weak, _) = s.maintain_personas(c.project.id).await.unwrap();
    assert_eq!((faded, weak), (15, 0));
    assert_eq!(
        files_of(&s, p.id).await,
        [format!("file:{}=0.38", c.engine)]
    );
}

/// One synapse is two edges, one each way: an edge alone, which a base written elsewhere may hold, does not
/// link two personas.
#[tokio::test]
async fn half_a_synapse_does_not_link_two_personas() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let mut notes = Vec::new();
    let mut personas = Vec::new();
    for name in ["a", "b"] {
        let (persona, note) = (
            created(&s, c.project.id, name).await,
            a_full_note(c.project.id, name),
        );
        s.create_note(&note).await.unwrap();
        s.add_persona_note(persona.id, note.id, 0.5).await.unwrap();
        personas.push(persona.id);
        notes.push(note.id.to_string());
    }
    let s = hurt(s, &path, move |db| {
        let [from, to] = [&notes[0], &notes[1]].map(|id| node_of(db, "Note", "id", id));
        let edge = db.create_edge(from, to, "SYNAPSE");
        // hors-poser: a number, which the WAL recovers.
        db.set_edge_property(edge, "weight", Value::from(0.9));
    })
    .await;
    let linked = s.find_synapse_linked_personas(personas[0]).await.unwrap();
    assert!(linked.is_empty(), "{linked:?}");
}
