//! The analysis of the code on obrain (`src/obrain/code/{analyse,mesures,cartes,processus}.rs`,
//! `src/obrain/bilans.rs`): what only this backend does. A card or a process cut at any engine write is once
//! reopened whole, out of date or absent; an analysis that finds nothing new writes nothing; what could not
//! be read at open is not counted. And a whole analysis, from the graph to what is read back.
//!
//! The behaviour shared with Neo4j is in `tests/common/analysis.rs` (`analysis_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::sync::Arc;

use common::analysis::{a_card, a_plan, ranked};
use common::code_graph::{a_call, a_file, a_function, id_of, CodeBase};
use common::knowledge::{a_full_note, a_session};
use common::on_obrain::{hurt, node_of, nothing_unread, refused, reopened, written};
use obrain_common::types::Value;
use obrain_core::graph::Direction;
use project_orchestrator::graph::engine::{AnalyticsEngine, GraphAnalyticsEngine};
use project_orchestrator::graph::models::*;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::EntityType;
use project_orchestrator::obrain::{Interruption, ObrainGraphStore};
use uuid::Uuid;

/// A card cut anywhere is the old one, the new one, or says that it is out of date.
#[tokio::test]
async fn a_card_is_written_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let given = |rank: f64, shape: u64| {
        let card = |path: &String| ContextCard {
            cc_community_label: format!("ranked {rank}"),
            cc_structural_dna: vec![rank; 3],
            cc_computed_at: format!("2026-12-2{shape}T00:00:00Z"),
            ..a_card(path, (rank, rank), shape)
        };
        [&c.engine, &c.usage].map(card)
    };
    let (old, new) = (given(0.25, 1), given(0.75, 2));
    let project = c.project.id.to_string();
    let read = |card: &ContextCard| serde_json::to_value(card).unwrap();
    let same = |a: &ContextCard, b: &ContextCard| read(a) == read(b);
    for k in 1.. {
        s.batch_save_context_cards(&old).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.batch_save_context_cards(&new).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let (mut news, mut stale) = (0, 0);
        for (old, new) in old.iter().zip(&new) {
            let now = s.get_context_card(&new.path, &project).await.unwrap();
            let now = now.expect("it keeps a card");
            match now.cc_version {
                -1 => stale += 1,
                _ if same(&now, new) => news += 1,
                _ => assert!(same(&now, old), "{k}: {now:?}"),
            }
        }
        assert!(stale <= 1, "{k}: they are written one after the other");
        if done {
            // Out of date, the five properties that change, the date, the version: twice.
            assert_eq!((news, k), (2, 2 * (1 + 5 + 2) + 1));
            break;
        }
    }
}

/// An analysis that finds what the last one found writes nothing; a card, its date alone.
#[tokio::test]
async fn what_does_not_change_is_not_written() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let files = [&c.engine, &c.usage].map(|f| ranked(f, (0.5, 0.25), (1, "core"), 0.5));
    let functions = [c.start(), c.run()].map(|f| FunctionAnalyticsUpdate {
        id: id_of(&f),
        pagerank: 0.5,
        betweenness: 0.25,
        community_id: 1,
        clustering_coefficient: 0.5,
        component_id: 0,
    });
    let dna = [StructuralDnaUpdate {
        path: c.engine.clone(),
        dna: vec![0.5, 0.25],
    }];
    let card = a_card(&c.engine, (0.5, 0.25), 7);
    s.batch_save_context_cards(std::slice::from_ref(&card))
        .await
        .unwrap();
    for pass in 0..2 {
        if pass == 1 {
            s.interrompre_au_prochain(Interruption::AvantEtape(1));
        }
        s.batch_update_file_analytics(&files).await.unwrap();
        s.batch_update_function_analytics(&functions).await.unwrap();
        s.batch_update_structural_dna(&dna).await.unwrap();
        s.batch_save_context_cards(std::slice::from_ref(&card))
            .await
            .unwrap();
        // Nothing has changed there either: they were out of date already, or have no card.
        let none = [c.readme.clone()];
        let project = c.project.id.to_string();
        s.invalidate_context_cards(&none, &project).await.unwrap();
    }
    // The same card, computed again: one write.
    let s = reopened(s, &path).await;
    let again = ContextCard {
        cc_computed_at: "2026-12-24T00:00:00Z".to_string(),
        ..card
    };
    s.interrompre_au_prochain(Interruption::AvantEtape(2));
    s.batch_save_context_cards(std::slice::from_ref(&again))
        .await
        .unwrap();
    let project = c.project.id.to_string();
    let read = s.get_context_card(&c.engine, &project).await.unwrap();
    let read = read.unwrap();
    assert_eq!(
        (read.cc_version, &read.cc_computed_at),
        (1, &again.cc_computed_at)
    );
    // Out of date once, it is not written again.
    let changed = std::slice::from_ref(&c.engine);
    s.invalidate_context_cards(changed, &project).await.unwrap();
    s.interrompre_au_prochain(Interruption::AvantEtape(1));
    s.invalidate_context_cards(changed, &project).await.unwrap();
    // A file that has no card gets none from a change of the code.
    let marked = s
        .invalidate_computed_properties(c.project.id, std::slice::from_ref(&c.readme))
        .await;
    assert_eq!(marked.unwrap(), 0);
    let none = s.get_context_card(&c.readme, &project).await.unwrap();
    assert!(none.is_none());
}

/// More files than one section writes, and a measure that is no number: it refuses, before any is written.
#[tokio::test]
async fn many_files_are_measured_or_none() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let paths: Vec<String> = (0..1200)
        .map(|n| format!("{}/many{n:04}.rs", c.project.root_path))
        .collect();
    let files: Vec<FileNode> = paths
        .iter()
        .map(|p| a_file(p, "rust", c.project.id))
        .collect();
    s.batch_upsert_files(&files).await.unwrap();
    let measured = |last: f64| -> Vec<FileAnalyticsUpdate> {
        let rank = |n: usize| if n == 1199 { last } else { n as f64 };
        let of = |(n, path): (usize, &String)| ranked(path, (rank(n), 0.0), (1, "many"), 0.0);
        paths.iter().enumerate().map(of).collect()
    };
    for wrong in [f64::NAN, f64::INFINITY] {
        refused(
            s.batch_update_file_analytics(&measured(wrong)).await,
            "n'est pas un nombre",
        );
        let ranks = s.get_all_pagerank_values(c.project.id).await.unwrap();
        assert!(ranks.is_empty());
    }
    let print = StructuralFingerprintUpdate {
        path: c.engine.clone(),
        fingerprint: vec![0.0, f64::NAN],
    };
    refused(
        s.batch_update_structural_fingerprints(&[print]).await,
        "n'est pas un nombre",
    );
    let card = ContextCard {
        cc_fingerprint: vec![f64::NAN],
        ..a_card(&c.engine, (0.1, 0.1), 1)
    };
    refused(
        s.batch_save_context_cards(&[card]).await,
        "n'est pas un nombre",
    );
    s.batch_update_file_analytics(&measured(1199.0))
        .await
        .unwrap();
    let ranks = s.get_all_pagerank_values(c.project.id).await.unwrap();
    assert_eq!((ranks.len(), ranks[1199]), (1200, 1199.0));
    let communities = s.get_project_communities(c.project.id).await.unwrap();
    assert_eq!(communities[0].file_count, 1200);
}

fn a_process(c: &CodeBase, name: &str, steps: &[&FunctionNode]) -> ProcessNode {
    ProcessNode {
        id: c.name(name),
        label: format!("Process: {name}"),
        process_type: "intra_community".to_string(),
        step_count: steps.len() as u32,
        entry_point_id: id_of(steps[0]),
        terminal_id: id_of(steps[steps.len() - 1]),
        communities: vec![1],
        project_id: Some(c.project.id),
    }
}

/// The processes of a project: their label and how many steps they have.
async fn processes(s: &ObrainGraphStore, c: &CodeBase) -> Vec<(String, i64)> {
    let found = s.list_processes(c.project.id).await.unwrap();
    let told = |p: &serde_json::Value| {
        let label = p["label"].as_str().unwrap().to_string();
        (label, p["step_count"].as_i64().unwrap())
    };
    found.iter().map(told).collect()
}

/// One of the three writes of the analysis on the processes.
async fn write_processes(
    s: &ObrainGraphStore,
    c: &CodeBase,
    which: usize,
    processes: &[ProcessNode],
    steps: &[(String, String, u32)],
) -> anyhow::Result<()> {
    match which {
        0 => s.delete_project_processes(c.project.id).await.map(|_| ()),
        1 => s.batch_upsert_processes(processes).await,
        _ => s.batch_create_step_relationships(steps).await,
    }
}

/// Each of the writes of an analysis on the processes, cut anywhere: each process is whole or is not there,
/// each step has its place, and the next analysis starts from there.
#[tokio::test]
async fn the_processes_are_written_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let (run, start) = (c.run(), c.start());
    let both = [
        a_process(&c, "one", &[&run, &start]),
        a_process(&c, "two", &[&start]),
    ];
    let steps = [
        (both[0].id.clone(), id_of(&run), 1),
        (both[0].id.clone(), id_of(&start), 2),
        (both[1].id.clone(), id_of(&start), 1),
    ];
    let told = |steps: [(&str, i64); 2]| {
        let told = |(name, n)| (format!("Process: {name}"), n);
        steps.map(told).to_vec()
    };
    let whole = told([("one", 2), ("two", 1)]);
    // What was written, what is cut then, and what it leaves when nothing cuts it.
    let cases = [
        (0..3, 0, Vec::new()),
        (0..1, 1, told([("two", 0), ("one", 0)])),
        (0..2, 2, whole.clone()),
        (0..3, 1, whole.clone()),
    ];
    for (before, cut, after) in cases {
        for k in 1.. {
            for which in before.clone() {
                write_processes(&s, &c, which, &both, &steps).await.unwrap();
            }
            s.interrompre_au_prochain(Interruption::AvantEtape(k));
            let done = write_processes(&s, &c, cut, &both, &steps).await.is_ok();
            s = reopened(s, &path).await;
            nothing_unread(&s);
            let now = processes(&s, &c).await;
            // One that is there is listed.
            for process in &both {
                let there = s.get_process_detail(&process.id).await.unwrap();
                let listed = now.iter().any(|(label, _)| *label == process.label);
                assert_eq!(there.is_some(), listed, "{cut} {k}");
            }
            // One that is being deleted has all its steps, or is gone.
            assert!(cut != 0 || now.iter().all(|p| whole.contains(p)), "{k}");
            for (label, count) in &now {
                let process = both.iter().find(|p| p.label == *label);
                let process = process.expect("one of the two");
                let detail = s.get_process_detail(&process.id).await.unwrap().unwrap();
                assert_eq!(detail["entry_point"], process.entry_point_id.as_str());
                let steps = detail["steps"].as_array().unwrap();
                assert_eq!(steps.len() as i64, *count, "{cut} {k}");
                let placed = steps.iter().all(|s| s["order"].is_i64());
                assert!(placed, "{cut} {k}: {detail}");
            }
            if done {
                assert_eq!(now, after, "{cut}");
                assert!(k > 6, "{cut}: cut {k} times only");
                break;
            }
        }
    }
    // One of a project that is not there has nobody to be listed by.
    let orphan = ProcessNode {
        project_id: Some(Uuid::new_v4()),
        ..both[0].clone()
    };
    refused(s.batch_upsert_processes(&[orphan]).await, "not found");
    // Everything that a sync wrote goes, and the processes with it.
    s.cleanup_sync_data().await.unwrap();
    assert!(processes(&s, &c).await.is_empty());
    let gone = s.get_process_detail(&both[0].id).await.unwrap();
    assert!(gone.is_none());
}

/// A process found again by the next analysis, and cut anywhere, is the old one or is not there: never a
/// little of each.
#[tokio::test]
async fn a_process_found_again_is_written_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let old = a_process(&c, "one", &[&c.run(), &c.start()]);
    let new = ProcessNode {
        label: "Process: again".to_string(),
        process_type: "cross_community".to_string(),
        entry_point_id: id_of(&c.start()),
        terminal_id: id_of(&c.run()),
        ..old.clone()
    };
    let told = |p: &ProcessNode| {
        let kind = p.process_type.as_str();
        serde_json::json!([p.label, kind, p.entry_point_id, p.terminal_id])
    };
    for k in 1.. {
        s.batch_upsert_processes(std::slice::from_ref(&old))
            .await
            .unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.batch_upsert_processes(std::slice::from_ref(&new)).await;
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let now = s.get_process_detail(&old.id).await.unwrap();
        let now = now.map(|p| {
            serde_json::json!([
                p["label"],
                p["process_type"],
                p["entry_point"],
                p["terminal"]
            ])
        });
        if done.is_ok() {
            assert_eq!(now, Some(told(&new)));
            assert!(k > 6, "cut {k} times only");
            break;
        }
        let wanted = (k == 1).then(|| told(&old));
        assert_eq!(now, wanted, "{k}");
    }
}

/// What is near a file is of its project, even when a base written elsewhere says that it changes with one of
/// another.
#[tokio::test]
async fn what_is_near_a_file_is_of_its_project() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let files = [&c.usage, &c.engine, &c.elsewhere].map(String::clone);
    let s = hurt(s, &path, move |db| {
        // hors-poser: a base written elsewhere.
        let [usage, engine, elsewhere] = files.map(|f| node_of(db, "File", "path", &f));
        for other in [engine, elsewhere] {
            let edge = db.create_edge(usage, other, "CO_CHANGED");
            db.set_edge_property(edge, "count", Value::from(3_i64));
        }
    })
    .await;
    let project = c.project.id.to_string();
    let near = s.get_bridge_proximity(&c.usage, &project).await.unwrap();
    assert_eq!(near, [(c.engine.clone(), 1.0)]);
}

/// A base written elsewhere: a process without identifier is one that was cut, two of one identifier are
/// both listed, and both go.
#[tokio::test]
async fn the_processes_of_another_base() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let process = a_process(&c, "one", &[&c.run()]);
    s.batch_upsert_processes(std::slice::from_ref(&process))
        .await
        .unwrap();
    let (id, project) = (process.id.clone(), c.project.id.to_string());
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        let twin = db.create_node(&["Process"]);
        db.set_node_property(twin, "id", Value::from(id));
        db.set_node_property(twin, "project_id", Value::from(project.clone()));
        db.set_node_property(twin, "label", Value::from("Process: twin"));
        let cut = db.create_node(&["Process"]);
        db.set_node_property(cut, "project_id", Value::from(project));
        // A step that leads to a file: old bases have some.
        let whole = db.store().nodes_by_label("Process")[0];
        let file = db.store().nodes_by_label("File")[0];
        db.create_edge(whole, file, "STEP_IN_PROCESS");
    })
    .await;
    assert_eq!(s.rapport_d_ouverture().brouillons_supprimes, 1);
    assert_eq!(processes(&s, &c).await.len(), 2);
    let detail = s.get_process_detail(&process.id).await.unwrap().unwrap();
    let steps = detail["steps"].as_array().unwrap();
    assert!(steps.iter().all(|step| step["name"].is_string()));
    assert_eq!(
        detail["label"],
        process.label.as_str(),
        "the first of the two"
    );
    assert_eq!(s.delete_project_processes(c.project.id).await.unwrap(), 2);
    let s = reopened(s, &path).await;
    assert!(processes(&s, &c).await.is_empty());
}

/// The predicted links that leave these files, as the base holds them: where each leads, and its properties.
async fn predicted(
    s: ObrainGraphStore,
    path: &std::path::Path,
    from: &str,
) -> (ObrainGraphStore, Vec<(String, f64, String)>) {
    let (told, links) = std::sync::mpsc::channel();
    let from = from.to_string();
    let s = hurt(s, path, move |db| {
        let from = node_of(db, "File", "path", &from);
        let edges = db.store().edges_from(from, Direction::Outgoing).into_iter();
        let mut found = Vec::new();
        for (to, edge) in edges {
            if db.store().edge_type(edge).as_deref() != Some("PREDICTED_LINK") {
                continue;
            }
            let (to, edge) = (db.get_node(to).unwrap(), db.get_edge(edge).unwrap());
            let text = |v: Option<&Value>| v.and_then(|v| v.as_str()).unwrap().to_string();
            assert!(edge.get_property("computed_at").is_some());
            found.push((
                text(to.get_property("path")),
                edge.get_property("plausibility")
                    .unwrap()
                    .as_float64()
                    .unwrap(),
                text(edge.get_property("signals")),
            ));
        }
        told.send(found).unwrap();
    })
    .await;
    (s, links.recv().unwrap())
}

/// The links that an analysis finds likely take the place of those of the one before.
#[tokio::test]
async fn the_predicted_links_are_those_of_the_last_analysis() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let link = |target: &String, plausibility: f64| LinkPrediction {
        source: c.engine.clone(),
        target: target.clone(),
        plausibility,
        signals: vec![("co_change".to_string(), 0.5), ("shape".to_string(), 0.25)],
        suggested_relation: "IMPORTS".to_string(),
    };
    let project = c.project.id.to_string();
    let first = [
        link(&c.usage, 0.75),
        link(&c.readme, 0.5),
        link(&c.elsewhere, 0.25),
    ];
    s.write_predicted_links(&project, &first).await.unwrap();
    let nowhere = "/nowhere/at/all.rs".to_string();
    let next = [
        link(&c.model, 0.5),
        link(&nowhere, 0.9),
        link(&c.model, 0.625),
    ];
    s.write_predicted_links(&project, &next).await.unwrap();
    // Asked for the other project, it leaves those of this one.
    let other = c.other.id.to_string();
    s.write_predicted_links(&other, &[]).await.unwrap();
    let wrong = [link(&c.usage, f64::NAN)];
    let wrong = s.write_predicted_links(&project, &wrong).await;
    refused(wrong, "non finie");
    let (_, links) = predicted(s, &path, &c.engine).await;
    let signals = "co_change=0.5000,shape=0.2500".to_string();
    assert_eq!(links, [(c.model.clone(), 0.625, signals)]);
}

/// What could not be read at open is not counted, and stops nothing: the figures stand for a whole.
#[tokio::test]
async fn what_could_not_be_read_is_not_counted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let project = c.project.id;
    let [lost, read] = ["lost", "read"].map(|content| a_full_note(project, content));
    for note in [&lost, &read] {
        s.create_note(note).await.unwrap();
        s.link_note_to_entity(note.id, &EntityType::File, &c.engine, None, None)
            .await
            .unwrap();
    }
    s.create_synapses(read.id, &[(lost.id, 0.8)]).await.unwrap();
    let id = lost.id.to_string();
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        db.remove_node_property(node_of(db, "Note", "id", &id), "created_at");
    })
    .await;
    assert_eq!(s.rapport_d_ouverture().en_quarantaine.len(), 1);
    let known = s.compute_knowledge_density(project).await.unwrap();
    assert_eq!((&known[0].path, known[0].note_count), (&c.engine, 1));
    let density = s
        .get_knowledge_density(&c.engine, &project.to_string())
        .await;
    assert_eq!(density.unwrap(), 1.0);
    let balance = s.compute_homeostasis(project, None).await.unwrap();
    assert_eq!(balance.total_notes_count, 1);
    let network = s.get_neural_metrics(project).await.unwrap();
    assert_eq!((network.total_notes_count, network.active_synapses), (1, 0));
    let state = s.compute_maintenance_snapshot(project).await.unwrap();
    assert_eq!((state.note_count, state.active_synapses), (1, 0));
    assert!(s
        .get_project_synapse_edges(project)
        .await
        .unwrap()
        .is_empty());
}

/// A whole analysis: the graph of the files, that of the calls, that of all the layers, the processes. What
/// it wrote is read back, by the store and after a stop.
#[tokio::test]
async fn a_project_is_analysed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let project = c.project.id;
    c.commit(&s, 1, &[&[&c.engine, &c.usage], &[&c.engine, &c.usage]])
        .await
        .unwrap();
    s.compute_co_changed(project, None, 2, 100).await.unwrap();
    let s = Arc::new(s);
    let store: Arc<dyn GraphStore> = s.clone();
    let engine = GraphAnalyticsEngine::new(store, AnalyticsConfig::default());
    for _ in 0..2 {
        let analysis = engine.analyze_project(project).await.unwrap();
        assert_eq!(analysis.file_analytics.metrics.len(), 4);
        // Those that a call links.
        assert_eq!(analysis.function_analytics.metrics.len(), 5);
        engine
            .analyze_fabric_graph(project, &FabricWeights::default())
            .await
            .unwrap();
        engine.detect_processes(project).await.unwrap();
    }
    drop(engine);
    let s = Arc::into_inner(s).expect("nobody else holds it");
    let s = reopened(s, &path).await;
    nothing_unread(&s);
    let id = project.to_string();
    let paths = [&c.engine, &c.model, &c.readme, &c.usage].map(String::clone);
    let cards = s.get_context_cards_batch(&paths, &id).await.unwrap();
    assert_eq!(cards.len(), 4);
    let of = |path: &String| cards.iter().find(|card| card.path == *path).unwrap();
    let engine = of(&c.engine);
    assert_eq!(
        (
            engine.cc_version,
            engine.cc_imports_in,
            engine.cc_imports_out
        ),
        (1, 2, 0)
    );
    assert!(cards
        .iter()
        .all(|card| card.cc_pagerank <= engine.cc_pagerank));
    let ranks = s.get_all_pagerank_values(project).await.unwrap();
    assert_eq!(ranks.len(), 4);
    assert!((ranks.iter().sum::<f64>() - 1.0).abs() < 1e-6, "{ranks:?}");
    let communities = s.get_project_communities(project).await.unwrap();
    let files: usize = communities.iter().map(|c| c.file_count).sum();
    assert_eq!(files, 4);
    let metrics = s.get_node_gds_metrics(&c.engine, "file", project).await;
    assert!(metrics.unwrap().unwrap().fabric_pagerank.is_some());
    let prints = s.get_project_structural_fingerprints(&id).await.unwrap();
    assert_eq!(prints.len(), 4);
    // `report` calls `run`, which leads to the `helper` of each file, to one of them through `start`.
    let found = s.list_processes(project).await.unwrap();
    let found = found.iter().map(|p| (&p["entry_point"], &p["step_count"]));
    let report = serde_json::json!(id_of(&c.report()));
    let [long, short] = [4, 3].map(|steps| serde_json::json!(steps));
    assert_eq!(
        found.collect::<Vec<_>>(),
        [(&report, &long), (&report, &short)]
    );
    let bridges = s.get_top_bridges_by_betweenness(project, 10).await.unwrap();
    assert_eq!(bridges.len(), 4);
}

/// The longest lists are cut, and of a history the end counts: ten functions, twenty files, ten of the files
/// that change with one, the last ten conversations, the last twenty tasks. Everything is deleted, however
/// much there is.
#[tokio::test]
async fn the_lists_have_an_end() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let project = c.project.id;
    let of = |kind: &str, n: usize| format!("{}/{kind}{n:02}.rs", c.project.root_path);
    let lone: Vec<String> = (0..25).map(|n| of("lone", n)).collect();
    let files: Vec<FileNode> = lone.iter().map(|p| a_file(p, "rust", project)).collect();
    s.batch_upsert_files(&files).await.unwrap();
    let called = |n: u32| {
        a_function(
            &c.engine,
            &c.name(&format!("called{n}")),
            (100 + n, 100 + n),
        )
    };
    let called: Vec<FunctionNode> = (0..12).map(called).collect();
    s.batch_upsert_functions(&called).await.unwrap();
    let calls = |by: FunctionNode| {
        let call = move |f: &FunctionNode| a_call(&by, &f.name, 0.9, "import-resolved");
        called.iter().map(call).collect::<Vec<_>>()
    };
    let calls = [calls(c.run()), calls(c.report())].concat();
    s.batch_create_call_relationships(&calls, Some(project))
        .await
        .unwrap();
    let health = s.get_code_health_report(project, 2).await.unwrap();
    assert_eq!(health.god_functions.len(), 10);
    let orphans = [std::slice::from_ref(&c.readme), &lone[..19]].concat();
    assert_eq!(health.orphan_files, orphans);

    // The n-th of the first twelve changes with the engine n + 1 times: the two that do it the least go.
    let changed: Vec<Vec<&String>> = (0..12)
        .map(|k| [&c.engine].into_iter().chain(&lone[k..12]).collect())
        .collect();
    let changed: Vec<&[&String]> = changed.iter().map(Vec::as_slice).collect();
    c.commit(&s, 1, &changed).await.unwrap();
    s.compute_co_changed(project, None, 1, 100).await.unwrap();
    let near = s
        .get_bridge_proximity(&c.engine, &project.to_string())
        .await;
    let near: Vec<String> = near.unwrap().into_iter().map(|(path, _)| path).collect();
    assert_eq!(near, lone[2..12]);

    for n in 0..12 {
        let session = a_session(Some(&c.project.slug), "s", n);
        s.create_chat_session(&session).await.unwrap();
        let file = if n % 2 == 0 { &c.engine } else { &lone[11] };
        let discussed = [("File".to_string(), file.clone())];
        s.add_discussed(session.id, &discussed).await.unwrap();
    }
    let health = s.get_code_health_report(project, 2).await.unwrap();
    let accuracy = health.prediction_accuracy.unwrap();
    assert_eq!((accuracy.sessions_analyzed, accuracy.hits), (9, 9));

    let plan = a_plan(project);
    s.create_plan(&plan).await.unwrap();
    s.link_plan_to_project(plan.id, project).await.unwrap();
    for n in 0..22 {
        let task = TaskNode::new("d".into());
        s.create_task(plan.id, &task).await.unwrap();
        let ended = if n < 2 {
            TaskStatus::Failed
        } else {
            TaskStatus::Completed
        };
        s.update_task_status(task.id, ended).await.unwrap();
    }
    let help = s.compute_scaffolding_level(project, None).await.unwrap();
    assert_eq!((help.tasks_analyzed, help.task_success_rate), (20, 1.0));

    let many: Vec<ProcessNode> = (0..205)
        .map(|n| a_process(&c, &format!("p{n}"), &[&c.run()]))
        .collect();
    s.batch_upsert_processes(&many).await.unwrap();
    assert_eq!(s.delete_project_processes(project).await.unwrap(), 205);
    assert!(processes(&s, &c).await.is_empty());
}
