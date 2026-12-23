//! The feature graphs on obrain (`src/obrain/featuregraph/`, `src/obrain/code/fonctionnalite.rs`): what
//! only this backend does. A build, a refresh or an entity added, cut at any engine write, is once
//! reopened whole or absent; a build gives what it reached and nothing of the same name; the communities
//! that the analysis wrote bound it, then widen it.
//!
//! The behaviour shared with Neo4j is in `tests/common/feature_graphs.rs` (`feature_graph_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use common::code_graph::{a_call, a_function, an_impl, id_of, CodeBase};
use common::feature_graphs::{a_feature_graph, included};
use common::on_obrain::{hurt, node_of, nothing_unread, reopened, written};
use obrain_common::types::Value;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{Interruption, ObrainGraphStore};
use uuid::Uuid;

type Included = Vec<(String, String, String)>;

async fn content(s: &ObrainGraphStore, graph: Uuid) -> Included {
    let detail = s.get_feature_graph_detail(graph).await.unwrap();
    included(&detail.expect("the graph is there"))
}

async fn build(
    s: &ObrainGraphStore,
    c: &CodeBase,
    depth: u32,
) -> anyhow::Result<FeatureGraphDetail> {
    let (project, run) = (c.project.id, c.name("run"));
    s.auto_build_feature_graph("built", None, project, &run, depth, None, None)
        .await
}

/// A build cut anywhere leaves nothing; the next one is whole.
#[tokio::test]
async fn a_graph_is_built_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    for k in 1.. {
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let built = build(&s, &c, 2).await;
        if let Ok(detail) = built {
            // The node, its marker, nine properties, the edge to the project, an edge and a role for
            // each of the ten entities, the marker.
            assert_eq!(detail.entities.len(), 10);
            assert_eq!(k, 1 + 2 + 9 + 1 + 2 * 10 + 1, "every write was cut");
            break;
        }
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let drafts = s.rapport_d_ouverture().brouillons_supprimes;
        assert_eq!(drafts, usize::from(k > 1), "{k}");
        let listed = s.list_feature_graphs(None).await.unwrap();
        assert!(listed.is_empty(), "{k}: {listed:?}");
    }
    s = reopened(s, &path).await;
    let listed = s.list_feature_graphs(Some(c.project.id)).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].entity_count, Some(10));
}

/// A refresh cut anywhere leaves what the graph included, or what it is to include: never a part of each.
#[tokio::test]
async fn what_a_graph_includes_is_replaced_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let graph = build(&s, &c, 1).await.unwrap().graph.id;
    let built = content(&s, graph).await;
    for k in 1.. {
        // One entity too many, one too few, one with another role.
        for file in [&c.readme, &c.engine] {
            s.add_entity_to_feature_graph(graph, "file", file, Some("stray"), None)
                .await
                .unwrap();
        }
        s.remove_entity_from_feature_graph(graph, "function", &c.name("start"))
            .await
            .unwrap();
        let before = content(&s, graph).await;
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.refresh_feature_graph(graph).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let expected = if k == 1 { &before } else { &built };
        assert_eq!(&content(&s, graph).await, expected, "{k}");
        if done {
            // The marker, an edge less, an edge and two roles more, the marker, the date.
            assert_eq!(k, 1 + 1 + 1 + 3 + 1 + 1, "every write was cut");
            break;
        }
    }
    assert!(!built.iter().any(|(_, id, _)| *id == c.readme));
}

/// An entity added, or given another role, cut anywhere: it is there with its role, or as before.
#[tokio::test]
async fn an_entity_is_added_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    let graph = a_feature_graph(c.project.id, "composed");
    s.create_feature_graph(&graph).await.unwrap();
    let entity = |role: &str| ("File".to_string(), c.engine.clone(), role.to_string());
    for (role, before) in [
        ("support", vec![]),
        ("entry_point", vec![entity("support")]),
    ] {
        for k in 1.. {
            s.interrompre_au_prochain(Interruption::AvantEtape(k));
            let project = Some(c.project.id);
            let added =
                s.add_entity_to_feature_graph(graph.id, "file", &c.engine, Some(role), project);
            let done = added.await.is_ok();
            s = reopened(s, &path).await;
            nothing_unread(&s);
            let after = content(&s, graph.id).await;
            if done {
                assert_eq!(after, [entity(role)]);
                break;
            }
            assert!(after == before || after == [entity(role)], "{role} {k}");
            // Back to what it was.
            match before.first() {
                None => {
                    s.remove_entity_from_feature_graph(graph.id, "file", &c.engine)
                        .await
                        .unwrap();
                }
                Some((_, _, role)) => {
                    let again = s.add_entity_to_feature_graph(
                        graph.id,
                        "file",
                        &c.engine,
                        Some(role),
                        None,
                    );
                    again.await.unwrap();
                }
            }
        }
    }
}

/// A graph deleted, cut anywhere, is there with all that it includes or is gone.
#[tokio::test]
async fn a_graph_is_deleted_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut s, c) = written(&path).await;
    for k in 1.. {
        let built = build(&s, &c, 1).await.unwrap();
        s.interrompre_au_prochain(Interruption::AvantEtape(k));
        let done = s.delete_feature_graph(built.graph.id).await.is_ok();
        s = reopened(s, &path).await;
        nothing_unread(&s);
        let after = s.get_feature_graph_detail(built.graph.id).await.unwrap();
        if done {
            assert!(after.is_none() && k > 5, "{k}");
            break;
        }
        match after {
            Some(after) => {
                assert_eq!((k, included(&after)), (1, included(&built)));
                s.delete_feature_graph(built.graph.id).await.unwrap();
            }
            None => assert_eq!(s.rapport_d_ouverture().suppressions_achevees, 1, "{k}"),
        }
    }
    // The code is as it was.
    let file = s.get_file_functions_summary(&c.usage).await.unwrap();
    assert_eq!(file.len(), 3);
}

/// Of two functions of one name, the one that is reached. A function that moves stays in the graph.
#[tokio::test]
async fn a_graph_includes_what_is_reached_and_follows_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let built = build(&s, &c, 1).await.unwrap();
    // By kind, then by what designates it.
    let shown = built
        .entities
        .iter()
        .map(|e| (&e.entity_type, &e.entity_id));
    assert!(shown.is_sorted());
    let helper = c.name("helper");
    let helpers = |detail: &FeatureGraphDetail| {
        let entities = detail.entities.iter().filter(|e| e.entity_id == helper);
        let place = |e: &FeatureGraphEntity| (e.file_path.clone().unwrap(), e.line_start.unwrap());
        entities.map(place).collect::<Vec<_>>()
    };
    assert_eq!(helpers(&built), [(c.usage.clone(), 22)]);
    let moved = a_function(&c.usage, &helper, (122, 125));
    s.batch_upsert_functions(std::slice::from_ref(&moved))
        .await
        .unwrap();
    let s = reopened(s, &path).await;
    let after = s.get_feature_graph_detail(built.graph.id).await.unwrap();
    assert_eq!(helpers(&after.unwrap()), [(c.usage.clone(), 122)]);

    // By its name, all of them; and those of the other project as well when no project is given.
    let graph = a_feature_graph(c.project.id, "composed");
    s.create_feature_graph(&graph).await.unwrap();
    let start = c.name("start");
    for (project, expected) in [(Some(c.project.id), 1), (None, 2)] {
        s.add_entity_to_feature_graph(graph.id, "function", &start, None, project)
            .await
            .unwrap();
        assert_eq!(content(&s, graph.id).await.len(), expected);
    }
    // The end of a path is the file of the project that is given; of every file when none is.
    let end = "src/engine.rs";
    for (project, expected) in [(Some(c.project.id), 3), (None, 4)] {
        s.add_entity_to_feature_graph(graph.id, "file", end, None, project)
            .await
            .unwrap();
        assert_eq!(content(&s, graph.id).await.len(), expected);
    }
    // To take out, every one of them; but not by the end of a name.
    for (end, left) in [("ngine.rs", 4), (end, 2)] {
        let removed = s.remove_entity_from_feature_graph(graph.id, "file", end);
        assert_eq!(removed.await.unwrap(), left < 4);
        assert_eq!(content(&s, graph.id).await.len(), left);
    }
    for (id, missing) in [(graph.id, c.name("nothing")), (Uuid::new_v4(), start)] {
        let project = Some(c.project.id);
        let added = s.add_entity_to_feature_graph(id, "function", &missing, None, project);
        assert!(added.await.is_err());
    }
}

/// A trait that every type implements says nothing of a feature, even when the project declares it.
#[tokio::test]
async fn a_common_trait_is_not_of_a_feature() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let mut code = c.parsed();
    let common = TraitNode {
        name: "Display".to_string(),
        line_start: 80,
        line_end: 82,
        ..code.traits.remove(0)
    };
    let of_engine = an_impl(
        &c.engine,
        &c.name("Engine"),
        Some(common.name.clone()),
        (90, 95),
    );
    s.batch_upsert_traits(&[common]).await.unwrap();
    s.batch_upsert_impls(&[of_engine]).await.unwrap();
    let implemented = s.get_type_traits(&c.name("Engine")).await.unwrap();
    assert!(
        implemented.contains(&"Display".to_string()),
        "{implemented:?}"
    );
    let built = build(&s, &c, 1).await.unwrap();
    let traits = built.entities.iter().filter(|e| e.entity_type == "Trait");
    let traits: Vec<_> = traits.map(|e| e.entity_id.clone()).collect();
    assert_eq!(traits, [c.name("Pilot")]);
}

/// The communities that the analysis wrote: a build leaves out what is of another one, except for what is
/// one call away, and adds the most central files of those it touches; the importance is a part of the
/// highest rank of the graph.
#[tokio::test]
async fn the_communities_bound_a_build_and_widen_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    // Seven more files of the project, of which the community of the engine has six.
    let extra: Vec<String> = (0..7)
        .map(|n| c.engine.replace("engine.rs", &format!("extra{n}.rs")))
        .collect();
    let files: Vec<FileNode> = extra
        .iter()
        .map(|path| common::code_graph::a_file(path, "rust", c.project.id))
        .collect();
    s.batch_upsert_files(&files).await.unwrap();
    // Two calls away, and in no community: nothing says that it is of another one.
    let unranked = a_function(&c.engine, &c.name("unranked"), (112, 115));
    let call = a_call(&c.start(), &unranked.name, 0.9, "same-file");
    s.batch_upsert_functions(&[unranked]).await.unwrap();
    s.batch_create_call_relationships(&[call], Some(c.project.id))
        .await
        .unwrap();
    let (run, start, far) = (
        id_of(&c.run()),
        id_of(&c.start()),
        id_of(&a_function(&c.engine, &c.name("helper"), (72, 75))),
    );
    let (engine, usage) = (c.engine.clone(), c.usage.clone());
    let ranked = extra.clone();
    let s = hurt(s, &path, move |db| {
        // hors-poser: what the analysis writes, that this backend does not yet.
        let set = |label: &str, key: &str, id: &str, community: i64, rank: f64| {
            let node = node_of(db, label, key, id);
            db.set_node_property(node, "community_id", Value::from(community));
            db.set_node_property(node, "pagerank", Value::from(rank));
        };
        set("Function", "id", &run, 1, 0.2);
        // One call away: it stays, though it is of another community. The function that it calls goes.
        set("Function", "id", &start, 2, 0.1);
        set("Function", "id", &far, 2, 0.1);
        set("File", "path", &usage, 1, 0.4);
        set("File", "path", &engine, 7, 0.3);
        for (n, path) in ranked.iter().enumerate() {
            let community = if n == 6 { 9 } else { 7 };
            set("File", "path", path, community, n as f64 / 100.0);
        }
    })
    .await;
    let built = build(&s, &c, 2).await.unwrap();
    let paths = |detail: &FeatureGraphDetail, kind: &str| {
        let entities = detail.entities.iter().filter(|e| e.entity_type == kind);
        let mut paths: Vec<_> = entities.map(|e| e.file_path.clone().unwrap()).collect();
        paths.sort();
        paths
    };
    // `run`, `start`, `report`, the helper of the same file, and the one that is in no community.
    let functions = [&c.engine, &c.engine, &c.usage, &c.usage, &c.usage].map(String::clone);
    assert_eq!(paths(&built, "Function"), functions);
    // The five most central of the six others.
    let mut files: Vec<String> = [&c.engine, &c.usage].map(String::clone).to_vec();
    files.extend_from_slice(&extra[1..6]);
    files.sort();
    assert_eq!(paths(&built, "File"), files);
    let importance = |id: &String| {
        let entity = built.entities.iter().find(|e| e.entity_id == *id);
        entity.unwrap().importance_score
    };
    assert_eq!(importance(&c.usage), Some(1.0));
    assert_eq!(importance(&c.name("run")), Some(0.5));
    assert_eq!(importance(&c.name("report")), None, "nothing ranked it");
    let stats = s.get_feature_graph_statistics(built.graph.id).await;
    assert!(stats.unwrap().unwrap().avg_importance.is_some());

    // Not bounded, it goes as far as the calls. The files are added all the same.
    let project = c.project.id;
    let free = s
        .auto_build_feature_graph("free", None, project, &c.name("run"), 2, None, Some(false))
        .await
        .unwrap();
    assert_eq!(paths(&free, "Function").len(), 6);
    assert_eq!(paths(&free, "File"), files);
    // A refresh does neither.
    let again = s.refresh_feature_graph(built.graph.id).await.unwrap();
    let again = again.unwrap();
    assert_eq!(paths(&again, "Function").len(), 6);
    assert_eq!(paths(&again, "File").len(), 2);
}
