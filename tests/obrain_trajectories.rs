//! The trajectories of the neural routing, on obrain (`src/obrain/trajectoire.rs`). What only this backend
//! does: they are found after a close, a write cut at any of its engine writes leaves a trajectory whole or
//! absent, a deletion takes the tools that nothing else used, and what could not be read refuses by name.
//!
//! The behaviour shared with Neo4j is in `tests/common/trajectories.rs`.
#![cfg(feature = "obrain-backend")]
mod common;

use std::path::Path;

use common::linked_entities::LinkedEntities;
use common::on_obrain::{hurt, node_of, nothing_unread, open, refused, reopened};
use common::trajectories::*;
use neural_routing_runtime::{ToolUsage, TouchedEntity, Trajectory, TrajectoryStore};
use obrain_common::types::Value;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{Interruption, ObrainGraphStore};
use uuid::Uuid;

fn used(tool: &str, success: bool) -> ToolUsage {
    ToolUsage {
        tool_name: tool.into(),
        action: "search".into(),
        params_hash: "h".into(),
        duration_ms: Some(7),
        success,
    }
}

fn touched(path: &str) -> TouchedEntity {
    TouchedEntity {
        entity_type: "file".into(),
        entity_id: path.into(),
        access_mode: "read".into(),
        relevance: Some(0.5),
    }
}

/// What a decision used or touched: the names on the other end, and one property of the link.
fn links(db: &ObrainDB, decision: Uuid, relation: &str, [name, of]: [&str; 2]) -> Vec<String> {
    let node = node_of(db, "TrajectoryNode", "id", &decision.to_string());
    let edges = db.store().edges_from(node, Direction::Outgoing).into_iter();
    let mut told: Vec<String> = edges
        .filter_map(|(end, edge)| {
            let edge = db.get_edge(edge)?;
            let name = db.get_node(end)?.get_property(name).cloned();
            (&*edge.edge_type == relation)
                .then(|| format!("{:?} {:?}", name, edge.get_property(of)))
        })
        .collect();
    told.sort();
    told
}

#[tokio::test]
async fn the_trajectories_are_kept_by_obrain() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let kept = store.trajectoires();
    check_a_trajectory_is_kept_whole(&kept).await;
    check_the_trajectories_are_listed(&kept).await;
    check_the_nearest_trajectories_are_found(&kept).await;
    check_the_trajectories_are_counted(&kept).await;
    assert_eq!(store.noeuds_pour_mesure(), 0);
}

#[tokio::test]
async fn the_trajectories_are_found_after_a_close() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let plane = Plane::new();
    let worth = [0.0, 0.2, 0.4, 1.0];
    let all = worth.map(|reward| a_trajectory("s", plane.at(reward as f32 * 90.0), reward, 2));
    let written = store.trajectoires().store_trajectories_batch(&all).await;
    assert_eq!(written.unwrap(), 4);
    // A question that has no direction is kept, and near nothing.
    let mut lost = a_trajectory("s", vec![0.0; 256], 0.4, 6);
    lost.created_at = at(5);
    store.trajectoires().store_trajectory(&lost).await.unwrap();

    let store = reopened(store, dir.path()).await;
    nothing_unread(&store);
    let kept = store.trajectoires();
    let listed = kept.list_trajectories(&Default::default()).await.unwrap();
    assert_eq!((listed.len(), listed[0].id), (5, lost.id));
    assert_eq!(listed[0].query_embedding, lost.query_embedding);
    let near = kept.search_similar(&plane.at(0.0), 9, 0.0).await.unwrap();
    for ((_, score), reward) in near.iter().zip(worth) {
        let wanted = (1.0 + (reward * 90.0).to_radians().cos()) / 2.0;
        assert!((score - wanted).abs() < 1e-6, "{score} is not {wanted}");
    }
    let near: Vec<Uuid> = near.into_iter().map(|(t, _)| t.id).collect();
    assert_eq!(near, [0, 1, 2, 3].map(|n| all[n].id));
    refused(
        kept.search_similar(&[0.0; 256], 9, 0.0)
            .await
            .map_err(anyhow::Error::from),
        "norme",
    );
    let read = kept.get_trajectory(&all[1].id).await.unwrap().unwrap();
    assert_eq!(
        read.nodes.iter().map(|d| d.order).collect::<Vec<_>>(),
        [0, 1]
    );
    // A causal walk goes from a decision to the next.
    let [first, second] = [0, 1].map(|n: usize| read.nodes[n].id.to_string());
    let walk = store.causal_walk("TrajectoryNode", &first, 2).await;
    let walk = walk.unwrap();
    let steps: Vec<_> = walk.steps.iter().map(|s| (&*s.edge, &*s.id)).collect();
    assert_eq!(steps, [("NEXT_DECISION", &*second)]);

    let stats = kept.get_stats().await.unwrap();
    let worth = stats.reward_distribution;
    let told = [
        stats.avg_reward,
        stats.avg_step_count,
        stats.avg_duration_ms,
        worth.min,
        worth.p25,
        worth.p50,
        worth.p75,
        worth.p90,
        worth.max,
    ];
    let wanted = [0.4, 2.8, 336.0, 0.0, 0.2, 0.4, 0.4, 0.76, 1.0];
    for (told, wanted) in told.iter().zip(wanted) {
        assert!((told - wanted).abs() < 1e-9, "{told} is not {wanted}");
    }
    assert_eq!(kept.count().await.unwrap(), 5);
}

/// Cut anywhere, a trajectory is whole or absent, and nothing of it is left behind; and so is a deletion.
#[tokio::test]
async fn a_trajectory_that_is_cut_is_whole_or_absent() {
    async fn state(store: &ObrainGraphStore, t: &Trajectory) -> (usize, Option<usize>) {
        let read = store.trajectoires().get_trajectory(&t.id).await.unwrap();
        (store.noeuds_pour_mesure(), read.map(|t| t.nodes.len()))
    }
    let whole = |path: &Path| {
        let path = path.to_path_buf();
        async move {
            let store = open(&path).await;
            let t = a_trajectory("s", Plane::new().at(0.0), 0.5, 2);
            (store, t)
        }
    };
    let mut cuts = [0, 0];
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let (store, t) = whole(dir.path()).await;
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let cut = store.trajectoires().store_trajectory(&t).await.is_err();
        let store = reopened(store, dir.path()).await;
        nothing_unread(&store);
        let left = state(&store, &t).await;
        assert!(
            [(0, None), (3, Some(2))].contains(&left),
            "write cut at {k}: {left:?}"
        );
        assert!(cut || left.0 == 3);
        if !cut {
            break;
        }
        // It can be written again.
        if left.1.is_none() {
            store.trajectoires().store_trajectory(&t).await.unwrap();
            assert_eq!(state(&store, &t).await, (3, Some(2)));
        }
        cuts[0] += 1;
    }
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let (store, t) = whole(dir.path()).await;
        let kept = store.trajectoires();
        kept.store_trajectory(&t).await.unwrap();
        let decision = t.nodes[0].id;
        kept.link_tool_usages_batch(&decision, &[used("code", true)])
            .await
            .unwrap();
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let cut = kept.delete_trajectory(&t.id).await.is_err();
        let store = reopened(store, dir.path()).await;
        nothing_unread(&store);
        let (nodes, read) = state(&store, &t).await;
        // Before its first write a deletion has done nothing; after it, opening finishes it. The tool may
        // stay, that the next decision takes up.
        let left = (nodes, read);
        assert!(
            [(4, Some(2)), (1, None), (0, None)].contains(&left),
            "cut at {k}: {left:?}"
        );
        assert_eq!(left == (4, Some(2)), k == 1 && cut);
        if !cut {
            assert_eq!(left, (0, None));
            break;
        }
        cuts[1] += 1;
    }
    assert!(cuts[0] > 30 && cuts[1] > 5, "{cuts:?}");
    // What a decision used is drawn once, whatever a stop left of it.
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let (store, t) = whole(dir.path()).await;
        store.trajectoires().store_trajectory(&t).await.unwrap();
        let (decision, tools) = (t.nodes[0].id, [used("code", true)]);
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let link = store.trajectoires();
        let cut = link.link_tool_usages_batch(&decision, &tools).await;
        let store = reopened(store, dir.path()).await;
        nothing_unread(&store);
        let again = store.trajectoires();
        again
            .link_tool_usages_batch(&decision, &tools)
            .await
            .unwrap();
        assert_eq!(state(&store, &t).await, (4, Some(2)), "cut at {k}");
        hurt(store, dir.path(), move |db| {
            let tools = links(db, decision, "USED_TOOL", ["tool_name", "duration_ms"]);
            assert!(tools.len() == 1 && tools[0].contains('7'), "{tools:?}");
        })
        .await;
        if cut.is_ok() {
            assert!(k > 4, "{k}");
            break;
        }
    }
}

/// A decision is linked to what it used and touched, each found again by its names; a deletion takes what
/// nothing else used.
#[tokio::test]
async fn a_decision_is_linked_to_what_it_used() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let kept = store.trajectoires();
    let [one, two] = [0.1, 0.2].map(|worth| a_trajectory("s", Plane::new().at(0.0), worth, 1));
    let batch = [one.clone(), two.clone()];
    kept.store_trajectories_batch(&batch).await.unwrap();
    let [first, second] = [&one, &two].map(|t| t.nodes[0].id);
    let tools = [used("code", true), used("note", true), used("code", false)];
    kept.link_tool_usages_batch(&first, &tools).await.unwrap();
    kept.link_touched_entities_batch(&first, &[touched("a.rs"), touched("b.rs")])
        .await
        .unwrap();
    let store = reopened(store, dir.path()).await;
    let kept = store.trajectoires();
    kept.link_tool_usages_batch(&second, &[used("code", true)])
        .await
        .unwrap();
    kept.link_touched_entities_batch(&second, &[touched("b.rs")])
        .await
        .unwrap();
    // Of a decision that is not there, nothing is linked.
    kept.link_tool_usages_batch(&Uuid::new_v4(), &[used("plan", true)])
        .await
        .unwrap();
    // Two trajectories of one decision, two tools, two files.
    assert_eq!(store.noeuds_pour_mesure(), 8);
    let store = hurt(store, dir.path(), move |db| {
        // The last use of a tool in a decision is the one that is told.
        let tools = links(db, first, "USED_TOOL", ["tool_name", "success"]);
        assert_eq!(tools.len(), 2);
        assert!(
            tools[0].contains("code") && tools[0].contains("false"),
            "{tools:?}"
        );
        let files = links(db, first, "TOUCHED_ENTITY", ["entity_id", "relevance"]);
        assert!(files.len() == 2 && files[0].contains("0.5"), "{files:?}");
    })
    .await;
    let kept = store.trajectoires();
    assert!(kept.delete_trajectory(&one.id).await.unwrap());
    // Its decision, the tool and the file that it was alone to use.
    assert_eq!(store.noeuds_pour_mesure(), 4);
    // Used again, the tool is another node.
    kept.link_tool_usages_batch(&second, &[used("note", true)])
        .await
        .unwrap();
    assert_eq!(store.noeuds_pour_mesure(), 5);
    assert!(kept.delete_trajectory(&two.id).await.unwrap());
    assert_eq!(store.noeuds_pour_mesure(), 0);
    // What is gone can come back.
    kept.store_trajectory(&two).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), 2);
}

/// A trajectory is linked once to the run that it was produced in, and outlives it.
#[tokio::test]
async fn a_trajectory_outlives_its_run() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let world = LinkedEntities::new("trajectory");
    world.create(&store).await;
    let mut t = a_trajectory("s", Plane::new().at(0.0), 0.5, 1);
    t.protocol_run_id = Some(world.run.id);
    let kept = store.trajectoires();
    kept.store_trajectory(&t).await.unwrap();
    for (id, run) in [
        (t.id, world.run.id),
        (t.id, world.run.id),
        (t.id, Uuid::new_v4()),
        (Uuid::new_v4(), world.run.id),
    ] {
        kept.link_trajectory_to_run(&id, &run).await.unwrap();
    }
    let id = t.id.to_string();
    let store = hurt(store, dir.path(), move |db| {
        let node = node_of(db, "Trajectory", "id", &id);
        let edges = db.store().edges_from(node, Direction::Outgoing).into_iter();
        let kinds = edges.filter_map(|(_, edge)| db.get_edge(edge));
        assert_eq!(kinds.filter(|e| &*e.edge_type == "DURING_RUN").count(), 1);
    })
    .await;
    assert!(store.delete_protocol_run(world.run.id).await.unwrap());
    let read = store.trajectoires().get_trajectory(&t.id).await.unwrap();
    assert_eq!(read.unwrap().protocol_run_id, Some(world.run.id));
}

/// What an import wrote is read, and what cannot be read is named rather than left out.
#[tokio::test]
async fn an_imported_trajectory_is_read_or_refused() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let plane = Plane::new();
    let [one, two] = [0.0, 10.0].map(|degrees| a_trajectory("s", plane.at(degrees), 0.5, 1));
    let kept = store.trajectoires();
    kept.store_trajectory(&one).await.unwrap();
    kept.store_trajectory(&two).await.unwrap();
    let again = kept.store_trajectory(&one).await;
    refused(again.map_err(anyhow::Error::from), "existe déjà");
    let worthless = a_trajectory("s", plane.at(0.0), f64::NAN, 1);
    let refusal = kept.store_trajectory(&worthless).await;
    refused(refusal.map_err(anyhow::Error::from), "NaN");
    // A decision is of one trajectory, once.
    let mut wrong = a_trajectory("s", plane.at(0.0), 0.5, 2);
    for id in [one.nodes[0].id, wrong.nodes[1].id] {
        wrong.nodes[0].id = id;
        let refusal = kept.store_trajectory(&wrong).await;
        refused(refusal.map_err(anyhow::Error::from), "existe déjà");
    }
    let long = a_trajectory("s", plane.at(0.0), 0.5, 2);
    kept.store_trajectory(&long).await.unwrap();
    let (id, question) = (one.id.to_string(), one.query_embedding.clone());
    let first = long.nodes[1].id.to_string();
    let store = hurt(store, dir.path(), move |db| {
        // Decisions that were not written in their order.
        let first = node_of(db, "TrajectoryNode", "id", &first);
        db.set_node_property(first, "order_idx", Value::from(7_i64));
        let node = node_of(db, "Trajectory", "id", &id);
        db.remove_node_property(node, "_po_trajectory_embedding_v1");
        db.set_node_property(node, "query_embedding", Value::Vector(question.into()));
    })
    .await;
    nothing_unread(&store);
    let (kept, question) = (store.trajectoires(), plane.at(0.0));
    let read = kept.get_trajectory(&long.id).await.unwrap().unwrap();
    let places: Vec<_> = read.nodes.iter().map(|d| (d.order, d.id)).collect();
    assert_eq!(places, [(1, long.nodes[0].id), (7, long.nodes[1].id)]);
    assert!(kept.delete_trajectory(&long.id).await.unwrap());
    let near = kept.search_similar(&question, 5, 0.9).await.unwrap();
    let near: Vec<Uuid> = near.into_iter().map(|(t, _)| t.id).collect();
    assert_eq!(near, [one.id, two.id]);

    let id = two.id.to_string();
    let store = hurt(store, dir.path(), move |db| {
        let node = node_of(db, "Trajectory", "id", &id);
        db.remove_node_property(node, "created_at");
    })
    .await;
    assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
    let kept = store.trajectoires();
    let filter = Default::default();
    for refusal in [
        kept.list_trajectories(&filter).await.map(|_| ()),
        kept.search_similar(&plane.at(0.0), 5, 0.9)
            .await
            .map(|_| ()),
        kept.get_stats().await.map(|_| ()),
        kept.count().await.map(|_| ()),
        kept.get_trajectory(&two.id).await.map(|_| ()),
        kept.store_trajectory(&two).await,
        kept.delete_trajectory(&two.id).await.map(|_| ()),
    ] {
        refused(refusal.map_err(anyhow::Error::from), "quarantaine");
    }
    assert!(kept.get_trajectory(&one.id).await.unwrap().is_some());
}
