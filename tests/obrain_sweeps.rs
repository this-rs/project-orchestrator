//! The sweeps of the conversations and the history of the sharing, on obrain (`src/obrain/chat.rs`,
//! `src/obrain/sharing.rs`). What only this backend does: they are found after a close, and a sweep cut at
//! any of its engine writes is finished by the next.
//!
//! The behaviour shared with Neo4j is in `tests/common/sweeps.rs` and `tests/common/sharing.rs`.
#![cfg(feature = "obrain-backend")]
mod common;

use common::on_obrain::{hurt, node_of, nothing_unread, open, refused, reopened};
use common::sharing::an_event;
use common::sweeps::{the_sweeps_reach_every_session, Swept};
use obrain_common::types::Value;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::chat::anchor::{
    AnchorActor, AnchorOp, AnchorRole, AnchorTargetType, NewAnchor,
};
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::Interruption;
use uuid::Uuid;

/// The edges from this session to the one that started it.
fn lineage(db: &ObrainDB, session: Uuid) -> usize {
    let node = node_of(db, "ChatSession", "id", &session.to_string());
    let edges = db.store().edges_from(node, Direction::Outgoing);
    let kinds = edges.into_iter().filter_map(|(_, e)| db.get_edge(e));
    kinds.filter(|e| &*e.edge_type == "SPAWNED_BY").count()
}

#[tokio::test]
async fn the_sweeps_reach_every_session_of_obrain() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    the_sweeps_reach_every_session(&store).await;
    store.close().await.unwrap();
}

#[tokio::test]
async fn a_lineage_drawn_by_a_sweep_is_on_disk_once() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let world = Swept::write(&store).await;
    let child = world.child;
    assert_eq!(store.backfill_spawned_by_edges().await.unwrap(), 1);
    let store = hurt(store, dir.path(), move |db| {
        assert_eq!(lineage(db, child), 1)
    })
    .await;
    assert_eq!(store.backfill_spawned_by_edges().await.unwrap(), 0);
    // The parent goes: its child is again without a lineage, and no sweep can give it one.
    assert!(store.delete_chat_session(world.parent).await.unwrap());
    assert_eq!(store.backfill_spawned_by_edges().await.unwrap(), 0);
    let store = hurt(store, dir.path(), move |db| {
        assert_eq!(lineage(db, child), 0)
    })
    .await;
    store.close().await.unwrap();
}

/// Of a sweep cut anywhere, the next one does the rest, and the base is as after a single one.
#[tokio::test]
async fn a_sweep_that_is_cut_is_finished_by_the_next() {
    let mut cuts = 0;
    for k in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let store = open(dir.path()).await;
        let world = Swept::write(&store).await;
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let cut = store.backfill_spawned_by_edges().await.is_err();
        let store = reopened(store, dir.path()).await;
        nothing_unread(&store);
        store.backfill_spawned_by_edges().await.unwrap();
        let child = world.child;
        let store = hurt(store, dir.path(), move |db| {
            assert_eq!(lineage(db, child), 1)
        })
        .await;

        store.backfill_project_anchors().await.unwrap();
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        let reverted = store.revert_inferred_anchors().await.is_err();
        let store = reopened(store, dir.path()).await;
        nothing_unread(&store);
        store.revert_inferred_anchors().await.unwrap();
        let anchors = store.list_session_anchors(world.session).await.unwrap();
        let journal = store.list_anchor_events(world.session).await.unwrap();
        assert!(anchors.is_empty() && journal.is_empty(), "cut at {k}");
        store.close().await.unwrap();
        if !cut && !reverted {
            break;
        }
        cuts += 1;
    }
    assert!(cuts >= 2, "{cuts}");
}

/// The entry of an anchor that is gone is what a sweep left only when the sweep wrote it.
#[tokio::test]
async fn what_someone_else_wrote_stays() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let world = Swept::write(&store).await;
    let theirs = NewAnchor::new(
        AnchorTargetType::Project,
        world.project.id.to_string(),
        [AnchorRole::Mention],
        AnchorActor::User,
        "somebody",
    );
    let theirs = AnchorOp::Add(theirs);
    store.apply_anchor_op(world.lost, theirs).await.unwrap();
    let store = hurt(store, dir.path(), |db| {
        for anchor in db.store().nodes_by_label("Anchor") {
            for (_, edge) in db.store().edges_from(anchor, Direction::Both) {
                db.delete_edge(edge);
            }
            assert!(db.delete_node(anchor));
        }
    })
    .await;
    assert_eq!(store.revert_inferred_anchors().await.unwrap(), 0);
    let journal = store.list_anchor_events(world.lost).await.unwrap();
    assert_eq!(journal.len(), 1);
    store.close().await.unwrap();
}

#[tokio::test]
async fn a_history_is_found_after_a_close() {
    let dir = tempfile::tempdir().unwrap();
    let store = open(dir.path()).await;
    let project = Uuid::new_v4();
    let events = [
        an_event(Some(project), "first".into(), 1),
        an_event(None, "second".into(), 2),
        an_event(Some(project), "third".into(), 3),
    ];
    for event in &events {
        store.create_sharing_event(event).await.unwrap();
    }
    let store = reopened(store, dir.path()).await;
    let told = store.list_sharing_events(project, 10, 0).await.unwrap();
    let ids: Vec<&str> = told.iter().map(|e| &*e.id).collect();
    assert_eq!(ids, ["third", "second", "first"]);
    assert_eq!(told[0].project_id, Some(project));
    refused(store.list_sharing_events(project, -1, 0).await, "négative");
    // A project that cannot be read is no reason to tell the event to every project.
    let store = hurt(store, dir.path(), |db| {
        let node = node_of(db, "SharingEvent", "id", "third");
        db.set_node_property(node, "project_id", Value::from("nobody"));
    })
    .await;
    assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
    let told = store.list_sharing_events(project, 10, 0).await.unwrap();
    assert_eq!(told.len(), 2);
    store.close().await.unwrap();
}
