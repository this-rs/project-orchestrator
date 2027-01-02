//! The events of the conversations on obrain (`src/obrain/chat/evenements.rs`): they stay in the base, a
//! session leads to its own. What the stores share is in `tests/store_conformance.rs`.
#![cfg(feature = "obrain-backend")]

mod common;

use std::path::Path;
use std::sync::Arc;

use chrono::{TimeZone, Utc};
use common::knowledge::a_session;
use common::on_obrain::{again, hurt, node_of, nothing_unread, open, refused};
use obrain_common::types::Value;
use obrain_core::graph::Direction;
use project_orchestrator::chat::effort::TurnEffort;
use project_orchestrator::neo4j::models::ChatEventRecord;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{etiquettes, Interruption, ObrainGraphStore};
use uuid::Uuid;

fn an_event(session: Uuid, seq: i64, kind: &str) -> ChatEventRecord {
    ChatEventRecord {
        id: Uuid::new_v4(),
        session_id: session,
        seq,
        event_type: kind.to_string(),
        data: format!("{kind} {seq}"),
        created_at: Utc.timestamp_opt(1_700_000_000 + seq, 0).unwrap(),
    }
}

/// A session, on the disk.
async fn a_conversation(store: &ObrainGraphStore, title: &str) -> Uuid {
    let session = a_session(None, title, 0);
    store.create_chat_session(&session).await.unwrap();
    session.id
}

/// A base with an open session.
async fn begun(path: &Path) -> (ObrainGraphStore, Uuid) {
    let store = open(path).await;
    let session = a_conversation(&store, "a boat").await;
    (store, session)
}

fn said(events: &[ChatEventRecord]) -> Vec<(i64, &str)> {
    events.iter().map(|e| (e.seq, e.data.as_str())).collect()
}

/// How many events the base holds that say something, whoever leads to them.
async fn on_the_disk(store: ObrainGraphStore, path: &Path) -> (ObrainGraphStore, usize) {
    let (tell, told) = std::sync::mpsc::channel();
    let store = hurt(store, path, move |db| {
        let events = etiquettes::noeuds(db, "ChatEvent").into_iter();
        let events = events.filter(|n| !db.get_node(*n).unwrap().properties.is_empty());
        tell.send(events.count()).unwrap();
    });
    (store.await, told.recv().unwrap())
}

#[tokio::test]
async fn the_events_of_a_session_are_in_order_whenever_they_came() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut store, session) = begun(&path).await;
    let other = a_conversation(&store, "bread").await;
    let kinds = [
        "user_message",
        "tool_use",
        "permission_request",
        "assistant_text",
        "result",
        "session_error",
    ];
    let mut events: Vec<_> = (1..)
        .zip(kinds)
        .map(|(seq, kind)| an_event(session, seq, kind))
        .collect();
    // The first ones before anybody asks, the others after; none in order.
    let late = events.split_off(3);
    for some in [
        vec![events[2].clone(), events[0].clone()],
        vec![events[1].clone()],
    ] {
        store.store_chat_events(session, some).await.unwrap();
    }
    assert_eq!(store.count_chat_events(session).await.unwrap(), 3);
    store
        .store_chat_events(session, late.iter().rev().cloned().collect())
        .await
        .unwrap();
    store
        .store_chat_events(other, vec![an_event(other, 9, "user_message")])
        .await
        .unwrap();
    events.extend(late);

    for _ in 0..2 {
        assert_eq!(store.count_chat_events(session).await.unwrap(), 6);
        assert_eq!(store.get_latest_chat_event_seq(session).await.unwrap(), 6);
        let all = store.get_chat_events(session, 0, 100).await.unwrap();
        assert_eq!(said(&all), said(&events));
        assert!(all
            .iter()
            .zip(&events)
            .all(|(a, b)| (a.id, a.created_at) == (b.id, b.created_at)));
        let some = store.get_chat_events(session, 3, 2).await.unwrap();
        assert_eq!(said(&some), said(&events[3..5]));
        let page = store
            .get_chat_events_paginated(session, 1, 2)
            .await
            .unwrap();
        assert_eq!(said(&page), said(&events[1..3]));
        assert!(store
            .get_chat_events(session, 0, -1)
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .get_chat_events_paginated(session, 6, 5)
            .await
            .unwrap()
            .is_empty());

        // What waits for someone, in both; a question without what it asks.
        let waiting = store
            .get_attention_events(&[session, other, session])
            .await
            .unwrap();
        let mut expected = [
            (session, 1, ""),
            (session, 3, "permission_request 3"),
            (session, 6, "session_error 6"),
            (other, 9, ""),
        ];
        expected.sort_unstable();
        let waiting: Vec<_> = waiting
            .iter()
            .map(|e| (e.session_id, e.seq, e.data.as_str()))
            .collect();
        assert_eq!(waiting, expected);

        let nobody = Uuid::new_v4();
        assert_eq!(store.count_chat_events(nobody).await.unwrap(), 0);
        assert_eq!(store.get_latest_chat_event_seq(nobody).await.unwrap(), 0);
        store = again(&store, &path).await;
    }

    // Those that were read are forgotten with them.
    assert_eq!(store.count_chat_events(session).await.unwrap(), 6);
    store.delete_chat_events(session).await.unwrap();
    assert_eq!(store.count_chat_events(session).await.unwrap(), 0);
    assert_eq!(store.get_latest_chat_event_seq(session).await.unwrap(), 0);
    let (store, left) = on_the_disk(store, &path).await;
    assert_eq!(left, 1, "that of the other session");
    assert_eq!(store.count_chat_events(other).await.unwrap(), 1);
}

/// Stopped before each of its writes in turn: the events that are read are whole, and the first ones of the
/// batch. Reading them takes away what the stop left.
#[tokio::test]
async fn an_event_is_there_whole_or_not_at_all() {
    for write in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base");
        let (store, session) = begun(&path).await;
        let events = [
            an_event(session, 1, "user_message"),
            an_event(session, 2, "result"),
        ];
        store.interrompre_au_prochain(Interruption::AvantEcriture(write));
        let done = store
            .store_chat_events(session, events.to_vec())
            .await
            .is_ok();

        let store = again(&store, &path).await;
        nothing_unread(&store);
        let kept = store.get_chat_events(session, 0, 10).await.unwrap();
        assert_eq!(said(&kept), said(&events[..kept.len()]), "write {write}");
        let (store, left) = on_the_disk(store, &path).await;
        assert_eq!(left, kept.len(), "write {write}");
        // The conversation goes on.
        let next = an_event(session, 3, "user_message");
        store.store_chat_events(session, vec![next]).await.unwrap();
        assert_eq!(
            store.count_chat_events(session).await.unwrap(),
            kept.len() as i64 + 1
        );
        if done {
            assert_eq!(kept.len(), 2);
            break;
        }
    }
}

/// Whoever reads while someone writes sees the first events, each once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_event_is_missed_or_told_twice_while_others_come() {
    const EVENTS: i64 = 60;
    let store = Arc::new(ObrainGraphStore::open_temporary().unwrap());
    for _ in 0..5 {
        let session = a_conversation(&store, "busy").await;
        let writer = store.clone();
        let writing = tokio::spawn(async move {
            for seq in 1..=EVENTS {
                let event = an_event(session, seq, "assistant_text");
                writer
                    .store_chat_events(session, vec![event])
                    .await
                    .unwrap();
            }
        });
        let mut readers = Vec::new();
        for _ in 0..3 {
            let reader = store.clone();
            readers.push(tokio::spawn(async move {
                loop {
                    let seen = reader.get_chat_events(session, 0, 1000).await.unwrap();
                    let seen: Vec<i64> = seen.iter().map(|e| e.seq).collect();
                    assert_eq!(seen, (1..=seen.len() as i64).collect::<Vec<_>>());
                    if seen.len() as i64 == EVENTS {
                        break;
                    }
                }
            }));
        }
        writing.await.unwrap();
        for reader in readers {
            reader.await.unwrap();
        }
    }
}

/// Stopped before each of its writes in turn, the deletion of a conversation has not begun, or ends when the
/// base opens again: nothing of what was said there is left.
#[tokio::test]
async fn a_conversation_goes_with_all_that_was_said() {
    for write in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base");
        let (store, session) = begun(&path).await;
        let other = a_conversation(&store, "bread").await;
        for (of, count) in [(session, 3), (other, 1)] {
            let events = (1..=count)
                .map(|seq| an_event(of, seq, "user_message"))
                .collect();
            store.store_chat_events(of, events).await.unwrap();
        }
        store.interrompre_au_prochain(Interruption::AvantEcriture(write));
        let done = store.delete_chat_session(session).await.is_ok();

        let store = again(&store, &path).await;
        let there = store.get_chat_session(session).await.unwrap().is_some();
        let (store, left) = on_the_disk(store, &path).await;
        assert_eq!(left, if there { 4 } else { 1 }, "write {write}");
        assert_eq!(
            store.count_chat_events(session).await.unwrap(),
            if there { 3 } else { 0 }
        );
        assert_eq!(store.count_chat_events(other).await.unwrap(), 1);
        assert_eq!(
            there,
            write == 1,
            "write {write}: only the mark comes before"
        );
        if done {
            break;
        }
    }
}

fn a_turn(effort: &str, tool_calls: i64) -> TurnEffort {
    TurnEffort {
        effort: effort.to_string(),
        source: "auto".to_string(),
        model: "m".to_string(),
        tool_calls,
        stalled: tool_calls == 0,
    }
}

/// `(effort, turns, without tools, stalled)`
async fn turns(store: &ObrainGraphStore) -> Vec<(String, i64, i64, i64)> {
    let rows = store.turn_effort_stalls().await.unwrap();
    let row = |r: project_orchestrator::chat::effort::EffortStallRow| {
        (r.effort, r.turns, r.turns_without_tools, r.stalled)
    };
    rows.into_iter().map(row).collect()
}

/// Stopped before each of its writes in turn, the record of a turn is there or not, on the event as in the
/// count: recorded otherwise since, it leaves the count.
#[tokio::test]
async fn the_record_of_a_turn_and_its_count_never_part() {
    let row = |effort: &str, stalled| (effort.to_string(), 1, stalled, stalled);
    for write in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base");
        let (store, session) = begun(&path).await;
        store
            .store_chat_events(session, vec![an_event(session, 1, "result")])
            .await
            .unwrap();
        store
            .record_turn_effort(session, 1, &a_turn("low", 0))
            .await
            .unwrap();
        store.interrompre_au_prochain(Interruption::AvantEcriture(write));
        let high = a_turn("high", 2);
        let done = store.record_turn_effort(session, 1, &high).await.is_ok();

        let store = again(&store, &path).await;
        let now = turns(&store).await;
        assert!(
            [[row("low", 1)], [row("high", 0)]]
                .iter()
                .any(|one| now == one),
            "write {write}: {now:?}"
        );
        assert!(!done || now == [row("high", 0)]);
        store
            .record_turn_effort(session, 1, &a_turn("max", 0))
            .await
            .unwrap();
        assert_eq!(turns(&store).await, [row("max", 1)], "write {write}");
        if done {
            break;
        }
    }
}

/// Its events deleted, a session has no turn left to count, now or when the base opens again, nor a link to
/// what is gone; and a report without the turns of a session that does not read would be short.
#[tokio::test]
async fn the_turns_of_a_session_go_with_its_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (mut store, session) = begun(&path).await;
    let ended = vec![an_event(session, 1, "result")];
    store.store_chat_events(session, ended).await.unwrap();
    let low = a_turn("low", 0);
    store.record_turn_effort(session, 1, &low).await.unwrap();
    assert_eq!(turns(&store).await.len(), 1);
    store.delete_chat_events(session).await.unwrap();
    for _ in 0..2 {
        assert_eq!(turns(&store).await, []);
        store = again(&store, &path).await;
    }

    let named = session.to_string();
    let hurt = hurt(store, &path, move |db| {
        let session = node_of(db, "ChatSession", "id", &named);
        let links = db.store().edges_from(session, Direction::Outgoing);
        assert!(links.is_empty(), "{links:?}");
        db.set_node_property(session, "id", Value::from("nobody"));
    });
    let mut store = hurt.await;
    for _ in 0..2 {
        refused(store.turn_effort_stalls().await, "en quarantaine");
        store = again(&store, &path).await;
    }
}

/// A session that has no preview takes its title and its preview from the first thing that was asked in it.
#[tokio::test]
async fn a_session_is_named_after_its_first_question() {
    let dir = tempfile::tempdir().unwrap();
    let (store, session) = begun(&dir.path().join("base")).await;
    let silent = a_conversation(&store, "nobody spoke").await;
    let asked = |seq, what: &str| ChatEventRecord {
        data: serde_json::json!({ "content": what }).to_string(),
        ..an_event(session, seq, "user_message")
    };
    let said = vec![
        an_event(session, 1, "system_init"),
        asked(2, "Where is the boat?"),
        asked(5, "And the oars?"),
    ];
    store.store_chat_events(session, said).await.unwrap();
    for expected in [1, 0] {
        let named = store.backfill_chat_session_previews().await.unwrap();
        assert_eq!(named, expected);
        let session = store.get_chat_session(session).await.unwrap().unwrap();
        let first = Some("Where is the boat?".to_string());
        assert_eq!((&session.title, &session.preview), (&first, &first));
    }
    let silent = store.get_chat_session(silent).await.unwrap().unwrap();
    assert_eq!(silent.title.as_deref(), Some("nobody spoke"));
}

/// A base copied from Neo4j has the events and what they recorded, not the counts; and what does not read
/// there is told by the copy, not by the opening nor by a silence.
#[tokio::test]
async fn a_copied_base_is_read_through_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (store, session) = begun(&path).await;
    let other = a_conversation(&store, "bread").await;
    let events = vec![
        an_event(session, 1, "user_message"),
        an_event(session, 2, "result"),
    ];
    let unreadable = events[1].id.to_string();
    store.store_chat_events(session, events).await.unwrap();
    let alone = an_event(other, 1, "user_message");
    let without_a_rank = alone.id.to_string();
    store.store_chat_events(other, vec![alone]).await.unwrap();
    store
        .record_turn_effort(session, 2, &a_turn("low", 3))
        .await
        .unwrap();

    let named = session.to_string();
    let store = hurt(store, &path, move |db| {
        db.remove_node_property(node_of(db, "ChatSession", "id", &named), "_tours");
        // Its conversation went without it, before the copy.
        db.create_node(&["ChatEvent"]);
    });
    let store = store.await;
    assert_eq!(turns(&store).await, []);
    let read = store.reprendre_les_conversations().await.unwrap();
    assert_eq!((read.lus, read.sans_conversation), (3, 1));
    assert_eq!(turns(&store).await, [("low".to_string(), 1, 0, 0)]);
    assert_eq!(turns(&again(&store, &path).await).await.len(), 1);

    let store = hurt(again(&store, &path).await, &path, move |db| {
        db.remove_node_property(node_of(db, "ChatEvent", "id", &unreadable), "data");
    });
    let store = store.await;
    nothing_unread(&store);
    refused(store.get_chat_events(session, 0, 10).await, "`data`");
    assert_eq!(store.get_chat_events(session, 0, 1).await.unwrap().len(), 1);
    assert_eq!(store.get_chat_events(other, 0, 10).await.unwrap().len(), 1);
    refused(
        store.reprendre_les_conversations().await,
        &session.to_string(),
    );

    // An event without its rank is not what a stop left: it stays, and is told.
    let store = hurt(store, &path, move |db| {
        db.remove_node_property(node_of(db, "ChatEvent", "id", &without_a_rank), "seq");
    });
    let store = store.await;
    refused(store.get_chat_events(other, 0, 10).await, "sans `seq`");
    let (store, left) = on_the_disk(store, &path).await;
    assert_eq!(left, 3);

    // A count that does not read: the report would be short.
    let named = session.to_string();
    let store = hurt(store, &path, move |db| {
        let session = node_of(db, "ChatSession", "id", &named);
        db.set_node_property(session, "_tours", Value::from("not a count"));
    });
    refused(store.await.turn_effort_stalls().await, "illisible");
}
