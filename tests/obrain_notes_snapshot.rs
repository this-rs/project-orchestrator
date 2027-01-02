//! A replay boundary for a list must describe the full query at the same
//! instant as the page. Exercise the trait object used by REST and a real
//! on-disk database, including a complete rebuild of its in-memory indexes.
#![cfg(feature = "obrain-backend")]

use std::path::Path;

use project_orchestrator::neo4j::traits::{GraphStore, NoteStore};
use project_orchestrator::notes::{Note, NoteFilters, NoteStatus, NoteType};
use project_orchestrator::obrain::{Creation, Interruption, ObrainGraphStore};
use this_app::convergence::{Conflict, Prefix};
use uuid::Uuid;

async fn open(path: &Path, creation: Creation) -> ObrainGraphStore {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, creation))
        .await
        .unwrap()
        .unwrap()
}

async fn read(store: &dyn GraphStore, query: &NoteFilters) -> (Vec<Note>, usize, String) {
    let (page, total, revision) = store.list_notes_snapshot(None, None, query).await.unwrap();
    let (regular, count) = store.list_notes(None, None, query).await.unwrap();
    assert_eq!(total, count);
    assert_eq!(
        serde_json::to_value(&page).unwrap(),
        serde_json::to_value(regular).unwrap()
    );
    (page, total, revision.expect("Obrain must witness the page"))
}

fn ids(page: &[Note]) -> Vec<Uuid> {
    page.iter().map(|n| n.id).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn full_query_revision_survives_reopen_and_detects_changes_outside_the_page() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("notes");
    let store = open(&path, Creation::Permise).await;
    let mut notes: Vec<_> = (1..=9)
        .map(|i| {
            let mut note = Note::new(None, NoteType::Tip, format!("tip {i}"), "alice".into());
            note.id = Uuid::from_u128(i);
            note.tags = vec!["check".into()];
            note
        })
        .collect();
    // Same sort key at every boundary. UUID is the stable tie breaker.
    let created = notes[0].created_at;
    for note in notes.iter_mut().rev() {
        note.created_at = created;
        store.create_note(note).await.unwrap();
    }
    let mut q = NoteFilters {
        limit: Some(3),
        sort_by: Some("created_at".into()),
        sort_order: Some("asc".into()),
        note_type: Some(vec![NoteType::Tip]),
        status: Some(vec![NoteStatus::Active]),
        tags: Some(vec!["check".into()]),
        ..Default::default()
    };
    let (first, total, before) = read(&store, &q).await;
    assert_eq!(ids(&first), ids(&notes[..3]));
    assert_eq!(total, 9);
    for offset in [3, 6, 9] {
        q.offset = Some(offset);
        let (page, count, revision) = read(&store, &q).await;
        assert_eq!(count, total);
        assert_eq!(revision, before);
        assert_eq!(
            ids(&page),
            ids(&notes[offset as usize..])
                .into_iter()
                .take(3)
                .collect::<Vec<_>>()
        );
    }
    q.offset = None;
    q.limit = Some(0);
    let (empty, count, revision) = read(&store, &q).await;
    assert!(empty.is_empty());
    assert_eq!((count, &revision), (total, &before));
    q.limit = Some(-1);
    assert!(store.list_notes_snapshot(None, None, &q).await.is_err());
    q.limit = Some(3);

    // An unrelated insertion leaves the filtered result unchanged.
    let mut unrelated = notes[0].clone();
    unrelated.id = Uuid::new_v4();
    unrelated.note_type = NoteType::Gotcha;
    store.create_note(&unrelated).await.unwrap();
    assert_eq!(read(&store, &q).await.2, before);
    let mut broader = q.clone();
    broader.note_type = None;
    let (_, count, broad_revision) = read(&store, &broader).await;
    assert_eq!(count, 10);
    assert_ne!(broad_revision, before);

    // No change in page 1, total, ids, order or creation times. A count or
    // high water mark based only on created_at would silently miss this edit.
    store
        .update_note(notes[7].id, Some("edited".into()), None, None, None, None)
        .await
        .unwrap()
        .unwrap();
    let (page, count, edited) = read(&store, &q).await;
    assert_eq!((ids(&page), count), (ids(&first), total));
    assert_ne!(edited, before);
    // Both pages look structurally valid. Never publish this mixed read.
    let prefix = Prefix::new(total)
        .append(0, first, total, Some(before), |note| note.id)
        .unwrap();
    q.offset = Some(3);
    let (second, count, revision) = read(&store, &q).await;
    assert!(matches!(
        prefix.append(3, second, count, Some(revision), |note| note.id),
        Err(Conflict::Version)
    ));
    q.offset = None;

    // Three independent requests race. The reader must eventually see the
    // replacement and neither the deleted row nor the one leaving the filter.
    let mut new = notes[8].clone();
    new.id = Uuid::from_u128(10);
    let (deleted, inserted, changed) = tokio::join!(
        store.delete_note(notes[0].id),
        store.create_note(&new),
        store.update_note(
            notes[4].id,
            None,
            None,
            Some(NoteStatus::NeedsReview),
            None,
            None
        )
    );
    assert!(deleted.unwrap());
    inserted.unwrap();
    assert!(changed.unwrap().is_some());
    q.limit = Some(100);
    let (all, count, after) = read(&store, &q).await;
    assert_eq!(count, 8);
    assert_ne!(after, edited);
    let expected: Vec<_> = [2, 3, 4, 6, 7, 8, 9, 10]
        .into_iter()
        .map(Uuid::from_u128)
        .collect();
    assert_eq!(ids(&all), expected);
    assert_eq!(all[5].content, "edited");
    store.close().await.unwrap();
    drop(store);

    let reopened = open(&path, Creation::Interdite).await;
    let (again, reopened_count, revision) = read(&reopened, &q).await;
    assert_eq!(revision, after);
    assert_eq!(reopened_count, count);
    assert_eq!(
        serde_json::to_value(&again).unwrap(),
        serde_json::to_value(&all).unwrap()
    );
    assert!(reopened.get_note(notes[0].id).await.unwrap().is_none());
    reopened.close().await.unwrap();
}

#[tokio::test]
async fn indeterminate_write_cannot_produce_a_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("notes");
    let store = open(&path, Creation::Permise).await;
    let note = Note::new(None, NoteType::Tip, "before".into(), "alice".into());
    store.create_note(&note).await.unwrap();
    let query = NoteFilters::default();
    assert_eq!(read(&store, &query).await.1, 1);
    store.interrompre_au_prochain(Interruption::SuppressionEchouee);
    assert!(store.delete_note(note.id).await.is_err());
    let err = store
        .list_notes_snapshot(None, None, &query)
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("indéterminé"), "{err:#}");
}

#[tokio::test]
async fn an_unversioned_store_preserves_the_page_without_inventing_a_revision() {
    let store = project_orchestrator::neo4j::mock::MockGraphStore::new();
    let note = Note::new(None, NoteType::Tip, "plain".into(), "alice".into());
    store.create_note(&note).await.unwrap();
    let (page, count, revision) = store
        .list_notes_snapshot(None, None, &NoteFilters::default())
        .await
        .unwrap();
    assert_eq!(ids(&page), [note.id]);
    assert_eq!(count, 1);
    assert!(revision.is_none());
}
