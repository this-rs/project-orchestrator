//! What was agreed to share, and what a project's history tells of it, on every store that keeps it.
use chrono::{Duration, TimeZone, Utc};
use project_orchestrator::episodes::distill_models::{
    PrivacyMode, SharingConsent, SharingEvent, SharingPolicy,
};
use project_orchestrator::neo4j::models::ProjectNode;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{Note, NoteType};
use project_orchestrator::reception::anchor::SignedTombstone;
use uuid::Uuid;

/// An event told `seconds` after this moment of the next century: newer than what the base holds.
pub fn an_event(project_id: Option<Uuid>, id: String, seconds: i64) -> SharingEvent {
    SharingEvent {
        id,
        project_id,
        content_hash: "note:1".into(),
        artifact_type: "note".into(),
        action: "retracted".into(),
        source_did: "did:key:me".into(),
        target_did: "broadcast".into(),
        timestamp: Utc::now() + Duration::days(36_500) + Duration::seconds(seconds),
        consent: SharingConsent::ExplicitDeny,
        privacy_mode: PrivacyMode::Standard,
        reason: (seconds > 1).then(|| "asked by its author".to_string()),
    }
}

/// A history tells the events of its project and those that say none, the newest first, page by page.
pub async fn check_a_history_is_that_of_its_project(store: &dyn GraphStore) {
    let [mine, other, run] = [(); 3].map(|_| Uuid::new_v4());
    let named = |name: &str| format!("{run}-{name}");
    let newest = an_event(Some(mine), named("newest"), 30);
    let nobodys = an_event(None, named("nobodys"), 20);
    let mut first = an_event(Some(mine), named("a"), 1);
    let second = an_event(Some(mine), named("b"), 1);
    first.timestamp = second.timestamp;
    let others = an_event(Some(other), named("others"), 25);
    for event in [&first, &others, &newest, &second, &nobodys] {
        store.create_sharing_event(event).await.unwrap();
    }
    let told = |events: Vec<SharingEvent>| -> Vec<serde_json::Value> {
        let events = events.iter().map(|e| serde_json::to_value(e).unwrap());
        events.collect()
    };
    // Of two events of one instant, the greatest identifier first.
    let history = [&newest, &nobodys, &second, &first].map(|e| serde_json::to_value(e).unwrap());
    let page = |limit, offset| store.list_sharing_events(mine, limit, offset);
    assert_eq!(told(page(4, 0).await.unwrap()), history);
    assert_eq!(told(page(2, 1).await.unwrap()), history[1..3]);
    assert!(page(0, 0).await.unwrap().is_empty());
    let theirs = store.list_sharing_events(other, 2, 0).await.unwrap();
    let theirs: Vec<&str> = theirs.iter().map(|e| &*e.id).collect();
    assert_eq!(theirs, [&others.id, &nobodys.id]);
}

/// What a project agrees to share, what a note agrees to, and what was withdrawn: each as it was last
/// told.
pub async fn check_what_was_agreed_to_share(store: &dyn GraphStore) {
    let id = Uuid::new_v4();
    let project: ProjectNode = serde_json::from_value(serde_json::json!({
        "id": id, "name": format!("shares {id}"), "slug": format!("shares-{id}"),
        "root_path": "", "created_at": Utc::now(),
    }))
    .unwrap();
    store.create_project(&project).await.unwrap();
    let told = |policy: Option<SharingPolicy>| serde_json::to_value(policy).unwrap();
    let agreed = |project| store.get_sharing_policy(project);
    assert!(agreed(id).await.unwrap().is_none());
    let policy = |overrides: serde_json::Value, enabled| -> SharingPolicy {
        serde_json::from_value(serde_json::json!({
            "mode": "suggest", "type_overrides": overrides, "l3_scan_enabled": true,
            "min_shareability_score": 1.0, "enabled": enabled,
        }))
        .unwrap()
    };
    let first = policy(serde_json::json!({"gotcha": "never", "tip": "auto"}), true);
    for policy in [first, policy(serde_json::json!({}), false)] {
        store.update_sharing_policy(id, &policy).await.unwrap();
        assert_eq!(told(agreed(id).await.unwrap()), told(Some(policy.clone())));
        let of_project = store.get_project(id).await.unwrap().unwrap();
        assert_eq!(told(of_project.sharing_policy), told(Some(policy)));
    }
    let nobody = Uuid::new_v4();
    let lost = policy(serde_json::json!({}), true);
    store.update_sharing_policy(nobody, &lost).await.unwrap();
    assert!(agreed(nobody).await.unwrap().is_none());

    let content = "agreed".to_string();
    let note = Note::new(Some(id), NoteType::Tip, content, "test".to_string());
    store.create_note(&note).await.unwrap();
    for consent in [
        SharingConsent::ExplicitDeny,
        SharingConsent::ExplicitAllow,
        SharingConsent::NotSet,
    ] {
        store
            .update_sharing_consent(note.id, &consent)
            .await
            .unwrap();
        let read = store.get_note(note.id).await.unwrap().unwrap();
        assert_eq!(read.sharing_consent, consent);
    }
    let lost = store.update_sharing_consent(nobody, &SharingConsent::ExplicitAllow);
    lost.await.unwrap();

    // Withdrawn again, a content is told once, as it was the last time.
    let [a, b] = ["a", "b"].map(|name| format!("{name} {id}"));
    let withdrawn = |hash: &str, seconds: i64, reason: Option<&str>| SignedTombstone {
        content_hash: hash.to_string(),
        issuer_did: "did:key:me".to_string(),
        signature_hex: format!("{seconds:0128x}"),
        issued_at: Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap(),
        reason: reason.map(str::to_string),
    };
    let last = [withdrawn(&a, 3, None), withdrawn(&b, 2, Some("« why »"))];
    let first = withdrawn(&a, 1, Some("before"));
    for tombstone in [&last[1], &first, &last[0]] {
        store.persist_tombstone(tombstone).await.unwrap();
    }
    let all = store.list_tombstones().await.unwrap();
    let mine = all.iter().filter(|t| [&a, &b].contains(&&t.content_hash));
    let told: Vec<_> = mine.map(|t| serde_json::to_value(t).unwrap()).collect();
    assert_eq!(told, last.map(|t| serde_json::to_value(t).unwrap()));

    store.delete_note(note.id).await.unwrap();
    store.delete_project(id, &project.name).await.unwrap();
}
