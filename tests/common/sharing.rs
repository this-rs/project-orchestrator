//! What a project's history tells of what was shared, on every store that keeps it.
use chrono::{Duration, Utc};
use project_orchestrator::episodes::distill_models::{PrivacyMode, SharingConsent, SharingEvent};
use project_orchestrator::neo4j::GraphStore;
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
