//! Entries 38–39 and 77–79. Isolated configuration and sharing, with no network transport.
use super::*;
use crate::obrain::{Creation, ObrainGraphStore};
use crate::test_helpers::{mock_app_state, router_over, test_note};
use std::path::Path;
use uuid::Uuid;

const POLICY: &str = "/api/projects/near/sharing/policy";
const FAR: &str = "/api/projects/far/sharing/policy";
const RETRACT: &str = "/api/projects/near/sharing/retract";

async fn open(path: &Path, mode: Creation) -> (Arc<ObrainGraphStore>, Screens) {
    let graph = Arc::new(ObrainGraphStore::open(path, mode).unwrap());
    assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
    let mut state = mock_app_state();
    state.neo4j = graph.clone();
    (graph, Screens(router_over(state).await.0))
}

async fn consent(graph: &ObrainGraphStore, id: Uuid) -> Value {
    let note = graph.get_note(id).await.unwrap().unwrap();
    json!(note.sharing_consent)
}

async fn history(api: &Screens, slug: &str) -> (Value, Value) {
    let at = format!("/api/projects/{slug}/sharing");
    let events = api.reads::<Value>(&format!("{at}/history")).await;
    let markers = api.reads::<Value>(&format!("{at}/tombstones")).await;
    (events, markers)
}

#[tokio::test]
async fn sharing_policy_consent_and_retraction_survive_two_reopens() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("store");
    let (graph, api) = open(&path, Creation::Permise).await;
    let mut near = test_project_named("near");
    let mut far = test_project_named("far");
    for project in [&mut near, &mut far] {
        project.watch_enabled = false;
        project.root_path = temp.path().join(&project.slug).display().to_string();
        graph.create_project(project).await.unwrap();
    }
    let mine = test_note(near.id, NoteType::Tip, "same text");
    let other = test_note(far.id, NoteType::Tip, "same text");
    for note in [&mine, &other] {
        graph.create_note(note).await.unwrap();
    }
    let draft = json!({
        "mode": "suggest", "enabled": true, "min_shareability_score": 0.75,
        "type_overrides": {"gotcha": "never"}
    });
    let far_default = api.reads::<Value>(FAR).await;
    let mut expected = draft.clone();
    expected["l3_scan_enabled"] = json!(true);
    api.changes("PUT", POLICY, Some(draft)).await;
    assert_eq!(api.reads::<Value>(POLICY).await, expected);
    let invalid = json!({"enabled": false, "min_shareability_score": 2.0});
    let rejected = api.ask("PUT", POLICY, Some(invalid)).await;
    assert_eq!(rejected.0, StatusCode::BAD_REQUEST);
    let at = format!("/api/notes/{}/sharing/consent", mine.id);
    let allow = json!({"consent": "explicit_allow"});
    api.changes("PUT", &at, Some(allow)).await;
    let cross = json!({"note_id": other.id});
    let refused = api.ask("POST", RETRACT, Some(cross)).await;
    assert_eq!(refused.0, StatusCode::BAD_REQUEST);
    assert_eq!(history(&api, "near").await, (json!([]), json!([])));
    drop(api);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, api) = open(&path, Creation::Interdite).await;
    assert_eq!(api.reads::<Value>(POLICY).await, expected);
    assert_eq!(api.reads::<Value>(FAR).await, far_default);
    assert_eq!(consent(&graph, mine.id).await, "explicit_allow");
    assert_eq!(consent(&graph, other.id).await, "not_set");
    let body = json!({"note_id": mine.id, "reason": "withdraw test"});
    let answer: Value = api.writes(RETRACT, body).await;
    let hash = format!("note:{}", mine.id);
    let receipt = json!({
        "retracted": true, "content_hash": hash,
        "tombstone_persisted": true, "event_recorded": true
    });
    assert_eq!(answer, receipt);
    let (events, markers) = history(&api, "near").await;
    assert_eq!(events.as_array().unwrap().len(), 1);
    assert_eq!(markers.as_array().unwrap().len(), 1);
    assert_eq!(events[0]["action"], "retracted");
    assert_eq!(events[0]["content_hash"], hash);
    assert_eq!(events[0]["consent"], "explicit_deny");
    assert_eq!(events[0]["reason"], "withdraw test");
    assert_eq!(markers[0]["content_hash"], hash);
    assert_eq!(markers[0]["verified"], true);
    assert_eq!(markers[0]["issuer_did"], events[0]["source_did"]);
    drop(api);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, api) = open(&path, Creation::Interdite).await;
    assert_eq!(api.reads::<Value>(POLICY).await, expected);
    assert_eq!(api.reads::<Value>(FAR).await, far_default);
    assert_eq!(consent(&graph, mine.id).await, "explicit_deny");
    assert_eq!(consent(&graph, other.id).await, "not_set");
    assert_eq!(history(&api, "near").await, (events, markers));
    assert_eq!(history(&api, "far").await, (json!([]), json!([])));
    drop(api);
    graph.close().await.unwrap();
}

/// Entry 39 configures the live router. Rebuilding the router over the same store
/// starts with its initial configuration. A 200 on this route is no durable PUT.
#[tokio::test]
async fn neural_routing_config_is_runtime_only_across_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("store");
    let (graph, api) = open(&path, Creation::Permise).await;
    let at = "/api/neural-routing/config";
    let before = api.reads::<Value>(at).await;
    let original = before["config"]["nn"]["top_k"].as_u64().unwrap();
    let next = if original == 3 { 4 } else { 3 };
    // "shadow" belongs to the provider routing stage, not to this mode.
    let mixed = json!({"enabled": false, "mode": "shadow", "inference_timeout_ms": 500});
    let refused = api.ask("PUT", at, Some(mixed)).await;
    assert_eq!(refused.0, StatusCode::BAD_REQUEST);
    assert_eq!(api.reads::<Value>(at).await, before);
    let draft = json!({"mode": "nn", "nn_top_k": next, "nn_min_similarity": 0.5});
    api.changes("PUT", at, Some(draft)).await;
    let after = api.reads::<Value>(at).await;
    assert_eq!(after["config"]["mode"], "nn");
    assert_eq!(after["config"]["nn"]["top_k"], next);
    assert_eq!(after["config"]["nn"]["min_similarity"], 0.5);
    let invalid = json!({"nn_top_k": 5, "nn_min_similarity": 1.5});
    let refused = api.ask("PUT", at, Some(invalid)).await;
    assert_eq!(refused.0, StatusCode::BAD_REQUEST);
    assert_eq!(api.reads::<Value>(at).await, after);
    drop(api);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, api) = open(&path, Creation::Interdite).await;
    assert_eq!(api.reads::<Value>(at).await, before);
    drop(api);
    graph.close().await.unwrap();
}

/// Entry 38 only registers a declaration. It sends no search request.
#[tokio::test]
async fn search_engine_registration_and_removal_survive_reopen() {
    use crate::chat::provider::nexus_tools::SEARCH_PROVIDER_PREFIX;
    use crate::chat::provider::settings::GLOBAL;

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("store");
    let (graph, api) = open(&path, Creation::Permise).await;
    let at = "/api/chat/search-engines";
    let key = format!("{SEARCH_PROVIDER_PREFIX}local-proof");
    let url = "https://example.invalid/search";
    let draft = json!({"engine": "searxng", "id": "local-proof", "base_url": url});
    let before = api.reads::<Value>(at).await;
    let (status, bytes) = api.ask("POST", at, Some(draft)).await;
    assert_eq!(status, StatusCode::CREATED);
    let declared: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(declared["id"], "local-proof");
    assert_eq!(declared["engine"], "searxng");
    assert_eq!(declared["base_url"], url);
    let listed = api.reads::<Value>(at).await;
    let items = listed.as_array().unwrap();
    assert_eq!(items.len(), before.as_array().unwrap().len() + 1);
    assert!(items.contains(&declared));
    drop(api);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, api) = open(&path, Creation::Interdite).await;
    let doc = graph.get_llm_setting(GLOBAL, &key).await.unwrap().unwrap();
    let entry: Value = serde_json::from_str(&doc).unwrap();
    assert_eq!(entry["id"], "local-proof");
    assert_eq!(entry["engine"], "searxng");
    assert_eq!(entry["base_url"], url);
    assert_eq!(api.reads::<Value>(at).await, listed);
    let other = json!({
        "engine": "searxng", "id": "local-proof", "base_url": "https://other.invalid"
    });
    let duplicate = api.ask("POST", at, Some(other)).await;
    assert_eq!(duplicate.0, StatusCode::CONFLICT);
    assert_eq!(api.reads::<Value>(at).await, listed);
    let deleted = api.ask("DELETE", &format!("{at}/local-proof"), None).await;
    assert_eq!(deleted.0, StatusCode::NO_CONTENT);
    drop(api);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, api) = open(&path, Creation::Interdite).await;
    assert!(graph.get_llm_setting(GLOBAL, &key).await.unwrap().is_none());
    assert_eq!(api.reads::<Value>(at).await, before);
    drop(api);
    graph.close().await.unwrap();
}
