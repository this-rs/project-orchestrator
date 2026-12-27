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
    (graph, Screens::new(router_over(state).await.0))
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

/// Entries 1–2. Activate a real watcher in a separate process. A watch flag
/// saved to the project is distinct from a watcher registered in this process.
#[tokio::test]
async fn sync_and_watch_obrain_process_restart() {
    use std::{env, fs, path::PathBuf, process};

    let Ok(step) = env::var("PO_SYNC_WATCH_STEP") else {
        let temp = tempfile::tempdir().unwrap();
        let module = module_path!().split_once("::").unwrap().1;
        let name = format!("{module}::sync_and_watch_obrain_process_restart");
        let mut pids = std::collections::BTreeSet::new();
        for phase in ["index", "unwatch", "verify"] {
            let child = process::Command::new(env::current_exe().unwrap())
                .args(["--exact", &name, "--nocapture"])
                .env("PO_SYNC_WATCH_STEP", phase)
                .env("PO_SYNC_WATCH_DIR", temp.path())
                .output()
                .unwrap();
            assert!(
                child.status.success(),
                "{phase}: {} {}",
                String::from_utf8_lossy(&child.stdout),
                String::from_utf8_lossy(&child.stderr)
            );
            let marker = fs::read_to_string(temp.path().join(phase)).unwrap();
            assert!(pids.insert(marker));
        }
        return;
    };
    let dir = PathBuf::from(env::var_os("PO_SYNC_WATCH_DIR").unwrap());
    let root = dir.join("source");
    let file = root.join("witness.rs");
    let other = dir.join("other");
    let mode = if step == "index" {
        Creation::Permise
    } else {
        Creation::Interdite
    };
    let (graph, api) = open(&dir.join("base"), mode).await;
    let id = Uuid::from_u128(4101);
    let outside = Uuid::from_u128(4102);
    let watch = "/api/watch";
    let at = root.display().to_string();
    let input = json!({"project_id":id, "path":at});
    if step == "index" {
        for (uid, slug, path) in [(id, "this", &root), (outside, "obrain", &other)] {
            fs::create_dir(path).unwrap();
            let mut repo = test_project_named(slug);
            repo.id = uid;
            repo.watch_enabled = false;
            repo.root_path = path.display().to_string();
            graph.create_project(&repo).await.unwrap();
        }
        fs::write(&file, "pub fn witness() -> u32 { 42 }\n").unwrap();
        fs::write(other.join("other.rs"), "pub fn other() {}\n").unwrap();
        for path in ["/api/sync", watch] {
            let wrong = json!({"project_id":id, "path":other});
            let refused = api.ask("POST", path, Some(wrong)).await;
            assert_eq!(refused.0, StatusCode::BAD_REQUEST);
        }
        let (status, body) = api.ask("POST", "/api/sync", Some(input.clone())).await;
        let reported: Value = serde_json::from_slice(&body).unwrap();
        match status {
            StatusCode::OK => {
                assert_eq!(reported["files_synced"], 1);
                assert_eq!(reported["errors"], 0);
            }
            StatusCode::ACCEPTED => {
                assert_eq!(reported["status"], "running");
                for _ in 0..120 {
                    let repo = graph.get_project(id).await.unwrap().unwrap();
                    if repo.last_synced.is_some() {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                }
            }
            _ => panic!("sync failed: {status} {reported}"),
        }
        let started: Value = api.writes(watch, &input).await;
        assert_eq!(started["running"], true);
        assert_eq!(started["watched_projects"][0]["project_id"], json!(id));
        assert_eq!(api.reads::<Value>(watch).await, started);
    }
    let repo = graph.get_project(id).await.unwrap().unwrap();
    assert!(repo.last_synced.is_some());
    assert_eq!(repo.watch_enabled, step != "verify");
    let other = graph.get_project(outside).await.unwrap().unwrap();
    assert!(!other.watch_enabled);
    assert!(other.last_synced.is_none());
    let them = graph.get_project_file_paths(outside).await.unwrap();
    assert!(them.is_empty());
    let ours = graph.get_project_file_paths(id).await.unwrap();
    assert_eq!(ours, [file.display().to_string()]);
    let found = graph.get_file(&ours[0]).await.unwrap().unwrap();
    assert_eq!(found.path, ours[0]);
    if step == "unwatch" {
        // This is a new router, without the startup service that registers watchers.
        // Re-register the same project before testing the explicit stop.
        let restored: Value = api.writes(watch, &input).await;
        assert_eq!(restored["running"], true);
        let stop = format!("{watch}?project_id={id}");
        api.changes("DELETE", &stop, None).await;
        let final_state = api.reads::<Value>(watch).await;
        assert_eq!(final_state["watched_projects"], json!([]));
        assert!(!graph.get_project(id).await.unwrap().unwrap().watch_enabled);
    }
    fs::write(dir.join(&step), process::id().to_string()).unwrap();
    if step == "index" {
        process::exit(0);
    }
    drop(api);
    graph.close().await.unwrap();
}

/// #70–71. Both projects share one local registry. Never contact a remote.
/// Check the stored package before importing it and again after a conflict.
#[tokio::test]
async fn registry_publication_and_import_survive_two_reopens() {
    use crate::skills::SkillNode;

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("store");
    let source = test_project_named("registry-source");
    let target = test_project_named("registry-target");
    let (graph, api) = open(&path, Creation::Permise).await;
    graph.create_project(&source).await.unwrap();
    graph.create_project(&target).await.unwrap();
    let draft = json!({"project_id":source.id, "name":"Typed boundary"});
    let item: SkillNode = api.writes("/api/skills", draft).await;
    let at = format!("/api/skills/{}", item.id);
    let status = json!({"status":"active"});
    api.changes("PUT", &at, Some(status)).await;
    let note = test_note(source.id, crate::notes::NoteType::Gotcha, "Keep the scope.");
    graph.create_note(&note).await.unwrap();
    let member = json!({"entity_type":"note", "entity_id":note.id});
    api.changes("POST", &format!("{at}/members"), Some(member))
        .await;

    let publish = "/api/registry/publish";
    let body = |id: Uuid| Some(json!({"project_id":id, "skill_id":item.id}));
    let refused = api.ask("POST", publish, body(target.id)).await;
    assert_eq!(refused.0, StatusCode::BAD_REQUEST);
    let (code, raw) = api.ask("POST", publish, body(source.id)).await;
    assert_eq!(code, StatusCode::CREATED);
    let shown: Value = serde_json::from_slice(&raw).unwrap();
    let id: Uuid = serde_json::from_value(shown["id"].clone()).unwrap();
    assert_eq!(shown["note_count"], 1);
    assert_eq!(shown["is_remote"], false);
    let entry = format!("/api/registry/{id}");
    let before = api.reads::<Value>(&entry).await;
    assert_eq!(before["source_project_id"], json!(source.id));
    assert_eq!(before["import_count"], 0);
    assert_eq!(before["package"]["skill"]["name"], "Typed boundary");
    drop(api);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, api) = open(&path, Creation::Interdite).await;
    assert_eq!(api.reads::<Value>(&entry).await, before);
    let import = format!("{entry}/import");
    let request = json!({"project_id":target.id, "conflict_strategy":"skip", "local_only":true});
    let (code, raw) = api.ask("POST", &import, Some(request.clone())).await;
    assert_eq!(code, StatusCode::CREATED);
    let receipt: Value = serde_json::from_slice(&raw).unwrap();
    let copy: Uuid = serde_json::from_value(receipt["skill_id"].clone()).unwrap();
    assert_ne!(copy, item.id);
    assert_eq!(receipt["notes_created"], 1);
    assert_eq!(receipt["was_merged"], false);
    let refused = api.ask("POST", &import, Some(request)).await;
    assert_eq!(refused.0, StatusCode::CONFLICT);
    drop(api);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, api) = open(&path, Creation::Interdite).await;
    let after = api.reads::<Value>(&entry).await;
    assert_eq!(after["import_count"], 1);
    assert_eq!(after["package"], before["package"]);
    let mut notes = Vec::new();
    for (project, skill) in [(source.id, item.id), (target.id, copy)] {
        let (items, count) = graph.list_skills(Some(project), None, 10, 0).await.unwrap();
        assert_eq!(count, 1);
        assert_eq!(items[0].id, skill);
        assert_eq!(items[0].project_id, Some(project));
        let at = format!("/api/skills/{skill}/members");
        let members = api.reads::<Value>(&at).await;
        assert_eq!(members["notes"].as_array().unwrap().len(), 1);
        let id: Uuid = serde_json::from_value(members["notes"][0]["id"].clone()).unwrap();
        notes.push(id);
    }
    assert_eq!(notes[0], note.id);
    assert_ne!(notes[0], notes[1]);
    drop(api);
    graph.close().await.unwrap();
}

#[tokio::test]
async fn a_disappearing_local_package_never_triggers_a_remote_import() {
    use crate::test_helpers::{server_state_with, test_auth_config};
    use std::{io::ErrorKind, net::TcpListener, time::Duration};

    let dir = tempfile::tempdir().unwrap();
    let graph =
        Arc::new(ObrainGraphStore::open(dir.path().join("store"), Creation::Permise).unwrap());
    let mut services = mock_app_state();
    services.neo4j = graph.clone();
    services.meili = Arc::new(graph.recherche());
    let mut state = server_state_with(services, None, Some(test_auth_config())).await;
    let witness = TcpListener::bind("127.0.0.1:0").unwrap();
    witness.set_nonblocking(true).unwrap();
    Arc::get_mut(&mut state).unwrap().registry_remote_url =
        Some(format!("http://{}", witness.local_addr().unwrap()));
    let api = Screens::new(crate::api::routes::create_router(state));
    let path = format!("/api/registry/{}/import", Uuid::new_v4());
    let request = json!({"project_id":Uuid::new_v4(), "local_only":true});
    let (status, _) = tokio::time::timeout(
        Duration::from_secs(5),
        api.ask("POST", &path, Some(request)),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(witness.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    drop(api);
    graph.close().await.unwrap();
}
