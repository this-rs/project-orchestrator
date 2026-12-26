//! TEST-ONLY witnesses for cancelling a real PATH setter while its env lock is held.
//! Each exact libtest child has a closed environment/cwd and its own process-wide
//! PATH state. No provider, helper, HTTP listener, account or SSH is opened.
//! This is cancellation at a real await, NOT an invented inversion of Tokio FIFO.

use super::ChatManager;
use crate::api::routes::create_router;
use crate::chat::process_env::LaunchSnapshot;
use crate::test_helpers::{answers, asks};
use axum::http::StatusCode;
use std::path::PathBuf;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

const CHILD: &str = "PO_TOOLCHAIN_PATH_CANCEL_CHILD";
const ROOT: &str = "PO_TOOLCHAIN_PATH_CANCEL_ROOT";
const FACTS: &str = "PO_PATH_CANCEL_FACTS ";
const ACCEPTED: &str = "PO_PATH_CANCEL_ACCEPTED ";

async fn isolated(name: &str, case: &str) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for sub in [
        "path-a",
        "path-b",
        "service-bin",
        "service-cwd",
        "home",
        "tmp",
    ] {
        std::fs::create_dir_all(root.join(sub)).unwrap();
    }
    let mut command = tokio::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            &format!("chat::manager::toolchain_path_cancel_tests::{name}"),
            "--test-threads=1",
            "--nocapture",
        ])
        .current_dir(root.join("service-cwd"))
        .env_clear()
        .env("HOME", root.join("home"))
        .env("XDG_CONFIG_HOME", root.join("home"))
        .env("XDG_DATA_HOME", root.join("home"))
        .env("XDG_CACHE_HOME", root.join("home"))
        .env("XDG_STATE_HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env("PATH", root.join("service-bin"))
        .env(CHILD, case)
        .env(ROOT, &root)
        .kill_on_drop(true);
    if let Some(profile) = std::env::var_os("LLVM_PROFILE_FILE") {
        command.env("LLVM_PROFILE_FILE", profile);
    }
    let out = tokio::time::timeout(Duration::from_secs(45), command.output())
        .await
        .expect("isolated PATH-cancel test deadline")
        .expect("isolated PATH-cancel test starts");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let rows = stdout
        .lines()
        .filter_map(|line| line.split_once(FACTS).map(|(_, json)| json))
        .map(|json| serde_json::from_str::<serde_json::Value>(json).expect("structured fact row"))
        .collect::<Vec<_>>();
    assert_eq!(
        rows.len(),
        1,
        "child must reach the post-cancellation witness: {stdout}"
    );
    assert_eq!(rows[0]["case"].as_str(), Some(case));
    assert!(
        out.status.success(),
        "isolated PATH-cancel child failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("1 passed"),
        "the exact child test must run: {stdout}"
    );
    // Keep successful outer output to one fact, never a second libtest summary.
    println!("{ACCEPTED}{}", rows[0]);
}

async fn witness(case: &str) {
    let root = PathBuf::from(std::env::var_os(ROOT).expect("isolated test root"));
    assert_eq!(
        std::env::var_os("PATH"),
        Some(root.join("service-bin").into_os_string())
    );
    assert!(std::env::var_os("CHAT_PROCESS_PATH").is_none());
    assert_eq!(std::env::current_dir().unwrap(), root.join("service-cwd"));
    let path_a = root.join("path-a").to_str().unwrap().to_owned();
    let path_b = root.join("path-b").to_str().unwrap().to_owned();
    assert_ne!(path_a, path_b);

    let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let state = crate::test_helpers::mock_app_state_with_graph(graph.clone());
    let manager = Arc::new(ChatManager::new_without_memory(
        state.neo4j,
        state.meili,
        super::tests::test_config(),
    ));
    let server = crate::test_helpers::server_state_with_chat(manager.clone(), graph).await;
    manager.update_process_path(Some(path_a.clone())).await;
    let before = LaunchSnapshot::capture();
    assert_eq!(before.process_path.as_deref(), Some(path_a.as_str()));
    assert_eq!(
        manager.get_env_config().await.process_path.as_deref(),
        Some(path_a.as_str())
    );

    // This REAL lock is the await boundary in update_process_path. The owned
    // BoxPin is polled ONCE, not spawned, slept, released by a seam, or detached.
    let held = manager.env_config.write().await;
    assert_eq!(held.process_path.as_deref(), Some(path_a.as_str()));
    let mut updating = Box::pin(manager.update_process_path(Some(path_b.clone())));
    assert!(
        matches!(futures::poll!(updating.as_mut()), Poll::Pending),
        "the held real env lock must leave the setter pending"
    );
    let while_locked = LaunchSnapshot::capture();
    let runtime_while_locked = held.process_path.clone();
    let cancel = case == "cancel-pending";
    let after = if cancel {
        // Drop the OWNER, not just Pin<&mut>. The env guard is still held here.
        drop(updating);
        let snapshot = LaunchSnapshot::capture();
        assert_eq!(held.process_path.as_deref(), Some(path_a.as_str()));
        // The real GET route takes env_config.read(): release BEFORE calling it.
        drop(held);
        snapshot
    } else {
        assert_eq!(case, "complete-pending");
        drop(held);
        updating.await;
        LaunchSnapshot::capture()
    };
    let read = asks("", "GET", "/api/chat/config", None);
    let (status, response) = answers(&create_router(server), read).await;
    assert_eq!(status, StatusCode::OK, "the real route, after unlocking");
    let response: serde_json::Value = serde_json::from_str(&response).unwrap();
    let expected = if cancel { &path_a } else { &path_b };
    assert_eq!(response["process_path"], expected.as_str());
    let facts = serde_json::json!({
        "case": case,
        "stage": "after-owned-future-resolution",
        "root": root,
        "path_a": path_a,
        "path_b": path_b,
        "before_snapshot_path": before.process_path,
        "before_generation": before.generation,
        "runtime_path_while_locked": runtime_while_locked,
        "snapshot_path_while_locked": while_locked.process_path,
        "generation_while_locked": while_locked.generation,
        "after_snapshot_path": after.process_path,
        "after_generation": after.generation,
        "get_handler_path": response["process_path"],
        "setter_polled_once_to_pending": true,
        "owned_future_dropped_while_lock_held": cancel,
        "same_future_completed_after_unlock": !cancel,
        "get_handler_called_after_unlock": true,
        "provider_was_opened": false,
        "helper_was_executed": false,
        "rest_update_or_http408_tested": false,
        "yaml_transaction_tested": false
    });
    println!("{FACTS}{facts}");
    if cancel {
        assert!(
            after.process_path.as_deref() == Some(path_a.as_str())
                && after.generation == before.generation,
            "dropping a pending PATH update published a value without its runtime setting"
        );
    } else {
        assert_eq!(after.process_path.as_deref(), Some(path_b.as_str()));
        assert_eq!(after.generation, before.generation + 1);
    }
}

#[tokio::test]
async fn dropping_a_path_update_waiting_for_env_lock_keeps_both_paths_unchanged() {
    let case = "cancel-pending";
    if std::env::var(CHILD).ok().as_deref() != Some(case) {
        isolated(
            "dropping_a_path_update_waiting_for_env_lock_keeps_both_paths_unchanged",
            case,
        )
        .await;
        return;
    }
    witness(case).await;
}

#[tokio::test]
async fn a_path_update_waiting_for_env_lock_completes_after_unlock() {
    let case = "complete-pending";
    if std::env::var(CHILD).ok().as_deref() != Some(case) {
        isolated(
            "a_path_update_waiting_for_env_lock_completes_after_unlock",
            case,
        )
        .await;
        return;
    }
    witness(case).await;
}
