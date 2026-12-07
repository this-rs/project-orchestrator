//! Isolated TEST-ONLY witnesses for clearing the operator PATH. No provider, account,
//! network, helper executable, health probe or full transition matrix is run here.
//! The OS environment/cwd are fixed only when the exact libtest child is spawned.

use super::{AgentSpecInput, ChatManager};
use crate::chat::process_env::LaunchSnapshot;
use crate::chat::provider::policy::SessionAccess;
use nexus_claude::agent::{ProviderKind, SessionSpec};
use nexus_claude::transport::spawn::LaunchContext;
use nexus_claude::ClaudeCodeOptions;
use std::ffi::OsStr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

const CHILD: &str = "PO_TOOLCHAIN_CLEAR_CYCLE_CHILD";
const ROOT: &str = "PO_TOOLCHAIN_CLEAR_CYCLE_ROOT";
const HELPER: &str = "po-clear-cycle-helper";
const FACTS: &str = "PO_CLEAR_CYCLE_FACTS ";
const ACCEPTED: &str = "PO_CLEAR_CYCLE_ACCEPTED ";

fn path_string(path: &Path) -> String {
    path.to_str()
        .expect("private test path is UTF-8")
        .to_owned()
}

fn selected_helper(env: &std::collections::HashMap<String, String>, cwd: &Path) -> PathBuf {
    LaunchContext::from_env(env.iter())
        .with_cwd(cwd)
        .locate(OsStr::new(HELPER))
        .expect("the controlled helper must be resolvable, never execute a host command")
}

fn selected_agent_helper(spec: &SessionSpec) -> PathBuf {
    LaunchContext::from_env(spec.env.set.iter())
        .with_cwd(&spec.cwd)
        .locate(OsStr::new(HELPER))
        .expect("the controlled agent helper must be resolvable")
}

async fn legacy_options(manager: &ChatManager, cwd: &str) -> ClaudeCodeOptions {
    manager
        .build_options(
            cwd,
            "fake-model",
            "clear cycle",
            None,
            None,
            None,
            &[],
            None,
            None,
        )
        .await
}

async fn agent_spec(manager: &ChatManager, cwd: &str, launch: &LaunchSnapshot) -> SessionSpec {
    manager
        .build_agent_spec_with_launch(
            AgentSpecInput {
                file_scope_lifted: false,
                cwd,
                model: "fake-model",
                system_prompt: "clear cycle",
                permission_mode: None,
                add_dirs: &[],
                user_claims: None,
                session_id: "clear-cycle-no-process",
                third_party: false,
                max_tokens: None,
                max_cost_usd: None,
                kind: ProviderKind::ClaudeCode,
                remote_cwd: None,
                per_session_mcp: false,
                hooks: None,
            },
            SessionAccess::Normal,
            launch,
        )
        .await
        .expect("the agent spec must build offline without per-session MCP")
}

async fn isolated(name: &str, case: &str) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for sub in [
        "service-bin",
        "configured-bin",
        "boot-bin",
        "service-cwd",
        "session-cwd",
        "home",
        "tmp",
    ] {
        std::fs::create_dir_all(root.join(sub)).unwrap();
    }
    for sub in ["service-bin", "configured-bin", "boot-bin"] {
        let helper = root.join(sub).join(HELPER);
        std::fs::write(&helper, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(helper, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let mut command = tokio::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            &format!("chat::manager::toolchain_clear_cycle_tests::{name}"),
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
    if case == "boot-fallback" {
        command.env("CHAT_PROCESS_PATH", root.join("boot-bin"));
    }
    if let Some(profile) = std::env::var_os("LLVM_PROFILE_FILE") {
        command.env("LLVM_PROFILE_FILE", profile);
    }
    let out = tokio::time::timeout(Duration::from_secs(45), command.output())
        .await
        .expect("isolated clear-cycle test deadline")
        .expect("isolated clear-cycle test starts");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let rows = stdout
        .lines()
        .filter_map(|line| line.split_once(FACTS).map(|(_, json)| json))
        .map(|json| {
            serde_json::from_str::<serde_json::Value>(json).expect("one structured fact row")
        })
        .collect::<Vec<_>>();
    assert_eq!(
        rows.len(),
        1,
        "child must reach the post-clear witness: {stdout}"
    );
    assert_eq!(rows[0]["case"].as_str(), Some(case));
    assert!(
        out.status.success(),
        "isolated clear-cycle child failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("1 passed"),
        "the exact child test must run: {stdout}"
    );
    // --show-output retains just this record for the successful outer test, not a
    // second libtest summary that an oracle could accidentally add to its count.
    println!("{ACCEPTED}{}", rows[0]);
}

async fn witness(case: &str) {
    let root = PathBuf::from(std::env::var_os(ROOT).expect("isolated test root"));
    let service = root.join("service-bin");
    let configured = root.join("configured-bin");
    let boot = root.join("boot-bin");
    let cwd = root.join("session-cwd");
    let has_boot_fallback = case == "boot-fallback";
    assert_eq!(
        std::env::var_os("PATH"),
        Some(service.clone().into_os_string())
    );
    assert_eq!(
        std::env::var_os("CHAT_PROCESS_PATH"),
        has_boot_fallback.then(|| boot.clone().into_os_string())
    );
    assert_eq!(std::env::current_dir().unwrap(), root.join("service-cwd"));
    let state = crate::test_helpers::mock_app_state();
    let manager =
        ChatManager::new_without_memory(state.neo4j, state.meili, super::tests::test_config());
    manager
        .update_process_path(Some(path_string(&configured)))
        .await;
    let before = LaunchSnapshot::capture();
    assert_eq!(
        before.process_path.as_deref(),
        Some(path_string(&configured).as_str())
    );
    let legacy_before = legacy_options(&manager, &path_string(&cwd)).await;
    let agent_before = agent_spec(&manager, &path_string(&cwd), &before).await;
    let configured_helper = configured.join(HELPER);
    assert_eq!(selected_helper(&legacy_before.env, &cwd), configured_helper);
    assert_eq!(selected_agent_helper(&agent_before), configured_helper);

    manager.update_process_path(None).await;
    assert!(manager.get_env_config().await.process_path.is_none());
    let after = LaunchSnapshot::capture();
    let expected_path = if has_boot_fallback { &boot } else { &service };
    assert_eq!(
        after.process_path,
        has_boot_fallback.then(|| path_string(&boot))
    );
    assert!(
        after.generation > before.generation,
        "the setting was actually cleared"
    );
    let legacy_after = legacy_options(&manager, &path_string(&cwd)).await;
    let agent_after = agent_spec(&manager, &path_string(&cwd), &after).await;
    let legacy_selected = selected_helper(&legacy_after.env, &cwd);
    let agent_selected = selected_agent_helper(&agent_after);
    let expected_helper = expected_path.join(HELPER);
    assert_eq!(
        agent_selected, expected_helper,
        "agent launch follows the captured policy"
    );
    let facts = serde_json::json!({
        "case": case,
        "stage": "after-clear",
        "root": root,
        "service_path": service,
        "configured_path": configured,
        "boot_path": boot,
        "configured_legacy_helper": selected_helper(&legacy_before.env, &cwd),
        "configured_agent_helper": selected_agent_helper(&agent_before),
        "cleared_runtime_setting": manager.get_env_config().await.process_path,
        "cleared_snapshot_path": after.process_path,
        "before_generation": before.generation,
        "after_generation": after.generation,
        "legacy_explicit_path": legacy_after.env.get("PATH"),
        "agent_explicit_path": agent_after.env.set.get("PATH"),
        "legacy_selected_helper": legacy_selected,
        "agent_selected_helper": agent_selected,
        "expected_helper": expected_helper,
        "helper_was_executed": false,
        "provider_was_opened": false
    });
    println!("{FACTS}{facts}");
    assert_eq!(
        legacy_selected, expected_helper,
        "clear-cycle legacy ignored the boot fallback after clear"
    );
}

#[tokio::test]
async fn clearing_process_path_keeps_the_boot_fallback_on_both_engines() {
    let case = "boot-fallback";
    if std::env::var(CHILD).ok().as_deref() != Some(case) {
        isolated(
            "clearing_process_path_keeps_the_boot_fallback_on_both_engines",
            case,
        )
        .await;
        return;
    }
    witness(case).await;
}

#[tokio::test]
async fn clearing_process_path_without_boot_fallback_uses_the_service_path_on_both_engines() {
    let case = "service-only";
    if std::env::var(CHILD).ok().as_deref() != Some(case) {
        isolated(
            "clearing_process_path_without_boot_fallback_uses_the_service_path_on_both_engines",
            case,
        )
        .await;
        return;
    }
    witness(case).await;
}
