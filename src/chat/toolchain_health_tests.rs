//! Regression witnesses for BuiltinProviders; intentionally use only the pinned96e API.

// These tests re-exec ONLY themselves in an isolated process. The parallel
// runner never changes PATH, HOME or cwd. All CLI/interpreter programs are
// fixtures; a complete turn is served by fake_claude, with no account/network.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt as _;
use nexus_claude::agent::{
    AgentEvent, AgentProvider, ProviderError, SessionSpec, StopReason, TurnInput,
};

const CHILD: &str = "PO_HEALTH_CONTEXT_CHILD";
const ROOT: &str = "PO_HEALTH_CONTEXT_ROOT";
const FAKE: &str = "PO_HEALTH_CONTEXT_FAKE";
const CANARY: &str = "PO_HEALTH_CONTEXT_SECRET_CANARY";

fn quote(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
}

fn executable(path: &Path, body: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, body).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn root() -> PathBuf {
    std::env::var_os(ROOT)
        .map(PathBuf::from)
        .expect("isolated fixture root")
}

fn interpreter(root: &Path, bin: &Path, marker: &str) {
    let body = format!(
        "#!/bin/sh\nprintf '%s|%s|%s|%s|%s\\n' '{marker}' \"$1\" \"$PWD\" \"$2\" \"${{PO_HEALTH_CONTEXT_SECRET_CANARY+present}}\" >> {log}\nPO_TEST_INTERPRETER={marker}; export PO_TEST_INTERPRETER\nexec /bin/sh \"$@\"\n",
        log = quote(&root.join("interpreters.log")),
    );
    executable(&bin.join("po-health-interpreter"), &body);
}

fn cli(root: &Path, path: &Path, marker: &str) {
    let transcript = root.join(format!("{marker}.jsonl"));
    let answer = format!("program {marker}");
    let lines = [
        serde_json::json!({"op":"await_stdin", "contains":"\"type\":\"user\"", "timeout_ms":5000}),
        serde_json::json!({"op":"emit_json", "json":{"type":"system", "subtype":"init", "session_id":"context-fake", "model":"fake", "tools":[], "permissionMode":"default", "apiKeySource":"none"}}),
        serde_json::json!({"op":"emit_json", "json":{"type":"assistant", "message":{"id":"context-msg", "type":"message", "role":"assistant", "model":"fake", "stop_reason":"end_turn", "content":[{"type":"text", "text":answer}]}}}),
        serde_json::json!({"op":"emit_json", "json":{"type":"result", "subtype":"success", "duration_ms":1, "duration_api_ms":1, "is_error":false, "num_turns":1, "session_id":"context-fake", "total_cost_usd":0.0, "result":answer}}),
        serde_json::json!({"op":"wait_eof", "timeout_ms":10000, "optional":true}),
    ];
    std::fs::write(
        &transcript,
        lines
            .iter()
            .map(|line| format!("{line}\n"))
            .collect::<String>(),
    )
    .unwrap();
    let fake = PathBuf::from(std::env::var_os(FAKE).expect("absolute fake path"));
    let body = format!(
        "#!/usr/bin/env po-health-interpreter\nif [ \"$1\" = --version ]; then case \"$PO_TEST_INTERPRETER\" in A) printf '9.9.9 (Claude Code)\\n';; B) printf '8.8.8 (Claude Code)\\n';; *) exit 91;; esac; exit 0; fi\nprintf '%s|%s\\n' '{marker}' \"$PWD\" >> {calls}\nexec /usr/bin/env -i HOME={home} XDG_CONFIG_HOME={home} XDG_DATA_HOME={home} XDG_CACHE_HOME={home} TMPDIR={tmp} PATH=/usr/bin:/bin FAKE_CLAUDE_TRANSCRIPT={transcript} FAKE_CLAUDE_MAX_RUNTIME_MS=10000 {fake} \"$@\"\n",
        calls = quote(&root.join("opens.log")),
        home = quote(&root.join("home")),
        tmp = quote(&root.join("tmp")),
        transcript = quote(&transcript),
        fake = quote(&fake),
    );
    executable(path, &body);
}

async fn isolate(name: &str, case: &str) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for sub in [
        "service/bin",
        "session/bin",
        "host/bin",
        "snapshot/bin",
        "shared",
        "home",
        "tmp",
    ] {
        std::fs::create_dir_all(root.join(sub)).unwrap();
    }
    let mut command = tokio::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            &format!("chat::agent_runtime::toolchain_health_tests::{name}"),
            "--test-threads=1",
            "--nocapture",
        ])
        .current_dir(root.join("service"))
        .env_clear()
        .env("HOME", root.join("home"))
        .env("XDG_CONFIG_HOME", root.join("home"))
        .env("XDG_DATA_HOME", root.join("home"))
        .env("XDG_CACHE_HOME", root.join("home"))
        .env("XDG_STATE_HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env(
            "PATH",
            std::env::join_paths([
                root.join("host/bin"),
                PathBuf::from("/usr/bin"),
                PathBuf::from("/bin"),
            ])
            .unwrap(),
        )
        .env(CHILD, case)
        .env(ROOT, &root)
        .env(FAKE, fake_binary())
        .env(CANARY, "synthetic-host-value-never-printed")
        .kill_on_drop(true);
    if let Some(profile) = std::env::var_os("LLVM_PROFILE_FILE") {
        command.env("LLVM_PROFILE_FILE", profile);
    }
    let out = tokio::time::timeout(Duration::from_secs(45), command.output())
        .await
        .expect("isolated test deadline")
        .expect("isolated test starts");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "isolated child failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("1 passed"),
        "the exact child test must run: {stdout}"
    );
}

async fn complete(provider: &dyn AgentProvider, root: &Path, path: &str) -> String {
    let mut spec = SessionSpec::new(root.join("session"));
    spec.env.set.insert("PATH".into(), path.into());
    spec.env
        .set
        .insert(CANARY.into(), "synthetic-session-only".into());
    let session = tokio::time::timeout(Duration::from_secs(10), provider.open(spec))
        .await
        .expect("bounded open")
        .expect("fake CLI opens");
    let mut stream = session
        .send_turn(TurnInput::text("context witness"))
        .await
        .unwrap();
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        let mut answer = String::new();
        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::Text { text, .. } => answer.push_str(&text),
                AgentEvent::Error { error, .. } => panic!("fake turn error: {error:?}"),
                AgentEvent::Done {
                    stop_reason,
                    is_error,
                    ..
                } => {
                    assert!(!is_error);
                    assert_eq!(stop_reason, StopReason::Completed);
                    return answer;
                }
                _ => {}
            }
        }
        panic!("fake stream ended without Done");
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), session.close())
        .await
        .expect("bounded close")
        .expect("fake closes");
    result.expect("bounded completed turn")
}

async fn relative_case(configured: Option<String>) {
    let root = root();
    // Keep host-context health valid: the discriminant here is the SESSION PROGRAM.
    interpreter(&root, &root.join("host/bin"), "A");
    interpreter(&root, &root.join("service/bin"), "A");
    interpreter(&root, &root.join("session/bin"), "B");
    cli(&root, &root.join("service/bin/claude"), "A");
    cli(&root, &root.join("session/bin/claude"), "B");
    let path = "bin:/usr/bin:/bin";
    let provider = provider(configured, path, &root.join("service"));
    let health = provider.health().await;
    let answer = complete(provider.as_ref(), &root, path).await;
    assert_eq!(
        health.version.as_deref(),
        Some("9.9.9"),
        "health has INSTANCE cwd A, not every future session cwd"
    );
    assert_eq!(
        answer, "program B",
        "the SESSION cwd must resolve its own relative PATH, not registry/service A"
    );
    let opened = std::fs::read_to_string(root.join("opens.log")).unwrap();
    assert_eq!(
        opened.trim(),
        format!("B|{}", root.join("session").display())
    );
    let log = std::fs::read_to_string(root.join("interpreters.log")).unwrap();
    let records: Vec<_> = log
        .lines()
        .map(|line| line.split('|').collect::<Vec<_>>())
        .collect();
    assert_eq!(records.len(), 3, "health, session preflight, actual open");
    assert_eq!(
        records.iter().map(|r| r[0]).collect::<Vec<_>>(),
        ["A", "B", "B"]
    );
    assert_eq!(
        records.iter().map(|r| r[4]).collect::<Vec<_>>(),
        ["", "", "present"],
        "host/session canaries stay out of health and session preflight"
    );
    assert_eq!(Path::new(records[0][1]), root.join("service/bin/claude"));
    for r in &records[1..] {
        assert_eq!(Path::new(r[1]), root.join("session/bin/claude"));
        assert_eq!(Path::new(r[2]), root.join("session"));
    }
}

#[tokio::test]
async fn a_configured_name_keeps_session_relative_path_semantics() {
    let name = "a_configured_name_keeps_session_relative_path_semantics";
    if std::env::var(CHILD).as_deref() != Ok(name) {
        return isolate(name, name).await;
    }
    relative_case(Some("claude".into())).await;
}

#[tokio::test]
async fn the_default_cli_keeps_session_relative_path_semantics() {
    let name = "the_default_cli_keeps_session_relative_path_semantics";
    if std::env::var(CHILD).as_deref() != Ok(name) {
        return isolate(name, name).await;
    }
    relative_case(None).await;
}

#[tokio::test]
async fn health_env_shebang_uses_the_instance_snapshot_not_the_host() {
    let name = "health_env_shebang_uses_the_instance_snapshot_not_the_host";
    if std::env::var(CHILD).as_deref() != Ok(name) {
        return isolate(name, name).await;
    }
    let root = root();
    interpreter(&root, &root.join("host/bin"), "B");
    interpreter(&root, &root.join("snapshot/bin"), "A");
    let program = root.join("shared/claude");
    cli(&root, &program, "fixed");
    let path = std::env::join_paths([
        root.join("snapshot/bin"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap()
    .into_string()
    .unwrap();
    let provider = provider(
        Some(program.display().to_string()),
        &path,
        &root.join("service"),
    );
    let health = provider.health().await;
    assert_eq!(
        complete(provider.as_ref(), &root, &path).await,
        "program fixed"
    );
    assert_eq!(
        health.version.as_deref(),
        Some("9.9.9"),
        "a frozen executable with a HOST interpreter is not the frozen launch context"
    );
    let log = std::fs::read_to_string(root.join("interpreters.log")).unwrap();
    let records: Vec<_> = log
        .lines()
        .map(|line| line.split('|').collect::<Vec<_>>())
        .collect();
    assert_eq!(records.len(), 3);
    assert_eq!(
        records.iter().map(|r| r[0]).collect::<Vec<_>>(),
        ["A", "A", "A"]
    );
    assert_eq!(
        records.iter().map(|r| r[4]).collect::<Vec<_>>(),
        ["", "", "present"]
    );
    for r in &records {
        assert_eq!(Path::new(r[1]), program);
    }
    assert_eq!(Path::new(records[0][2]), root.join("service"));
    assert!(
        records[1..]
            .iter()
            .all(|r| Path::new(r[2]) == root.join("session"))
    );
}

#[tokio::test]
async fn a_missing_configured_name_never_probes_the_default_cli() {
    let name = "a_missing_configured_name_never_probes_the_default_cli";
    if std::env::var(CHILD).as_deref() != Ok(name) {
        return isolate(name, name).await;
    }
    let root = root();
    interpreter(&root, &root.join("host/bin"), "B");
    interpreter(&root, &root.join("snapshot/bin"), "A");
    cli(
        &root,
        &root.join("snapshot/bin/claude"),
        "default-must-not-run",
    );
    let path = std::env::join_paths([
        root.join("snapshot/bin"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap()
    .into_string()
    .unwrap();
    let provider = provider(
        Some("po-health-name-that-does-not-exist".into()),
        &path,
        &root.join("service"),
    );
    let health = provider.health().await;
    assert!(
        matches!(health.error, Some(ProviderError::CliNotFound { ref program }) if program == "po-health-name-that-does-not-exist")
    );
    assert!(
        !root.join("interpreters.log").exists(),
        "missing configured name must not probe another CLI"
    );
    let mut spec = SessionSpec::new(root.join("session"));
    spec.env.set.insert("PATH".into(), path);
    assert!(
        provider.open(spec).await.is_err(),
        "missing configured name cannot silently open the default CLI"
    );
    assert!(!root.join("opens.log").exists());
}

fn fake_binary() -> PathBuf {
    std::path::absolute(crate::chat::agent_e2e_tests::fake_bin("fake_claude")).unwrap()
}

fn provider(configured: Option<String>, path: &str, _cwd: &Path) -> Arc<dyn AgentProvider> {
    use super::{BuiltinProviders, ProviderSource};
    let snapshot = crate::chat::process_env::LaunchSnapshot::from_process_path(Some(path.into()));
    BuiltinProviders::new(configured)
        .get_with("claude-code", &snapshot)
        .expect("builtin")
}
