//! Real legacy creation against the nexus fake CLI, not an already-inserted
//! MockTransport session. The fake inherits no account environment or real HOME.
//! Missing nexus fakes fail just like the existing agent/engine parity suites.

use super::{tests::test_config, ChatManager};
use crate::chat::agent_e2e_tests::fake_bin;
use crate::chat::types::ChatRequest;
use futures::FutureExt;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;
use uuid::Uuid;

const OPEN_BOUND: Duration = Duration::from_secs(15);
const INPUT_BOUND: Duration = Duration::from_secs(5);
const CLEANUP_BOUND: Duration = Duration::from_secs(10);
const QUIET_WINDOW: Duration = Duration::from_millis(300);

struct FakeCli {
    dir: tempfile::TempDir,
}

fn shell_path(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
}

impl FakeCli {
    fn new() -> Self {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("home")).unwrap();
        let transcript = [
            json!({"op": "capture_hooks", "timeout_ms": 5000}),
            json!({"op": "emit_json", "json": {
                "type": "system", "subtype": "init", "session_id": "empty-opening-fake",
                "model": "fake-claude", "tools": [],
                "permissionMode": "default", "apiKeySource": "none"
            }}),
            // Its stdin reader records every JSON line, independently of this
            // wait. No unsolicited answer can wake the empty session by itself.
            json!({"op": "wait_eof", "timeout_ms": 20000, "optional": true}),
        ];
        let transcript_path = dir.path().join("transcript.jsonl");
        std::fs::write(
            &transcript_path,
            transcript
                .iter()
                .map(|line| format!("{line}\n"))
                .collect::<String>(),
        )
        .unwrap();
        let wrapper = dir.path().join("claude");
        // Clear inherited API keys, CLI authentication and settings. The only
        // executable is the existing deterministic fake, also for --version.
        let script = format!(
            "#!/bin/sh\nexec /usr/bin/env -i PATH=/usr/bin:/bin HOME={home} \
             FAKE_CLAUDE_TRANSCRIPT={transcript} FAKE_CLAUDE_STDIN_OUT={input} \
             FAKE_CLAUDE_MAX_RUNTIME_MS=25000 {fake} \"$@\"\n",
            home = shell_path(&dir.path().join("home")),
            transcript = shell_path(&transcript_path),
            input = shell_path(&dir.path().join("stdin.jsonl")),
            fake = shell_path(&fake_bin("fake_claude")),
        );
        std::fs::write(&wrapper, script).unwrap();
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
        Self { dir }
    }

    fn path(&self) -> String {
        self.dir.path().join("claude").display().to_string()
    }

    fn input(&self) -> Vec<Value> {
        let text = std::fs::read_to_string(self.dir.path().join("stdin.jsonl")).unwrap_or_default();
        // Polling a file while its writer appends must ignore the unfinished
        // final line; the fake flushes each complete line immediately.
        let complete = text.rfind('\n').map_or("", |end| &text[..end]);
        complete
            .lines()
            .map(|line| serde_json::from_str(line).expect("the SDK writes JSON to the fake CLI"))
            .collect()
    }

    fn users(&self) -> Vec<Value> {
        self.input()
            .into_iter()
            .filter(|line| line["type"] == "user")
            .collect()
    }

    async fn wait_until(&self, predicate: impl Fn(&[Value]) -> bool) {
        tokio::time::timeout(INPUT_BOUND, async {
            loop {
                if predicate(&self.input()) {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the fake CLI must read the expected input within its bounded wait");
    }
}

struct Observation {
    users: Vec<Value>,
    user_events: usize,
    has_stream_task: bool,
    streaming: bool,
}

async fn observe_creation(message: &str) -> Observation {
    let cli = FakeCli::new();
    let cwd = tempfile::tempdir().unwrap();
    let state = crate::test_helpers::mock_app_state();
    let graph = state.neo4j.clone();
    let mut config = test_config();
    config.claude_cli_path = Some(cli.path());
    config.mcp_server_path = fake_bin("fake_mcp");
    config.jwt_secret = Some("empty-opening-fake-jwt-secret-only".into());
    config.lasting_rules_dir = Some(cli.dir.path().join("rules"));
    let manager = ChatManager::new_without_memory(state.neo4j, state.meili, config)
        .with_claude_cli_present(true);

    // Always close sessions, including if a wire/state assertion panics. The
    // fake has an independent 25-second watchdog as the final process bound.
    let observed = std::panic::AssertUnwindSafe(async {
        let opened = tokio::time::timeout(
            OPEN_BOUND,
            manager.create_session(&ChatRequest {
                message: message.to_owned(),
                cwd: cwd.path().display().to_string(),
                provider: Some("claude-code".into()),
                permission_mode: Some("default".into()),
                ..Default::default()
            }),
        )
        .await
        .expect("legacy creation is bounded")
        .expect("the real legacy creation path opens the fake CLI");
        assert!(!manager.agent_runtime.owns(&opened.session_id).await);
        cli.wait_until(|lines| {
            lines.iter().any(|line| {
                line["type"] == "control_request" && line["request"]["subtype"] == "initialize"
            })
        })
        .await;
        if !message.is_empty() {
            cli.wait_until(|lines| lines.iter().any(|line| line["type"] == "user"))
                .await;
        }
        // A bounded wire observation, after initialization was actually read.
        // The empty-case stream_task assertion below also detects a latent
        // initial send that has not reached the fake yet (no timing-only pass).
        tokio::time::sleep(QUIET_WINDOW).await;
        let (has_stream_task, streaming) = {
            let sessions = manager.active_sessions.read().await;
            let session = sessions.get(&opened.session_id).unwrap();
            let tracked = session
                .stream_task
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some();
            (tracked, session.is_streaming.load(Ordering::SeqCst))
        };
        let events = graph
            .get_chat_events(Uuid::parse_str(&opened.session_id).unwrap(), 0, 100)
            .await
            .unwrap();
        Observation {
            users: cli.users(),
            user_events: events
                .iter()
                .filter(|event| event.event_type == "user_message")
                .count(),
            has_stream_task,
            streaming,
        }
    })
    .catch_unwind()
    .await;

    let sessions: Vec<String> = manager
        .active_sessions
        .read()
        .await
        .keys()
        .cloned()
        .collect();
    for id in sessions {
        tokio::time::timeout(CLEANUP_BOUND, manager.close_session(&id))
            .await
            .expect("fake CLI cleanup is bounded")
            .expect("fake CLI disconnect succeeds");
    }
    assert!(manager.active_sessions.read().await.is_empty());
    match observed {
        Ok(observation) => observation,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

#[tokio::test]
async fn a_real_empty_legacy_creation_stays_idle_without_sending_a_user_json_line() {
    let observed = observe_creation("").await;
    assert!(
        observed.users.is_empty(),
        "the fake CLI received a user turn"
    );
    assert_eq!(observed.user_events, 0, "no manufactured empty human event");
    assert!(!observed.streaming, "an empty opening must remain idle");
    assert!(
        !observed.has_stream_task,
        "no latent initial stream task may send after the quiet observation"
    );
}

#[tokio::test]
async fn a_real_nonempty_legacy_creation_sends_exactly_one_initial_user_json_line() {
    const MESSAGE: &str = "nonempty legacy creation witness";
    let observed = observe_creation(MESSAGE).await;
    assert_eq!(observed.users.len(), 1, "one real initial turn, never two");
    assert!(observed.users[0].to_string().contains(MESSAGE));
    assert_eq!(observed.user_events, 1);
    assert!(observed.has_stream_task);
    assert!(observed.streaming, "the fake deliberately waits for close");
}
