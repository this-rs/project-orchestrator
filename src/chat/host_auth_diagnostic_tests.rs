//! HOST-AUTH: real manager/open/handle and persisted replay, fake helpers only.
//! JSON assertions compile before the diagnostic field is ported.
//! GhNotFound is not forced: discovery fallback could touch a real gh.
use super::*;
use crate::chat::agent_runtime::fake::FakeProvider;
use crate::neo4j::mock::MockGraphStore;
use nexus_claude::agent::{AgentEvent, McpServerSpec, ProviderKind};
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::Ordering;

const PRIVATE_OUTPUT: &str = "TEST_ONLY_HOST_AUTH_PRIVATE_OUTPUT_DO_NOT_RELAY";
const TOKEN_CANARY: &str = "TEST_ONLY_HOST_AUTH_TOKEN_NOT_A_CREDENTIAL";
const CODE_FIELD: &str = "host_context_diagnostics";
const HOST_AUTH_CODES: [&str; 6] = [
    "host_gh_not_found",
    "host_gh_login_unavailable",
    "host_gh_launch_failed",
    "host_gh_timeout",
    "host_gh_invalid_output",
    "host_gh_empty_token",
];
#[derive(Clone, Copy)]
enum Helper {
    LoginUnavailable,
    LaunchFailed,
    Timeout,
    InvalidOutput,
    EmptyToken,
    Success,
}
impl Helper {
    fn code(self) -> Option<&'static str> {
        match self {
            Self::LoginUnavailable => Some("host_gh_login_unavailable"),
            Self::LaunchFailed => Some("host_gh_launch_failed"),
            Self::Timeout => Some("host_gh_timeout"),
            Self::InvalidOutput => Some("host_gh_invalid_output"),
            Self::EmptyToken => Some("host_gh_empty_token"),
            Self::Success => None,
        }
    }
}
fn quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}
fn executable(path: &Path, script: &str) {
    std::fs::write(path, script).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
}
fn calls(path: &Path) -> usize {
    match std::fs::read_to_string(path) {
        Ok(text) => text.lines().count(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => panic!("fixture call marker is unreadable: {e}"),
    }
}
struct Observed {
    live: Value,
    replay: Value,
    replay_typed: Value,
    spec_codes: Option<Value>,
    token_present: bool,
    grant_present: bool,
    calls_after_open: (usize, usize),
    calls_after_replay: (usize, usize),
    expected_gh_calls: usize,
    fixture_path: String,
}
/// Close before intentionally red assertions. Timeout execs sleep: no untracked shell child.
#[allow(clippy::await_holding_lock)]
async fn observe(helper: Helper, host_home: bool, tools_support: bool) -> Observed {
    // The `gh` helper is found on the LAUNCH snapshot of the operator PATH (HOST-TOOLCHAIN:
    // the MCP env, the helper and the provider see the same PATH), which is process-wide.
    // Publish the fixture's PATH there, serialised with every other reader/mutator, and put
    // the previous value back on drop (even on panic): nothing leaks into other tests.
    let _operator_path_guard = crate::chat::process_env::OPERATOR_PATH_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    struct RestorePath(Option<String>);
    impl Drop for RestorePath {
        fn drop(&mut self) {
            crate::chat::process_env::set_operator_path(self.0.take());
        }
    }
    let _restore = RestorePath(crate::chat::process_env::operator_path());
    let fixture = tempfile::tempdir().unwrap();
    let bin = fixture.path().join("bin");
    let home = fixture.path().join("home");
    let cwd = fixture.path().join("project");
    for dir in [&bin, &home, &cwd] {
        std::fs::create_dir(dir).unwrap();
    }
    let gh_marker = fixture.path().join("gh.calls");
    let tools_marker = fixture.path().join("tools.calls");
    let gh = bin.join("gh");
    let tools = bin.join("nexus-tools");
    let poison = format!("{PRIVATE_OUTPUT}:{}", fixture.path().display());
    let prefix = format!(
        "#!/bin/sh\n[ \"$1 $2\" = 'auth token' ] || exit 81\n\
         [ -z \"${{GH_TOKEN+x}}\" ] || exit 82\n\
         [ -z \"${{GH_CONFIG_DIR+x}}\" ] || exit 83\n\
         [ \"$HOME\" = {} ] || exit 84\n\
         printf 'called\\n' >> {}\nprintf '%s' {} >&2\n",
        quote(home.to_str().unwrap()),
        quote(gh_marker.to_str().unwrap()),
        quote(&poison)
    );
    let suffix = match helper {
        Helper::LoginUnavailable => "exit 9\n".to_owned(),
        Helper::LaunchFailed => String::new(),
        Helper::Timeout => "exec /bin/sleep 30\n".to_owned(),
        Helper::InvalidOutput => "printf '\\377'\n".to_owned(),
        Helper::EmptyToken => "printf '  \\n'\n".to_owned(),
        Helper::Success => format!("printf '%s' {}\n", quote(TOKEN_CANARY)),
    };
    if matches!(helper, Helper::LaunchFailed) {
        executable(
            &gh,
            &format!(
                "#!{}\n",
                fixture.path().join("missing-interpreter").display()
            ),
        );
    } else {
        executable(&gh, &(prefix + &suffix));
    }
    executable(
        &tools,
        &format!(
            "#!/bin/sh\n[ \"$1\" = --capabilities ] || exit 85\n\
         printf 'called\\n' >> {}\n\
         printf '%s\\n' '{{\"shell_env_inherit\":{tools_support},\"obscura\":false}}'\n",
            quote(tools_marker.to_str().unwrap())
        ),
    );
    let graph = Arc::new(MockGraphStore::new());
    let dyn_graph: Arc<dyn GraphStore> = graph.clone();
    let state = crate::test_helpers::mock_app_state();
    let mut config = super::tests::test_config();
    config.provider_path = crate::chat::config::ProviderPath::Agent;
    config.nexus_tools_path = Some(tools);
    // The fixture PATH, both as the manager's setting and as the published operator PATH the
    // launch snapshot reads (see the guard above). The process environment is not mutated.
    config.process_path = Some(bin.to_string_lossy().into_owned());
    crate::chat::process_env::set_operator_path(config.process_path.clone());
    let fake = FakeProvider::new();
    *fake.kind.lock().unwrap() = ProviderKind::Native;
    let mut manager = ChatManager::new_without_memory(dyn_graph, state.meili, config)
        .with_provider_source(Arc::new(fake.clone()));
    manager.host_home = host_home.then(|| home.clone());
    let request: ChatRequest = serde_json::from_value(json!({
        "message": "host-auth diagnostic fixture", "cwd": cwd,
        "model": "fixture", "permission_mode": "acceptEdits"
    }))
    .unwrap();
    let sid = tokio::time::timeout(Duration::from_secs(15), manager.create_session(&request))
        .await
        .expect("fixture opening, including existing helper deadline, must finish")
        .expect("fake provider opening must succeed")
        .session_id;
    let mut rx = manager.subscribe(&sid).await.unwrap();
    let (spec_codes, token_present, grant_present) = {
        let opened = fake.state.opened_specs.lock().unwrap();
        assert_eq!(
            opened.len(),
            1,
            "exactly the real opening must reach the fake"
        );
        let spec = &opened[0];
        let Some(McpServerSpec::Stdio { env, .. }) = spec.mcp_servers.get("nexus") else {
            panic!("the manager must attach its tools server, not a synthetic replacement");
        };
        assert!(
            !env.contains_key("GH_TOKEN"),
            "generic inheritance is not the credential seam"
        );
        assert!(
            !spec.env.set.contains_key("HOME"),
            "no host HOME restoration"
        );
        (
            spec.extension(CODE_FIELD).cloned(),
            env.contains_key("NEXUS_TOOLS_GH_TOKEN"),
            env.contains_key("NEXUS_TOOLS_ENV_INHERIT"),
        )
    };
    let calls_after_open = (calls(&gh_marker), calls(&tools_marker));
    fake.state.push(AgentEvent::SessionStarted {
        provider_session_id: Some("fixture-provider-session".into()),
        model: Some("fixture".into()),
        policy_mode: None,
        native_mode: None,
        tools: vec![],
        mcp_servers: vec![],
        cwd: None,
    });
    let live = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let event = rx.recv().await.expect("fake session broadcast stays open");
            if matches!(event, ChatEvent::SystemInit { .. }) {
                break serde_json::to_value(event).unwrap();
            }
        }
    })
    .await
    .expect("the real handle must announce SystemInit");
    // Broadcast precedes the asynchronous write. Query the actual replay API until it lands.
    // No clone/reinsertion of the live event and no store method is called by this fixture.
    let record = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let records = manager.get_events_since(&sid, -1).await.unwrap();
            let mut inits = records
                .into_iter()
                .filter(|r| r.event_type == "system_init");
            if let Some(record) = inits.next() {
                assert!(inits.next().is_none(), "one SystemInit must be persisted");
                break record;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("SystemInit must reach persisted replay");
    let replay: Value = serde_json::from_str(&record.data).unwrap();
    let typed: ChatEvent = serde_json::from_str(&record.data).unwrap();
    let replay_typed = serde_json::to_value(typed).unwrap();
    let calls_after_replay = (calls(&gh_marker), calls(&tools_marker));
    tokio::time::timeout(Duration::from_secs(5), manager.close_session(&sid))
        .await
        .expect("fixture close must finish")
        .unwrap();
    assert!(
        fake.state.closed.load(Ordering::SeqCst),
        "close must reach fake session"
    );
    crate::auth::agent_tokens::revoke_session(&sid);
    Observed {
        live,
        replay,
        replay_typed,
        spec_codes,
        token_present,
        grant_present,
        calls_after_open,
        calls_after_replay,
        expected_gh_calls: usize::from(host_home && !matches!(helper, Helper::LaunchFailed)),
        fixture_path: fixture.path().to_string_lossy().into_owned(),
    }
}
fn assert_no_leak_or_render_probe(o: &Observed) {
    assert_eq!(o.calls_after_open, (o.expected_gh_calls, 1));
    assert_eq!(
        o.calls_after_replay, o.calls_after_open,
        "reading/rendering replay must not ask either helper again"
    );
    for value in [&o.live, &o.replay, &o.replay_typed] {
        let json = serde_json::to_string(value).unwrap();
        for forbidden in [PRIVATE_OUTPUT, TOKEN_CANARY, o.fixture_path.as_str()] {
            assert!(
                !json.contains(forbidden),
                "SystemInit must not expose fixture auth context"
            );
        }
        if let Some(codes) = value.get(CODE_FIELD) {
            let codes = codes
                .as_array()
                .expect("host diagnostics are an array of closed codes");
            assert!(
                codes
                    .iter()
                    .all(|v| v.as_str().is_some_and(|s| HOST_AUTH_CODES.contains(&s))),
                "host diagnostics must contain only known, value-free codes"
            );
        }
    }
}
async fn failure_is_announced(helper: Helper) {
    let o = observe(helper, true, true).await;
    assert_no_leak_or_render_probe(&o);
    let expected = json!([helper.code().unwrap()]);
    assert_eq!(
        o.spec_codes.as_ref(),
        Some(&expected),
        "precondition: real helper and builder must produce the intended typed cause"
    );
    assert!(
        !o.token_present,
        "failed helper must not inject an empty token"
    );
    assert!(
        o.grant_present,
        "auth failure must not revoke authorized tooling"
    );
    let actual = json!([
        o.live.get(CODE_FIELD),
        o.replay.get(CODE_FIELD),
        o.replay_typed.get(CODE_FIELD)
    ]);
    assert_eq!(
        actual,
        json!([expected.clone(), expected.clone(), expected]),
        "HOST_AUTH_WIRE_MISSING: typed cause must survive live, stored replay and typed replay"
    );
}
#[tokio::test]
async fn host_login_unavailable_is_announced_live_and_replayed() {
    failure_is_announced(Helper::LoginUnavailable).await;
}
#[tokio::test]
async fn host_helper_launch_failure_is_announced_live_and_replayed() {
    failure_is_announced(Helper::LaunchFailed).await;
}
#[tokio::test]
async fn host_helper_timeout_is_announced_live_and_replayed() {
    failure_is_announced(Helper::Timeout).await;
}
#[tokio::test]
async fn host_helper_invalid_output_is_announced_live_and_replayed() {
    failure_is_announced(Helper::InvalidOutput).await;
}
#[tokio::test]
async fn host_helper_empty_token_is_announced_live_and_replayed() {
    failure_is_announced(Helper::EmptyToken).await;
}
#[tokio::test]
async fn a_successful_host_mirror_has_no_failure_or_extra_render_probe() {
    let o = observe(Helper::Success, true, true).await;
    assert_no_leak_or_render_probe(&o);
    assert!(o.spec_codes.is_none());
    assert!(o.token_present && o.grant_present);
    for v in [&o.live, &o.replay, &o.replay_typed] {
        assert!(v.get(CODE_FIELD).is_none_or(|v| v == &json!([])));
    }
}
#[tokio::test]
async fn an_absent_host_context_does_not_consult_gh_or_invent_a_failure() {
    let o = observe(Helper::Success, false, true).await;
    assert_no_leak_or_render_probe(&o);
    assert!(o.spec_codes.is_none());
    assert!(!o.token_present && o.grant_present);
    for v in [&o.live, &o.replay, &o.replay_typed] {
        assert!(v.get(CODE_FIELD).is_none_or(|v| v == &json!([])));
    }
}
#[tokio::test]
async fn an_old_tools_binary_gets_no_shell_grant_or_invented_gh_failure() {
    let o = observe(Helper::Success, false, false).await;
    assert_no_leak_or_render_probe(&o);
    assert!(o.spec_codes.is_none());
    assert!(!o.token_present && !o.grant_present);
    for v in [&o.live, &o.replay, &o.replay_typed] {
        assert!(v.get(CODE_FIELD).is_none_or(|v| v == &json!([])));
    }
}
