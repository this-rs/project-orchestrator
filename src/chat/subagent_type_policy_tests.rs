//! Type policy witnesses: warm prefixes never lend another type's permissions,
//! and read-only built-ins/review/research children keep persistent access ceilings.

use super::*;
use crate::chat::agent_runtime::fake::FakeProvider;
use crate::chat::config::{ChatConfig, PermissionConfig, ProviderPath};
use crate::neo4j::mock::MockGraphStore;
use nexus_claude::agent::{PolicyDecision, ProviderKind, ToolCategory};
use std::path::PathBuf;
use std::time::Instant;

fn manager() -> (Arc<MockGraphStore>, ChatManager) {
    manager_in("bypassPermissions")
}

fn manager_in(mode: &str) -> (Arc<MockGraphStore>, ChatManager) {
    let graph = Arc::new(MockGraphStore::new());
    let manager = ChatManager::new_without_memory(
        graph.clone(),
        crate::test_helpers::mock_app_state().meili,
        ChatConfig {
            provider_path: ProviderPath::Agent,
            mcp_server_path: PathBuf::from("/nonexistent/mcp"),
            permission: PermissionConfig {
                mode: mode.to_owned(),
                ..Default::default()
            },
            ..Default::default()
        },
    );
    (graph, manager)
}

fn child() -> ChatRequest {
    ChatRequest {
        provider: Some("claude-code".into()),
        model: Some("m".into()),
        cwd: "/work/project".into(),
        permission_mode: Some("bypassPermissions".into()),
        access: Some(SessionAccess::Normal),
        ..Default::default()
    }
}

fn claim(manager: &ChatManager, child: &ChatRequest) -> Reuse {
    manager.reuse_for(child, None, "parent").unwrap()
}

#[test]
fn a_warm_prefix_with_other_denied_tools_is_never_reused() {
    let (_graph, manager) = manager();
    let unrestricted = child();
    let original = claim(&manager, &unrestricted);
    let original_facts = original.facts.clone();
    original.release(&manager.session_pool, "warm-writer", Instant::now());

    // Keep mode/access identical: this must be the denied-tools fingerprint,
    // not another guard accidentally making this test green.
    let restricted = ChatRequest {
        denied_tools: vec!["Edit".into(), "Write".into()],
        ..unrestricted
    };
    let rejected = claim(&manager, &restricted);
    assert!(
        rejected.warm.is_none(),
        "a writer's warm session escaped the type's denies"
    );
    assert_eq!(
        original_facts.mismatch(&rejected.facts),
        Some(super::super::session_pool::Refusal::AnotherToolPolicy)
    );
}

#[test]
fn equivalent_denied_tool_sets_still_reuse_the_same_prefix() {
    let (_graph, manager) = manager();
    let first = ChatRequest {
        denied_tools: vec!["Write".into(), "Edit".into()],
        ..child()
    };
    claim(&manager, &first).release(&manager.session_pool, "warm-reviewer", Instant::now());
    let reordered = ChatRequest {
        denied_tools: vec!["Edit".into(), "Write".into(), "Edit".into()],
        ..first
    };
    let reused = claim(&manager, &reordered);
    assert_eq!(reused.warm.unwrap().session_id, "warm-reviewer");
}

#[test]
fn access_and_actual_mode_remain_independent_warm_prefix_boundaries() {
    for (access, mode) in [
        (SessionAccess::ReadOnly, "bypassPermissions"),
        (SessionAccess::Normal, "plan"),
    ] {
        let (_graph, manager) = manager();
        let wide = child();
        claim(&manager, &wide).release(&manager.session_pool, "warm-writer", Instant::now());
        let narrowed = ChatRequest {
            access: Some(access),
            permission_mode: Some(mode.into()),
            ..wide
        };
        assert!(claim(&manager, &narrowed).warm.is_none());
    }
}

#[test]
fn readonly_builtin_and_po_types_keep_their_ceiling_and_routing_class() {
    use crate::chat::provider::cognitive::signature::TaskClass;

    for (name, class) in [
        ("research", TaskClass::Simple),
        ("code-reviewer", TaskClass::Complex),
        ("explore", TaskClass::Simple),
        ("plan", TaskClass::Creative),
        ("claude-code-guide", TaskClass::Simple),
        (" Explore ", TaskClass::Simple),
        ("PLAN", TaskClass::Creative),
        ("Claude-Code-Guide", TaskClass::Simple),
        ("consult", TaskClass::Complex),
        (" Consult ", TaskClass::Complex),
    ] {
        let definition = resolve_subagent_type(name).unwrap();
        assert_eq!(definition.access, SessionAccess::ReadOnly, "{name}");
        assert_eq!(definition.class, class, "{name}");
        // The router reads `signature.rs`, not the registry: the two must agree.
        let routed = crate::chat::provider::cognitive::signature::TaskSignature::from_subagent(
            Some(name),
            "x",
            None,
            Default::default(),
        );
        assert_eq!(routed.class, class, "routed class of {name}");
        for tool in ["Edit", "Write", "NotebookEdit"] {
            assert!(definition.denied_tools.contains(&tool), "{name}/{tool}");
        }
    }
    for name in ["general-purpose", "claude", "fork", "web-fetch"] {
        let definition = resolve_subagent_type(name).unwrap();
        assert_eq!(definition.access, SessionAccess::Normal, "{name}");
        assert!(definition.denied_tools.is_empty(), "{name}");
    }
}

/// A real `launch_subagent` through the manager to an in-memory provider. Its
/// reported kind selects the real backend spec path; no CLI or account is used.
#[tokio::test]
async fn readonly_type_access_preserves_modes_and_mcp_reads_on_every_agent_spec() {
    for kind in [
        ProviderKind::Native,
        ProviderKind::ClaudeCode,
        ProviderKind::Codex,
    ] {
        for name in [
            "research",
            "code-reviewer",
            "explore",
            "plan",
            "claude-code-guide",
        ] {
            for mode in ["default", "bypassPermissions"] {
                let (graph, manager) = manager_in(mode);
                let dir = tempfile::tempdir().unwrap();
                let fake = FakeProvider::new();
                *fake.kind.lock().unwrap() = kind;
                let manager = Arc::new(manager.with_provider_source(Arc::new(fake.clone())));
                manager.enable_subagents();
                let mut parent = crate::test_helpers::test_chat_session(None);
                parent.cwd = dir.path().to_string_lossy().into_owned();
                parent.provider_id = Some("claude-code".into());
                parent.permission_mode = Some(mode.into());
                graph.create_chat_session(&parent).await.unwrap();
                let mut request = SubagentRequest::new("review-policy", "review the supplied code");
                request.subagent_type = Some(name.into());

                let launched = tokio::time::timeout(
                    Duration::from_secs(5),
                    manager
                        .clone()
                        .launch_subagent(&parent.id.to_string(), None, &request, None),
                )
                .await
                .expect("the fake child opens without a human or model call")
                .unwrap();
                let node = graph
                    .get_chat_session(Uuid::parse_str(&launched.child_session_id).unwrap())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(node.access, SessionAccess::ReadOnly, "{kind:?}/{name}");
                assert_eq!(
                    node.permission_mode.as_deref(),
                    Some(mode),
                    "{kind:?}/{name}"
                );
                let spec = fake.state.opened_specs.lock().unwrap()[0].clone();
                assert_eq!(
                    spec.policy.mode,
                    super::super::provider::policy::parse_mode(mode)
                        .unwrap()
                        .neutral,
                    "the type must not turn a read-capable mode into plan-only: {kind:?}/{name}"
                );
                for (tool, category) in [
                    ("Edit", ToolCategory::Edit),
                    ("Write", ToolCategory::Edit),
                    ("MultiEdit", ToolCategory::Edit),
                    ("NotebookEdit", ToolCategory::Edit),
                    ("Bash", ToolCategory::Command),
                    ("Agent", ToolCategory::Agent),
                ] {
                    assert_eq!(
                        spec.policy.decide(tool, None, category),
                        PolicyDecision::Deny,
                        "{kind:?}/{name}/{tool}"
                    );
                }
                assert_eq!(
                    spec.policy.decide("Read", None, ToolCategory::Read),
                    PolicyDecision::Allow
                );
                // The read-only MCP profile controls mixed-tool actions. Keeping the
                // parent's mode lets permitted MCP reads reach that action boundary.
                assert_eq!(
                    spec.policy
                        .decide("mcp__project-orchestrator__note", None, ToolCategory::Mcp),
                    PolicyDecision::Allow
                );
                if kind == ProviderKind::Codex {
                    // This asserts the backend contract handed to the adapter. The
                    // Nexus extension tests establish its effective sandbox mapping;
                    // a backend-only fake is not evidence that Codex enforces it.
                    assert_eq!(
                        spec.extensions
                            .get("codex")
                            .and_then(|value| value.get("read_only")),
                        Some(&serde_json::Value::Bool(true))
                    );
                    assert_eq!(
                        spec.extensions
                            .get("codex")
                            .and_then(|v| v.get("disable_native_subagents")),
                        Some(&serde_json::Value::Bool(true)),
                        "a read-only reviewer cannot delegate through Codex native collaboration"
                    );
                }

                // Legacy options are rebuilt from the stored child, just as on resume.
                // Read-only access closes shell and all edit spellings even under trust.
                let options = manager
                    .build_options_with_access(
                        &node.cwd,
                        &node.model,
                        "review",
                        None,
                        node.permission_mode.as_deref(),
                        None,
                        &[],
                        None,
                        None,
                        node.access,
                    )
                    .await;
                for tool in [
                    "Edit",
                    "Write",
                    "MultiEdit",
                    "NotebookEdit",
                    "Bash",
                    "Agent",
                    "Task",
                ] {
                    assert!(
                        options.disallowed_tools.iter().any(|entry| entry == tool),
                        "legacy/{name}/{tool}"
                    );
                }
                manager
                    .close_session(&launched.child_session_id)
                    .await
                    .unwrap();
            }
        }
    }
}
