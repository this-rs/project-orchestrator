//! What the screens in Leptos read of a conversation is what it says, and what they say in it is understood.

use po_contract::conversations::{
    Ask, BesideTask, BesideTool, Consent, HistoryEvent, Permit, Point, QueueChange, Reference,
    Rename, Reply, StartConversation, Statement, Usage, Waiting,
};

use po_contract::engines::{self, Engines, Move, Pick, Route, Think};

use super::*;
use crate::chat::effort::EffortChoice;
use crate::chat::provider::cognitive::{LearningStage, ProviderRoutingMode, RoutingScope};
use crate::chat::provider::listing;
use crate::chat::types::{ChatRequest, ChatSession, SessionRoutingRequest};
use crate::modules::live::conversation::Asks;

/// As a socket tells it.
fn read(event: &ChatEvent) -> Statement {
    let mut said = serde_json::to_value(event).unwrap();
    said["seq"] = json!(0);
    said["created_at"] = json!(1_798_373_675.914);
    let read = serde_json::from_value::<HistoryEvent>(said.clone());
    let read = read.unwrap_or_else(|why| panic!("{why}: {said}"));
    assert_eq!((read.seq, read.created_at), (0, Some(1_798_373_675.914)));
    read.event
}

fn made(said: Value) -> ChatEvent {
    serde_json::from_value(said).unwrap()
}

#[test]
fn the_screens_read_each_event_that_they_show() {
    const ID: &str = "0f3c2a10-0000-4000-8000-000000000002";
    let input = json!({"command": "ls"});
    let some = |it: &str| Some(it.to_string());
    let pairs = [
        (
            json!({"type": "user_message", "content": "hi"}),
            Statement::UserMessage {
                content: "hi".into(),
            },
        ),
        (
            json!({"type": "assistant_text", "content": "hello", "parent_tool_use_id": "p"}),
            Statement::AssistantText {
                content: "hello".into(),
                parent_tool_use_id: some("p"),
            },
        ),
        (
            json!({"type": "thinking", "content": "hm"}),
            Statement::Thinking {
                content: "hm".into(),
                parent_tool_use_id: None,
            },
        ),
        (
            json!({"type": "stream_delta", "text": "w"}),
            Statement::StreamDelta {
                text: "w".into(),
                parent_tool_use_id: None,
            },
        ),
        (
            json!({"type": "tool_use", "id": "t", "tool": "Bash", "input": input, "category": "command"}),
            Statement::ToolUse {
                id: "t".into(),
                tool: "Bash".into(),
                input: input.clone(),
                category: some("command"),
                parent_tool_use_id: None,
            },
        ),
        (
            json!({"type": "tool_use_input_resolved", "id": "t", "input": input}),
            Statement::ToolUseInputResolved {
                id: "t".into(),
                input: input.clone(),
            },
        ),
        (
            json!({"type": "tool_result", "id": "t", "result": "a", "is_error": true}),
            Statement::ToolResult {
                id: "t".into(),
                result: json!("a"),
                is_error: true,
            },
        ),
        (
            json!({"type": "tool_cancelled", "id": "t"}),
            Statement::ToolCancelled { id: "t".into() },
        ),
        (
            json!({"type": "tool_timing", "id": "t", "run_started_at": 1.5, "ended_at": 2.5}),
            Statement::ToolTiming {
                id: "t".into(),
                run_started_at: Some(1.5),
                ended_at: 2.5,
            },
        ),
        (
            json!({"type": "permission_request", "id": "p", "tool": "Bash", "input": input, "tool_use_id": "t", "always": true}),
            Statement::PermissionRequest {
                id: "p".into(),
                tool: "Bash".into(),
                input: input.clone(),
                category: None,
                tool_use_id: some("t"),
                always: Some(true),
                consent: None,
            },
        ),
        (
            json!({"type": "permission_request", "id": "p", "tool": "WebFetch", "input": input, "category": "web",
                "consent": {"subject": "https://a.b", "destinations": ["http://a.b", "https://a.b"]}}),
            Statement::PermissionRequest {
                id: "p".into(),
                tool: "WebFetch".into(),
                input: input.clone(),
                category: some("web"),
                tool_use_id: None,
                always: None,
                consent: Some(Consent {
                    subject: "https://a.b".into(),
                    destinations: vec!["http://a.b".into(), "https://a.b".into()],
                }),
            },
        ),
        (
            json!({"type": "permission_decision", "id": "p", "allow": true, "scope": "session", "rule": "Bash: ls"}),
            Statement::PermissionDecision {
                id: "p".into(),
                allow: true,
                scope: some("session"),
                rule: some("Bash: ls"),
            },
        ),
        (
            json!({"type": "ask_user_question", "id": "q", "tool_call_id": "t", "questions": [], "input": {}, "synthetic": true}),
            Statement::AskUserQuestion {
                id: "q".into(),
                tool_call_id: "t".into(),
                questions: json!([]),
                synthetic: Some(true),
            },
        ),
        (
            json!({"type": "result", "session_id": "s", "duration_ms": 12, "cost_usd": 0.5, "subtype": "success", "is_error": false,
                "model": "m", "stop_reason": "completed", "usage": {"input_tokens": 20, "output_tokens": 10, "cache_read_tokens": 5}}),
            Statement::Result {
                duration_ms: 12,
                cost_usd: Some(0.5),
                subtype: "success".into(),
                is_error: false,
                result_text: None,
                model: some("m"),
                stop_reason: some("completed"),
                error_message: None,
                error_code: None,
                usage: Some(Usage {
                    input_tokens: Some(20),
                    output_tokens: Some(10),
                    cache_read_tokens: Some(5),
                    cache_creation_tokens: None,
                }),
            },
        ),
        (
            json!({"type": "cites_resolved", "refs": [
                {"kind": "plan", "id": "0f3c2a10-0000-4000-8000-000000000000", "status": "ok", "label": "Le chat"}]}),
            Statement::CitesResolved {
                refs: vec![Reference {
                    kind: "plan".into(),
                    id: "0f3c2a10-0000-4000-8000-000000000000".into(),
                    status: "ok".into(),
                    label: some("Le chat"),
                }],
            },
        ),
        (
            json!({"type": "refs_resolved", "refs": [
                {"kind": "task", "id": "0f3c2a10-0000-4000-8000-000000000001", "status": "not_found"}]}),
            Statement::RefsResolved {
                refs: vec![Reference {
                    kind: "task".into(),
                    id: "0f3c2a10-0000-4000-8000-000000000001".into(),
                    status: "not_found".into(),
                    label: None,
                }],
            },
        ),
        (
            json!({"type": "system_init", "cli_session_id": "c", "model": "m", "tools": ["Bash"],
                "mcp_servers": [{"name": "po", "status": "connected"}], "permission_mode": "default", "policy_mode": "ask",
                "capabilities": {"images": false, "tools": true, "context_window": {"value": 8000, "source": "probed"}},
                "degraded_features": ["message_queue"], "provider": {"id": "home", "kind": "openai_compatible"}}),
            Statement::SystemInit {
                model: some("m"),
                tools: vec!["Bash".into()],
                mcp_servers: vec![json!({"name": "po", "status": "connected"})],
                permission_mode: some("default"),
                policy_mode: some("ask"),
                capabilities: Some(engines::Capabilities {
                    images: Some(false),
                    tools: Some(true),
                    context_window: Some(engines::Window { value: Some(8000) }),
                    ..Default::default()
                }),
                degraded_features: Some(vec!["message_queue".into()]),
                provider: Some(engines::Ran {
                    id: "home".into(),
                    kind: some("openai_compatible"),
                }),
            },
        ),
        (
            json!({"type": "permission_mode_changed", "mode": "plan", "policy_mode": "plan_only"}),
            Statement::PermissionModeChanged {
                mode: "plan".into(),
                policy_mode: some("plan_only"),
            },
        ),
        (
            json!({"type": "effort_changed", "effort": "high", "requested": "max", "source": "user", "reason": "not_supported"}),
            Statement::EffortChanged {
                effort: some("high"),
                requested: some("max"),
                source: some("user"),
                reason: some("not_supported"),
            },
        ),
        (
            json!({"type": "streaming_status", "is_streaming": true}),
            Statement::StreamingStatus { is_streaming: true },
        ),
        (
            json!({"type": "error", "message": "no", "code": "refs_invalid", "request_id": "p"}),
            Statement::Error {
                message: "no".into(),
                code: some("refs_invalid"),
                request_id: some("p"),
            },
        ),
        (
            json!({"type": "session_error", "reason": "subprocess_exited", "message": "gone", "received_at": "2026-12-27T00:00:00Z"}),
            Statement::SessionError {
                reason: "subprocess_exited".into(),
                message: "gone".into(),
            },
        ),
        (
            json!({"type": "model_changed", "model": "m"}),
            Statement::ModelChanged { model: "m".into() },
        ),
        (
            json!({"type": "compact_boundary", "trigger": "auto", "pre_tokens": 9}),
            Statement::CompactBoundary {
                trigger: some("auto"),
                pre_tokens: Some(9),
            },
        ),
        (
            json!({"type": "compaction_started", "trigger": "auto"}),
            Statement::CompactionStarted,
        ),
        (
            json!({"type": "compaction_recovery", "hint_tokens": 812, "build_latency_ms": 340, "recovery_success": true}),
            Statement::CompactionRecovery {
                hint_tokens: 812,
                build_latency_ms: 340,
                recovery_success: true,
            },
        ),
        (
            json!({"type": "retrying", "attempt": 1, "max_attempts": 3, "delay_ms": 5, "error_message": "busy"}),
            Statement::Retrying {
                attempt: 1,
                max_attempts: 3,
                error_message: "busy".into(),
            },
        ),
        (
            json!({"type": "background_output", "source": "Monitor", "content": "tick", "received_at": "2026-12-27T00:00:00Z", "correlation_id": "t"}),
            Statement::BackgroundOutput {
                source: "Monitor".into(),
                content: "tick".into(),
                correlation_id: some("t"),
                tool: None,
            },
        ),
        (
            json!({"type": "background_output", "source": "tool_result", "content": "", "received_at": "2026-12-27T00:00:00Z", "tool": {"name": "Read", "input": input, "is_error": true, "result_head": "no"}}),
            Statement::BackgroundOutput {
                source: "tool_result".into(),
                content: String::new(),
                correlation_id: None,
                tool: Some(BesideTool {
                    name: "Read".into(),
                    input: Some(input.clone()),
                    is_error: true,
                    result_head: some("no"),
                }),
            },
        ),
        (
            json!({"type": "workflow", "subtype": "task_started", "data": {"task_id": "t"}}),
            Statement::Workflow {
                subtype: "task_started".into(),
                data: json!({"task_id": "t"}),
            },
        ),
        (
            json!({"type": "active_tasks_update", "tasks": [{"id": "t", "kind": "bash_background", "description": "d", "started_at": "2026-12-27T00:00:00Z", "last_seen_at": "2026-12-27T00:00:00Z", "pid": 3}]}),
            Statement::ActiveTasksUpdate {
                tasks: vec![BesideTask {
                    id: "t".into(),
                    kind: "bash_background".into(),
                    description: "d".into(),
                    started_at: "2026-12-27T00:00:00Z".into(),
                }],
            },
        ),
        (
            json!({"type": "secret_request", "id": ID, "name": "KEY", "reason": "publish", "exists": true}),
            Statement::SecretRequest {
                id: ID.parse().unwrap(),
                name: "KEY".into(),
                reason: "publish".into(),
                exists: true,
            },
        ),
        (
            json!({"type": "secret_request_resolved", "id": ID, "outcome": "granted"}),
            Statement::SecretRequestResolved {
                id: ID.parse().unwrap(),
            },
        ),
        (
            json!({"type": "provider_notice", "kind": "model_retry", "code": "overloaded", "message": "again", "severity": "latency",
                "data": {"attempt": 1, "max_attempts": 5, "delay_ms": 2000}}),
            Statement::ProviderNotice {
                kind: "model_retry".into(),
                code: some("overloaded"),
                message: "again".into(),
                severity: "latency".into(),
                data: Some(json!({"attempt": 1, "max_attempts": 5, "delay_ms": 2000})),
            },
        ),
        (
            json!({"type": "provider_outage", "provider_id": "home", "phase": "up", "failures": 0,
                "started_at": "2026-12-27T00:00:00Z", "duration_ms": 65000}),
            Statement::ProviderOutage {
                provider_id: "home".into(),
                phase: "up".into(),
                cause: None,
                failures: 0,
                duration_ms: Some(65_000),
            },
        ),
        (
            json!({"type": "provider_switched", "session_id": "s", "from_provider": "a", "to_provider": "b", "model": "m", "relayed_entries": 4}),
            Statement::ProviderSwitched {
                from_provider: "a".into(),
                to_provider: "b".into(),
                model: "m".into(),
                relayed_entries: Some(4),
                omitted_entries: None,
            },
        ),
        (
            json!({"type": "conversation_relayed", "from_session_id": "s", "to_session_id": "t", "from_provider": "a", "to_provider": "b",
                "relayed_entries": 4, "omitted_entries": 1, "moved_by": "auto"}),
            Statement::ConversationRelayed {
                to_session_id: "t".into(),
                from_provider: "a".into(),
                to_provider: "b".into(),
                relayed_entries: 4,
                omitted_entries: 1,
                moved_by: some("auto"),
            },
        ),
        (
            json!({"type": "session_closed", "session_id": "s", "reason": "idle"}),
            Statement::SessionClosed {
                reason: some("idle"),
            },
        ),
        // One that they do not show.
        (
            json!({"type": "system_hint", "content": "x"}),
            Statement::Other,
        ),
    ];
    for (said, expected) in pairs {
        assert_eq!(read(&made(said)), expected);
    }
    let id = Uuid::new_v4();
    let waits = json!({"type": "pending_queue", "messages": [{"id": id, "content": "next", "queued_at": "2026-12-27T00:00:00Z"}]});
    let waiting = Waiting {
        id,
        content: "next".into(),
        prioritized: false,
    };
    assert_eq!(
        read(&made(waits)),
        Statement::PendingQueue {
            messages: vec![waiting]
        }
    );
    // What the line says of itself is no event of the conversation.
    for (said, expected) in [
        ("auth_ok", Statement::AuthOk),
        ("replay_complete", Statement::ReplayComplete),
        ("events_lagged", Statement::EventsLagged),
    ] {
        let said = json!({"type": said, "skipped": 3, "user": {"id": "u"}});
        let said: HistoryEvent = serde_json::from_value(said).unwrap();
        assert_eq!((said.seq, said.event), (0, expected));
    }
}

#[test]
fn what_the_screens_say_in_a_conversation_is_understood() {
    let id = Uuid::new_v4();
    let understood = |ask: Ask| {
        let said = serde_json::to_string(&ask).unwrap();
        serde_json::from_str::<Asks>(&said).unwrap_or_else(|why| panic!("{why}: {said}"))
    };
    let queued = understood(Ask::UserMessage {
        content: "hi",
        queue: true,
        attachments: &[],
        refs: &[],
    });
    assert!(matches!(queued, Asks::UserMessage { content, queue: true, .. } if content == "hi"));
    // The files that were sent before, and what the message names.
    let refs = [Point {
        kind: "plan".into(),
        id: id.to_string(),
    }];
    let named = json!([{"kind": "plan", "id": id}]);
    let with = understood(Ask::UserMessage {
        content: "hi",
        queue: false,
        attachments: &[id],
        refs: &refs,
    });
    let Asks::UserMessage {
        attachments, refs, ..
    } = with
    else {
        panic!()
    };
    assert_eq!((attachments, json!(refs)), (vec![id], named.clone()));
    let answer = understood(Ask::InputResponse {
        id: "t",
        content: "B",
    });
    assert!(
        matches!(answer, Asks::InputResponse { id: Some(id), content } if id == "t" && content == "B")
    );
    use crate::chat::pending_queue::QueueOp;
    for (op, expected) in [
        (
            QueueChange::Edit { id, content: "b" },
            QueueOp::Edit {
                id,
                content: "b".into(),
            },
        ),
        (QueueChange::Remove { id }, QueueOp::Remove { id }),
        (QueueChange::Prioritize { id }, QueueOp::Prioritize { id }),
        (QueueChange::SendNow { id }, QueueOp::SendNow { id }),
    ] {
        assert!(matches!(understood(Ask::QueueOp { op }), Asks::QueueOp { op } if op == expected));
    }
    let refs = [Point {
        kind: "plan".into(),
        id: id.to_string(),
    }];
    let next = Reply {
        content: "hi",
        attachments: &[id],
        refs: &refs,
    };
    let next = serde_json::to_value(next).unwrap();
    assert_eq!(
        next,
        json!({"content": "hi", "attachments": [id], "refs": named})
    );
    serde_json::from_value::<crate::modules::chats::talk::Message>(next).unwrap();
    let pool = ["m", "n"].map(|model| Pick {
        provider: "e".into(),
        model: model.into(),
    });
    let first = StartConversation {
        message: "hi",
        cwd: "/w",
        workspace_slug: Some("w"),
        project_slug: Some("p"),
        attachments: &[id],
        refs: &refs,
        permission_mode: Some("plan_only"),
        provider: Some("e"),
        model: Some("m"),
        routing_mode: Some("mixed"),
        routing_pool: &pool,
        effort: Some("high"),
    };
    let first = serde_json::to_value(first).unwrap();
    let first: ChatRequest = serde_json::from_value(first).unwrap();
    assert_eq!((first.message.as_str(), first.cwd.as_str()), ("hi", "/w"));
    assert_eq!((first.attachments, json!(first.refs)), (vec![id], named));
    assert_eq!(first.project_slug.as_deref(), Some("p"));
    assert_eq!(first.permission_mode.as_deref(), Some("plan_only"));
    let named = (first.provider.as_deref(), first.model.as_deref());
    assert_eq!(named, (Some("e"), Some("m")));
    assert_eq!(
        json!([first.routing_mode, first.routing_pool]),
        json!(["mixed", pool])
    );
    assert_eq!(first.effort.as_deref(), Some("high"));
    assert_eq!(first.workspace_slug.as_deref(), Some("w"));
    assert_eq!(
        serde_json::to_value(Permit {
            allow: true,
            scope: "session"
        })
        .unwrap(),
        json!({"allow": true, "scope": "session"})
    );
    assert_eq!(
        serde_json::to_value(Rename { title: "a" }).unwrap(),
        json!({"title": "a"})
    );
}

#[test]
fn what_the_screens_change_of_a_conversation_is_understood() {
    let pool = [Pick {
        provider: "e".into(),
        model: "m".into(),
    }];
    let route = |auto, routing_pool| {
        let said = serde_json::to_value(Route { auto, routing_pool }).unwrap();
        serde_json::from_value::<SessionRoutingRequest>(said).unwrap()
    };
    let to_po = route(true, &[]);
    assert_eq!((to_po.auto, to_po.routing_pool.len()), (true, 0));
    let to_one = route(false, &pool);
    assert_eq!(
        (to_one.auto, json!(to_one.routing_pool)),
        (false, json!(pool))
    );
    for (effort, expected) in [
        (None, None),
        (Some("auto"), Some("auto")),
        (Some("max"), Some("max")),
    ] {
        let said = serde_json::to_value(Think { effort }).unwrap();
        let read = EffortChoice::from_body(&said).unwrap();
        assert_eq!(read.map(EffortChoice::as_str), expected);
    }
    let id = Uuid::new_v4();
    let refs = [Point {
        kind: "plan".into(),
        id: id.to_string(),
    }];
    let to = Move {
        provider: "e",
        model: "m",
        message: "go on",
        attachments: &[id],
        refs: &refs,
    };
    let to = serde_json::to_value(to).unwrap();
    serde_json::from_value::<crate::modules::chats::talk::Elsewhere>(to).unwrap();
}

/// What a conversation runs on, and what it could.
#[test]
fn the_screens_read_the_engines() {
    let said = json!({
        "id": Uuid::new_v4(), "cwd": "/w", "model": "m", "created_at": "2026-12-27T00:00:00Z", "updated_at": "2026-12-27T00:00:00Z",
        "message_count": 1, "provider_id": "e", "routed_by": "request", "routing_mode": "mixed",
        "routing_pool": [{"provider": "e", "model": "m"}], "effort": "high", "effort_applied": "medium",
        "capabilities": {"images": true, "set_model_live": false},
    });
    let session: ChatSession = serde_json::from_value(said).unwrap();
    let read = serde_json::to_value(session).unwrap();
    let read: po_contract::conversations::ConversationSeen = serde_json::from_value(read).unwrap();
    let runs = read.runs;
    let said = [
        &runs.routing_mode,
        &runs.routed_by,
        &runs.effort,
        &runs.effort_applied,
    ];
    let said = said.map(|it| it.as_deref().unwrap_or_default());
    assert_eq!(said, ["mixed", "request", "high", "medium"]);
    assert_eq!(runs.routing_pool.unwrap()[0].model, "m");
    assert_eq!(runs.capabilities.unwrap().set_model_live, Some(false));

    let health = listing::HealthEntry::unknown();
    let claude = listing::builtin_claude_code(health, vec![], true);
    let mut all = listing::assemble(vec![claude], None, true, &[]);
    all.routing = Some(listing::RoutingSummary {
        mode: ProviderRoutingMode::Full,
        stage: LearningStage::Shadow,
        scope: RoutingScope::Global,
    });
    let read: Engines = serde_json::from_value(serde_json::to_value(all).unwrap()).unwrap();
    assert_eq!(read.default_provider.as_deref(), Some("claude-code"));
    let claude = &read.providers[0];
    assert_eq!(
        (claude.kind.as_str(), claude.health.state.as_str()),
        ("claude_code", "unknown")
    );
    assert_eq!(claude.allowed_for_project, Some(true));
    let rule = read.routing.unwrap();
    assert_eq!(
        (rule.mode.as_str(), rule.stage.as_str()),
        ("full", "shadow")
    );
}
