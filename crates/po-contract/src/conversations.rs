//! The conversations, as another screen shows them.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::engines::{Pick, Runs};

/// The conversations that are about one thing: what `/api/chat/anchored-sessions` answers, a page at a time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchoredPage {
    pub items: Vec<Anchored>,
    #[serde(default)]
    pub next_cursor: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Anchored {
    pub session: SessionSeen,
    pub anchor: AnchorSeen,
}

/// A part of a conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSeen {
    pub id: Uuid,
    #[serde(default)]
    pub title: Option<String>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub activity: Option<ActivitySeen>,
}

/// What it does now. A server that says nothing of it, or of a part of it, says that it does nothing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActivitySeen {
    /// Its program runs.
    pub live: bool,
    pub streaming: bool,
    pub pending_permissions: usize,
    /// What it watches, and the commands that it left running.
    pub monitors: usize,
    pub bash_tasks: usize,
    /// `working`, `waiting_on_person`, `done`…, and the rule that says so.
    pub state: Option<String>,
    pub state_reason: Option<StateReason>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StateReason {
    pub rule: String,
}

impl ActivitySeen {
    /// It asked something, and it waits for the answer. Only what the server says for sure counts: an answer to a question
    /// that is over is said to nobody.
    pub fn awaits_an_answer(&self) -> bool {
        let rule = self.state_reason.as_ref().map(|it| it.rule.as_str());
        self.live
            && self.state.as_deref() == Some("waiting_on_person")
            && rule == Some("question_open")
    }
}

/// What every conversation does now: `/api/chat/live-activity`. One that is not there does nothing.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct AtWork {
    #[serde(default)]
    pub sessions: HashMap<Uuid, ActivitySeen>,
}

/// How it is about the thing: `focus`, `mention`, `origin`, and whether the thing is still there. The words stay words: a
/// role that a newer server adds does not empty the list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorSeen {
    pub id: Uuid,
    pub roles: Vec<String>,
    pub state: String,
}

/// What one conversation is anchored on: `/api/chat/sessions/{id}/anchors`. A change names the version that it read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorSet {
    pub version: u64,
    pub anchors: Vec<AnchorPlaced>,
}

/// One of them, with the thing that it is on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorPlaced {
    #[serde(flatten)]
    pub anchor: AnchorSeen,
    pub target_type: String,
    pub target_id: String,
    /// `user`, `agent`, `system`.
    #[serde(default)]
    pub by: String,
    /// What it was called when it was placed.
    #[serde(default)]
    pub snapshot_name: Option<String>,
}

/// A new one.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AnchorAsked {
    pub target_type: String,
    pub target_id: String,
    pub roles: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_name: Option<String>,
}

/// What came of a change: the version that the set has from then on.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct AnchorChanged {
    pub version: u64,
}

/// `promote`, `demote`: it has a role, or has it no more.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AnchorRoleChange {
    pub action: &'static str,
    pub role: &'static str,
}

/// A plan or a task that a conversation belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Associate {
    /// `Plan`, `Task`.
    pub entity_type: &'static str,
    pub entity_id: Uuid,
    /// `manual`: somebody said so.
    pub source: &'static str,
}

/// A conversation in a workspace, as returned by both session reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationSeen {
    #[serde(flatten)]
    pub session: SessionSeen,
    #[serde(default)]
    pub created_at: Option<DateTime<Utc>>,
    pub workspace_slug: Option<String>,
    pub project_slug: Option<String>,
    pub preview: Option<String>,
    pub model: String,
    pub mirror_of: Option<String>,
    #[serde(default)]
    pub message_count: i64,
    #[serde(default)]
    pub total_cost_usd: Option<f64>,
    #[serde(default)]
    pub permission_mode: Option<String>,
    #[serde(default)]
    pub provider_id: Option<String>,
    #[serde(default)]
    pub cwd: String,
    /// `project`, `neutral`: the folder that the server made for it is nobody's.
    #[serde(default)]
    pub execution_place: Option<String>,
    #[serde(default)]
    pub spawned_by: Option<SpawnedBySeen>,
    /// So many conversations were opened from this one. A server that does not count them says none.
    #[serde(default)]
    pub children: usize,
    #[serde(default)]
    pub linked_plans: Vec<Subject>,
    #[serde(default)]
    pub linked_tasks: Vec<Subject>,
    #[serde(default)]
    pub linked_rfcs: Vec<Subject>,
    #[serde(flatten)]
    pub runs: Runs,
}

/// What opened a conversation that nobody opened by hand: `runner`, `pipeline`, `gate`, `trigger`, `conversation`,
/// `delegation`, or a word that a newer server adds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpawnedBySeen {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub parent_session_id: Option<Uuid>,
    /// The plan that a run of the runner is of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<String>,
    /// The run that it is of: what its agents did is said there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// The call that opened it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_use_id: Option<String>,
}

/// What a conversation read and wrote: `/api/chat/sessions/{id}/usage`. What nobody reported is not there, and is not zero.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageSeen {
    pub turns: u64,
    /// The turns whose engine said what they used.
    pub turns_with_usage: u64,
    /// Those that the cache did not serve.
    #[serde(default)]
    pub input_tokens: Option<u64>,
    #[serde(default)]
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub cache_read_tokens: Option<u64>,
    /// What the cache served of all that was read, from 0 to 1.
    #[serde(default)]
    pub cache_hit_ratio: Option<f64>,
}

/// One of the conversations that come from another, however far: `/api/chat/sessions/{id}/tree`, the first one first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Branch {
    pub session_id: Uuid,
    #[serde(default)]
    pub parent_session_id: Option<Uuid>,
    /// What opened it, as [`SpawnedBySeen::kind`].
    #[serde(default)]
    pub spawn_type: Option<String>,
    #[serde(default)]
    pub created_at: Option<DateTime<Utc>>,
    /// It, its title, its messages and what it does come with a newer server: an older one gives none of them.
    #[serde(default)]
    pub updated_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub message_count: Option<i64>,
    #[serde(default)]
    pub activity: Option<ActivitySeen>,
    /// None: the program of the server.
    #[serde(default)]
    pub provider_id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    /// None: nobody knows what it cost.
    #[serde(default)]
    pub cost_usd: Option<f64>,
    /// With all that comes from it, when each of them is known.
    #[serde(default)]
    pub subtree_cost_usd: Option<f64>,
    /// So deep, and so many at work under one, at the most: said of the first one.
    #[serde(default)]
    pub max_depth: Option<u32>,
    #[serde(default)]
    pub max_children: Option<u32>,
}

/// What an agent of a run did: `/api/runs/{run_id}/agent-executions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Execution {
    pub id: Uuid,
    pub task_id: Uuid,
    #[serde(default)]
    pub session_id: Option<Uuid>,
    pub started_at: DateTime<Utc>,
    #[serde(default)]
    pub completed_at: Option<DateTime<Utc>>,
    /// `running`, `completed`, `failed`, `timeout`, `interrupted`.
    pub status: String,
    #[serde(default)]
    pub cost_usd: f64,
    /// How many times each was used, or their list: written in a text.
    #[serde(default)]
    pub tools_used: String,
    #[serde(default)]
    pub files_modified: Vec<String>,
    #[serde(default)]
    pub commits: Vec<String>,
    #[serde(default)]
    pub persona_profile: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub provider_id: Option<String>,
    /// From 1: a task that failed can be tried again in the same run.
    #[serde(default)]
    pub attempt: u32,
    /// What was measured of it, written in a text.
    #[serde(default)]
    pub report_json: Option<String>,
}

/// The conversations where something was said: `/api/chat/search`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Found {
    pub session_id: String,
    #[serde(default)]
    pub session_title: Option<String>,
    #[serde(default)]
    pub project_slug: Option<String>,
    #[serde(default)]
    pub workspace_slug: Option<String>,
    #[serde(default)]
    pub hits: Vec<Hit>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Hit {
    pub message_id: String,
    /// `user`, `assistant`.
    pub role: String,
    pub content_snippet: String,
    /// Seconds since the epoch.
    pub created_at: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Subject {
    pub id: Uuid,
    pub title: String,
}

/// Offsets count *events*, including the ones that carry no message.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct HistoryPage {
    pub offset: usize,
    pub total_count: usize,
    pub messages: Vec<HistoryEvent>,
}

/// A part of an answer that was too long to be said to a model: `GET /api/chat/sessions/{id}/spilled/{key}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spilled {
    pub text: String,
    /// How long all of it is.
    pub bytes: u64,
    /// Where the rest begins. None: this is the end.
    #[serde(default)]
    pub next: Option<u64>,
}

/// What was said or done, as it is kept, and as `/ws/chat/{id}` tells it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct HistoryEvent {
    /// Its rank among those that are kept. `0`: it is told now, and its rank is not known yet.
    #[serde(default)]
    pub seq: i64,
    /// Seconds since the epoch, and their fraction.
    #[serde(default)]
    pub created_at: Option<f64>,
    /// It was said before the client listened.
    #[serde(default)]
    pub replaying: bool,
    #[serde(flatten)]
    pub event: Statement,
}

/// What a conversation says, for whom reads it. A kind that a newer server adds is [`Statement::Other`]: it hides nothing of
/// the rest. What belongs to a sub-agent names the call that started it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Statement {
    UserMessage {
        #[serde(default)]
        content: String,
    },
    AssistantText {
        #[serde(default)]
        content: String,
        #[serde(default)]
        parent_tool_use_id: Option<String>,
    },
    Thinking {
        #[serde(default)]
        content: String,
        #[serde(default)]
        parent_tool_use_id: Option<String>,
    },
    /// The words of the answer, as they come.
    StreamDelta {
        text: String,
        #[serde(default)]
        parent_tool_use_id: Option<String>,
    },
    /// Those that came before the client listened, since the last thing that was kept.
    PartialText {
        content: String,
    },
    ToolUse {
        id: String,
        tool: String,
        #[serde(default)]
        input: Value,
        /// `command`, `read`, `edit`, `search`, `web`, `mcp`, `agent`, `other`.
        #[serde(default)]
        category: Option<String>,
        #[serde(default)]
        parent_tool_use_id: Option<String>,
    },
    /// What it was called with, when it was announced before it was known.
    ToolUseInputResolved {
        id: String,
        #[serde(default)]
        input: Value,
    },
    ToolResult {
        id: String,
        #[serde(default)]
        result: Value,
        #[serde(default)]
        is_error: bool,
    },
    ToolCancelled {
        id: String,
    },
    /// When it really ran, as the engine saw it.
    ToolTiming {
        id: String,
        #[serde(default)]
        run_started_at: Option<f64>,
        ended_at: f64,
    },
    /// It waits for somebody to allow a call.
    PermissionRequest {
        id: String,
        tool: String,
        #[serde(default)]
        input: Value,
        #[serde(default)]
        category: Option<String>,
        /// The call that it is about, when the engine says it.
        #[serde(default)]
        tool_use_id: Option<String>,
        /// This one can be allowed for good.
        #[serde(default)]
        always: Option<bool>,
        /// It is about a place of the network, and not about a tool.
        #[serde(default)]
        consent: Option<Consent>,
    },
    PermissionDecision {
        id: String,
        allow: bool,
        /// `session`, `always`. None: this time.
        #[serde(default)]
        scope: Option<String>,
        /// What it covers from now on: `Bash: git status`.
        #[serde(default)]
        rule: Option<String>,
    },
    AskUserQuestion {
        id: String,
        #[serde(default)]
        tool_call_id: String,
        #[serde(default)]
        questions: Value,
        /// The engine has no question of its own: the answer is the next message.
        #[serde(default)]
        synthetic: Option<bool>,
    },
    /// The turn is over.
    Result {
        #[serde(default)]
        duration_ms: u64,
        #[serde(default)]
        cost_usd: Option<f64>,
        /// `success`, `error_max_turns`, `error_during_execution`.
        #[serde(default)]
        subtype: String,
        #[serde(default)]
        is_error: bool,
        #[serde(default)]
        result_text: Option<String>,
        #[serde(default)]
        model: Option<String>,
        /// `completed`, `interrupted`, `max_turns`…
        #[serde(default)]
        stop_reason: Option<String>,
        #[serde(default)]
        error_message: Option<String>,
        /// What the engine ran into, when it is known: `rate_limited`, `auth_required`…
        #[serde(default)]
        error_code: Option<String>,
        #[serde(default)]
        usage: Option<Usage>,
    },
    /// What the message before it names.
    RefsResolved {
        refs: Vec<Reference>,
    },
    /// What the answer before it names.
    CitesResolved {
        refs: Vec<Reference>,
    },
    /// Its program starts, with what it can call.
    SystemInit {
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        tools: Vec<String>,
        /// `{ name, status }`.
        #[serde(default)]
        mcp_servers: Vec<Value>,
        #[serde(default)]
        permission_mode: Option<String>,
        #[serde(default)]
        policy_mode: Option<String>,
        #[serde(default)]
        capabilities: Option<crate::engines::Capabilities>,
        /// What this conversation goes without: `images`, `compaction`, `nexus_tools`… None: it did not say.
        #[serde(default)]
        degraded_features: Option<Vec<String>>,
        #[serde(default)]
        provider: Option<crate::engines::Ran>,
    },
    StreamingStatus {
        is_streaming: bool,
    },
    /// The messages that wait for the end of the turn: all of them, each time.
    PendingQueue {
        #[serde(default)]
        messages: Vec<Waiting>,
    },
    Error {
        #[serde(default)]
        message: String,
        #[serde(default)]
        code: Option<String>,
        /// The request for a permission that it refuses the answer to.
        #[serde(default)]
        request_id: Option<String>,
    },
    /// Its program is gone: the next message starts another one.
    SessionError {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        message: String,
    },
    /// The server closed what it ran on: `closed`, `idle`, `error`. The next message opens it again.
    SessionClosed {
        #[serde(default)]
        reason: Option<String>,
    },
    /// It goes on with another engine, which was told what was said before.
    ProviderSwitched {
        from_provider: String,
        to_provider: String,
        #[serde(default)]
        model: String,
        #[serde(default)]
        relayed_entries: Option<u64>,
        /// The oldest ones, which had no room.
        #[serde(default)]
        omitted_entries: Option<u64>,
    },
    /// The same, when it went on in another conversation: it is said in both.
    ConversationRelayed {
        #[serde(default)]
        to_session_id: String,
        from_provider: String,
        to_provider: String,
        #[serde(default)]
        relayed_entries: u64,
        #[serde(default)]
        omitted_entries: u64,
        /// `user`, `auto`.
        #[serde(default)]
        moved_by: Option<String>,
    },
    /// An engine answers nobody any more, or does again.
    ProviderOutage {
        provider_id: String,
        /// `down`, `up`.
        phase: String,
        #[serde(default)]
        cause: Option<String>,
        #[serde(default)]
        failures: u32,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    ModelChanged {
        model: String,
    },
    /// What its tools may do from here on, in the words of its engine, and in those of all.
    PermissionModeChanged {
        mode: String,
        #[serde(default)]
        policy_mode: Option<String>,
    },
    /// How hard its model thinks from here on. None: it did not say.
    EffortChanged {
        #[serde(default)]
        effort: Option<String>,
        /// What was asked, when it is something else.
        #[serde(default)]
        requested: Option<String>,
        /// `user`, `auto`, `default`.
        #[serde(default)]
        source: Option<String>,
        /// `segment_simple`, `stalled_turn`, `not_supported`…
        #[serde(default)]
        reason: Option<String>,
    },
    /// What was said is too long, and is being made shorter.
    CompactionStarted,
    /// What it was about was told again after that, or could not be.
    CompactionRecovery {
        #[serde(default)]
        hint_tokens: u32,
        #[serde(default)]
        build_latency_ms: u64,
        #[serde(default)]
        recovery_success: bool,
    },
    CompactBoundary {
        /// `auto`, `manual`.
        #[serde(default)]
        trigger: Option<String>,
        #[serde(default)]
        pre_tokens: Option<u64>,
    },
    Retrying {
        #[serde(default)]
        attempt: u32,
        #[serde(default)]
        max_attempts: u32,
        #[serde(default)]
        error_message: String,
    },
    /// What something that runs beside the turn says, or after it.
    BackgroundOutput {
        #[serde(default)]
        source: String,
        #[serde(default)]
        content: String,
        /// The call that started it.
        #[serde(default)]
        correlation_id: Option<String>,
        /// What it called, or what it was given back, when its engine says it apart.
        #[serde(default)]
        tool: Option<BesideTool>,
    },
    /// Where a command that was left to itself, a sub-agent or a workflow is, in the words of its engine.
    Workflow {
        /// `task_started`, `task_progress`, `task_updated`, `task_notification`: this one is the last.
        #[serde(default)]
        subtype: String,
        #[serde(default)]
        data: Value,
    },
    /// Those that run now, all of them, each time.
    ActiveTasksUpdate {
        #[serde(default)]
        tasks: Vec<BesideTask>,
    },
    /// The agent asks for a secret. What is typed goes to the safe, and is never said here.
    SecretRequest {
        id: Uuid,
        #[serde(default)]
        name: String,
        #[serde(default)]
        reason: String,
        #[serde(default)]
        exists: bool,
    },
    SecretRequestResolved {
        id: Uuid,
    },
    /// What its engine says of itself: it waits for somebody, or for a model.
    ProviderNotice {
        /// `credentials_locked`, `model_retry`, `model_recovered`…
        #[serde(default)]
        kind: String,
        #[serde(default)]
        code: Option<String>,
        #[serde(default)]
        message: String,
        /// `action_required`, `latency`, `diagnostic`.
        #[serde(default)]
        severity: String,
        #[serde(default)]
        data: Option<Value>,
    },
    /// The socket: who listens was recognised.
    AuthOk,
    AuthError,
    /// The socket: from here, all is said as it happens.
    ReplayComplete,
    /// The socket: the client was too slow, and something was not told.
    EventsLagged,
    #[serde(other)]
    Other,
}

/// What a conversation works on: the plans and the tasks that it is about, and that are not over.
/// `GET /api/chat/sessions/{id}/work`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkSeen {
    pub plans: Vec<PlanWorked>,
    pub tasks: Vec<TaskWorked>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanWorked {
    pub id: Uuid,
    pub title: String,
    pub status: crate::plans::PlanStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskWorked {
    pub id: Uuid,
    pub title: String,
    pub status: crate::tasks::TaskStatus,
    /// Its plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<Uuid>,
    /// Its steps that are over, and all of them.
    pub done: usize,
    pub steps: usize,
    /// The step that is under way, or the first that is not over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<String>,
}

/// A call of something that runs beside: its input when it is made, what came back when it is over.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct BesideTool {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub input: Option<Value>,
    #[serde(default)]
    pub is_error: bool,
    /// Its first lines.
    #[serde(default)]
    pub result_head: Option<String>,
}

/// A monitor, or a command that was left to itself, for as long as it runs.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct BesideTask {
    /// The call that started it: `cancel-task` takes it.
    pub id: String,
    /// `monitor`, `bash_background`.
    pub kind: String,
    #[serde(default)]
    pub description: String,
    /// RFC 3339.
    #[serde(default)]
    pub started_at: String,
}

/// `GET /api/chat/sessions/{id}/background-tasks`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct BesideTasks {
    #[serde(default)]
    pub tasks: Vec<BesideTask>,
}

/// What was told to stop: `POST /api/chat/sessions/{id}/cancel-task/{task}` and `cancel-tools`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Cut {
    /// The processes that got the signal. They may go on for a while.
    #[serde(default)]
    pub killed_pids: Vec<u32>,
    /// It was asked too many times.
    #[serde(default)]
    pub capped: bool,
}

/// Something that a message points at: `#plan:…` for a thing, `@skill:…` for who does something.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub kind: String,
    pub id: String,
}

/// Something of the graph that a text names with `#plan:…`, as the server read it for this conversation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Reference {
    pub kind: String,
    pub id: String,
    /// `ok`, `truncated`; anything else: it is not there, or not for this conversation, and nobody says which.
    pub status: String,
    #[serde(default)]
    pub label: Option<String>,
}

impl Reference {
    pub fn is_read(&self) -> bool {
        matches!(self.status.as_str(), "ok" | "truncated")
    }
}

/// A place of the network that a call reaches, as the server judges it: what is allowed is the place, not the call.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Consent {
    /// `https://example.com`.
    pub subject: String,
    /// What is kept when it is allowed for good.
    #[serde(default)]
    pub destinations: Vec<String>,
}

/// How much a turn read, and wrote. What was read before and kept by the engine counts too: it was read.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_tokens: Option<u64>,
    pub cache_creation_tokens: Option<u64>,
}

impl Usage {
    pub fn both(&self) -> Option<(u64, u64)> {
        let kept = self.cache_read_tokens.unwrap_or(0) + self.cache_creation_tokens.unwrap_or(0);
        let read = self.input_tokens.map(|it| it + kept);
        Some((read?, self.output_tokens?)).filter(|(read, wrote)| read + wrote > 0)
    }
}

/// A message that waits for the end of the turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Waiting {
    pub id: Uuid,
    pub content: String,
    #[serde(default)]
    pub prioritized: bool,
}

/// What a client says on `/ws/chat/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Ask<'a> {
    /// `queue`: after the turn under way. It is interrupted otherwise.
    UserMessage {
        content: &'a str,
        queue: bool,
        /// Documents that were sent before (`POST /api/documents`).
        #[serde(skip_serializing_if = "<[_]>::is_empty")]
        attachments: &'a [Uuid],
        #[serde(skip_serializing_if = "<[_]>::is_empty")]
        refs: &'a [Point],
    },
    /// The answer to a question of the engine.
    InputResponse {
        id: &'a str,
        content: &'a str,
    },
    QueueOp {
        #[serde(flatten)]
        op: QueueChange<'a>,
    },
    SetPermissionMode {
        mode: &'a str,
    },
}

/// What is done to a message that waits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum QueueChange<'a> {
    /// The files and the things that it names stay with it. Nothing written takes it away.
    Edit {
        id: Uuid,
        content: &'a str,
    },
    Remove {
        id: Uuid,
    },
    Prioritize {
        id: Uuid,
    },
    SendNow {
        id: Uuid,
    },
}

/// The answer to a request for a permission: `POST /api/chat/sessions/{id}/permissions/{request}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Permit<'a> {
    pub allow: bool,
    /// `once`, `session`, `always`.
    pub scope: &'a str,
}

/// What `POST /api/chat/sessions/{id}/interrupt` did.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Interrupted {
    /// Something was running, and it was told to stop.
    #[serde(default)]
    pub delivered: bool,
    /// What became of those that it opened, when they were to stop too.
    #[serde(default)]
    pub cascade: Option<Cascade>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Cascade {
    pub stopped: usize,
    pub total: usize,
}

/// `PATCH /api/chat/sessions/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rename<'a> {
    pub title: &'a str,
}

/// The first message of a conversation, where it opens, and what it runs on. What is not said is what the server chooses.
#[derive(Debug, Default, Serialize)]
pub struct StartConversation<'a> {
    pub message: &'a str,
    /// The folder of a project. Empty: one that the server makes.
    pub cwd: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace_slug: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_slug: Option<&'a str>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub attachments: &'a [Uuid],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub refs: &'a [Point],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub permission_mode: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<&'a str>,
    /// `primary`: that model and no other. `mixed`: PO chooses among those of `routing_pool`. `full`: among all.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_mode: Option<&'a str>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub routing_pool: &'a [Pick],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<&'a str>,
}

#[derive(Debug, Deserialize)]
pub struct StartedConversation {
    pub session_id: Uuid,
}

#[derive(Debug, Default, Serialize)]
pub struct Reply<'a> {
    pub content: &'a str,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub attachments: &'a [Uuid],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub refs: &'a [Point],
}
