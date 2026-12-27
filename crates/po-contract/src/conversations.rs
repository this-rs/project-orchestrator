//! The conversations, as another screen shows them.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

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

/// What it is doing now, when it does something.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivitySeen {
    #[serde(default)]
    pub streaming: bool,
}

/// How it is about the thing: `focus`, `mention`, `origin`, and whether the thing is still there. The words stay words: a
/// role that a newer server adds does not empty the list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorSeen {
    pub id: Uuid,
    pub roles: Vec<String>,
    pub state: String,
}

/// A conversation in a workspace, as returned by both session reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationSeen {
    #[serde(flatten)]
    pub session: SessionSeen,
    pub workspace_slug: Option<String>,
    pub project_slug: Option<String>,
    pub preview: Option<String>,
    pub model: String,
    pub mirror_of: Option<String>,
    #[serde(default)]
    pub linked_plans: Vec<Subject>,
    #[serde(default)]
    pub linked_tasks: Vec<Subject>,
    #[serde(default)]
    pub linked_rfcs: Vec<Subject>,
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
    },
    PermissionDecision {
        id: String,
        allow: bool,
        /// `session`, `always`. None: this time.
        #[serde(default)]
        scope: Option<String>,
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
    ModelChanged {
        model: String,
    },
    CompactBoundary {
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
    UserMessage { content: &'a str, queue: bool },
    /// The answer to a question of the engine.
    InputResponse { id: &'a str, content: &'a str },
    QueueOp {
        #[serde(flatten)]
        op: QueueChange,
    },
}

/// What is done to a message that waits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum QueueChange {
    Remove { id: Uuid },
    Prioritize { id: Uuid },
    SendNow { id: Uuid },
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
}

/// `PATCH /api/chat/sessions/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rename<'a> {
    pub title: &'a str,
}

/// Opening a conversation does not select a directory, grant permissions
/// or override the provider configured on the server.
#[derive(Debug, Serialize)]
pub struct StartConversation<'a> {
    pub workspace_slug: &'a str,
    pub message: &'a str,
}

#[derive(Debug, Deserialize)]
pub struct StartedConversation {
    pub session_id: Uuid,
}

#[derive(Debug, Serialize)]
pub struct Reply<'a> {
    pub content: &'a str,
}
