//! What the server is doing: all that runs now (`GET /api/activity/snapshot`), and what happens, as a journal that one takes
//! up again where one left it (`/ws/activity`).

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::events::{CrudEvent, EntityType};

/// What kind of thing the event is about — the axis the Activity Hub filters on.
///
/// This is deliberately *not* [`EntityType`]: the UI groups by what the user is
/// watching (a plan run, a protocol run, a conversation), and several entity
/// types collapse into one category (the runner writes `Runner` events whose id
/// is the plan run id).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityCategory {
    /// A plan execution (`PlanRun`), emitted by the runner.
    PlanRun,
    /// An FSM protocol execution (`ProtocolRun`).
    ProtocolRun,
    /// A conversation (`ChatSession`), including its background work.
    ChatSession,
    /// Anything else in the graph: plan, task, step, note, decision, …
    Entity,
    /// The orchestrator's own machinery: ingestion progress, attention changes.
    System,
}

impl ActivityCategory {
    /// The wire name (`snake_case`), used in `?entity_types=` filters.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PlanRun => "plan_run",
            Self::ProtocolRun => "protocol_run",
            Self::ChatSession => "chat_session",
            Self::Entity => "entity",
            Self::System => "system",
        }
    }

    /// Parse a wire name, case-insensitively. Unknown names are `None` so a
    /// caller can refuse them instead of silently subscribing to nothing.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "plan_run" | "planrun" => Some(Self::PlanRun),
            "protocol_run" | "protocolrun" => Some(Self::ProtocolRun),
            "chat_session" | "chatsession" => Some(Self::ChatSession),
            "entity" => Some(Self::Entity),
            "system" => Some(Self::System),
            _ => None,
        }
    }

    /// The category a CRUD event belongs to.
    pub fn of(entity_type: &EntityType) -> Self {
        match entity_type {
            EntityType::Runner => Self::PlanRun,
            EntityType::ProtocolRun => Self::ProtocolRun,
            EntityType::ChatSession => Self::ChatSession,
            EntityType::Ingestion | EntityType::AttentionChanged | EntityType::Learning => {
                Self::System
            }
            _ => Self::Entity,
        }
    }
}

/// One normalized record of something that happened.
///
/// Serialized as-is on `/ws/activity`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivityEvent {
    /// Strictly increasing within a process; the client's replay cursor.
    pub seq: u64,
    /// RFC 3339 timestamp of the mutation.
    pub ts: String,
    /// The axis the UI groups and filters on.
    pub category: ActivityCategory,
    /// The graph entity type, as emitted (`runner`, `task`, …).
    pub entity_type: String,
    /// The mutated entity's id. For a plan run this *is* the run id; for a
    /// protocol run and a chat session, likewise.
    pub entity_id: String,
    /// The mutation, as emitted (`created`, `updated`, `status_changed`, …).
    pub action: String,
    /// Owning project when the emitter knew it. `None` is common (the runner and
    /// the chat manager do not stamp it) — the WebSocket handler resolves it
    /// from the run/session id before filtering, so a client never has to guess.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    /// Human label when the payload carries one (`title`, `name`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Short status hint when the payload carries one (`status`, `new_status`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// The emitter's own payload, untouched: a `RunnerEvent` for a plan run, the
    /// `ChatEvent`-derived fields for a session, the CRUD payload otherwise.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub detail: serde_json::Value,
}

impl ActivityEvent {
    /// Build an event from a CRUD event, attributing it to `seq`.
    ///
    /// `project_id` of the CRUD event wins; when it is absent the field stays
    /// `None` and the caller (the WebSocket handler) may fill it in — see the
    /// module docs on why runner and chat events arrive unscoped.
    pub fn from_crud(event: &CrudEvent, seq: u64) -> Self {
        let payload = &event.payload;
        Self {
            seq,
            ts: event.timestamp.clone(),
            category: ActivityCategory::of(&event.entity_type),
            entity_type: wire_name(&event.entity_type),
            entity_id: event.entity_id.clone(),
            action: wire_name(&event.action),
            project_id: event.project_id.clone(),
            title: payload
                .get("title")
                .or_else(|| payload.get("name"))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            status: payload
                .get("new_status")
                .or_else(|| payload.get("status"))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            detail: payload.clone(),
        }
    }
}

/// Serialize an enum to its `snake_case` wire name without allocating a `String`
/// through serde (falls back to the variant name lowercased, which cannot happen
/// in practice but must not panic if a variant is added without a serializer).
fn wire_name<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => s,
        _ => "unknown".to_string(),
    }
}

/// What the journal says: where it is first, then each event, and that there is a hole when some were lost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActivityFrame {
    Ready {
        seq: u64,
        replayed: usize,
    },
    Activity {
        event: ActivityEvent,
    },
    /// 0: nobody knows how many, the server was started again.
    LagDropped {
        skipped: u64,
    },
}

/// Counts per family, so a client can render the tabs before reading the lists.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityCounts {
    pub plan_runs: usize,
    pub protocol_runs: usize,
    pub chat_sessions: usize,
    pub total: usize,
}

/// One task an agent is working on inside a plan run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveTaskActivity {
    pub task_id: Uuid,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<Uuid>,
    pub status: String,
    pub elapsed_secs: i64,
    pub cost_usd: f64,
}

/// A plan execution in flight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanRunActivity {
    pub run_id: Uuid,
    pub plan_id: Uuid,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_title: Option<String>,
    pub status: String,
    pub current_wave: usize,
    pub total_tasks: usize,
    pub completed_tasks: usize,
    pub failed_tasks: usize,
    pub active_tasks: Vec<ActiveTaskActivity>,
    pub git_branch: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub started_at: String,
    pub elapsed_secs: i64,
    pub cost_usd: f64,
    pub tokens_used: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lifecycle_run_id: Option<Uuid>,
}

/// An FSM protocol execution in flight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolRunActivity {
    pub run_id: Uuid,
    pub protocol_id: Uuid,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub protocol_name: Option<String>,
    pub current_state: Uuid,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_state_name: Option<String>,
    pub status: String,
    pub states_visited: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_run_id: Option<Uuid>,
    pub triggered_by: String,
    pub started_at: String,
    pub elapsed_secs: i64,
}

/// What a conversation is doing right now (mirror of `SessionActivity`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatActivity {
    pub live: bool,
    pub streaming: bool,
    pub pending_permissions: usize,
    pub monitors: usize,
    pub bash_tasks: usize,
}

/// A conversation that is doing something.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatSessionActivity {
    pub session_id: Uuid,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_slug: Option<String>,
    pub message_count: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    pub updated_at: String,
    pub idle_secs: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    pub activity: ChatActivity,
}

/// Body of `GET /api/activity/snapshot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivitySnapshot {
    /// When the snapshot was taken, so a client can tell a fresh "nothing is
    /// running" from a response it failed to refresh.
    pub generated_at: String,
    /// Sequence number the client must pass to `/ws/activity?last_seq=…` to
    /// receive only what happened after this snapshot.
    pub last_event_seq: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace_slug: Option<String>,
    pub counts: ActivityCounts,
    pub plan_runs: Vec<PlanRunActivity>,
    pub protocol_runs: Vec<ProtocolRunActivity>,
    pub chat_sessions: Vec<ChatSessionActivity>,
}
