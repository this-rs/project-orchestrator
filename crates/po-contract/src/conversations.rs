//! The conversations, as another screen shows them.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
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

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct HistoryEvent {
    pub seq: i64,
    pub created_at: f64,
    #[serde(flatten)]
    pub event: Statement,
}

/// The main transcript has two voices. Tool arguments, private reasoning,
/// child conversations and new kinds of events are never printed as messages.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Statement {
    UserMessage {
        content: String,
    },
    AssistantText {
        content: String,
        parent_tool_use_id: Option<String>,
    },
    #[serde(other)]
    Other,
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
