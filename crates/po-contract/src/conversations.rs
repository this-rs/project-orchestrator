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
