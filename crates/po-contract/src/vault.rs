//! The safe of the secrets, for whoever opens it: what is asked of it, and never what is in it.
//!
//! What a person types here goes to the server and nowhere else. No answer has a value in it.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// `GET /api/vault`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct VaultSeen {
    /// Somebody gave it a passphrase.
    pub initialized: bool,
    /// None: it is locked.
    pub unlocked_until: Option<DateTime<Utc>>,
    /// Why nobody can open it here.
    pub unavailable: Option<String>,
    pub requests: Vec<SecretAsked>,
}

/// An agent asks for a secret that it does not have.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SecretAsked {
    pub id: Uuid,
    pub name: String,
    /// In its own words.
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub project_slug: Option<String>,
    /// It is there already: it is enough to let the agent read it.
    #[serde(default)]
    pub exists: bool,
}

/// `POST /api/vault/unlock`.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Unlock<'a> {
    pub passphrase: &'a str,
    pub minutes: i64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Unlocked {
    #[serde(default)]
    pub unlocked_until: Option<DateTime<Utc>>,
    /// That whoever is here knows the passphrase. It is kept for as long as the page, and sent with each change.
    pub unlock_proof: String,
}

/// Who can read it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Reader<'a> {
    Session(&'a str),
    Project(&'a str),
}

/// `POST /api/vault/requests/{id}/answer`.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct SecretAnswer<'a> {
    /// `provide`, `grant`, `decline`.
    pub action: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<Reader<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minutes: Option<i64>,
    /// It opens the safe at the same time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passphrase: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unlock_minutes: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SecretAnswered {
    pub outcome: String,
    #[serde(default)]
    pub unlock_proof: Option<String>,
}

/// A task that writes in a folder of its own once a person said so: `GET /api/execution-places?status=pending`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PlaceAsked {
    pub placement_id: Uuid,
    /// What is confirmed, word for word.
    pub path: String,
    #[serde(default)]
    pub branch: String,
    #[serde(default)]
    pub task_id: Option<Uuid>,
    #[serde(default)]
    pub expires_at: Option<DateTime<Utc>>,
}

/// `POST /api/execution-places/{id}/confirm`.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct PlaceConfirmed<'a> {
    pub path: &'a str,
}
