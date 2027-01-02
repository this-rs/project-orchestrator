//! The proposals (`rfc` on the wire): notes that are discussed, and that say where they stand.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize, Serializer};
use uuid::Uuid;

use crate::notes::NoteImportance;

/// Where one stands. A project can have a life of its own for its proposals: a state that is not known goes by its name.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum RfcStatus {
    Draft,
    Proposed,
    UnderReview,
    Accepted,
    Planning,
    InProgress,
    Implemented,
    Rejected,
    Superseded,
    Other(String),
}

impl RfcStatus {
    /// The way of one that is carried out, step by step.
    pub const STEPS: [Self; 7] = [
        Self::Draft,
        Self::Proposed,
        Self::UnderReview,
        Self::Accepted,
        Self::Planning,
        Self::InProgress,
        Self::Implemented,
    ];

    pub fn all() -> impl Iterator<Item = Self> {
        let given_up = [Self::Rejected, Self::Superseded];
        Self::STEPS.into_iter().chain(given_up)
    }

    /// What it is called on the wire.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Draft => "draft",
            Self::Proposed => "proposed",
            Self::UnderReview => "under_review",
            Self::Accepted => "accepted",
            Self::Planning => "planning",
            Self::InProgress => "in_progress",
            Self::Implemented => "implemented",
            Self::Rejected => "rejected",
            Self::Superseded => "superseded",
            Self::Other(name) => name,
        }
    }
}

impl From<String> for RfcStatus {
    fn from(name: String) -> Self {
        let known = Self::all().find(|it| it.as_str() == name);
        known.unwrap_or(Self::Other(name))
    }
}

impl From<RfcStatus> for String {
    fn from(status: RfcStatus) -> Self {
        status.as_str().to_string()
    }
}

/// A part of a proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RfcSection {
    pub title: String,
    pub content: String,
}

/// What the note of a proposal holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RfcContent {
    pub title: String,
    pub sections: Vec<RfcSection>,
}

impl RfcContent {
    /// The section of what was written as a note, whole.
    pub const WHOLE: &'static str = "Content";

    /// What was written as a note has the title of its first heading, and a single section.
    pub fn of(note: &str) -> Self {
        serde_json::from_str(note).unwrap_or_else(|_| Self {
            title: heading(note).unwrap_or("Untitled RFC").to_string(),
            sections: vec![RfcSection {
                title: Self::WHOLE.to_string(),
                content: note.to_string(),
            }],
        })
    }
}

/// The first heading of a note, less what says that it is an RFC.
fn heading(note: &str) -> Option<&str> {
    note.lines().find_map(|line| {
        let line = line.trim();
        let title = line.strip_prefix("## ").or(line.strip_prefix("# "))?;
        let of_an_rfc = title.strip_prefix("RFC");
        let marks = [" — ", " - ", ": "];
        let bare = of_an_rfc.and_then(|rest| marks.iter().find_map(|mark| rest.strip_prefix(mark)));
        Some(bare.unwrap_or(title).trim()).filter(|title| !title.is_empty())
    })
}

/// What can come next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RfcWay {
    /// What makes it go there.
    pub trigger: String,
    pub target_state: String,
    pub guard: Option<String>,
}

/// A proposal, as it is shown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RfcSeen {
    pub id: Uuid,
    pub title: String,
    pub status: RfcStatus,
    pub importance: NoteImportance,
    pub sections: Vec<RfcSection>,
    pub protocol_run_id: Option<String>,
    pub current_state: Option<String>,
    /// Not there when its life is over, or when nobody asked for it: a list says it only then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_transitions: Option<Vec<RfcWay>>,
    #[serde(serialize_with = "with_its_offset")]
    pub created_at: DateTime<Utc>,
    /// A note does not say it.
    pub updated_at: Option<DateTime<Utc>>,
    pub created_by: String,
    pub tags: Vec<String>,
}

/// `+00:00`, as this answer always said it, and not `Z`.
fn with_its_offset<S: Serializer>(at: &DateTime<Utc>, to: S) -> Result<S::Ok, S::Error> {
    to.serialize_str(&at.to_rfc3339())
}

/// Makes a proposal go on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RfcGoes {
    /// What makes it go: `propose`, `accept`, `reject`… as told by `available_transitions`
    pub action: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_title_of_a_note_is_its_first_heading() {
        for (note, title) in [
            ("intro\n# RFC — Locks", Some("Locks")),
            ("## RFC - Locks", Some("Locks")),
            ("# RFC: Locks\n# Other", Some("Locks")),
            ("# RFCs of the year", Some("RFCs of the year")),
            ("### Deep\n#\n# ", None),
            ("", None),
        ] {
            assert_eq!(heading(note), title, "{note:?}");
        }
    }

    #[test]
    fn a_status_keeps_its_name_known_or_not() {
        for name in ["under_review", "superseded", "frozen"] {
            let written = format!("{name:?}");
            let read: RfcStatus = serde_json::from_str(&written).unwrap();
            assert_eq!(matches!(read, RfcStatus::Other(_)), name == "frozen");
            assert_eq!(serde_json::to_string(&read).unwrap(), written);
        }
        assert_eq!(RfcStatus::all().count(), 9);
    }
}
