//! The files that somebody attaches to a project, a conversation, a task…

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// What a file is, for who reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentFormat {
    /// Plain text, Markdown, source code, JSON, CSV, YAML, TOML — anything whose
    /// bytes are already the text.
    PlainText,
    /// Office Open XML word processing document (`.docx`).
    Docx,
    /// Portable Document Format.
    Pdf,
    /// Office Open XML spreadsheet (`.xlsx`).
    Xlsx,
    /// Office Open XML presentation (`.pptx`).
    Pptx,
    /// Anything else, stored as an opaque attachment: no extractor read it, so
    /// there is no text and no chunks. Never produced by an extractor — only by
    /// the upload pipeline when nothing recognised the bytes.
    Binary,
}

impl DocumentFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PlainText => "plain_text",
            Self::Docx => "docx",
            Self::Pdf => "pdf",
            Self::Xlsx => "xlsx",
            Self::Pptx => "pptx",
            Self::Binary => "binary",
        }
    }
}

/// An ingested document, as stored on a `(:Document)` node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub id: Uuid,
    /// Filename as supplied by the uploader. Display only — it is not identity.
    pub filename: String,
    pub format: DocumentFormat,
    /// Hex-encoded SHA-256 of the **original bytes**: the same bytes are kept once, however many documents have them.
    pub sha256: String,
    pub size_bytes: u64,
    /// Number of pages the extractor reported. `0` for unpaginated formats —
    /// that is information, not a gap (see `documents::extract`).
    pub page_count: usize,
    pub chunk_count: usize,
    /// What its reader said of it: a chunk that reads oddly can be explained rather than merely doubted.
    pub warnings: Vec<String>,
    pub created_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<Uuid>,
    /// Whether any extractor read this file. `false` for an opaque attachment
    /// (a `.zip`, an image…): the bytes are stored and downloadable, but there
    /// is no text, no chunks, and nothing for search or an agent to read.
    ///
    /// Nodes written before this field existed were all extracted, so a
    /// missing property reads back as `true`.
    #[serde(default = "default_extracted")]
    pub extracted: bool,
    /// Media type the file is served as, derived server-side from the content
    /// (never echoed from the client). `None` on nodes that predate the field;
    /// readers fall back to a type implied by `format`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

fn default_extracted() -> bool {
    true
}
