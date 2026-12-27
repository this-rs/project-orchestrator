//! What was learned, and what is known of it.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Type of knowledge note
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum NoteType {
    /// A rule or best practice to follow
    Guideline,
    /// A trap or pitfall to avoid
    Gotcha,
    /// An established pattern in the codebase
    Pattern,
    /// Temporary context (expires quickly)
    Context,
    /// A useful tip or suggestion
    Tip,
    /// A general observation
    Observation,
    /// A verifiable rule/assertion about the code
    Assertion,
    /// A Request for Comments (RFC) — lifecycle managed by Protocol FSM
    Rfc,
}

impl fmt::Display for NoteType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Guideline => write!(f, "guideline"),
            Self::Gotcha => write!(f, "gotcha"),
            Self::Pattern => write!(f, "pattern"),
            Self::Context => write!(f, "context"),
            Self::Tip => write!(f, "tip"),
            Self::Observation => write!(f, "observation"),
            Self::Assertion => write!(f, "assertion"),
            Self::Rfc => write!(f, "rfc"),
        }
    }
}

impl FromStr for NoteType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "guideline" => Ok(Self::Guideline),
            "gotcha" => Ok(Self::Gotcha),
            "pattern" => Ok(Self::Pattern),
            "context" => Ok(Self::Context),
            "tip" => Ok(Self::Tip),
            "observation" => Ok(Self::Observation),
            "assertion" => Ok(Self::Assertion),
            "rfc" => Ok(Self::Rfc),
            _ => Err(format!("Unknown note type: {}", s)),
        }
    }
}

/// Lifecycle status of a note
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum NoteStatus {
    /// Note is valid and active
    #[default]
    Active,
    /// Code changed, note needs human review
    NeedsReview,
    /// Note hasn't been confirmed for a long time
    Stale,
    /// Note has been invalidated (code deleted, etc.)
    Obsolete,
    /// Note archived with history preserved
    Archived,
}

impl fmt::Display for NoteStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Active => write!(f, "active"),
            Self::NeedsReview => write!(f, "needs_review"),
            Self::Stale => write!(f, "stale"),
            Self::Obsolete => write!(f, "obsolete"),
            Self::Archived => write!(f, "archived"),
        }
    }
}

impl FromStr for NoteStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "needs_review" => Ok(Self::NeedsReview),
            "stale" => Ok(Self::Stale),
            "obsolete" => Ok(Self::Obsolete),
            "archived" => Ok(Self::Archived),
            _ => Err(format!("Unknown note status: {}", s)),
        }
    }
}

/// Importance level of a note, from the least to the most: what a list is sorted by. As texts, `critical` would come
/// before all the others.
#[derive(
    Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash,
)]
#[serde(rename_all = "snake_case")]
pub enum NoteImportance {
    Low,
    #[default]
    Medium,
    High,
    Critical,
}

impl NoteImportance {
    /// Get the numeric weight for scoring (0.0 - 1.0)
    pub fn weight(&self) -> f64 {
        match self {
            Self::Low => 0.3,
            Self::Medium => 0.5,
            Self::High => 0.8,
            Self::Critical => 1.0,
        }
    }

    /// Get the staleness decay multiplier (lower = decays slower)
    pub fn decay_factor(&self) -> f64 {
        match self {
            Self::Critical => 0.5,
            Self::High => 0.7,
            Self::Medium => 1.0,
            Self::Low => 1.3,
        }
    }
}

impl fmt::Display for NoteImportance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Low => write!(f, "low"),
            Self::Medium => write!(f, "medium"),
            Self::High => write!(f, "high"),
            Self::Critical => write!(f, "critical"),
        }
    }
}

impl FromStr for NoteImportance {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "critical" => Ok(Self::Critical),
            _ => Err(format!("Unknown importance level: {}", s)),
        }
    }
}

/// Memory horizon for multi-scale note lifecycle.
///
/// Inspired by Elun's `SleepSystem` — consolidation via experience replay.
/// Notes are born with a horizon that determines their lifecycle:
/// - Ephemeral: short-lived, auto-archived after 48h without reactivation
/// - Operational: working knowledge, promoted on activation
/// - Consolidated: permanent knowledge, core of the knowledge base
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryHorizon {
    /// Short-lived notes (no project, ad-hoc observations).
    /// Auto-archived after 48h without reactivation.
    Ephemeral,
    /// Working knowledge (project-scoped, active during task execution).
    /// Promoted to Consolidated on high activation or manual confirmation.
    #[default]
    Operational,
    /// Permanent knowledge (guidelines, patterns, critical gotchas).
    /// Core of the knowledge base, never auto-archived.
    Consolidated,
}

impl fmt::Display for MemoryHorizon {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ephemeral => write!(f, "ephemeral"),
            Self::Operational => write!(f, "operational"),
            Self::Consolidated => write!(f, "consolidated"),
        }
    }
}

impl FromStr for MemoryHorizon {
    type Err = UnknownHorizon;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "ephemeral" => Ok(Self::Ephemeral),
            "operational" => Ok(Self::Operational),
            "consolidated" => Ok(Self::Consolidated),
            _ => Err(UnknownHorizon(s.to_string())),
        }
    }
}

/// A word that is none of the horizons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownHorizon(String);

impl fmt::Display for UnknownHorizon {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Invalid memory horizon: {}", self.0)
    }
}

impl std::error::Error for UnknownHorizon {}

/// Hierarchical scope for a note
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", content = "path", rename_all = "snake_case")]
pub enum NoteScope {
    /// Applies to an entire workspace (propagates to all projects)
    Workspace,
    /// Applies to the entire project
    Project,
    /// Applies to a specific module
    Module(String),
    /// Applies to a specific file
    File(String),
    /// Applies to a specific function
    Function(String),
    /// Applies to a specific struct
    Struct(String),
    /// Applies to a specific trait
    Trait(String),
}

impl NoteScope {
    /// Get the scope level (higher = more specific)
    /// Lower numbers are broader scope (workspace = -1, project = 0)
    pub fn specificity(&self) -> i8 {
        match self {
            Self::Workspace => -1, // Broadest scope
            Self::Project => 0,
            Self::Module(_) => 1,
            Self::File(_) => 2,
            Self::Function(_) | Self::Struct(_) | Self::Trait(_) => 3,
        }
    }
}

impl fmt::Display for NoteScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Workspace => write!(f, "workspace"),
            Self::Project => write!(f, "project"),
            Self::Module(path) => write!(f, "module:{}", path),
            Self::File(path) => write!(f, "file:{}", path),
            Self::Function(name) => write!(f, "function:{}", name),
            Self::Struct(name) => write!(f, "struct:{}", name),
            Self::Trait(name) => write!(f, "trait:{}", name),
        }
    }
}

/// A note, as the screens read it: a part of what the server answers wherever it answers with one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteSeen {
    /// Historical responses may predate the consent field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sharing_consent: Option<crate::consent::SharingConsent>,
    pub id: Uuid,
    pub project_id: Option<Uuid>,
    pub note_type: NoteType,
    pub status: NoteStatus,
    pub importance: NoteImportance,
    pub scope: NoteScope,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub anchors: Vec<NoteAnchorSeen>,
    pub created_at: DateTime<Utc>,
    pub created_by: String,
    pub last_confirmed_at: Option<DateTime<Utc>>,
    pub last_confirmed_by: Option<String>,
    /// From 0, fresh, to 1.
    #[serde(default)]
    pub staleness_score: f64,
    /// From 0, asleep, to 1.
    #[serde(default)]
    pub energy: f64,
    #[serde(default)]
    pub activation_count: i64,
    pub last_activated: Option<DateTime<Utc>>,
    #[serde(default)]
    pub reactivation_count: i64,
    pub freshness_pinged_at: Option<DateTime<Utc>>,
    /// What it lost for having been wrong, from 0 to 1.
    #[serde(default)]
    pub scar_intensity: f64,
    #[serde(default)]
    pub memory_horizon: MemoryHorizon,
    pub supersedes: Option<Uuid>,
    pub superseded_by: Option<Uuid>,
    #[serde(default)]
    pub changes: Vec<NoteChangeSeen>,
    pub assertion_rule: Option<AssertionSeen>,
    pub last_assertion_result: Option<AssertedSeen>,
}

/// What a note is about. The kind stays a word: one that a screen does not know is still shown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteAnchorSeen {
    pub entity_type: String,
    pub entity_id: String,
    pub last_verified: Option<DateTime<Utc>>,
    #[serde(default)]
    pub is_valid: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteChangeSeen {
    pub timestamp: DateTime<Utc>,
    /// `created`, `status_changed`…
    pub change_type: String,
    pub details: Option<serde_json::Value>,
    pub actor: String,
}

/// What a note says that can be checked in the code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssertionSeen {
    /// `exists`, `depends_on`…
    pub check_type: String,
    pub target: String,
}

/// What came out of it, the last time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssertedSeen {
    pub passed: bool,
    pub message: String,
}

/// A note that means what is looked for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteFound {
    pub note: NoteSeen,
    /// From 0 to 1.
    pub score: f64,
}

/// What is known of a thing: said of it, or that comes to it from what is around.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotesAround {
    pub direct_notes: Vec<NoteSeen>,
    pub propagated_notes: Vec<NoteAround>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteAround {
    pub note: NoteSeen,
    pub relevance_score: f64,
    /// Where it was said.
    pub source_entity: String,
    pub distance: u32,
}

// ============================================================================
// What is written
// ============================================================================

/// A note to write, or that takes the place of another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteWritten {
    /// None: it is for every project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<Uuid>,
    pub note_type: NoteType,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<NoteImportance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
}

/// What a change of a note carries: what is left out stays as it was.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NoteChanged {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<NoteImportance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<NoteStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
}

/// Why a note does not hold any more.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteInvalidated {
    pub reason: String,
}
