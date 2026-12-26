//! A decision: what was chosen, why, what was put aside, and what it changes.

use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::consent::SharingConsent;

/// Decision status lifecycle: proposed → accepted → deprecated/superseded
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DecisionStatus {
    /// Newly created, not yet validated
    Proposed,
    /// Validated and active
    Accepted,
    /// No longer recommended but not replaced
    Deprecated,
    /// Replaced by another decision (via SUPERSEDES relation)
    Superseded,
}

impl DecisionStatus {
    /// In the order of its life: what a choice of status proposes.
    pub const ALL: [Self; 4] = [
        Self::Proposed,
        Self::Accepted,
        Self::Deprecated,
        Self::Superseded,
    ];
}

impl fmt::Display for DecisionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Proposed => write!(f, "proposed"),
            Self::Accepted => write!(f, "accepted"),
            Self::Deprecated => write!(f, "deprecated"),
            Self::Superseded => write!(f, "superseded"),
        }
    }
}

/// A word that is none of the statuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownStatus(String);

impl fmt::Display for UnknownStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Invalid decision status: {}", self.0)
    }
}

impl std::error::Error for UnknownStatus {}

impl std::str::FromStr for DecisionStatus {
    type Err = UnknownStatus;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "proposed" => Ok(Self::Proposed),
            "accepted" => Ok(Self::Accepted),
            "deprecated" => Ok(Self::Deprecated),
            "superseded" => Ok(Self::Superseded),
            _ => Err(UnknownStatus(s.to_string())),
        }
    }
}

/// An architectural decision
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionNode {
    pub id: Uuid,
    pub description: String,
    pub rationale: String,
    pub alternatives: Vec<String>,
    pub chosen_option: Option<String>,
    pub decided_by: String,
    pub decided_at: DateTime<Utc>,
    /// Lifecycle status: proposed, accepted, deprecated, superseded
    #[serde(default = "default_decision_status")]
    pub status: DecisionStatus,
    /// Vector embedding (768d, nomic-embed-text) for semantic search.
    /// Stored via `db.create.setNodeVectorProperty` for HNSW index compatibility.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f64>>,
    /// Name of the embedding model used (for traceability on re-embed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    /// Scar intensity from negative reasoning feedback (0.0 = no scar, 1.0 = max).
    /// Biomimicry: Elun HypersphereIdentity.Scar — penalizes decisions in search scoring.
    #[serde(default)]
    pub scar_intensity: f64,
    /// Consent to share this decision beyond its project. `NotSet` for every
    /// node written before this field existed (absent property); the project
    /// policy decides for cross-project reads, see `sharing::consent_gate::may_read`.
    #[serde(default)]
    pub sharing_consent: SharingConsent,
}

fn default_decision_status() -> DecisionStatus {
    DecisionStatus::Proposed
}

/// An AFFECTS relation from a Decision to an entity
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AffectsRelation {
    /// Type of the affected entity (File, Function, Struct, Trait, etc.)
    pub entity_type: String,
    /// Identifier of the affected entity (path for File, id for others)
    pub entity_id: String,
    /// Human-readable name of the entity
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity_name: Option<String>,
    /// Optional description of how the decision impacts this entity
    #[serde(skip_serializing_if = "Option::is_none")]
    pub impact_description: Option<String>,
}

/// A decision as listed by status (cockpit "to decide" lane), with the
/// task that recorded it and the project that task belongs to so the caller
/// can attach it to a workspace lane without a second round trip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionListItem {
    #[serde(flatten)]
    pub decision: DecisionNode,
    /// Task that recorded the decision (INFORMED_BY), if still linked.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub task_id: Option<Uuid>,
    /// Project owning that task's plan, if any.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub project_id: Option<Uuid>,
}

/// A decision in a timeline view, with its supersession chain
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTimelineEntry {
    pub decision: DecisionNode,
    /// IDs of decisions this one supersedes (chain from newest to oldest)
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub supersedes_chain: Vec<Uuid>,
    /// ID of the decision that supersedes this one (if any)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<Uuid>,
}

#[cfg(feature = "make")]
impl DecisionNode {
    /// Create a new decision node
    pub fn new(
        description: String,
        rationale: String,
        alternatives: Vec<String>,
        decided_by: String,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            description,
            rationale,
            alternatives,
            chosen_option: None,
            decided_by,
            decided_at: Utc::now(),
            status: DecisionStatus::Proposed,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        }
    }
}

/// What a change of a decision carries: what is left out stays as it was.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecisionChange {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_option: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<DecisionStatus>,
}
