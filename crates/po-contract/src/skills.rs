//! A skill: what is known together, and what makes it come up.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::catalog::Heading;
use crate::decisions::DecisionNode;
use crate::notes::NoteSeen;

/// Lifecycle status of a Skill.
///
/// Skills follow an autonomous lifecycle driven by usage patterns:
/// - Emerging → Active: after 2+ successful hook activations
/// - Active → Dormant: after 30+ days of inactivity or energy < 0.1
/// - Dormant → Archived: after 90+ days without reactivation
/// - Imported: created from an external SkillPackage, in probation
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SkillStatus {
    /// Newly detected by Louvain, needs validation through usage
    #[default]
    Emerging,
    /// Proven useful, actively matched by hooks
    Active,
    /// Inactive for 30+ days or low energy, excluded from hook matching
    Dormant,
    /// Dead skill (90+ days inactive), data preserved but not matched
    Archived,
    /// Created from an imported SkillPackage, in probation period
    Imported,
}

impl SkillStatus {
    /// Those that serve first, those that are over last: the order of a list by status.
    pub const ALL: [Self; 5] = [
        Self::Active,
        Self::Emerging,
        Self::Imported,
        Self::Dormant,
        Self::Archived,
    ];

    /// Where it stands in [`Self::ALL`].
    pub fn rank(self) -> usize {
        let is_it = |it: &Self| *it == self;
        Self::ALL.iter().position(is_it).unwrap_or(Self::ALL.len())
    }

    /// Returns true if transitioning from `self` to `to` is a valid lifecycle transition.
    ///
    /// Valid transitions:
    /// - Emerging → Active, Dormant, Archived
    /// - Active → Dormant, Archived
    /// - Dormant → Active, Archived
    /// - Archived → (terminal state, no outgoing transitions)
    /// - Imported → Active, Archived
    /// - Same status → always valid (no-op)
    pub fn can_transition_to(self, to: Self) -> bool {
        if self == to {
            return true;
        }
        matches!(
            (self, to),
            (Self::Emerging, Self::Active)
                | (Self::Emerging, Self::Dormant)
                | (Self::Emerging, Self::Archived)
                | (Self::Active, Self::Dormant)
                | (Self::Active, Self::Archived)
                | (Self::Dormant, Self::Active)
                | (Self::Dormant, Self::Archived)
                | (Self::Imported, Self::Active)
                | (Self::Imported, Self::Archived)
        )
    }
}

impl fmt::Display for SkillStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Emerging => "emerging",
            Self::Active => "active",
            Self::Dormant => "dormant",
            Self::Archived => "archived",
            Self::Imported => "imported",
        })
    }
}

impl FromStr for SkillStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "emerging" => Ok(Self::Emerging),
            "active" => Ok(Self::Active),
            "dormant" => Ok(Self::Dormant),
            "archived" => Ok(Self::Archived),
            "imported" => Ok(Self::Imported),
            _ => Err(format!("Unknown skill status: {}", s)),
        }
    }
}

/// Type of trigger pattern for matching tool inputs to skills.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TriggerType {
    /// Regular expression pattern (e.g., `neo4j|cypher|UNWIND`)
    Regex,
    /// File glob pattern (e.g., `src/neo4j/**`)
    FileGlob,
    /// Semantic vector centroid (embedding cosine similarity)
    Semantic,
    /// MCP mega-tool action pattern (e.g., `note`, `note:create`, `task:create`)
    /// Matches against the extracted MCP pattern via prefix check.
    McpAction,
}

impl fmt::Display for TriggerType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Regex => "regex",
            Self::FileGlob => "file_glob",
            Self::Semantic => "semantic",
            Self::McpAction => "mcp_action",
        })
    }
}

impl FromStr for TriggerType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().replace("_", "").as_str() {
            "regex" => Ok(Self::Regex),
            "fileglob" | "glob" => Ok(Self::FileGlob),
            "semantic" => Ok(Self::Semantic),
            "mcpaction" | "mcp" => Ok(Self::McpAction),
            _ => Err(format!("Unknown trigger type: {}", s)),
        }
    }
}

/// A trigger that is wrong more often than this is passed over.
pub const UNRELIABLE: f64 = 0.3;

/// What makes a skill come up.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriggerSeen {
    pub pattern_type: TriggerType,
    /// For a semantic one, a vector: nobody reads it.
    pub pattern_value: String,
    pub confidence_threshold: f64,
    /// How often it is right, from 0 to 1.
    pub quality_score: Option<f64>,
}

/// A skill, as the screens read it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillSeen {
    #[serde(flatten)]
    pub heading: Heading,
    pub status: SkillStatus,
    /// From 0, asleep, to 1.
    pub energy: f64,
    /// How much what it is made of holds together, from 0 to 1.
    pub cohesion: f64,
    /// How many notes were around it when it was found.
    pub coverage: i64,
    pub note_count: i64,
    pub decision_count: i64,
    pub activation_count: i64,
    pub hit_rate: f64,
    pub last_activated: Option<DateTime<Utc>>,
    pub trigger_patterns: Vec<TriggerSeen>,
    pub context_template: Option<String>,
    pub version: i64,
    pub fingerprint: Option<String>,
    pub imported_at: Option<DateTime<Utc>>,
    pub is_validated: bool,
    pub tags: Vec<String>,
}

/// To write one, in a project.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewSkill {
    pub project_id: Uuid,
    pub name: String,
    pub description: String,
    pub tags: Vec<String>,
}

/// What changes in one: what is not told stays. Its project is not here, and `null` would take it to every project.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SkillChange {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<SkillStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_template: Option<String>,
}

/// What a skill is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillMembers {
    pub notes: Vec<NoteSeen>,
    pub decisions: Vec<DecisionNode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillAdvice {
    Healthy,
    NeedsAttention,
    AtRisk,
    ShouldArchive,
}

/// How a skill does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillHealth {
    pub recommendation: SkillAdvice,
    /// In English, as the agents read it.
    pub explanation: String,
    pub is_validated: bool,
    pub days_since_import: Option<i64>,
    pub in_probation: bool,
    pub probation_days_remaining: Option<i64>,
}

/// What an agent would be given for a question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillAnswer {
    pub activated_notes: Vec<NoteCalled>,
    pub relevant_decisions: Vec<DecisionNode>,
    pub context_text: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteCalled {
    pub note: NoteSeen,
    pub activation_score: f64,
    pub source: CalledBy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CalledBy {
    /// By what it says.
    Direct,
    /// By another note, that many links away.
    Propagated { via: Uuid, hops: usize },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillQuestion {
    pub query: String,
}

/// What was found among the notes of a project.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SkillsFound {
    status: String,
    pub skills_created: usize,
    pub skills_updated: usize,
}

impl SkillsFound {
    /// There were too few notes to find a group in them.
    pub fn is_not_enough(&self) -> bool {
        self.status == "InsufficientData"
    }
}

// ============================================================================
// From one project to another
// ============================================================================

/// What is done when the project already has a skill of this name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnConflict {
    /// Nothing is brought.
    #[default]
    Skip,
    /// What comes is added to it.
    Merge,
    /// It goes, and what comes takes its place.
    Replace,
}

/// A file that holds a skill, for a project. The file goes as it is: the server reads it.
#[derive(Debug, Clone, Serialize)]
pub struct BringSkill {
    pub project_id: Uuid,
    pub package: serde_json::Value,
    pub conflict_strategy: OnConflict,
}

/// A skill of the catalogue, for a project.
#[derive(Debug, Clone, Serialize)]
pub struct BringPublished {
    pub project_id: Uuid,
    pub conflict_strategy: OnConflict,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SkillBrought {
    pub skill_id: Uuid,
    pub notes_created: usize,
    pub decisions_imported: usize,
}

/// What a file of a skill says of itself: what one is shown before it is brought.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SkillFile {
    /// Every file that was exported says it.
    pub schema_version: u32,
    pub metadata: FileFrom,
    pub skill: FileSkill,
    pub notes: Vec<FileNote>,
    pub decisions: Vec<serde_json::Value>,
    #[serde(default)]
    pub protocols: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FileFrom {
    pub source_project: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FileSkill {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FileNote {
    pub note_type: String,
    pub content: String,
}

/// A skill that a project shows to the others.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublishedSeen {
    pub id: Uuid,
    pub name: String,
    pub description: String,
    pub tags: Vec<String>,
    /// From 0 to 1.
    pub trust_score: f64,
    pub source_project_name: String,
    pub published_at: DateTime<Utc>,
    pub note_count: usize,
    pub protocol_count: usize,
    pub import_count: i64,
    /// Of another server.
    #[serde(default)]
    pub is_remote: bool,
}

/// The same, with what it brings.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PublishedWhole {
    pub package: SkillFile,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn those_that_serve_come_first_and_what_is_over_goes_nowhere() {
        use SkillStatus::*;
        let ranks = SkillStatus::ALL.map(SkillStatus::rank);
        assert_eq!(ranks, [0, 1, 2, 3, 4]);
        assert!(Active.rank() < Archived.rank());
        let from_there = SkillStatus::ALL.map(|to| Archived.can_transition_to(to));
        assert_eq!(from_there, [false, false, false, false, true]);
        for status in SkillStatus::ALL {
            assert_eq!(status.to_string().parse(), Ok(status));
        }
    }

    #[test]
    fn what_does_not_change_is_not_told() {
        let change = SkillChange {
            description: Some(String::new()),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_string(&change).unwrap(),
            r#"{"description":""}"#
        );
    }
}
