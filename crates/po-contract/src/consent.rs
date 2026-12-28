//! Whether something may leave its project.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// How the project handles sharing of knowledge artifacts.
///
/// Controls the default behavior for notes/decisions in the distillation
/// pipeline. Stored on `ProjectNode.sharing_policy`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SharingPolicy {
    /// Global sharing mode: manual (human approves each), suggest (AI suggests,
    /// human confirms), auto (AI decides based on score thresholds).
    #[serde(default)]
    pub mode: SharingMode,
    /// Per-type overrides: key = note_type (e.g. "guideline", "gotcha"),
    /// value = action (auto/never/review).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub type_overrides: HashMap<String, SharingAction>,
    /// Whether the L3 scan is enabled at write time (always true, non-overridable).
    #[serde(default = "default_true")]
    pub l3_scan_enabled: bool,
    /// Minimum shareability score (0.0-1.0) for auto mode.
    #[serde(default = "default_min_score")]
    pub min_shareability_score: f64,
    /// Whether sharing is globally enabled for this project.
    /// Fresh install = false (opt-in strict, GDPR Art. 25).
    #[serde(default)]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

fn default_min_score() -> f64 {
    0.7
}

impl Default for SharingPolicy {
    fn default() -> Self {
        Self {
            mode: SharingMode::Manual,
            type_overrides: HashMap::new(),
            l3_scan_enabled: true,
            min_shareability_score: 0.7,
            enabled: false, // opt-in by default
        }
    }
}

/// Global sharing mode for a project.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharingMode {
    /// Human must approve every sharing action.
    #[default]
    Manual,
    /// AI suggests, human confirms.
    Suggest,
    /// AI decides automatically based on score thresholds.
    Auto,
}

/// Per-type sharing action override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharingAction {
    /// Automatically shared if score >= threshold.
    Auto,
    /// Never shared regardless of score.
    Never,
    /// Always requires human review.
    Review,
}

/// Consent status for an individual artifact (note or decision).
///
/// Stored on `NoteNode.sharing_consent`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharingConsent {
    /// No consent decision has been made yet (default).
    #[default]
    NotSet,
    /// User explicitly allowed sharing of this artifact.
    ExplicitAllow,
    /// User explicitly denied sharing of this artifact.
    ExplicitDeny,
    /// Consent was automatically granted by policy (auto mode + score above threshold).
    PolicyAuto,
}

impl SharingConsent {
    /// Stable storage form (same string as the serde representation; what
    /// `n.sharing_consent` / `d.sharing_consent` hold in Neo4j).
    pub fn as_db_str(&self) -> &'static str {
        match self {
            Self::NotSet => "not_set",
            Self::ExplicitAllow => "explicit_allow",
            Self::ExplicitDeny => "explicit_deny",
            Self::PolicyAuto => "policy_auto",
        }
    }

    /// Parse the storage form. An absent or unknown value is `NotSet`
    /// (existing nodes have no property: they stay `NotSet`, never rewritten).
    pub fn from_db_str(s: &str) -> Self {
        match s {
            "explicit_allow" => Self::ExplicitAllow,
            "explicit_deny" => Self::ExplicitDeny,
            "policy_auto" => Self::PolicyAuto,
            _ => Self::NotSet,
        }
    }
}
