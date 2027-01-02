//! Whether something may leave its project.

use serde::{Deserialize, Serialize};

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
