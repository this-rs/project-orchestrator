//! The workspaces, and what the screens show of the projects that they hold.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// A workspace that groups related projects together
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceNode {
    pub id: Uuid,
    pub name: String,
    /// URL-safe unique identifier
    pub slug: String,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
    /// Extensible metadata as JSON
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// What kind of work a project holds.
///
/// Drives which parts of the product are relevant, not what is possible: a
/// `work` project (a marketing plan, a budget, a hiring pipeline) has plans,
/// tasks, notes and attachments like any other, but no source tree to index.
/// Stored on the node as a lowercase string; a node with no `profile` property
/// predates the field and is `software`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectProfile {
    /// A codebase: has a root path, is synced, parsed and watched.
    #[default]
    Software,
    /// Knowledge work around documents and tasks; no code to analyse.
    Work,
}

impl ProjectProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Work => "work",
        }
    }
}

impl std::str::FromStr for ProjectProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "software" => Ok(Self::Software),
            "work" => Ok(Self::Work),
            other => Err(format!(
                "unknown project profile {other:?} (expected \"software\" or \"work\")"
            )),
        }
    }
}

/// A project, as the screens read it: a part of what `/api/workspaces/{slug}/projects`
/// answers. The server checks that it can be read from the whole (`src/api/front_contract_tests.rs`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectSeen {
    pub id: Uuid,
    pub name: String,
    pub slug: String,
    #[serde(default)]
    pub profile: ProjectProfile,
    #[serde(default)]
    pub description: Option<String>,
    /// Where its code is: none, or nothing, without code.
    #[serde(default)]
    pub root_path: Option<String>,
    pub created_at: DateTime<Utc>,
    /// When its code was read last.
    #[serde(default)]
    pub last_synced: Option<DateTime<Utc>>,
}
