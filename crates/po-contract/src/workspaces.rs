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

/// A missing slug uses the name. Metadata defaults to JSON null on the server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateWorkspaceRequest {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slug: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub metadata: serde_json::Value,
}

/// Omit unchanged fields. An empty description explicitly removes the text.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UpdateWorkspaceRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slug: Option<String>,
}

/// The slug that a name gives: it may not be one (the server checks the result).
pub fn slug_of(name: &str) -> String {
    let name = name.to_lowercase().replace(' ', "-");
    let kept = |c: &char| c.is_alphanumeric() || *c == '-';
    name.chars().filter(kept).collect()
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

/// Projection of GET /api/workspaces/{slug}/overview. A project summary
/// doesn't carry its profile. Don't infer software just because it's absent.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct WorkspaceOverview {
    pub workspace: WorkspaceNode,
    pub projects: Vec<OverviewProject>,
    pub milestones: Vec<crate::objectives::ObjectiveSeen>,
    pub resources: Vec<OverviewResource>,
    pub components: Vec<OverviewComponent>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OverviewProject {
    pub name: String,
    pub slug: String,
    pub root_path: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OverviewResource {
    pub name: String,
    pub resource_type: String,
    pub file_path: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OverviewComponent {
    pub name: String,
    pub component_type: String,
    pub description: Option<String>,
}
