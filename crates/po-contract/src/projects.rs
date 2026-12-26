//! The projects: what each is, its objectives, its releases, and its code.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::dates::{a_date, DateChange};
use crate::double_option;
use crate::workspaces::{ProjectProfile, ProjectSeen};

/// One, with how much it holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectWhole {
    #[serde(flatten)]
    pub project: ProjectSeen,
    pub file_count: i64,
    pub plan_count: i64,
}

/// Request to create a project
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateProjectRequest {
    pub name: String,
    /// That of the name, when nothing is said.
    pub slug: Option<String>,
    /// Where its code is: a `work` project has none.
    pub root_path: Option<String>,
    pub description: Option<String>,
    /// `software` when it does not say, or `work`
    #[serde(default)]
    pub profile: Option<ProjectProfile>,
}

/// Request to update a project: what it does not say stays
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateProjectRequest {
    pub name: Option<String>,
    /// `null` for none.
    #[serde(
        default,
        deserialize_with = "double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub description: Option<Option<String>>,
    /// Empty for none.
    pub root_path: Option<String>,
    pub profile: Option<ProjectProfile>,
}

/// Request to add a project to a workspace
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddProjectRequest {
    pub project_id: String,
}

// ============================================================================
// Its code
// ============================================================================

/// What came of reading its code: it was read, or it still is when nobody waits for it any more.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Synced {
    Read(SyncResponse),
    GoesOn { status: String, reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncResponse {
    pub files_synced: usize,
    pub files_skipped: usize,
    pub files_deleted: usize,
    pub symbols_deleted: usize,
    pub errors: usize,
    /// Set when there was nothing to read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchStatus {
    pub running: bool,
    /// Their real paths.
    pub watched_paths: Vec<String>,
    /// A client knows a project by its id here: the real path of a directory is not the one that the project says when a
    /// link leads to it.
    pub watched_projects: Vec<WatchedProject>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchedProject {
    pub project_id: Uuid,
    pub slug: String,
    pub path: String,
}

/// Watch request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchRequest {
    /// A directory: that of the project when it does not say
    pub path: Option<String>,
    /// The project that it is in: none for code of no project
    pub project_id: Option<String>,
}

/// What is known of it, in numbers: a part of `/api/projects/{slug}/intelligence/summary`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnownOfIt {
    pub code: CodeKnown,
    pub knowledge: KnowledgeKept,
    pub neural: NeuronsKept,
    pub skills: SkillsKept,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeKnown {
    pub files: i64,
    pub functions: i64,
    /// Files that nothing is linked to.
    pub orphans: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeKept {
    pub notes: i64,
    pub decisions: i64,
    pub stale_count: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuronsKept {
    pub active_synapses: i64,
    pub avg_energy: f64,
    pub dead_notes_count: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillsKept {
    pub total: i64,
    pub active: i64,
    pub emerging: i64,
}

// ============================================================================
// What it goes toward
// ============================================================================

/// Status of a milestone
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MilestoneStatus {
    Planned,
    Open,
    InProgress,
    Completed,
    Closed,
}

impl MilestoneStatus {
    pub const ALL: [Self; 5] = [
        Self::Planned,
        Self::Open,
        Self::InProgress,
        Self::Completed,
        Self::Closed,
    ];

    /// Nobody has to come back to it.
    pub fn is_over(&self) -> bool {
        matches!(self, Self::Completed | Self::Closed)
    }
}

impl fmt::Display for MilestoneStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Planned => "planned",
            Self::Open => "open",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Closed => "closed",
        })
    }
}

impl FromStr for MilestoneStatus {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let known = Self::ALL.into_iter().find(|it| it.to_string() == name);
        known.ok_or_else(|| format!("unknown milestone status {name:?}"))
    }
}

/// An objective of a project, as the screens show it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilestoneSeen {
    pub id: Uuid,
    pub title: String,
    pub description: Option<String>,
    pub status: MilestoneStatus,
    pub target_date: Option<DateTime<Utc>>,
    pub closed_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub project_id: Uuid,
}

/// Request to create a milestone
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateMilestoneRequest {
    pub title: String,
    pub description: Option<String>,
    #[serde(default, deserialize_with = "a_date")]
    pub target_date: Option<DateTime<Utc>>,
}

/// Request to update a milestone
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateMilestoneRequest {
    pub status: Option<MilestoneStatus>,
    #[serde(default, skip_serializing_if = "DateChange::is_left")]
    pub target_date: DateChange,
    #[serde(default, skip_serializing_if = "DateChange::is_left")]
    pub closed_at: DateChange,
    pub title: Option<String>,
    pub description: Option<String>,
}

/// Status of a release
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseStatus {
    Planned,
    InProgress,
    Released,
    Cancelled,
}

impl ReleaseStatus {
    pub const ALL: [Self; 4] = [
        Self::Planned,
        Self::InProgress,
        Self::Released,
        Self::Cancelled,
    ];

    /// Nobody has to come back to it.
    pub fn is_over(&self) -> bool {
        matches!(self, Self::Released | Self::Cancelled)
    }
}

impl fmt::Display for ReleaseStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Planned => "planned",
            Self::InProgress => "in_progress",
            Self::Released => "released",
            Self::Cancelled => "cancelled",
        })
    }
}

/// A version of a project, as the screens show it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseSeen {
    pub id: Uuid,
    pub version: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub status: ReleaseStatus,
    pub target_date: Option<DateTime<Utc>>,
    pub released_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
}

/// Request to create a release
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateReleaseRequest {
    pub version: String,
    pub title: Option<String>,
    pub description: Option<String>,
    #[serde(default, deserialize_with = "a_date")]
    pub target_date: Option<DateTime<Utc>>,
}

/// Request to update a release
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateReleaseRequest {
    pub status: Option<ReleaseStatus>,
    #[serde(default, skip_serializing_if = "DateChange::is_left")]
    pub target_date: DateChange,
    #[serde(default, skip_serializing_if = "DateChange::is_left")]
    pub released_at: DateChange,
    pub title: Option<String>,
    pub description: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_status_is_written_as_it_is_said() {
        for status in MilestoneStatus::ALL {
            assert_eq!(status.to_string().parse(), Ok(status.clone()));
            let wire = serde_json::to_string(&status).unwrap();
            assert_eq!(wire, format!("\"{status}\""));
        }
        for status in ReleaseStatus::ALL {
            let wire = serde_json::to_string(&status).unwrap();
            assert_eq!(wire, format!("\"{status}\""));
        }
    }

    #[test]
    fn a_description_is_left_or_taken_away() {
        let left = UpdateProjectRequest::default();
        let left = serde_json::to_value(left).unwrap();
        assert!(left.get("description").is_none());
        let taken: UpdateProjectRequest = serde_json::from_str(r#"{"description": null}"#).unwrap();
        assert_eq!(taken.description, Some(None));
    }

    #[test]
    fn code_that_is_still_read_is_not_code_that_was() {
        let goes_on = r#"{"status": "running", "reason": "it is long"}"#;
        let goes_on: Synced = serde_json::from_str(goes_on).unwrap();
        assert!(matches!(goes_on, Synced::GoesOn { .. }));
    }
}
