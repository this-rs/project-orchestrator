//! The objectives: what a project goes toward, or a whole workspace. The server calls them milestones.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::dates::{a_date, DateChange};
use crate::plans::{PlanStatus, TasksDone};
use crate::tasks::TaskStatus;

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

/// One, as the screens show it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveSeen {
    pub id: Uuid,
    pub title: String,
    pub description: Option<String>,
    pub status: MilestoneStatus,
    pub target_date: Option<DateTime<Utc>>,
    pub closed_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    /// The project it is of: none when it is of the whole workspace.
    #[serde(default)]
    pub project_id: Option<Uuid>,
    /// Those of a workspace have some.
    #[serde(default)]
    pub tags: Vec<String>,
}

impl ObjectiveSeen {
    /// What comes first: what goes on, by its date, then what has none, then what is over, the last first.
    pub fn place(&self) -> impl Ord {
        let over = self.status.is_over();
        let when = match over {
            true => -self.closed_at.map_or(i64::MIN + 1, |at| at.timestamp()),
            false => self.target_date.map_or(i64::MAX, |at| at.timestamp()),
        };
        (over, when, self.created_at, self.id)
    }
}

/// Whose objectives one looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectivesOf {
    Workspace,
    Projects,
}

/// One of a project, with what it holds: a part of `/api/milestones/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveOfProject {
    pub milestone: ObjectiveSeen,
    pub plans: Vec<PlanToward>,
    pub progress: TasksDone,
}

/// One of a workspace, with what it holds: a part of `/api/workspace-milestones/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveOfWorkspace {
    #[serde(flatten)]
    pub milestone: ObjectiveSeen,
    pub plans: Vec<PlanToward>,
    pub progress: TasksDone,
}

/// A plan of an objective, with those of its tasks that count in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanToward {
    pub id: Uuid,
    pub title: String,
    pub status: Option<PlanStatus>,
    /// All its tasks count, those to come too. Otherwise they were put in the objective one by one.
    pub linked: bool,
    pub tasks: Vec<TaskToward>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskToward {
    pub id: Uuid,
    pub status: TaskStatus,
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

/// Request to create an objective of a workspace
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateWorkspaceMilestoneRequest {
    pub title: String,
    pub description: Option<String>,
    #[serde(default, deserialize_with = "a_date")]
    pub target_date: Option<DateTime<Utc>>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Request to link a plan to an objective
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddPlanRequest {
    pub plan_id: String,
}

/// Request to put a task in an objective by itself, whatever its plan is linked to
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddTaskRequest {
    pub task_id: String,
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
    }

    #[test]
    fn what_goes_on_comes_first_by_its_date_and_what_is_over_last() {
        let one = |title: &str, status: MilestoneStatus, when: Option<&str>| {
            let when = when.map(|day| format!("{day}T00:00:00Z").parse().unwrap());
            let over = status.is_over();
            ObjectiveSeen {
                id: Uuid::nil(),
                title: title.into(),
                description: None,
                status,
                target_date: when.filter(|_| !over),
                closed_at: when.filter(|_| over),
                created_at: DateTime::UNIX_EPOCH,
                project_id: None,
                tags: Vec::new(),
            }
        };
        use MilestoneStatus::{Closed, Completed, InProgress, Open};
        let mut all = [
            one("ended, nobody knows when", Closed, None),
            one("done long ago", Completed, Some("2025-01-02")),
            one("done", Completed, Some("2026-01-02")),
            one("some day", Open, None),
            one("later", Open, Some("2027-02-01")),
            one("soon", InProgress, Some("2027-01-01")),
        ];
        all.sort_by_key(ObjectiveSeen::place);
        let order = all.each_ref().map(|it| &*it.title);
        let (ago, unknown) = ("done long ago", "ended, nobody knows when");
        assert_eq!(order, ["soon", "later", "some day", "done", ago, unknown]);
    }
}
