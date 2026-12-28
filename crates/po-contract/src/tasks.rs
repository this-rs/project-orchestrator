//! The tasks of the plans, and their steps.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::conversations::SessionSeen;
use crate::decisions::DecisionNode;

/// Status of a task
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    InProgress,
    Blocked,
    Completed,
    Failed,
    /// Work that was under way when whatever was driving it disappeared (the server stopped, a
    /// session ended). Neither `Pending` (the information that something was started would be
    /// lost) nor `Failed` (nothing failed). Never picked up by the scheduler on its own and never
    /// counted as done for the tasks that depend on it: it waits for somebody to resume it.
    Interrupted,
}

impl TaskStatus {
    pub const ALL: [Self; 6] = [
        Self::Pending,
        Self::InProgress,
        Self::Blocked,
        Self::Completed,
        Self::Failed,
        Self::Interrupted,
    ];
}

impl fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Blocked => "blocked",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        })
    }
}

impl FromStr for TaskStatus {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let known = Self::ALL.into_iter().find(|it| it.to_string() == name);
        known.ok_or_else(|| format!("unknown task status {name:?}"))
    }
}

/// Status of a step
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pending,
    InProgress,
    Completed,
    Skipped,
}

impl StepStatus {
    pub const ALL: [Self; 4] = [
        Self::Pending,
        Self::InProgress,
        Self::Completed,
        Self::Skipped,
    ];

    /// Nobody has to come back to it.
    pub fn is_over(&self) -> bool {
        matches!(self, Self::Completed | Self::Skipped)
    }
}

impl fmt::Display for StepStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Skipped => "skipped",
        })
    }
}

// ============================================================================
// What is read
// ============================================================================

/// A task, as the screens show it: a part of what the server says of one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskSeen {
    pub id: Uuid,
    pub title: Option<String>,
    pub description: String,
    pub status: TaskStatus,
    pub assigned_to: Option<String>,
    #[serde(default)]
    pub interrupted_reason: Option<String>,
    /// The higher, the more it matters.
    pub priority: Option<i32>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    #[serde(default)]
    pub affected_files: Vec<String>,
    pub estimated_complexity: Option<u32>,
    pub actual_complexity: Option<u32>,
    pub due_date: Option<NaiveDate>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
    pub started_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
    /// The model that it is done with, when it is not that of its plan. Said of one alone.
    #[serde(default)]
    pub model_alias: Option<String>,
}

/// One of a list, with its plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskListed {
    #[serde(flatten)]
    pub task: TaskSeen,
    pub plan_id: Uuid,
    pub plan_title: String,
}

/// A step of a task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepSeen {
    pub id: Uuid,
    pub order: u32,
    pub description: String,
    pub status: StepStatus,
    /// How one knows that it is done.
    pub verification: Option<String>,
    pub completed_at: Option<DateTime<Utc>>,
}

/// One, with what goes with it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskWhole {
    pub task: TaskSeen,
    pub steps: Vec<StepSeen>,
    pub decisions: Vec<DecisionNode>,
    /// The tasks that it waits for, or waited for.
    pub depends_on: Vec<Uuid>,
}

/// Where a task is: its plan, and the project of its plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskPlace {
    pub task_id: Uuid,
    pub plan_id: Uuid,
    pub plan_title: String,
    pub project: Option<ProjectNamed>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectNamed {
    pub id: Uuid,
    pub name: String,
    pub slug: String,
}

/// Explicit task-level execution target. None inherits the plan's default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskExecutionProject {
    pub project_id: Option<Uuid>,
    pub effective_project_id: Option<Uuid>,
    pub projects: Vec<crate::plans::PlanProject>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetTaskExecutionProjectRequest {
    pub project_id: Uuid,
}

/// A commit that is linked to a task, or to a plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitSeen {
    pub hash: String,
    pub message: String,
    pub author: String,
    pub timestamp: DateTime<Utc>,
}

/// A conversation that worked on a task, and how one knows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkedOn {
    pub session: SessionSeen,
    pub source: String,
}

/// A name for a model, that a task can be done with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelAlias {
    pub alias: String,
}

// ============================================================================
// What is written
// ============================================================================

/// Request to update a task
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateTaskRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub status: Option<TaskStatus>,
    #[serde(default)]
    pub assigned_to: Option<String>,
    #[serde(default)]
    pub priority: Option<i32>,
    #[serde(default)]
    pub tags: Option<Vec<String>>,
    #[serde(default)]
    pub acceptance_criteria: Option<Vec<String>>,
    #[serde(default)]
    pub affected_files: Option<Vec<String>>,
    #[serde(default)]
    pub actual_complexity: Option<u32>,
    #[serde(default)]
    pub estimated_complexity: Option<u32>,
    #[serde(default)]
    pub due_date: Option<NaiveDate>,
    #[serde(default)]
    pub estimated_minutes: Option<u32>,
    /// Optional session_id for auto-linking: when status changes to in_progress,
    /// creates ASSOCIATED_WITH between this session and the task + its parent plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Model alias of the task (A16 level "task"); empty clears it. Kept in the
    /// provider settings store, not on the task node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_alias: Option<String>,
}

/// Request to add a step to a task
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddStepRequest {
    pub description: String,
    pub verification: Option<String>,
}

/// Request to update a step
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateStepRequest {
    pub description: Option<String>,
    pub status: Option<StepStatus>,
    pub verification: Option<String>,
}

/// Request to add dependencies to a task
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddDependenciesRequest {
    pub depends_on: Vec<Uuid>,
}

/// Request to link a commit to a task, or to a plan
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkCommitRequest {
    pub commit_hash: String,
}

/// Request to record a decision
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateDecisionRequest {
    pub description: String,
    pub rationale: String,
    pub alternatives: Option<Vec<String>>,
    pub chosen_option: Option<String>,
    /// Optional protocol run ID for PRODUCED_DURING relation
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<Uuid>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_status_is_read_as_it_is_written() {
        for status in TaskStatus::ALL {
            assert_eq!(status.to_string().parse(), Ok(status.clone()));
            let wire = serde_json::to_string(&status).unwrap();
            assert_eq!(wire, format!("\"{status}\""));
        }
        assert!("whim".parse::<TaskStatus>().is_err());
    }
}
