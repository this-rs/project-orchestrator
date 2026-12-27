//! The plans: what they are for, what they are held to, and how far they are.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::tasks::{AddStepRequest, TaskStatus, TaskWhole};

/// Status of a plan
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    Draft,
    Approved,
    InProgress,
    Completed,
    Cancelled,
}

impl PlanStatus {
    pub const ALL: [Self; 5] = [
        Self::Draft,
        Self::Approved,
        Self::InProgress,
        Self::Completed,
        Self::Cancelled,
    ];

    /// Nobody has to come back to it.
    pub fn is_over(&self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled)
    }
}

impl fmt::Display for PlanStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Draft => "draft",
            Self::Approved => "approved",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        })
    }
}

/// Type of constraint
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintType {
    Performance,
    Compatibility,
    Security,
    Style,
    Testing,
    Other,
}

impl ConstraintType {
    pub const ALL: [Self; 6] = [
        Self::Performance,
        Self::Compatibility,
        Self::Security,
        Self::Style,
        Self::Testing,
        Self::Other,
    ];
}

impl fmt::Display for ConstraintType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Performance => "performance",
            Self::Compatibility => "compatibility",
            Self::Security => "security",
            Self::Style => "style",
            Self::Testing => "testing",
            Self::Other => "other",
        })
    }
}

impl FromStr for ConstraintType {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let known = Self::ALL.into_iter().find(|it| it.to_string() == name);
        known.ok_or_else(|| format!("unknown constraint type {name:?}"))
    }
}

// ============================================================================
// What is read
// ============================================================================

/// A plan, as the screens show it: a part of what the server says of one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanSeen {
    pub id: Uuid,
    pub title: String,
    pub description: String,
    pub status: PlanStatus,
    pub created_at: DateTime<Utc>,
    pub created_by: String,
    /// The higher, the more it matters.
    pub priority: i32,
    #[serde(default)]
    pub project_id: Option<Uuid>,
}

/// One of the projects linked to a plan. PlanSeen.project_id is the default
/// execution project, not the membership set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanProject {
    pub id: Uuid,
    pub slug: String,
    pub name: String,
}

/// What its tasks must respect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintSeen {
    pub id: Uuid,
    pub constraint_type: ConstraintType,
    pub description: String,
    /// What checks it: a test, a tool.
    pub enforced_by: Option<String>,
}

/// One, with all its tasks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanWhole {
    pub plan: PlanSeen,
    pub tasks: Vec<TaskWhole>,
    pub constraints: Vec<ConstraintSeen>,
}

/// The approved execution scope reviewed before an explicit plan start.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedPlan {
    pub primary_project_id: Uuid,
    pub multi_project: bool,
    pub tasks: Vec<ExpectedPlanTask>,
}

/// Include every task, even one the runner will skip. Its project is the
/// effective target, including an inherited primary project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedPlanTask {
    pub task_id: Uuid,
    pub project_id: Uuid,
    pub status: TaskStatus,
    pub depends_on: Vec<Uuid>,
}

/// How many tasks something has, and how many of them are done.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TasksDone {
    pub total: u32,
    pub completed: u32,
}

// ============================================================================
// What is written
// ============================================================================

/// Request to add a constraint to a plan
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AddConstraintRequest {
    pub constraint_type: ConstraintType,
    pub description: String,
    pub enforced_by: Option<String>,
}

/// Request to create a new plan
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreatePlanRequest {
    pub title: String,
    pub description: String,
    pub priority: Option<i32>,
    pub constraints: Option<Vec<AddConstraintRequest>>,
    /// Optional project ID to associate the plan with
    pub project_id: Option<Uuid>,
}

/// Request to update a plan (title, description, priority)
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdatePlanRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub priority: Option<i32>,
}

/// Request to update a plan: its words, its priority, where it stands
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdatePlanFullRequest {
    #[serde(flatten)]
    pub fields: UpdatePlanRequest,
    pub status: Option<PlanStatus>,
}

/// Request to say what project a plan is for
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkPlanToProjectRequest {
    pub project_id: Uuid,
}

/// Request to create a new task
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateTaskRequest {
    /// Short title for the task
    pub title: Option<String>,
    /// Detailed description of what needs to be done
    pub description: String,
    /// Priority (higher = more important)
    pub priority: Option<i32>,
    /// Labels/tags for categorization (e.g., "backend", "refactor", "bug")
    pub tags: Option<Vec<String>>,
    /// Acceptance criteria - conditions that must be met for completion
    pub acceptance_criteria: Option<Vec<String>>,
    /// Files expected to be modified
    pub affected_files: Option<Vec<String>>,
    /// Task IDs this task depends on
    pub depends_on: Option<Vec<Uuid>>,
    /// Steps/subtasks to complete this task
    pub steps: Option<Vec<AddStepRequest>>,
    /// Estimated complexity (1-10)
    pub estimated_complexity: Option<u32>,
    /// Due date (a YYYY-MM-DD calendar day).
    pub due_date: Option<NaiveDate>,
    /// Estimated duration in minutes.
    pub estimated_minutes: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_status_and_a_type_are_written_as_they_are_said() {
        for status in PlanStatus::ALL {
            let wire = serde_json::to_string(&status).unwrap();
            assert_eq!(wire, format!("\"{status}\""));
        }
        for kind in ConstraintType::ALL {
            assert_eq!(kind.to_string().parse(), Ok(kind));
            let wire = serde_json::to_string(&kind).unwrap();
            assert_eq!(wire, format!("\"{kind}\""));
        }
        assert!("whim".parse::<ConstraintType>().is_err());
    }
}
