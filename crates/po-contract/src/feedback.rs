//! What somebody thinks of a result: did it deliver?

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// What entity the feedback targets.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackTarget {
    /// A knowledge note (gotcha, guideline, pattern, etc.)
    Note,
    /// An architectural decision
    Decision,
    /// A plan
    Plan,
    /// A task within a plan
    Task,
    /// A commit
    Commit,
    /// A reasoning tree path
    ReasoningPath,
}

impl fmt::Display for FeedbackTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Note => write!(f, "note"),
            Self::Decision => write!(f, "decision"),
            Self::Plan => write!(f, "plan"),
            Self::Task => write!(f, "task"),
            Self::Commit => write!(f, "commit"),
            Self::ReasoningPath => write!(f, "reasoning_path"),
        }
    }
}

impl FromStr for FeedbackTarget {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "note" => Ok(Self::Note),
            "decision" => Ok(Self::Decision),
            "plan" => Ok(Self::Plan),
            "task" => Ok(Self::Task),
            "commit" => Ok(Self::Commit),
            "reasoning_path" => Ok(Self::ReasoningPath),
            _ => Err(format!("Unknown feedback target: {}", s)),
        }
    }
}

/// Request body for POST /api/feedback
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateFeedbackRequest {
    /// Target entity type
    pub target_type: FeedbackTarget,
    /// Target entity UUID
    pub target_id: Uuid,
    /// Score in [-1.0, +1.0]
    pub score: f64,
    /// Optional comment
    #[serde(default)]
    pub comment: Option<String>,
    /// Optional project context
    #[serde(default)]
    pub project_id: Option<Uuid>,
    /// Optional session context
    #[serde(default)]
    pub session_id: Option<Uuid>,
}

/// What people thought of the work, all together.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Judged {
    pub total_feedback_count: usize,
    #[serde(default)]
    pub avg_score: f64,
}
