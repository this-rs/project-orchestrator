//! Where each project runs, and what was put there.

use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// A place where a project runs, what was put there last, and how the last ones went, the latest first.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct MatrixEntry {
    pub environment: Environment,
    pub latest_deployment: Option<Deployment>,
    pub recent_statuses: Vec<DeploymentStatus>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Environment {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub kind: EnvironmentKind,
    pub url: Option<String>,
    pub description: Option<String>,
    /// JSON, as it was written: the machine, the region, what runs it.
    pub config: Option<String>,
}

/// From where one tries to where people are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentKind {
    Dev,
    Staging,
    Production,
    Other,
}

impl EnvironmentKind {
    pub const ALL: [Self; 4] = [Self::Dev, Self::Staging, Self::Production, Self::Other];
}

impl fmt::Display for EnvironmentKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Dev => "dev",
            Self::Staging => "staging",
            Self::Production => "production",
            Self::Other => "other",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Deployment {
    pub id: Uuid,
    pub version: Option<String>,
    pub commit_sha: Option<String>,
    pub status: DeploymentStatus,
    pub notes: Option<String>,
    pub created_by: String,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeploymentStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
    RolledBack,
}

impl DeploymentStatus {
    pub const ALL: [Self; 5] = [
        Self::Pending,
        Self::Running,
        Self::Succeeded,
        Self::Failed,
        Self::RolledBack,
    ];

    /// Somebody will still say how it went.
    pub fn is_open(self) -> bool {
        matches!(self, Self::Pending | Self::Running)
    }
}

impl fmt::Display for DeploymentStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::RolledBack => "rolled_back",
        })
    }
}

/// What one writes of an environment: a word that is empty is taken away.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WrittenEnvironment {
    pub name: String,
    pub kind: EnvironmentKind,
    pub url: String,
    pub description: String,
    pub config: String,
}

/// What was put somewhere, and how it went.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NewDeployment {
    pub status: DeploymentStatus,
    pub created_by: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_sha: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// How one that was open went.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Settled {
    pub status: DeploymentStatus,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_on_the_wire_is_the_one_that_is_read() {
        for status in DeploymentStatus::ALL {
            assert_eq!(serde_json::to_value(status).unwrap(), status.to_string());
        }
        for kind in EnvironmentKind::ALL {
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.to_string());
        }
    }
}
