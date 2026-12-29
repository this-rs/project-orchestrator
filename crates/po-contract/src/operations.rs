//! Small, typed projections of existing This domains. Omit configuration,
//! provider credentials, raw tool arguments and user data that is not shown.
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MatrixEntry {
    pub environment: Environment,
    pub latest_deployment: Option<Deployment>,
    pub recent_statuses: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Environment {
    pub name: String,
    pub kind: String,
    pub description: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Deployment {
    pub version: Option<String>,
    pub status: String,
    pub started_at: DateTime<Utc>,
    pub commit_sha: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Sharing {
    pub policy: SharingPolicy,
    pub enabled: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Routing {
    pub enabled: bool,
    pub mode: String,
    pub collecting: bool,
    pub cpu_guard_paused: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Server {
    pub id: String,
    pub display_name: String,
    pub status: String,
    pub transport_type: String,
    pub tool_count: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Job {
    pub status: String,
    pub progress: Option<Progress>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Progress {
    pub total: usize,
    pub processed: usize,
    pub errors: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct SharingPolicy {
    pub mode: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Day {
    pub date: String,
    pub tasks: Vec<Planned>,
}

/// All that a day is made of, in order.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SetDay {
    pub date: String,
    pub ids: Vec<Uuid>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Planned {
    pub id: Uuid,
    pub order: u32,
}
