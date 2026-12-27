//! Small, typed projections of existing This domains. Omit configuration,
//! provider credentials, raw tool arguments and user data that is not shown.
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Architecture {
    pub total_files: usize,
    pub total_orphan_files: usize,
    pub languages: Vec<Language>,
    pub modules: Vec<Module>,
    pub orphan_files: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Language {
    pub language: String,
    pub file_count: usize,
    pub function_count: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Module {
    pub path: String,
    pub files: usize,
    pub functions: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CodeMatches {
    pub hits: Vec<CodeHit>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CodeHit {
    pub document: CodeFile,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CodeFile {
    pub path: String,
    pub language: String,
    pub symbols: Vec<String>,
    pub signatures: Vec<String>,
    pub project_slug: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Run {
    pub run_id: Uuid,
    pub plan_id: Uuid,
    #[serde(default)]
    pub plan_title: String,
    pub total_tasks: usize,
    pub completed_tasks: Vec<Uuid>,
    pub failed_tasks: Vec<Uuid>,
    pub status: String,
    pub started_at: DateTime<Utc>,
    pub current_task_title: Option<String>,
    /// Earlier histories have no persisted limits.
    #[serde(default)]
    pub limits: Option<RunLimits>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RunLimits {
    pub budget: RunBudget,
    pub session_max_tokens: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RunBudget {
    pub max_cost_usd: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MatrixEntry {
    pub environment: Environment,
    pub latest_deployment: Option<Deployment>,
    pub recent_statuses: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Environment {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub kind: String,
    pub description: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Deployment {
    pub id: Uuid,
    pub environment_id: Uuid,
    pub notes: Option<String>,
    pub version: Option<String>,
    pub status: String,
    pub started_at: DateTime<Utc>,
    pub commit_sha: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Trigger {
    pub id: Uuid,
    pub name: String,
    pub enabled: bool,
    pub project_scope: Option<Uuid>,
    pub protocol_id: Uuid,
    pub entity_type_pattern: Option<String>,
    pub action_pattern: Option<String>,
    pub cooldown_secs: u32,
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
    pub started_at: Option<String>,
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
