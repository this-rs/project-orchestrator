//! What the skills, the personas, the protocols and the feature graphs of a project have in common.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Heading {
    pub id: Uuid,
    pub project_id: Option<Uuid>,
    pub name: String,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
}

/// Editing must omit project_id. Sending null promotes a skill or protocol to global.
#[derive(Debug, Serialize)]
pub struct Rename {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Serialize)]
pub struct NewInProject {
    pub project_id: Uuid,
    #[serde(flatten)]
    pub fields: Rename,
}
