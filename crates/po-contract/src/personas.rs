//! A persona: what an agent knows and how it works, when it is that one.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::catalog::Heading;

/// Origin of a persona: how it was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonaOrigin {
    /// Created automatically from graph analysis (communities, call graph, etc.)
    AutoBuild,
    /// Created manually by the user or agent
    #[default]
    Manual,
    /// Imported from another project via PersonaPackage
    Imported,
}

impl fmt::Display for PersonaOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::AutoBuild => "auto_build",
            Self::Manual => "manual",
            Self::Imported => "imported",
        })
    }
}

impl FromStr for PersonaOrigin {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto_build" => Ok(Self::AutoBuild),
            "manual" => Ok(Self::Manual),
            "imported" => Ok(Self::Imported),
            _ => Err(format!("Unknown PersonaOrigin: {s}")),
        }
    }
}

/// Status of a persona lifecycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonaStatus {
    /// Recently used, ready for activation
    Active,
    /// Not used recently, still available
    Dormant,
    /// Newly created, accumulating knowledge
    #[default]
    Emerging,
    /// Archived, no longer available for activation
    Archived,
}

impl PersonaStatus {
    /// Those that serve first, those that are over last: the order of a list by status.
    pub const ALL: [Self; 4] = [Self::Active, Self::Emerging, Self::Dormant, Self::Archived];

    /// Where it stands in [`Self::ALL`].
    pub fn rank(self) -> usize {
        let is_it = |it: &Self| *it == self;
        Self::ALL.iter().position(is_it).unwrap_or(Self::ALL.len())
    }
}

impl fmt::Display for PersonaStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Active => "active",
            Self::Dormant => "dormant",
            Self::Emerging => "emerging",
            Self::Archived => "archived",
        })
    }
}

impl FromStr for PersonaStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "active" => Ok(Self::Active),
            "dormant" => Ok(Self::Dormant),
            "emerging" => Ok(Self::Emerging),
            "archived" => Ok(Self::Archived),
            _ => Err(format!("Unknown PersonaStatus: {s}")),
        }
    }
}

/// How much a persona knows, in a list of them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Knows {
    pub files: usize,
    /// The paths of those that it knows best: three at the most.
    pub first_files: Vec<String>,
    pub skills: usize,
}

/// A persona, as the screens read it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaSeen {
    /// Of no project, it is of all of them.
    #[serde(flatten)]
    pub heading: Heading,
    pub status: PersonaStatus,
    pub origin: PersonaOrigin,
    /// `simple`, `complex` or `creative`: how its tasks are taken when nobody says.
    pub complexity_default: Option<String>,
    pub timeout_secs: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub model_preference: Option<String>,
    /// What it is told besides the rest, in Markdown.
    pub system_prompt_override: Option<String>,
    /// From 0, asleep, to 1.
    pub energy: f64,
    /// How much what it knows holds together, from 0 to 1.
    pub cohesion: f64,
    pub activation_count: i64,
    /// How many of its tasks went well, from 0 to 1.
    pub success_rate: f64,
    pub avg_duration_secs: f64,
    pub last_activated: Option<DateTime<Utc>>,
    /// In a list that was asked `with=knows`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knows: Option<Knows>,
}

/// `POST /api/personas`: one that a person writes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaWritten {
    pub project_id: Option<Uuid>,
    pub name: String,
    pub description: String,
}

/// `POST /api/personas/auto-build`: one that begins with what a part of the code is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaFromCode {
    pub project_id: Uuid,
    pub name: String,
    pub description: String,
    /// A function: it, and those that it calls, `depth` calls away.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_function: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<usize>,
    /// The files whose path has all that is between the `*`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_pattern: Option<String>,
    /// The files that the analysis of the code put together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub community_id: Option<i64>,
}

/// Files that go together, and that no persona is for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaProposed {
    pub community_id: i64,
    pub suggested_name: String,
    pub file_count: usize,
    pub sample_files: Vec<String>,
    /// From 0 to 1.
    pub confidence: f64,
}

/// `POST /api/personas/detect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonasProposed {
    pub proposals: Vec<PersonaProposed>,
}

/// `PUT /api/personas/{persona_id}`: what is told changes, the rest stays. How it works is told `null` to go back to what is
/// usual.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PersonaChange {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<PersonaStatus>,
    #[serde(
        default,
        deserialize_with = "crate::double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub complexity_default: Option<Option<String>>,
    #[serde(
        default,
        deserialize_with = "crate::double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub timeout_secs: Option<Option<u64>>,
    #[serde(
        default,
        deserialize_with = "crate::double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_cost_usd: Option<Option<f64>>,
    #[serde(
        default,
        deserialize_with = "crate::double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub model_preference: Option<Option<String>>,
    #[serde(
        default,
        deserialize_with = "crate::double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub system_prompt_override: Option<Option<String>>,
}

/// Something that a persona is linked to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tie {
    /// A path for a file, an identifier for the rest.
    pub entity_id: String,
    /// How much it counts for it, from 0 to 1.
    pub weight: f64,
    /// How one calls it: the beginning of a note, what a decision is about, a name. None for a file and a function, that
    /// their identifiers name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The type of a note, what a decision chose, how a skill stands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// `GET /api/personas/{persona_id}/subgraph`: all that it is linked to.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Ties {
    pub files: Vec<Tie>,
    pub functions: Vec<Tie>,
    pub notes: Vec<Tie>,
    pub decisions: Vec<Tie>,
    pub skills: Vec<Tie>,
    pub protocols: Vec<Tie>,
    /// Those that it takes after, the nearest first.
    pub parents: Vec<Tie>,
    /// Those that take after it.
    #[serde(default)]
    pub children: Vec<Tie>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_taken_away_is_said_and_what_is_left_alone_is_not() {
        let change = PersonaChange {
            max_cost_usd: Some(None),
            timeout_secs: Some(Some(90)),
            ..Default::default()
        };
        let said = serde_json::to_string(&change).unwrap();
        assert_eq!(said, r#"{"timeout_secs":90,"max_cost_usd":null}"#);
        let read: PersonaChange = serde_json::from_str(&said).unwrap();
        assert_eq!(read, change);
    }
}
