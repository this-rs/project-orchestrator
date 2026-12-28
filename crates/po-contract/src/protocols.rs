//! A protocol: the states that a work goes through and how it goes from one to the next; and its runs.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::catalog::{Heading, NewInProject};

/// Category of a Protocol.
///
/// Protocols are classified by their origin and trigger behavior:
/// - **System**: Auto-triggered by PO for self-maintenance (inference, health checks)
/// - **Business**: Created and piloted by the agent for user-facing workflows
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolCategory {
    /// Auto-triggered by PO for self-maintenance (hidden from UI by default)
    System,
    /// Created/piloted by the agent for user-facing workflows
    #[default]
    Business,
}

impl fmt::Display for ProtocolCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::System => write!(f, "system"),
            Self::Business => write!(f, "business"),
        }
    }
}

impl FromStr for ProtocolCategory {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "system" => Ok(Self::System),
            "business" => Ok(Self::Business),
            _ => Err(format!("Unknown protocol category: {}", s)),
        }
    }
}

/// Type of a state within a protocol FSM.
///
/// Determines the behavior and role of the state:
/// - **Start**: The initial entry point (exactly one per protocol)
/// - **Intermediate**: A processing step between start and terminal
/// - **Terminal**: A final state where the protocol run ends
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum StateType {
    /// Initial entry point of the protocol
    Start,
    /// Processing step between start and terminal
    #[default]
    Intermediate,
    /// Final state where the protocol run ends
    Terminal,
    /// Generator state that dynamically creates RuntimeStates
    #[serde(rename = "generator")]
    Generator,
}

impl fmt::Display for StateType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start => write!(f, "start"),
            Self::Intermediate => write!(f, "intermediate"),
            Self::Terminal => write!(f, "terminal"),
            Self::Generator => write!(f, "generator"),
        }
    }
}

impl FromStr for StateType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "start" => Ok(Self::Start),
            "intermediate" => Ok(Self::Intermediate),
            "terminal" => Ok(Self::Terminal),
            "generator" => Ok(Self::Generator),
            _ => Err(format!("Unknown state type: {}", s)),
        }
    }
}

/// Trigger mode for automatic protocol execution.
///
/// Determines how a protocol can be started:
/// - **Manual**: Only via explicit `protocol(start_run)` — the default
/// - **Event**: Triggered automatically by system events (post_sync, post_import, etc.)
/// - **Scheduled**: Triggered on a periodic schedule (hourly, daily, weekly)
/// - **Auto**: Combines Event + Scheduled — triggered by both events and schedule
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TriggerMode {
    /// Only via explicit start_run
    #[default]
    Manual,
    /// Triggered by system events
    Event,
    /// Triggered on a periodic schedule
    Scheduled,
    /// Event + Scheduled combined
    Auto,
}

impl fmt::Display for TriggerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manual => write!(f, "manual"),
            Self::Event => write!(f, "event"),
            Self::Scheduled => write!(f, "scheduled"),
            Self::Auto => write!(f, "auto"),
        }
    }
}

impl FromStr for TriggerMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "manual" => Ok(Self::Manual),
            "event" => Ok(Self::Event),
            "scheduled" => Ok(Self::Scheduled),
            "auto" => Ok(Self::Auto),
            _ => Err(format!("Unknown trigger mode: {}", s)),
        }
    }
}

impl TriggerMode {
    /// Returns true if this mode responds to events.
    pub fn listens_to_events(&self) -> bool {
        matches!(self, Self::Event | Self::Auto)
    }

    /// Returns true if this mode responds to scheduling.
    pub fn is_scheduled(&self) -> bool {
        matches!(self, Self::Scheduled | Self::Auto)
    }
}

/// Status of a protocol execution run.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    /// The run is actively progressing through states
    #[default]
    Running,
    /// The run reached a terminal state successfully
    Completed,
    /// The run was aborted due to an error
    Failed,
    /// The run was manually cancelled
    Cancelled,
}

impl fmt::Display for RunStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Running => write!(f, "running"),
            Self::Completed => write!(f, "completed"),
            Self::Failed => write!(f, "failed"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl FromStr for RunStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "running" => Ok(Self::Running),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(format!("Unknown run status: {}", s)),
        }
    }
}

/// When a protocol starts by itself.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TriggerWhen {
    /// What happens in PO: `post_sync`, `post_plan_complete`.
    #[serde(default)]
    pub events: Vec<String>,
    /// `hourly`, `daily` or `weekly`.
    pub schedule: Option<String>,
    /// Kept as they are: nothing reads them yet.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<String>,
}

/// `PUT /api/protocols/{protocol_id}`: what is not told stays as it is.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProtocolChange {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger_mode: Option<TriggerMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger_config: Option<TriggerWhen>,
}

/// A protocol, as the screens read it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolSeen {
    /// Of no project, it is of all of them.
    #[serde(flatten)]
    pub heading: Heading,
    pub protocol_category: ProtocolCategory,
    pub trigger_mode: TriggerMode,
    pub trigger_config: Option<TriggerWhen>,
    pub skill_id: Option<Uuid>,
    pub last_triggered_at: Option<DateTime<Utc>>,
    /// In a list that was asked `with=holds`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holds: Option<Holds>,
}

/// What a protocol is made of, and how it went last, in a list of them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Holds {
    pub states: usize,
    pub transitions: usize,
    /// How many of its states are protocols themselves.
    pub sub_protocols: usize,
    pub last_run: Option<LastRun>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LastRun {
    pub id: Uuid,
    pub status: RunStatus,
    pub started_at: DateTime<Utc>,
    pub completed_at: Option<DateTime<Utc>>,
}

/// `GET /api/protocols/{protocol_id}`: with all its states and all its transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolWhole {
    #[serde(flatten)]
    pub protocol: ProtocolSeen,
    #[serde(default)]
    pub states: Vec<StateSeen>,
    #[serde(default)]
    pub transitions: Vec<TransitionSeen>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateSeen {
    pub id: Uuid,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub state_type: StateType,
    pub action: Option<String>,
    /// It is a protocol itself, and ends with it.
    #[serde(default)]
    pub sub_protocol_id: Option<Uuid>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionSeen {
    pub id: Uuid,
    pub from_state: Uuid,
    pub to_state: Uuid,
    /// What makes it go.
    pub trigger: String,
    /// What has to be true for it to go.
    pub guard: Option<String>,
}

/// A run, as the screens read it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSeen {
    pub id: Uuid,
    pub protocol_id: Uuid,
    /// In the list of every run, and in a tree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_name: Option<String>,
    pub plan_id: Option<Uuid>,
    pub task_id: Option<Uuid>,
    #[serde(default)]
    pub parent_run_id: Option<Uuid>,
    pub current_state: Uuid,
    pub states_visited: Vec<Visit>,
    pub status: RunStatus,
    pub started_at: DateTime<Utc>,
    pub completed_at: Option<DateTime<Utc>>,
    pub error: Option<String>,
    /// `manual`, `event:post_sync`, `schedule:daily`.
    pub triggered_by: String,
}

impl RunSeen {
    /// Where it is, or where it ended.
    pub fn state_name(&self) -> Option<&str> {
        let is_it = |it: &&Visit| it.state_id == self.current_state;
        let there = self.states_visited.iter().rev().find(is_it);
        there
            .or(self.states_visited.last())
            .map(|it| it.state_name.as_str())
    }
}

/// A state that a run went through.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Visit {
    pub state_id: Uuid,
    pub state_name: String,
    pub entered_at: DateTime<Utc>,
    #[serde(default)]
    pub exited_at: Option<DateTime<Utc>>,
    /// What made it come there. None for the first one.
    pub trigger: Option<String>,
}

/// `GET /api/protocols/runs/{run_id}/tree`: a run, and those that it waits for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunTree {
    #[serde(flatten)]
    pub run: RunSeen,
    pub children: Vec<RunTree>,
}

/// A protocol that one writes: some steps, one after the other. A transition refers to the states by their name; those that
/// are read refer to them by their id.
#[derive(Debug, Serialize)]
pub struct NewProtocol {
    #[serde(flatten)]
    pub protocol: NewInProject,
    pub trigger_mode: TriggerMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger_config: Option<TriggerWhen>,
    states: Vec<NewState>,
    transitions: Vec<NewTransition>,
}

#[derive(Debug, Serialize)]
struct NewState {
    name: String,
    state_type: StateType,
}

#[derive(Debug, Serialize)]
struct NewTransition {
    from_state: String,
    to_state: String,
    trigger: &'static str,
}

/// What makes a protocol that was written as steps go from one to the next.
pub const NEXT: &str = "next";

impl NewProtocol {
    /// None: there is no start and end in less than two steps, and two of the same name are one.
    pub fn of_steps(protocol: NewInProject, steps: Vec<String>) -> Option<Self> {
        let mut known = std::collections::HashSet::new();
        if steps.len() < 2 || !steps.iter().all(|step| known.insert(step)) {
            return None;
        }
        let transitions = steps.windows(2).map(|two| NewTransition {
            from_state: two[0].clone(),
            to_state: two[1].clone(),
            trigger: NEXT,
        });
        let transitions = transitions.collect();
        let last = steps.len() - 1;
        let states = steps.into_iter().enumerate().map(|(rank, name)| NewState {
            name,
            state_type: match rank {
                0 => StateType::Start,
                rank if rank == last => StateType::Terminal,
                _ => StateType::Intermediate,
            },
        });
        Some(Self {
            protocol,
            trigger_mode: TriggerMode::Manual,
            trigger_config: None,
            states: states.collect(),
            transitions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Rename;
    use serde_json::{json, to_value};

    fn written(steps: &[&str]) -> Option<NewProtocol> {
        let fields = Rename {
            name: "release".into(),
            description: "Ship".into(),
        };
        let protocol = NewInProject {
            project_id: Uuid::from_u128(11),
            fields,
        };
        let steps = steps.iter().map(|it| it.to_string()).collect();
        NewProtocol::of_steps(protocol, steps)
    }

    #[test]
    fn what_is_written_goes_from_its_first_step_to_its_last() {
        let request = to_value(written(&["build", "test", "ship"]).unwrap()).unwrap();
        assert_eq!(request["project_id"], json!(Uuid::from_u128(11)));
        assert_eq!(request["name"], "release");
        assert_eq!(request["trigger_mode"], "manual");
        assert!(request.get("trigger_config").is_none());
        let kinds = request["states"].as_array().unwrap().iter();
        let kinds: Vec<_> = kinds.map(|it| &it["state_type"]).collect();
        assert_eq!(kinds, ["start", "intermediate", "terminal"]);
        assert_eq!(
            request["transitions"],
            json!([
                {"from_state": "build", "to_state": "test", "trigger": "next"},
                {"from_state": "test", "to_state": "ship", "trigger": "next"},
            ])
        );
    }

    #[test]
    fn steps_that_make_no_way_are_refused() {
        assert!(written(&["alone"]).is_none());
        assert!(written(&["build", "test", "build"]).is_none());
    }

    #[test]
    fn only_what_changes_is_told() {
        let change = ProtocolChange {
            name: Some("ship".into()),
            ..Default::default()
        };
        assert_eq!(to_value(change).unwrap(), json!({"name": "ship"}));
    }

    #[test]
    fn a_run_is_in_the_state_that_it_entered_last() {
        let visit = |id: u128, name: &str| json!({"state_id": Uuid::from_u128(id), "state_name": name, "entered_at": "2026-12-01T00:00:00Z", "trigger": null});
        let run = |current: u128| -> RunSeen {
            serde_json::from_value(json!({
                "id": Uuid::nil(), "protocol_id": Uuid::nil(), "current_state": Uuid::from_u128(current),
                "states_visited": [visit(1, "build"), visit(2, "test")],
                "status": "running", "started_at": "2026-12-01T00:00:00Z", "triggered_by": "manual",
            }))
            .unwrap()
        };
        assert_eq!(run(1).state_name(), Some("build"));
        assert_eq!(run(2).state_name(), Some("test"));
        // It is in one that was not told: the last one that was is the nearest.
        assert_eq!(run(3).state_name(), Some("test"));
    }
}
