//! The runs of a plan, as their screen reads and starts them: which tasks go together, who does each, and what it costs.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::tasks::TaskStatus;

/// A run: `GET /api/plans/{id}/runs`, the last one first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanRunSeen {
    pub run_id: Uuid,
    pub plan_id: Uuid,
    /// What its plan is called, in the list of every run: `GET /api/runs`. Empty: that plan is gone.
    #[serde(default)]
    pub plan_title: String,
    pub total_tasks: usize,
    /// From 1; 0: no wave has begun.
    pub current_wave: usize,
    pub completed_tasks: Vec<Uuid>,
    pub failed_tasks: Vec<Uuid>,
    #[serde(default)]
    pub git_branch: String,
    pub started_at: DateTime<Utc>,
    #[serde(default)]
    pub completed_at: Option<DateTime<Utc>>,
    /// `running`, `completed`, `completed_with_errors`, `failed`, `cancelled`, `budget_exceeded`, `interrupted`.
    pub status: String,
    /// What was spent, in USD.
    pub cost_usd: f64,
    /// What it would have cost where one pays otherwise: it is not spent.
    #[serde(default)]
    pub notional_usd: f64,
    #[serde(default)]
    pub tokens_used: u64,
    /// How many times nobody said the price.
    #[serde(default)]
    pub unknown_cost_attempts: u32,
    /// `"manual"`, or what started it with what is known of it: `{"chat": {"session_id": …}}`.
    #[serde(default)]
    pub triggered_by: Value,
    /// Where its assistants work.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Why each task failed, by task: one that could not even start has no assistant to tell it.
    #[serde(default)]
    pub failures: HashMap<Uuid, String>,
    /// Why the run itself could not go on, when it is no task's doing.
    #[serde(default)]
    pub stopped_because: Option<String>,
}

impl PlanRunSeen {
    pub fn is_running(&self) -> bool {
        self.status == "running"
    }

    /// `manual`, `chat`, `schedule`, `webhook`, `event`, or a word that is newer than this version.
    pub fn started_by(&self) -> &str {
        let named = || self.triggered_by.as_object()?.keys().next();
        let word = self.triggered_by.as_str();
        word.or_else(|| named().map(String::as_str))
            .unwrap_or_default()
    }

    /// The conversation where somebody asked for it.
    pub fn asked_in(&self) -> Option<Uuid> {
        let session = self.triggered_by.pointer("/chat/session_id")?;
        session.as_str()?.parse().ok()
    }
}

/// The one that is under way on this server, if it is of this plan: `GET /api/plans/{id}/run/status`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct RunNow {
    pub running: bool,
    pub run_id: Option<Uuid>,
    pub current_wave: Option<usize>,
    pub active_agents: Vec<AgentNow>,
    pub tasks_completed: usize,
    pub cost_usd: f64,
    /// In USD: it stops when it is spent.
    pub max_cost_usd: f64,
    pub notional_usd: f64,
    pub tokens_used: u64,
    pub max_tokens: Option<u64>,
}

/// An assistant at work, and its task.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct AgentNow {
    pub task_id: Uuid,
    pub task_title: String,
    pub session_id: Option<Uuid>,
    pub elapsed_secs: f64,
    pub cost_usd: f64,
    /// `spawning`, `running`, `verifying`, `completed`, `failed`.
    pub status: String,
}

/// The order of a plan: `GET /api/plans/{id}/waves`. The tasks of a wave are done at the same time.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Waves {
    pub waves: Vec<WaveSeen>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct WaveSeen {
    /// From 1.
    pub wave_number: usize,
    pub tasks: Vec<WaveTask>,
    /// Its tasks could be done with others, but they change the same files.
    #[serde(default)]
    pub split_from_conflicts: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct WaveTask {
    pub id: Uuid,
    pub title: Option<String>,
    pub status: TaskStatus,
}

/// Starts a plan: `POST /api/plans/{id}/run`. What is not said is the server's to choose.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StartRun {
    /// `.`: where the project of the plan is.
    pub cwd: &'static str,
    pub triggered_by: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl Default for StartRun {
    fn default() -> Self {
        Self {
            cwd: ".",
            triggered_by: "manual",
            max_cost_usd: None,
            max_tokens: None,
            provider: None,
            model: None,
        }
    }
}

/// `PATCH /api/plans/{id}/run/budget`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Budget {
    pub max_cost_usd: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(triggered_by: Value) -> PlanRunSeen {
        let run = json!({"run_id": Uuid::nil(), "plan_id": Uuid::nil(), "total_tasks": 1, "current_wave": 0,
            "completed_tasks": [], "failed_tasks": [], "started_at": "2026-12-28T10:00:00Z", "status": "running",
            "cost_usd": 0.0, "triggered_by": triggered_by});
        serde_json::from_value(run).unwrap()
    }

    #[test]
    fn who_started_a_run_is_read_in_all_its_forms() {
        let session = Uuid::from_u128(7);
        for (said, by, asked) in [
            (json!("manual"), "manual", None),
            (
                json!({"chat": {"session_id": session}}),
                "chat",
                Some(session),
            ),
            (json!({"chat": {"session_id": null}}), "chat", None),
            (
                json!({"schedule": {"trigger_id": Uuid::nil()}}),
                "schedule",
                None,
            ),
            (json!({"tomorrow": {}}), "tomorrow", None),
            (Value::Null, "", None),
        ] {
            let run = run(said);
            assert_eq!((run.started_by(), run.asked_in()), (by, asked));
        }
    }

    #[test]
    fn what_is_not_chosen_is_not_said() {
        let said = serde_json::to_value(StartRun::default()).unwrap();
        assert_eq!(said, json!({"cwd": ".", "triggered_by": "manual"}));
    }
}
