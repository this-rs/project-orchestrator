//! The execution of a plan, as it goes: `GET /ws/run/{run_id}`.
//!
//! - `{type: "run_status", running, tasks_completed, tasks_total, active_sessions}`: first, and at the end.
//! - `{type: "runner_event", event}`: what the execution tells ([`RunnerEvent`]).
//! - `{type: "chat_event", task_id, session_id, event}`: what its agents say, each in the conversation of its task.
//!
//! The socket ends with the execution. One that was over already says so, and ends.

use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use axum::extract::{Path, State};
use axum::response::Response;
use futures::StreamExt;
use serde::Serialize;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio::time::{interval, Interval, MissedTickBehavior};
use uuid::Uuid;

use super::line::{frame, Opening};
use super::{listen, Source, Talks};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::chat::event_stream::Said;
use crate::chat::types::ChatEvent;
use crate::events::{CrudEvent, EntityType};
use crate::modules::code::Server;
use crate::modules::Result;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::runner::{PlanRunStatus, RunnerEvent, RunnerState, RUNNER_STATE};

/// How often the new agents are looked for: an agent has a conversation some time after its task has started.
const LOOKS: Duration = Duration::from_secs(2);

pub(super) async fn open(
    opening: Opening,
    State(state): Server,
    Path(id): Path<Uuid>,
) -> Result<Response> {
    // Before one looks at where it is: it can end meanwhile.
    let events = state.event_bus.subscribe();
    let run = where_it_is(&state, id).await?;
    let run = run.ok_or_else(|| AppError::NotFound(format!("Run {id} not found")))?;
    let mut looks = interval(LOOKS);
    looks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut execution = Execution {
        state,
        id,
        events,
        tasks: HashMap::new(),
        talks: Talks::new(),
        looks,
        says: VecDeque::new(),
        ends: Ends::NotYet,
    };
    execution.follows(&run).await;
    execution.says_where(&run);
    Ok(opening.opens(None, |line| line.tells(execution)))
}

/// In the memory of the server that drives it, else as the store has it.
async fn where_it_is(state: &OrchestratorState, id: Uuid) -> anyhow::Result<Option<RunnerState>> {
    let here = RUNNER_STATE.read().await;
    if let Some(run) = here.as_ref().filter(|run| run.run_id == id) {
        return Ok(Some(run.clone()));
    }
    drop(here);
    state.orchestrator.neo4j().get_plan_run(id).await
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Frame<'a> {
    RunStatus {
        running: bool,
        tasks_completed: usize,
        tasks_total: usize,
        active_sessions: Vec<Agent>,
    },
    RunnerEvent {
        event: &'a RunnerEvent,
    },
    ChatEvent {
        task_id: Uuid,
        session_id: &'a str,
        event: &'a ChatEvent,
    },
}

#[derive(Serialize)]
struct Agent {
    task_id: Uuid,
    task_title: String,
    session_id: Uuid,
}

fn agents(run: &RunnerState) -> impl Iterator<Item = Agent> + '_ {
    run.active_agents.iter().filter_map(|agent| {
        Some(Agent {
            task_id: agent.task_id,
            task_title: agent.task_title.clone(),
            session_id: agent.session_id?,
        })
    })
}

#[derive(PartialEq)]
enum Ends {
    NotYet,
    /// It is over, and has a moment left to tell it itself.
    Soon,
    Now,
}

struct Execution {
    state: OrchestratorState,
    id: Uuid,
    events: broadcast::Receiver<CrudEvent>,
    /// The task of each conversation that was followed.
    tasks: HashMap<String, Uuid>,
    talks: Talks,
    looks: Interval,
    says: VecDeque<String>,
    ends: Ends,
}

impl Execution {
    /// The last word of it, when it is over.
    fn says_where(&mut self, run: &RunnerState) {
        let running = run.status == PlanRunStatus::Running;
        if !running {
            self.ends = Ends::Now;
        }
        self.says.push_back(frame(&Frame::RunStatus {
            running,
            tasks_completed: run.completed_tasks.len(),
            tasks_total: run.total_tasks,
            active_sessions: agents(run).filter(|_| running).collect(),
        }));
    }

    async fn follows(&mut self, run: &RunnerState) {
        for agent in agents(run) {
            let id = agent.session_id.to_string();
            if !self.talks.contains_key(&id) {
                self.tasks.insert(id.clone(), agent.task_id);
                listen(&self.state, &mut self.talks, id).await;
            }
        }
    }

    async fn looks(&mut self) {
        let run = match where_it_is(&self.state, self.id).await {
            Ok(Some(run)) => run,
            // It was deleted: it will tell nothing more.
            Ok(None) => {
                self.ends = Ends::Now;
                return;
            }
            Err(why) => {
                tracing::warn!(run = %self.id, %why, "where an execution is could not be read");
                return;
            }
        };
        self.follows(&run).await;
        if run.status == PlanRunStatus::Running {
            return;
        }
        // It tells its end itself, just after it is over. That can be missed: the client is slow, or the server that drove it
        // stopped.
        match self.ends {
            Ends::NotYet => self.ends = Ends::Soon,
            _ => self.says_where(&run),
        }
    }

    async fn tells(&mut self, event: RunnerEvent) {
        self.says
            .push_back(frame(&Frame::RunnerEvent { event: &event }));
        match event {
            RunnerEvent::TaskStarted { .. } => self.looks().await,
            RunnerEvent::PlanCompleted { status, .. } => {
                // The store can have it a moment later.
                if let Ok(Some(mut run)) = where_it_is(&self.state, self.id).await {
                    run.status = status;
                    self.says_where(&run);
                }
                self.ends = Ends::Now;
            }
            _ => {}
        }
    }
}

/// What the bus carries for an execution: its event is the payload of a write of the runner.
fn told(write: CrudEvent, id: Uuid) -> Option<RunnerEvent> {
    if write.entity_type != EntityType::Runner {
        return None;
    }
    let event: RunnerEvent = serde_json::from_value(write.payload).ok()?;
    (event.run_id() == id).then_some(event)
}

impl Source for Execution {
    async fn next(&mut self) -> Option<String> {
        loop {
            if let Some(frame) = self.says.pop_front() {
                return Some(frame);
            }
            if self.ends == Ends::Now {
                return None;
            }
            tokio::select! {
                write = self.events.recv() => match write {
                    Ok(write) => if let Some(event) = told(write, self.id) {
                        self.tells(event).await;
                    },
                    Err(RecvError::Lagged(missed)) => {
                        tracing::warn!(run = %self.id, missed, "a client of /ws/run is too slow");
                    }
                    Err(RecvError::Closed) => return None,
                },
                Some((session, said)) = self.talks.next(), if !self.talks.is_empty() => match said {
                    Said::Event(event) => {
                        let task_id = self.tasks.get(&session).copied().unwrap_or_default();
                        let said = Frame::ChatEvent { task_id, session_id: &session, event: &event };
                        return Some(frame(&said));
                    }
                    Said::Missed(missed) => {
                        tracing::warn!(%session, missed, "a client of /ws/run is too slow for an agent");
                    }
                    Said::Stopped => {
                        self.talks.remove(&session);
                    }
                },
                _ = self.looks.tick() => self.looks().await,
            }
        }
    }
}
