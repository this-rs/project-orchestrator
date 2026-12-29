//! Where each task of a plan is in one of its runs. Several say it: the server that drives the run, the run as it is kept,
//! what each assistant did, and the task itself. The one that knows the most is heard.

use std::collections::HashMap;

use po_contract::conversations::Execution;
use po_contract::plan_runs::{AgentNow, PlanRunSeen, RunNow, WaveTask, Waves};
use po_contract::tasks::TaskStatus;
use uuid::Uuid;

use crate::tr;
use crate::ui::Tone;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Starts,
    Works,
    /// What it did is being checked.
    IsChecked,
    Done,
    Failed,
    /// Nobody knows how far it went.
    Interrupted,
    /// It was done before this run, that leaves it as it is.
    DoneBefore,
    Waits,
    /// The run ended before it.
    NotReached,
}

impl Stage {
    pub fn tone(self) -> Tone {
        match self {
            Self::Starts | Self::Works | Self::IsChecked => Tone::Progress,
            Self::Done => Tone::Success,
            Self::Failed => Tone::Danger,
            Self::Interrupted => Tone::Warning,
            Self::DoneBefore | Self::Waits | Self::NotReached => Tone::Neutral,
        }
    }

    pub fn word(self) -> String {
        match self {
            Self::Starts => tr!("siteRest.runner.agentState.starting"),
            Self::Works => tr!("siteRest.runner.agentState.running"),
            Self::IsChecked => tr!("siteRest.runner.agentState.verifying"),
            Self::Done => tr!("ui.status.completed"),
            Self::Failed => tr!("ui.status.failed"),
            Self::Interrupted => tr!("ui.status.interrupted"),
            Self::DoneBefore => tr!("front.run.doneBefore"),
            Self::Waits => tr!("ui.status.pending"),
            Self::NotReached => tr!("front.run.notReached"),
        }
    }

    pub fn goes_on(self) -> bool {
        matches!(self, Self::Starts | Self::Works | Self::IsChecked)
    }

    pub fn is_done(self) -> bool {
        matches!(self, Self::Done | Self::DoneBefore)
    }
}

/// A task in a run.
#[derive(Debug, Clone, PartialEq)]
pub struct Done {
    pub id: Uuid,
    pub title: Option<String>,
    pub stage: Stage,
    /// The conversation where it is done, or was.
    pub session: Option<Uuid>,
    /// When its assistant started, in milliseconds since 1970, while it works.
    pub since: Option<i64>,
    /// Each time that it was tried, the first one first.
    pub tries: Vec<Execution>,
    /// Why it failed, in the words of what failed.
    pub why: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave {
    pub number: usize,
    pub tasks: Vec<Done>,
    pub is_apart: bool,
}

impl Wave {
    pub fn count(&self, is_it: impl Fn(Stage) -> bool) -> usize {
        self.tasks.iter().filter(|it| is_it(it.stage)).count()
    }

    /// The word for all of it.
    pub fn stage(&self) -> Stage {
        let has = |is_it: fn(Stage) -> bool| self.count(is_it) > 0;
        if has(Stage::goes_on) {
            return Stage::Works;
        }
        for stage in [Stage::Failed, Stage::Interrupted, Stage::NotReached] {
            if self.tasks.iter().any(|it| it.stage == stage) {
                return stage;
            }
        }
        match self.tasks.iter().all(|it| it.stage.is_done()) {
            true => Stage::Done,
            false => Stage::Waits,
        }
    }
}

fn stage_of(
    task: &WaveTask,
    run: &PlanRunSeen,
    agent: Option<&AgentNow>,
    last: Option<&Execution>,
) -> Stage {
    match agent.map(|it| &*it.status) {
        Some("spawning") => return Stage::Starts,
        Some("running") => return Stage::Works,
        Some("verifying") => return Stage::IsChecked,
        Some("completed") => return Stage::Done,
        Some("failed") => return Stage::Failed,
        _ => {}
    }
    if run.failed_tasks.contains(&task.id) {
        return Stage::Failed;
    }
    if run.completed_tasks.contains(&task.id) {
        // It counts those that were done when it started: nobody did them for it.
        return match last {
            Some(_) => Stage::Done,
            None => Stage::DoneBefore,
        };
    }
    match last.map(|it| &*it.status) {
        Some("completed") => Stage::Done,
        Some("failed" | "timeout") => Stage::Failed,
        Some("running") if run.is_running() => Stage::Works,
        Some(_) => Stage::Interrupted,
        None if task.status == TaskStatus::Completed => Stage::DoneBefore,
        None if run.is_running() => Stage::Waits,
        None => Stage::NotReached,
    }
}

/// Before anything runs, it only says in which order it will be done.
fn planned(task: &WaveTask) -> Stage {
    match task.status {
        TaskStatus::Completed => Stage::DoneBefore,
        _ => Stage::Waits,
    }
}

/// The tasks of a plan, by wave, in one of its runs, or as they would be done when there is none. `now` is what its server says of it while it is under way, read at
/// `read_at`, in milliseconds since 1970.
pub fn waves(
    of: &Waves,
    run: Option<&PlanRunSeen>,
    now: Option<(&RunNow, i64)>,
    executions: &[Execution],
) -> Vec<Wave> {
    let mut tries: HashMap<Uuid, Vec<Execution>> = HashMap::new();
    for it in executions {
        tries.entry(it.task_id).or_default().push(it.clone());
    }
    for all in tries.values_mut() {
        all.sort_by_key(|it| (it.started_at, it.attempt));
    }
    let agents = now.iter().flat_map(|(now, _)| &now.active_agents);
    let agents: HashMap<Uuid, &AgentNow> = agents.map(|it| (it.task_id, it)).collect();
    let mut one = |task: &WaveTask| {
        let agent = agents.get(&task.id).copied();
        let tries = tries.remove(&task.id).unwrap_or_default();
        let last = tries.last();
        let stage = run.map_or_else(|| planned(task), |run| stage_of(task, run, agent, last));
        let began = |(_, read_at): (&RunNow, i64)| {
            let ago = agent.map(|it| (it.elapsed_secs * 1000.0) as i64)?;
            Some(read_at - ago)
        };
        Done {
            id: task.id,
            title: task.title.clone(),
            stage,
            session: agent
                .and_then(|it| it.session_id)
                .or_else(|| last?.session_id),
            since: now.and_then(began).filter(|_| stage.goes_on()),
            tries,
            why: run
                .and_then(|run| run.failures.get(&task.id).cloned())
                .filter(|_| stage == Stage::Failed),
        }
    };
    let waves = of.waves.iter().map(|wave| Wave {
        number: wave.wave_number,
        tasks: wave.tasks.iter().map(&mut one).collect(),
        is_apart: wave.split_from_conflicts,
    });
    waves.collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    fn plan(tasks: &[(u128, &str)]) -> Waves {
        let tasks: Vec<_> = tasks
            .iter()
            .map(|(n, status)| json!({"id": id(*n), "title": "t", "status": status}))
            .collect();
        serde_json::from_value(json!({"waves": [{"wave_number": 1, "tasks": tasks}]})).unwrap()
    }

    fn run(status: &str, done: &[u128], failed: &[u128]) -> PlanRunSeen {
        let ids = |all: &[u128]| all.iter().map(|n| id(*n)).collect::<Vec<_>>();
        let run = json!({"run_id": id(100), "plan_id": id(99), "total_tasks": 4, "current_wave": 1,
            "completed_tasks": ids(done), "failed_tasks": ids(failed), "started_at": "2026-12-28T10:00:00Z",
            "status": status, "cost_usd": 0.0, "triggered_by": "manual",
            "failures": failed.iter().map(|n| (id(*n).to_string(), "no such model")).collect::<HashMap<_, _>>()});
        serde_json::from_value(run).unwrap()
    }

    fn tried(task: u128, status: &str, minute: u32) -> Execution {
        let it = json!({"id": id(1000 + u128::from(minute)), "task_id": id(task), "session_id": id(50 + u128::from(minute)),
            "started_at": format!("2026-12-28T10:{minute:02}:00Z"), "status": status});
        serde_json::from_value(it).unwrap()
    }

    fn stages(waves: &[Wave]) -> Vec<Stage> {
        waves[0].tasks.iter().map(|it| it.stage).collect()
    }

    #[test]
    fn a_run_that_goes_on_says_where_each_task_is() {
        let of = plan(&[
            (1, "completed"),
            (2, "in_progress"),
            (3, "pending"),
            (4, "completed"),
        ]);
        let now: RunNow = serde_json::from_value(json!({"running": true, "run_id": id(100), "current_wave": 1,
            "active_agents": [{"task_id": id(2), "task_title": "t", "session_id": id(7), "elapsed_secs": 2.5,
                "cost_usd": 0.0, "status": "verifying"}],
            "tasks_completed": 1, "cost_usd": 0.0, "max_cost_usd": 5.0, "notional_usd": 0.0, "tokens_used": 0,
            "max_tokens": null}))
        .unwrap();
        let tried = [tried(1, "completed", 1), tried(2, "running", 2)];
        let all = waves(
            &of,
            Some(&run("running", &[1], &[])),
            Some((&now, 10_000)),
            &tried,
        );
        assert_eq!(
            stages(&all),
            [
                Stage::Done,
                Stage::IsChecked,
                Stage::Waits,
                Stage::DoneBefore
            ]
        );
        let works = &all[0].tasks[1];
        assert_eq!((works.session, works.since), (Some(id(7)), Some(7_500)));
        assert_eq!(all[0].stage(), Stage::Works);
        assert_eq!(all[0].count(Stage::is_done), 2);
    }

    #[test]
    fn what_a_run_did_not_reach_did_not_fail() {
        let of = plan(&[
            (1, "failed"),
            (2, "pending"),
            (3, "interrupted"),
            (4, "completed"),
        ]);
        let tried = [
            tried(1, "failed", 1),
            tried(3, "running", 2),
            tried(4, "failed", 3),
            tried(4, "completed", 4),
        ];
        let all = waves(&of, Some(&run("failed", &[], &[1])), None, &tried);
        assert_eq!(
            stages(&all),
            [
                Stage::Failed,
                Stage::NotReached,
                Stage::Interrupted,
                Stage::Done
            ]
        );
        // Tried again: the last time is the one that counts, and all of them are there.
        let last = &all[0].tasks[3];
        assert_eq!((last.tries.len(), last.session), (2, Some(id(54))));
        assert_eq!(all[0].tasks[0].why.as_deref(), Some("no such model"));
        assert_eq!(all[0].stage(), Stage::Failed);
    }

    #[test]
    fn a_task_that_was_done_before_the_run_is_not_its_doing() {
        let of = plan(&[(1, "completed"), (2, "completed")]);
        let all = waves(
            &of,
            Some(&run("completed", &[1, 2], &[])),
            None,
            &[tried(2, "completed", 1)],
        );
        assert_eq!(stages(&all), [Stage::DoneBefore, Stage::Done]);
        assert_eq!(all[0].stage(), Stage::Done);
        assert_eq!(
            stages(&waves(
                &plan(&[(1, "completed"), (2, "failed")]),
                None,
                None,
                &[]
            )),
            [Stage::DoneBefore, Stage::Waits]
        );
    }
}
