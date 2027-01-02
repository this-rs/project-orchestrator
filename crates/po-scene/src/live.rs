//! The scene of a plan as it goes: each task is a station, built at the pace of the work itself. What is still to be done is
//! seen through; what is under way rises without ever ending by itself; what is done takes its turn; what failed stays as
//! it was left, in red.

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::eye::{Eye, Picture};
use crate::meaning;
use crate::opens::Opens;
use crate::space::{ease, span};
use crate::stage::{middle, places, Flat, Look, Now, Spark, State, TALL};
use crate::{Layout, Stands, Station};

/// More than this is not seen: the others are counted.
const MOST: usize = 12;
/// How long each one that is done has its turn.
const TURN: f64 = 2.6;
/// How long a station goes from one place to another, a work ends, and a spark goes up.
const MOVES: f64 = 0.9;
const ENDS: f64 = 1.4;
const SPARK: f64 = 1.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Nobody works on it, whatever it waits for.
    Planned,
    UnderWay,
    Done,
    Failed,
}

impl Stage {
    pub fn color(self) -> &'static str {
        match self {
            Self::Planned => "#8b93a8",
            Self::UnderWay => "#38bdf8",
            Self::Done => "#34d399",
            Self::Failed => "#f87171",
        }
    }
}

/// A task, as its plan says it.
#[derive(Debug, Clone, PartialEq)]
pub struct Task {
    pub id: String,
    pub title: String,
    pub tags: Vec<String>,
    pub stage: Stage,
    /// Those that it waits for.
    pub after: Vec<String>,
    /// When it was done, in any unit that grows.
    pub done_at: Option<i64>,
}

struct Shown {
    id: String,
    stage: Stage,
    /// When it became so, and how far it was built then.
    since: f64,
    from: f64,
    /// Where it was before, and since when it goes to where it is.
    was_at: Flat,
    moved: f64,
}

/// A plan on the screen. The time is in seconds, from any beginning.
#[derive(Default)]
pub struct Live {
    shown: Vec<Shown>,
    stations: Vec<Station>,
    links: Vec<(usize, usize)>,
    /// What one saw before the stations changed.
    before: Vec<Flat>,
    changed: f64,
    sparks: Vec<(String, f64)>,
    hidden: usize,
}

/// Those that are seen: all of them, or the most telling ones, in the order of the plan.
fn chosen(tasks: &[Task]) -> Vec<&Task> {
    if tasks.len() <= MOST {
        return tasks.iter().collect();
    }
    let done = |id: &String| {
        tasks
            .iter()
            .any(|it| it.id == *id && it.stage == Stage::Done)
    };
    // Under way, failed, those that can begin, the last that were done, then those that wait.
    let rank = |it: &Task| match it.stage {
        Stage::UnderWay => 0,
        Stage::Failed => 1,
        Stage::Planned if it.after.iter().all(done) => 2,
        Stage::Done => 3,
        Stage::Planned => 4,
    };
    let mut all: Vec<(usize, &Task)> = tasks.iter().enumerate().collect();
    all.sort_by_key(|(n, it)| {
        (
            rank(it),
            if it.stage == Stage::Done {
                -it.done_at.unwrap_or(0)
            } else {
                0
            },
            *n,
        )
    });
    all.truncate(MOST);
    all.sort_by_key(|it| it.0);
    all.into_iter().map(|it| it.1).collect()
}

impl Shown {
    /// How far it is built.
    fn built(&self, now: f64) -> f64 {
        let t = (now - self.since).max(0.0);
        let to = |end: f64, by: f64| self.from + (end - self.from) * by;
        match self.stage {
            Stage::Planned => to(0.0, ease(span(t, 0.0, ENDS))),
            // A long work is still a work: it slows down, and does not end by itself.
            Stage::UnderWay => to(0.9_f64.max(self.from), 1.0 - (-t / 20.0).exp()),
            Stage::Done => to(1.0, ease(span(t, 0.0, ENDS))),
            Stage::Failed => self.from,
        }
    }

    fn at(&self, there: Flat, now: f64) -> Flat {
        let t = ease(span(now - self.moved, 0.0, MOVES));
        [0, 1].map(|n| self.was_at[n] + (there[n] - self.was_at[n]) * t)
    }
}

impl Live {
    /// The plan as it is now. What it says for the first time was so before: only what changes is seen changing.
    pub fn tell(&mut self, tasks: &[Task], now: f64) {
        let chosen = chosen(tasks);
        self.hidden = tasks.len() - chosen.len();
        let is_new = self.shown.is_empty();
        let old_places = self.places(now);
        let mut known: HashMap<String, (Shown, Flat)> = HashMap::new();
        for (it, at) in std::mem::take(&mut self.shown).into_iter().zip(&old_places) {
            known.insert(it.id.clone(), (it, *at));
        }
        let new_places = places(Layout::Compact, chosen.len(), &[]);
        let ids: Vec<&str> = chosen.iter().map(|it| &*it.id).collect();
        let mut has_moved = known.len() != chosen.len();
        for (n, it) in chosen.iter().enumerate() {
            let shown = match known.remove(&it.id) {
                Some((old, at)) => {
                    let has_changed = old.stage != it.stage;
                    has_moved |= at != new_places[n];
                    Shown {
                        id: old.id.clone(),
                        stage: it.stage,
                        from: if has_changed {
                            old.built(now)
                        } else {
                            old.from
                        },
                        since: if has_changed { now } else { old.since },
                        was_at: at,
                        moved: now,
                    }
                }
                None => Shown {
                    id: it.id.clone(),
                    stage: it.stage,
                    from: match it.stage {
                        Stage::Planned => 0.0,
                        Stage::UnderWay => 0.25,
                        Stage::Done => 1.0,
                        Stage::Failed => 0.55,
                    },
                    since: now,
                    was_at: new_places[n],
                    moved: now,
                },
            };
            self.shown.push(shown);
        }
        self.stations = chosen.iter().map(|it| station(it)).collect();
        self.links = Vec::new();
        for (n, it) in chosen.iter().enumerate() {
            let from = it
                .after
                .iter()
                .filter_map(|id| ids.iter().position(|it| it == id));
            self.links
                .extend(from.filter(|from| *from != n).map(|from| (from, n)));
        }
        if is_new {
            self.before.clone_from(&new_places);
            self.changed = now - MOVES;
        } else if has_moved {
            self.before = old_places;
            self.changed = now;
        }
        self.sparks.retain(|it| now - it.1 < SPARK);
    }

    /// Something was brought to a task: one sees it leave.
    pub fn spark(&mut self, id: &str, now: f64) {
        self.sparks.push((id.to_string(), now));
    }

    /// Those that are seen, in the order of their numbers.
    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.shown.iter().map(|it| &*it.id)
    }

    /// How many are not.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    fn places(&self, now: f64) -> Vec<Flat> {
        let there = places(Layout::Compact, self.shown.len(), &[]);
        self.shown
            .iter()
            .zip(there)
            .map(|(it, at)| it.at(at, now))
            .collect()
    }

    fn eye(&self, look: &Look) -> Eye {
        let there = Eye::over(&places(Layout::Compact, self.shown.len(), &[]), 0.0, look);
        if self.before.is_empty() || look.is_still {
            return there;
        }
        let t = ease(span(look.seconds - self.changed, 0.0, MOVES));
        Eye::over(&self.before, 0.0, look).towards(there, t)
    }

    /// All of it. `seconds` is the time that was given with what the plan says.
    pub fn at(&self, look: &Look) -> Picture {
        // When nothing moves, each is where it goes, and as far as it goes.
        let now = if look.is_still { 1e7 } else { look.seconds };
        let done: Vec<usize> = (0..self.shown.len())
            .filter(|n| self.shown[*n].stage == Stage::Done)
            .collect();
        let turns = if look.is_still { 0.8 } else { now / TURN };
        let (step, far) = (turns as usize, turns.fract());
        let served = done.get(step % done.len().max(1)).copied();
        let lit = ease(span(far, 0.0, 0.12)) * (1.0 - ease(span(far, 0.92, 1.0)));
        let places = self.places(now);
        let state = |(n, it): (usize, &Shown)| {
            let built = it.built(now);
            let is_served = served == Some(n) && built > 0.99;
            State {
                at: places[n],
                built,
                is_planned: it.stage != Stage::Done || built < 1.0,
                is_worked_on: it.stage == Stage::UnderWay,
                has_failed: it.stage == Stage::Failed,
                is_served,
                turn: if is_served {
                    span(far, 0.08, 0.86)
                } else {
                    0.0
                },
                lit: if is_served { lit } else { 0.0 },
                cycle: (turns / 4.0).fract(),
                step,
            }
        };
        let sparks = self.sparks.iter().filter_map(|(id, since)| {
            let n = self.shown.iter().position(|it| it.id == *id)?;
            let t = (now - since) / SPARK;
            (0.0..1.0).contains(&t).then(|| {
                let mut at = middle(places[n]);
                at[2] = 0.8 + (TALL + 0.4) * ease(t);
                Spark {
                    at,
                    r: 0.2 * (t * PI).sin().max(0.05),
                    tone: self.stations[n].tone,
                }
            })
        });
        let now = Now {
            stations: &self.stations,
            states: self.shown.iter().enumerate().map(state).collect(),
            links: &self.links,
            sparks: sparks.collect(),
            seconds: if look.is_still { 0.0 } else { now },
            is_bare: false,
            opens: Opens::default(),
        };
        self.eye(look).picture(&now.pieces(), look)
    }

    /// Where the foot of each is in the picture.
    pub fn feet(&self, look: &Look) -> Vec<Flat> {
        let eye = self.eye(look);
        let now = if look.is_still { 1e7 } else { look.seconds };
        self.places(now)
            .into_iter()
            .map(|it| eye.foot(it, look.aspect))
            .collect()
    }
}

fn station(it: &Task) -> Station {
    Station {
        stands: Stands::Machine(
            meaning::machine(&format!("{} {}", it.title, it.tags.join(" "))).to_string(),
        ),
        tone: it.stage.color(),
        label: it.title.clone(),
        after: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(n: usize, stage: Stage, after: &[usize]) -> Task {
        Task {
            id: n.to_string(),
            title: format!("Tâche {n}"),
            tags: Vec::new(),
            stage,
            after: after.iter().map(usize::to_string).collect(),
            done_at: (stage == Stage::Done).then_some(n as i64),
        }
    }

    fn solid(live: &Live, seconds: f64) -> usize {
        let groups = live
            .at(&Look {
                seconds,
                ..Look::default()
            })
            .groups;
        groups
            .iter()
            .filter(|it| !it.is_ghost)
            .map(|it| it.rows.len() / crate::ROW)
            .sum()
    }

    #[test]
    fn a_work_rises_slowly_and_ends_when_it_is_done() {
        let mut live = Live::default();
        live.tell(&[task(0, Stage::Planned, &[])], 0.0);
        let planned = solid(&live, 1.0);
        live.tell(&[task(0, Stage::UnderWay, &[])], 1.0);
        let built = |live: &Live, now| live.shown[0].built(now);
        assert!(
            built(&live, 1.0) < 0.01 && built(&live, 20.0) > 0.3 && built(&live, 9_000.0) < 0.95
        );
        let left = built(&live, 20.0);
        live.tell(&[task(0, Stage::Done, &[])], 20.0);
        // It goes on from where it was, and what was already done is not done again.
        assert!((built(&live, 20.0) - left).abs() < 1e-9);
        assert_eq!(built(&live, 22.0), 1.0);
        assert!(solid(&live, 23.0) > planned + 4);
        live.tell(&[task(0, Stage::Done, &[])], 30.0);
        assert_eq!(built(&live, 30.0), 1.0);
    }

    #[test]
    fn what_was_so_before_is_not_played_again() {
        let mut live = Live::default();
        live.tell(
            &[task(0, Stage::Done, &[]), task(1, Stage::Failed, &[0])],
            5.0,
        );
        assert_eq!(live.shown[0].built(5.0), 1.0);
        assert_eq!(live.links, [(0, 1)]);
        assert!(live.ids().count() == 2 && live.hidden() == 0);
    }

    #[test]
    fn a_task_that_comes_moves_the_others_and_nothing_jumps() {
        let mut live = Live::default();
        let mut all: Vec<Task> = (0..4).map(|n| task(n, Stage::Planned, &[])).collect();
        live.tell(&all, 0.0);
        let (at, seen) = (
            live.places(9.0),
            live.at(&Look {
                seconds: 9.0,
                ..Look::default()
            })
            .seen,
        );
        all.push(task(4, Stage::Planned, &[3]));
        live.tell(&all, 9.0);
        let now = live.places(9.0);
        assert_eq!(at[..], now[..4]);
        let near = |a: [f32; 16], b: [f32; 16]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
        assert!(near(
            seen,
            live.at(&Look {
                seconds: 9.0,
                ..Look::default()
            })
            .seen
        ));
        assert!(!near(
            seen,
            live.at(&Look {
                seconds: 12.0,
                ..Look::default()
            })
            .seen
        ));
        assert_eq!(live.places(12.0), places(Layout::Compact, 5, &[]));
    }

    #[test]
    fn of_many_the_most_telling_are_seen() {
        let mut all: Vec<Task> = (0..20).map(|n| task(n, Stage::Done, &[])).collect();
        all.extend((20..40).map(|n| task(n, Stage::Planned, &[39])));
        all[30].stage = Stage::UnderWay;
        all[31].stage = Stage::Failed;
        all[32].after = vec!["3".into()];
        let mut live = Live::default();
        live.tell(&all, 0.0);
        let ids: Vec<&str> = live.ids().collect();
        assert_eq!((ids.len(), live.hidden()), (12, 28));
        assert_eq!(ids[..3], ["11", "12", "13"]);
        assert_eq!(ids[9..], ["30", "31", "32"]);
    }

    #[test]
    fn what_is_brought_to_a_task_is_seen_leaving() {
        let mut live = Live::default();
        live.tell(&[task(0, Stage::Planned, &[])], 0.0);
        let before = solid(&live, 3.5);
        live.spark("0", 3.0);
        live.spark("elsewhere", 3.0);
        assert_eq!(solid(&live, 3.5), before + 1);
        assert_eq!(solid(&live, 5.5), before);
    }
}
