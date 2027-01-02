//! What a conversation does now, in one line. One that runs always says so: it can watch a file for minutes without a word,
//! and a line that says nothing is read as one that has stopped.

use std::collections::HashMap;

use gloo_timers::callback::Interval;
use leptos::prelude::*;
use po_contract::conversations::{ActivitySeen, AtWork};
use uuid::Uuid;

use crate::api;
use crate::{tr, trn};

/// How it is written: what waits for somebody is what one must see.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tone {
    Blocked,
    Working,
    Watching,
}

impl Tone {
    pub fn class(self) -> &'static str {
        match self {
            Self::Blocked => "po-doing--blocked",
            Self::Working => "po-doing--working",
            Self::Watching => "po-doing--watching",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Doing {
    pub tone: Tone,
    /// The two that matter most.
    pub says: String,
    /// All of them, for whoever stops on it.
    pub whole: String,
    /// Something moves.
    pub moves: bool,
}

fn is_quiet(it: &ActivitySeen) -> bool {
    !it.live && !it.streaming && it.pending_permissions + it.monitors + it.bash_tasks == 0
}

/// None: it does nothing, or what it waits for is said elsewhere (its open question has a mark of its own).
pub fn doing(it: &ActivitySeen) -> Option<Doing> {
    if is_quiet(it) {
        return None;
    }
    let mut all = Vec::new();
    if it.pending_permissions > 0 {
        all.push((
            Tone::Blocked,
            trn!(
                "front.chat.doing.approval.one",
                "front.chat.doing.approval.other",
                it.pending_permissions
            ),
        ));
    }
    if it.streaming {
        all.push((Tone::Working, tr!("front.chat.works")));
    }
    if it.monitors > 0 {
        all.push((
            Tone::Watching,
            trn!(
                "front.chat.doing.watch.one",
                "front.chat.doing.watch.other",
                it.monitors
            ),
        ));
    }
    if it.bash_tasks > 0 {
        all.push((
            Tone::Watching,
            trn!(
                "front.chat.doing.command.one",
                "front.chat.doing.command.other",
                it.bash_tasks
            ),
        ));
    }
    if all.is_empty() {
        return (!it.awaits_an_answer()).then(|| Doing {
            tone: Tone::Watching,
            says: tr!("front.chat.doing.idle"),
            whole: tr!("front.chat.doing.idleWhole"),
            moves: false,
        });
    }
    let says = |many: usize| {
        let all = all.iter().take(many).map(|it| &*it.1);
        all.collect::<Vec<_>>().join(" · ")
    };
    Some(Doing {
        tone: all[0].0,
        says: says(2),
        whole: says(all.len()),
        moves: true,
    })
}

/// What each conversation does, as far as one knows.
pub type Now = RwSignal<HashMap<Uuid, ActivitySeen>>;

/// A list tells it of those that it gave, and says nothing of the others.
pub fn learns<'a>(now: Now, all: impl Iterator<Item = (Uuid, Option<&'a ActivitySeen>)>) {
    let mut next = now.get_untracked();
    for (id, it) in all {
        match it.filter(|it| !is_quiet(it)) {
            Some(it) => next.insert(id, it.clone()),
            None => next.remove(&id),
        };
    }
    if now.with_untracked(|now| *now != next) {
        now.set(next);
    }
}

/// While one of them does something, the server is asked again: the word of an end that was lost would leave it at work for
/// ever. When none does, nothing is asked.
pub fn stays_true(now: Now) {
    const EVERY_MS: u32 = 5_000;
    let any = Memo::new(move |_| !now.read().is_empty());
    let asks = StoredValue::new_local(None::<Interval>);
    Effect::new(move |_| {
        let every = any.get().then(|| {
            Interval::new(EVERY_MS, move || {
                // Nobody looks.
                if document().hidden() {
                    return;
                }
                leptos::task::spawn_local(async move {
                    let Ok(all) = api::get::<AtWork>("/api/chat/live-activity").await else {
                        return;
                    };
                    let mut all = all.sessions;
                    all.retain(|_, it| !is_quiet(it));
                    if now.try_with_untracked(|now| *now != all) == Some(true) {
                        now.set(all);
                    }
                });
            })
        });
        asks.set_value(every);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use po_contract::conversations::StateReason;

    #[test]
    fn what_waits_for_somebody_is_said_first_and_one_that_runs_is_never_silent() {
        let live = ActivitySeen {
            live: true,
            ..Default::default()
        };
        assert_eq!(doing(&ActivitySeen::default()), None);
        let idle = doing(&live).unwrap();
        assert_eq!((idle.tone, idle.moves), (Tone::Watching, false));
        let all = ActivitySeen {
            streaming: true,
            pending_permissions: 2,
            monitors: 1,
            ..live.clone()
        };
        let it = doing(&all).unwrap();
        assert_eq!((it.tone, it.moves), (Tone::Blocked, true));
        assert_eq!(it.says.matches(" · ").count(), 1, "{}", it.says);
        assert_eq!(it.whole.matches(" · ").count(), 2, "{}", it.whole);
        // Its question has a mark: a line that says that it rests would say the contrary.
        let asks = ActivitySeen {
            state: Some("waiting_on_person".into()),
            state_reason: Some(StateReason {
                rule: "question_open".into(),
            }),
            ..live
        };
        assert!(asks.awaits_an_answer());
        assert_eq!(doing(&asks), None);
    }
}
