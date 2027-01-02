//! What asks for somebody and what goes on by itself: read once, and shown the same way by the activity of a workspace and
//! by the day of whoever reads.

use std::collections::HashMap;

use leptos::prelude::*;
use po_contract::activity::ActivitySnapshot;
use po_contract::attention::{
    AttentionResponse, RunnerState, RunnerStatus, ThinkingItem, Thread, WaveSummaryDto,
};
use po_contract::events::EntityType;
use uuid::Uuid;

use super::bands::{Asked, Bands, Stopped};
use super::runs::{AllThatRuns, apart};
use super::waits::{Request, StoppedOnes, ToRead};
use crate::api::{self, Failure, with_query};
use crate::live;
use crate::reading::{Reading, Shape, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Empty, RowsToCome, Section, TryAgain};

/// Where the server puts what is in no workspace.
const NOWHERE: &str = "unassigned";

/// What asks for somebody in another workspace.
#[derive(Debug, Clone, PartialEq)]
pub struct Elsewhere {
    pub slug: String,
    pub name: String,
    pub asked: usize,
    pub stopped: usize,
}

/// What is of a workspace, and what the others wait for. What is in none is with it: no page would show it otherwise.
fn cut(said: &AttentionResponse, slug: &str) -> (Bands, Vec<Elsewhere>) {
    let of = |is_there: &dyn Fn(&str) -> bool| {
        let mut said = said.clone();
        said.threads.retain(|it| is_there(&it.workspace));
        said.waiting.retain(|it| is_there(&it.workspace));
        said.orphans.retain(|it| is_there(&it.workspace));
        said.unattached.retain(|it| is_there(&it.workspace_slug));
        let is_read_there = |it: &ThinkingItem| it.workspace.as_deref().is_none_or(is_there);
        said.thinking.retain(is_read_there);
        Bands::of(&said)
    };
    let others = said.lanes.iter();
    let others = others.filter(|it| it.slug != slug && it.slug != NOWHERE);
    let others = others.map(|lane| {
        let bands = of(&|it| it == lane.slug);
        Elsewhere {
            slug: lane.slug.clone(),
            name: lane.name.clone(),
            asked: bands.asked.len(),
            stopped: bands.stopped.len(),
        }
    });
    let mut others: Vec<_> = others.filter(|it| it.asked + it.stopped > 0).collect();
    others.sort_by(|a, b| (b.asked, &a.name).cmp(&(a.asked, &b.name)));
    (of(&|it| it == slug || it == NOWHERE), others)
}

/// A page goes to one of its parts.
pub fn goes_to(part: &str) {
    if let Some(part) = document().get_element_by_id(part) {
        part.scroll_into_view();
    }
}

#[derive(Clone, Copy)]
pub struct Now {
    attention: Reading<AttentionResponse>,
    running: Reading<ActivitySnapshot>,
    pub asked: Memo<Vec<Asked>>,
    pub stopped: Memo<Vec<Stopped>>,
    pub to_read: Memo<Vec<ThinkingItem>>,
    pub elsewhere: Memo<Vec<Elsewhere>>,
    pub runner: Memo<RunnerState>,
    /// The tasks of each plan that is followed, wave by wave.
    pub waves: Memo<HashMap<Uuid, Vec<WaveSummaryDto>>>,
    /// All that works.
    pub runs: Memo<Option<ActivitySnapshot>>,
    /// How many work.
    pub works: Memo<usize>,
}

impl Now {
    /// `everywhere`: what waits in the other workspaces is read too.
    pub fn read(everywhere: bool) -> Self {
        let (here, live) = (Here::using(), live::using());
        let within =
            move |at: &str| with_query(at, &[("workspace_slug", Some(&*here.slug.read()))]);
        let attention: Reading<AttentionResponse> = reading(move || {
            live.follow(EntityType::AttentionChanged);
            live.follow(EntityType::Decision);
            let at = match everywhere {
                true => "/api/attention".to_string(),
                false => within("/api/attention"),
            };
            async move { api::get(&at).await }
        });
        let running: Reading<ActivitySnapshot> = reading(move || {
            for what in [
                EntityType::Runner,
                EntityType::ProtocolRun,
                EntityType::ChatSession,
            ] {
                live.follow(what);
            }
            let at = within("/api/activity/snapshot");
            async move { api::get(&at).await }
        });
        let bands = Memo::new(move |_| {
            let said = attention.ready();
            said.map_or_else(Default::default, |it| cut(&it, &here.slug.read()))
        });
        let runs = Memo::new(move |_| running.ready().map(apart));
        Self {
            attention,
            running,
            asked: Memo::new(move |_| bands.read().0.asked.clone()),
            stopped: Memo::new(move |_| bands.read().0.stopped.clone()),
            to_read: Memo::new(move |_| bands.read().0.to_read.clone()),
            elsewhere: Memo::new(move |_| bands.read().1.clone()),
            runner: Memo::new(move |_| {
                let free = RunnerState {
                    status: RunnerStatus::Free,
                    busy_with: None,
                };
                attention.ready().map_or(free, |it| it.runner)
            }),
            waves: Memo::new(move |_| {
                let threads = attention.ready().map(|it| it.threads).unwrap_or_default();
                let slug = here.slug.read();
                let of = |it: Thread| Some((it.plan?.id, it.waves));
                let threads = threads.into_iter().filter(|it| it.workspace == *slug);
                threads.filter_map(of).collect()
            }),
            runs,
            works: Memo::new(move |_| runs.read().as_ref().map_or(0, |it| it.counts.total)),
        }
    }

    pub fn again(self) -> Callback<()> {
        Callback::new(move |()| {
            self.attention.again();
            self.running.again();
        })
    }

    /// Whether what asks for somebody is known.
    pub fn is_known(self) -> bool {
        self.attention.ready().is_some()
    }

    /// What works, as it is read: what has ended since is not in it.
    pub fn snapshot(self) -> Option<ActivitySnapshot> {
        self.running.ready()
    }

    /// What the server could not read: what is not there may only be unknown.
    pub fn missing(self) -> Vec<String> {
        let errors = self.attention.ready().map(|it| it.source_errors);
        let errors = errors.unwrap_or_default().into_iter();
        errors.map(|it| it.source).collect()
    }

    fn failed(self, why: Failure) -> AnyView {
        view! { <TryAgain title=tr!("ui.errorState.title") why=why again=self.again() /> }
            .into_any()
    }

    /// Who waits for an answer, then what stopped. What one types in an answer stays when something else changes: only
    /// another shape is drawn again.
    pub fn asks(self) -> impl IntoView {
        let shape = Memo::new(move |_| self.attention.state.with(|it| Shape::of(it, |_| false)));
        let again = self.again();
        let missing = move || {
            let what = self.missing();
            let says = tr!("front.now.incomplete", what = what.join(", "));
            (!what.is_empty()).then(|| view! { <p class="po-hint" role="status">{says}</p> })
        };
        let (asked, stopped, runner) = (self.asked, self.stopped, self.runner);
        move || {
            match shape.get() {
            Shape::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
            Shape::Failed(why) => self.failed(why),
            Shape::Nothing | Shape::Something => view! {
                {missing}
                <Show when=move || !asked.read().is_empty()>
                    <Section title=tr!("front.now.asked") says=tr!("front.now.askedSays") count=Signal::derive(move || Some(asked.read().len()))>
                        <ul class="po-waits" id="asked" aria-label=tr!("front.now.asked")>
                            <For each=move || asked.get() key=|it| it.request.request_id.clone() let(it)><Request it=it again=again /></For>
                        </ul>
                    </Section>
                </Show>
                <Show when=move || !stopped.read().is_empty()>
                    <Section title=tr!("front.now.stopped") count=Signal::derive(move || Some(stopped.read().len()))>
                        <div id="stopped"><StoppedOnes all=stopped runner=runner again=again /></div>
                    </Section>
                </Show>
            }
            .into_any(),
        }
        }
    }

    /// All that works.
    pub fn goes(self) -> impl IntoView {
        let is_nothing = |it: &ActivitySnapshot| it.counts.total == 0;
        let shape = Memo::new(move |_| self.running.state.with(|it| Shape::of(it, is_nothing)));
        let goes = move || {
            match shape.get() {
            Shape::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
            Shape::Failed(why) => self.failed(why),
            Shape::Nothing => view! {
                <Empty title=tr!("activity.hub.emptyTitle") says=tr!("activity.hub.emptyDescription") />
            }
            .into_any(),
            Shape::Something => {
                view! { <AllThatRuns now=self.runs waves=self.waves /> }.into_any()
            }
        }
        };
        let count = Signal::derive(move || Some(self.works.get()).filter(|n| *n > 0));
        view! { <Section title=tr!("front.now.running") count=count><div id="running">{goes}</div></Section> }
    }

    /// What is only to be read. `first`: so many are there, and the others when one asks for them.
    pub fn reads(self, first: usize) -> impl IntoView {
        let again = self.again();
        let all = self.to_read;
        let is_whole = RwSignal::new(false);
        let shown = Memo::new(move |_| {
            let first = if is_whole.get() { usize::MAX } else { first };
            all.read().iter().take(first).cloned().collect::<Vec<_>>()
        });
        view! {
            <Show when=move || !all.read().is_empty()>
                <Section title=tr!("front.now.toRead") says=tr!("front.now.toReadSays") count=Signal::derive(move || Some(all.read().len()))>
                    <div id="to-read"><ToRead all=shown again=again /></div>
                    <Show when=move || shown.read().len() < all.read().len()>
                        <button type="button" class="vw-bouton vw-bouton--petit po-more" on:click=move |_| is_whole.set(true)>
                            {move || tr!("front.showAll", n = all.read().len())}
                        </button>
                    </Show>
                </Section>
            </Show>
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_waits_in_another_workspace_is_counted_and_what_is_in_none_is_here() {
        let id = Uuid::from_u128;
        let at = "2026-12-29T10:00:00Z";
        let asks = |n: u128, at_home: &str| {
            json!({"request_id": format!("r{n}"), "kind": "question", "session_id": id(n), "thread_id": null,
                "workspace": at_home, "tool_name": null, "text": "Which?", "options": [], "seq": n,
                "requested_at": at, "age_secs": 60})
        };
        let talk = |n: u128, at_home: &str| {
            json!({"id": id(n), "workspace_slug": at_home, "title": "One", "state": "live", "pending": [],
                "since": at, "age_secs": 60})
        };
        let lane =
            |n: u128, slug: &str| json!({"id": id(n), "slug": slug, "name": slug.to_uppercase()});
        let said = json!({"generated_at": at, "lanes": [lane(1, "here"), lane(2, "there"), lane(3, NOWHERE)],
            "threads": [], "waiting": [asks(4, "here"), asks(5, "there"), asks(6, NOWHERE)], "orphans": [],
            "runner": {"status": "free", "busy_with": null}, "thinking": [],
            "unattached": [talk(4, "here"), talk(5, "there"), talk(6, NOWHERE)], "source_errors": []});
        let said: AttentionResponse = serde_json::from_value(said).unwrap();
        let (bands, others) = cut(&said, "here");
        let asked = bands.asked.iter().map(|it| &*it.request.request_id);
        assert_eq!(asked.collect::<Vec<_>>(), ["r4", "r6"]);
        let there = Elsewhere {
            slug: "there".into(),
            name: "THERE".into(),
            asked: 1,
            stopped: 0,
        };
        assert_eq!(others, [there]);
    }
}
