//! The runs of every plan of a workspace: those that go on first, the plans that only wait to be started, then what was run.

use std::collections::HashSet;

use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::events::EntityType;
use po_contract::plan_runs::PlanRunSeen;
use po_contract::plans::PlanSeen;
use uuid::Uuid;

use super::activity::runs::{RUN_IS, run_is};
use super::notes::with_all;
use super::plans::{Done, InProject, how_far, of_it};
use super::run::{Start, stops, told};
use crate::address::{keep, settle};
use crate::api::{self, with_query};
use crate::live;
use crate::moment::{Moment, Recency, by_recency};
use crate::nav::{self, Concept};
use crate::reading::{Answer, Paged, Shape, reading};
use crate::shell::{Here, listed_at};
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, FilterBar, HowItWorks, ListGroup, Page, Priority,
    RelativeTime, Row, RowMenu, RowsToCome, Select, Tone, TryAgain, copied, icon, shown,
    use_notices, words,
};
use crate::{tr, trn};

/// How many runs are read at once, and how many more each time that one asks.
const AT_ONCE: usize = 30;
/// The most that the server gives in one answer.
const MOST: usize = 200;
/// How many of the plans that wait are shown first.
const READY: usize = 5;

/// The runs that were read, and whether there are others.
#[derive(Debug, Clone, Default, PartialEq)]
struct Runs {
    all: Vec<PlanRunSeen>,
    are_more: bool,
}

/// The last `wanted` of those that these words and this state keep.
async fn runs(wanted: usize, slug: String, status: String, search: String) -> api::Asked<Runs> {
    let mut all: Vec<PlanRunSeen> = Vec::new();
    let mut known = HashSet::new();
    let mut offset = 0;
    // One more than what is shown says whether there are others.
    while offset <= wanted {
        let limit = (wanted + 1 - offset).min(MOST);
        let (from, most) = (offset.to_string(), limit.to_string());
        let some = |it: &'static str, value: &str| {
            Some((it, value.to_string())).filter(|it| !it.1.is_empty())
        };
        let query = [
            some("workspace_slug", &slug),
            some("status", &status),
            some("search", &search),
            some("offset", &from),
            some("limit", &most),
        ];
        let query: Vec<_> = query
            .iter()
            .flatten()
            .map(|(it, value)| (*it, Some(&**value)))
            .collect();
        let page: Vec<PlanRunSeen> = api::get(&with_query("/api/runs", &query)).await?;
        let read = page.len();
        offset += read;
        // One that started between two answers pushes the others: the same can come twice.
        all.extend(page.into_iter().filter(|it| known.insert(it.run_id)));
        if read < limit {
            break;
        }
    }
    let are_more = all.len() > wanted;
    all.truncate(wanted);
    Ok(Runs { all, are_more })
}

/// How the list is cut: what goes on is not lost among what was run the same day.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Part {
    GoesOn,
    Began(Recency),
}

impl Part {
    fn title(self) -> String {
        match self {
            Self::GoesOn => run_is("running").1,
            Self::Began(when) => when.title(),
        }
    }
}

fn parts(
    all: Vec<PlanRunSeen>,
    when: impl Fn(&PlanRunSeen) -> Recency,
) -> Vec<(Part, Vec<PlanRunSeen>)> {
    let (goes_on, over): (Vec<_>, Vec<_>) = all.into_iter().partition(PlanRunSeen::is_running);
    let over = by_recency(over, when).into_iter();
    let over = over.map(|(when, runs)| (Part::Began(when), runs));
    let goes_on = (!goes_on.is_empty()).then_some((Part::GoesOn, goes_on));
    goes_on.into_iter().chain(over).collect()
}

/// What those that are shown come to: how many of each, and what was spent.
#[derive(Debug, Clone, Default, PartialEq)]
struct Sums {
    shown: usize,
    go_on: usize,
    done: usize,
    failed: usize,
    /// In USD, and whether somebody did not say the price of something: it is that much at least.
    spent: f64,
    at_least: bool,
}

impl Sums {
    fn of(all: &[PlanRunSeen]) -> Self {
        let count = |which: &[&str]| {
            let of = all.iter().filter(|it| which.contains(&&*it.status));
            of.count()
        };
        Self {
            shown: all.len(),
            go_on: count(&["running"]),
            done: count(&["completed"]),
            failed: count(&["failed", "cancelled", "budget_exceeded", "interrupted"]),
            spent: all.iter().map(|it| it.cost_usd).sum(),
            at_least: all.iter().any(|it| it.unknown_cost_attempts > 0),
        }
    }

    fn spent(&self) -> Option<String> {
        let least = if self.at_least { "≥ " } else { "" };
        (self.spent >= 0.005).then(|| format!("{least}${:.2}", self.spent))
    }
}

#[component]
fn Totals(#[prop(into)] of: Signal<Sums>) -> impl IntoView {
    let some = |n: usize, tone: Tone, says: fn(usize) -> String| {
        (n > 0)
            .then(|| view! { <span class=format!("po-status {}", tone.class())>{says(n)}</span> })
    };
    view! {
        <div class="po-list-head">
            {move || {
                let it = of.get();
                view! {
                    <span>{trn!("pipeline.dashboard.runsLoaded.one", "pipeline.dashboard.runsLoaded.other", it.shown)}</span>
                    {some(it.go_on, Tone::Progress, |n| tr!("pipeline.dashboard.running", count = n))}
                    {some(it.done, Tone::Success, |n| trn!("front.automation.done.one", "front.automation.done.other", n))}
                    {some(it.failed, Tone::Danger, |n| tr!("siteOps.runnerHeader.failed", count = n))}
                    {it.spent().map(|amount| view! { <span>{tr!("pipeline.dashboard.total", amount = amount)}</span> })}
                }
            }}
        </div>
    }
}

#[component]
fn RunRow(run: PlanRunSeen, again: Callback<()>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let (id, plan) = (run.run_id, run.plan_id);
    let title = Some(run.plan_title.clone()).filter(|it| !it.trim().is_empty());
    let title = title.unwrap_or_else(|| {
        let short: String = plan.to_string().chars().take(8).collect();
        tr!("pipeline.dashboard.planFallback", id = short)
    });
    let page = here.one(Concept::Plans, plan);
    let href = MaybeProp::derive(move || Some(format!("{}/runner?run={id}", page.get())));
    let when = run.started_at.timestamp_millis();
    let goes_on = run.is_running();
    let wave = (goes_on && run.current_wave > 0)
        .then(|| tr!("siteOps.runnerHeader.wave", wave = run.current_wave));
    let branch = Some(run.git_branch.clone()).filter(|it| !it.is_empty());
    let facts = view! {
        {told(&run)}
        {wave.map(|says| view! { <Fact drawing=lu::LuLayers says=says /> })}
        {branch.map(|says| view! { <Fact drawing=lu::LuGitBranch says=says /> })}
    };
    let copies = Action::new(
        tr!("siteOps.runnerHeader.copyRunId"),
        lu::LuHash,
        move || {
            copied(
                notices,
                id.to_string(),
                tr!("siteOps.runnerHeader.runIdCopied"),
            )
        },
    );
    let stop = goes_on.then(|| stops(notices, plan, again));
    let actions: Vec<Action> = stop.into_iter().chain([copies]).collect();
    let (menu_of, over) = (title.clone(), run.status == "cancelled");
    view! {
        <Row title=title href=href over=Signal::stored(over)
            tone=Signal::stored(run_is(&run.status).0)
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
            facts=ViewFnOnce::from(move || facts)
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

/// The plans that one can start: those that were accepted, and those that were begun and that nothing carries out now.
#[derive(Clone, Copy)]
pub struct ToStart {
    plans: Paged<PlanSeen>,
    pub all: Memo<Vec<PlanSeen>>,
    /// How many there are, those that are not shown yet with them.
    pub count: Signal<usize>,
    /// One is started: which one.
    starts: RwSignal<Option<PlanSeen>>,
}

impl ToStart {
    /// `but`: the plans that are carried out, or that are shown elsewhere on the page.
    pub fn read(
        words: impl Fn() -> String + Copy + Send + Sync + 'static,
        but: impl Fn(Uuid) -> bool + Copy + Send + Sync + 'static,
    ) -> Self {
        let here = Here::using();
        let plans: Paged<PlanSeen> = listed_at(READY, vec![EntityType::Plan], move || {
            let query = vec![
                ("workspace_slug", here.slug.get()),
                ("status", "approved,in_progress".to_string()),
                ("search", words()),
            ];
            ("/api/plans".to_string(), query)
        });
        let all = Memo::new(move |_| {
            let known = plans.state.with(|state| match state {
                Answer::Ready(pages) => pages.items.clone(),
                _ => Vec::new(),
            });
            let waits = known.into_iter().filter(|it| !but(it.id));
            waits.collect::<Vec<_>>()
        });
        // Those that are left out are read with the others: they are not of what waits.
        let count = Signal::derive(move || {
            let shown = all.read().len();
            let read = plans.ids().len();
            plans.total().unwrap_or_default().saturating_sub(read) + shown
        });
        Self {
            plans,
            all,
            count,
            starts: RwSignal::new(None),
        }
    }

    /// `is_taken`: another plan runs, and only one does at a time.
    pub fn rows(self, is_taken: Signal<bool>) -> impl IntoView {
        let (here, plans, starts) = (Here::using(), self.plans, self.starts);
        let done = how_far("plan", move || plans.ids());
        let row = move |plan: PlanSeen| {
            let (id, project) = (plan.id, plan.project_id);
            let kept = StoredValue::new(plan.clone());
            let label = tr!(
                "front.automation.startOf",
                name = plan.title.trim().to_string()
            );
            let (status, priority) = (plan.status.clone(), plan.priority);
            view! {
                <Row title=plan.title href=here.one(Concept::Plans, id) says=words::gist(&plan.description)
                    facts=ViewFnOnce::from(move || view! {
                        {shown(&status)}
                        <Priority of=Some(priority) />
                        <Done of=of_it(done, id) />
                        <InProject id=project />
                    })
                    menu=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton vw-bouton--petit po-row-does" aria-label=label disabled=is_taken
                            on:click=move |_| starts.set(Some(kept.get_value()))>
                            {icon(lu::LuPlay)}{tr!("siteOps.runTargetDialog.launch")}
                        </button>
                    }) />
            }
        };
        view! { <Each of=self.all row=row /> }
    }

    pub fn more(self) -> impl IntoView {
        let plans = self.plans;
        let are_more = Memo::new(move |_| plans.total().is_some_and(|all| plans.ids().len() < all));
        view! {
            <Show when=move || are_more.get()>
                <button type="button" class="vw-bouton vw-bouton--petit po-more" on:click=move |_| plans.more()>
                    {tr!("ui.loadMore.more")}
                </button>
            </Show>
        }
    }

    /// How the one that is started is carried out, and by whom. It is looked at once it runs.
    pub fn sheet(self) -> impl IntoView {
        let (here, starts) = (Here::using(), self.starts);
        let go = StoredValue::new_local(use_navigate());
        move || {
            let plan = starts.get()?;
            let open = RwSignal::new(true);
            Effect::new(move |_| {
                if !open.get() {
                    starts.set(None);
                }
            });
            let slug = here
                .projects
                .known()
                .and_then(|all| all.into_iter().find(|it| Some(it.id) == plan.project_id))
                .map(|it| it.slug);
            let page = here.one(Concept::Plans, plan.id);
            let started = Callback::new(move |()| {
                let to = format!("{}/runner", page.get_untracked());
                go.try_with_value(|go| go(nav::within(&to), NavigateOptions::default()));
            });
            Some(
                view! { <Start plan=plan.id title=plan.title project=slug open=open on_done=started /> },
            )
        }
    }
}

#[component]
pub fn Automation() -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status) = (kept("q"), kept("status"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([("q", looked_for), ("status", status)]);
    let wanted = RwSignal::new(AT_ONCE);
    // What one looks for changed: it begins again from the last ones.
    Effect::watch(
        move || (looked_for.get(), status.get()),
        move |_, _, _| wanted.set(AT_ONCE),
        false,
    );
    let all = reading(move || {
        for what in [EntityType::Runner, EntityType::Plan] {
            live.follow(what);
        }
        let (slug, status) = (here.slug.get(), status.get());
        let search = looked_for.read().trim().to_string();
        runs(wanted.get(), slug, status, search)
    });
    let again = Callback::new(move |()| all.again());
    let read = Memo::new(move |_| all.ready());
    let groups = Memo::new(move |_| {
        let known = read.get().map(|it| it.all).unwrap_or_default();
        let now = Moment::now();
        parts(known, |it| {
            Recency::of(&Moment::at(it.started_at.timestamp_millis()), &now)
        })
    });
    let of = move |part: Part| {
        Memo::new(move |_| {
            let groups = groups.read();
            let known = groups.iter().find(|(it, _)| *it == part);
            known.map(|(_, runs)| runs.clone()).unwrap_or_default()
        })
    };
    let sums = Memo::new(move |_| {
        let read = read.read();
        Sums::of(read.as_ref().map_or(&[][..], |it| &it.all))
    });
    let at_work = Memo::new(move |_| {
        let read = read.read();
        let runs = read.iter().flat_map(|it| &it.all);
        let go_on = runs.filter(|it| it.is_running());
        go_on.map(|it| it.plan_id).collect::<HashSet<_>>()
    });

    let ready = ToStart::read(
        move || looked_for.read().trim().to_string(),
        move |id| at_work.read().contains(&id),
    );

    let statuses = RUN_IS.map(|it| Choice::new(it, run_is(it).1));
    let statuses = StoredValue::new(with_all(tr!("pipeline.dashboard.status.all"), statuses));
    let on = Signal::derive(move || {
        let status = status.get();
        let known = (!status.is_empty()).then(|| run_is(&status).1);
        known.into_iter().collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| status.set(String::new()));
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };
    let is_filtered =
        Memo::new(move |_| !on.read().is_empty() || !looked_for.read().trim().is_empty());
    let nothing = move || match is_filtered.get() {
        true => view! {
            <Empty title=tr!("pipeline.dashboard.emptyFilteredTitle") says=tr!("pipeline.dashboard.emptyFilteredBody")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("pipeline.dashboard.clear")}</button>
                }) />
        },
        false => view! {
            <Empty title=tr!("pipeline.dashboard.emptyPristineTitle") says=tr!("pipeline.dashboard.emptyPristineBody") />
        },
    };
    let shape = Memo::new(move |_| {
        all.state
            .with(|answer| Shape::of(answer, |it| it.all.is_empty()))
    });
    let part = move |part: Part| {
        let runs = of(part);
        let row = move |run| view! { <RunRow run=run again=again /> };
        view! {
            <ListGroup title=part.title() count=Signal::derive(move || runs.read().len())>
                <Each of=runs row=row />
            </ListGroup>
        }
    };
    let went = move || -> Vec<Part> {
        let groups = groups.read();
        let parts = groups.iter().map(|(it, _)| *it);
        parts.filter(|it| *it != Part::GoesOn).collect()
    };
    let list = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Shape::Failed(why) => view! {
            <TryAgain title=tr!("pipeline.dashboard.loadFailed") why=why again=again />
        }
        .into_any(),
        Shape::Nothing => nothing().into_any(),
        Shape::Something => view! {
            <Totals of=sums />
            <Show when=move || { sums.read().go_on > 0 }>{part(Part::GoesOn)}</Show>
        }
        .into_any(),
    };
    // What only waits comes before what is over: it is what one can do here.
    let waits = move || {
        let is_it = status.read().is_empty() && !matches!(shape.get(), Shape::Waiting);
        is_it.then(|| view! {
            <Show when=move || !ready.all.read().is_empty()>
                <ListGroup title=tr!("pipeline.dashboard.ready") says=tr!("pipeline.dashboard.readyDescription") count=ready.count>
                    {ready.rows(Signal::stored(false))}
                </ListGroup>
                {ready.more()}
            </Show>
        })
    };
    view! {
        <Page title=Concept::Automation.name() says=tr!("nomenclature.automation.description")
            under=ViewFnOnce::from(move || view! {
                <Explained key="automation" what=tr!("nomenclature.automation.what") why=tr!("nomenclature.automation.why")
                    different=tr!("nomenclature.automation.different") />
                <HowItWorks says=tr!("pipeline.dashboard.explainer") />
                <FilterBar words=typed hint=tr!("pipeline.dashboard.searchPlaceholder") on=on on_clear=clear>
                    <Select label=tr!("pipeline.dashboard.status.all") choices=statuses.get_value() value=status />
                </FilterBar>
            })>
            {list}
            {waits}
            <For each=went key=|it| *it children=part />
            <Show when=move || read.read().as_ref().is_some_and(|it| it.are_more)>
                <button type="button" class="vw-bouton po-more" on:click=move |_| wanted.update(|n| *n += AT_ONCE)>
                    {tr!("ui.loadMore.more")}
                </button>
            </Show>
        </Page>
        {ready.sheet()}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(n: u128, status: &str, day: u32, cost: f64, unknown: u32) -> PlanRunSeen {
        let run = json!({"run_id": Uuid::from_u128(n), "plan_id": Uuid::nil(), "total_tasks": 1, "current_wave": 0,
            "completed_tasks": [], "failed_tasks": [], "started_at": format!("2026-12-{day:02}T10:00:00Z"),
            "status": status, "cost_usd": cost, "unknown_cost_attempts": unknown});
        serde_json::from_value(run).unwrap()
    }

    #[test]
    fn what_goes_on_comes_first_and_the_rest_by_day() {
        let all = vec![
            run(1, "completed", 29, 0.0, 0),
            run(2, "running", 28, 0.0, 0),
            run(3, "failed", 28, 0.0, 0),
            run(4, "running", 20, 0.0, 0),
        ];
        let parts = parts(all, |it| match it.started_at.to_string() {
            at if at.starts_with("2026-12-29") => Recency::Today,
            _ => Recency::Yesterday,
        });
        let ids = |at: usize| {
            let runs = parts[at].1.iter();
            runs.map(|it| it.run_id.as_u128()).collect::<Vec<_>>()
        };
        let which: Vec<_> = parts.iter().map(|it| it.0).collect();
        assert_eq!(
            which,
            [
                Part::GoesOn,
                Part::Began(Recency::Today),
                Part::Began(Recency::Yesterday)
            ]
        );
        assert_eq!((ids(0), ids(1), ids(2)), (vec![2, 4], vec![1], vec![3]));
    }

    #[test]
    fn a_price_that_nobody_said_makes_the_sum_a_least() {
        let sums = Sums::of(&[
            run(1, "completed", 1, 1.25, 0),
            run(2, "interrupted", 1, 0.5, 0),
        ]);
        assert_eq!((sums.done, sums.failed, sums.go_on), (1, 1, 0));
        assert_eq!(sums.spent().as_deref(), Some("$1.75"));
        let sums = Sums::of(&[run(1, "completed", 1, 1.25, 2)]);
        assert_eq!(sums.spent().as_deref(), Some("≥ $1.25"));
        assert_eq!(Sums::of(&[run(1, "completed", 1, 0.0, 2)]).spent(), None);
    }
}
