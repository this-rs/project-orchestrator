//! A run of a plan: its tasks wave by wave, who does each and what they do now, what it costs, and the runs before it.

mod follows;
mod stages;
mod start;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::conversations::Execution;
use po_contract::events::EntityType;
use po_contract::plan_runs::{Budget, PlanRunSeen, RunNow, Waves};
use po_contract::plans::{PlanWhole, TasksDone};
use serde_json::json;
use uuid::Uuid;

use self::follows::{Doings, Follows};
use self::stages::{Done as Task, Stage, Wave, waves};
pub use self::start::Start;
use super::activity::runs::{GoesOn, cost, run_stands};
use super::one::{One, Without, named_here};
use super::parts::filled;
use super::plans::Done;
use crate::api::{self, Failure, encoded};
use crate::chat::{Executions, lasts};
use crate::live;
use crate::moment::{Moment, in_full, now_ms};
use crate::nav::{self, Concept};
use crate::reading::{Answer, Reading, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Each, Empty, Fact, Facts, Field, Form, Notices, OnceSure, RelativeTime, Row, RowMenu,
    Rows, RowsToCome, Section, TryAgain, copied, icon, use_notices,
};
use crate::{tr, trn};

/// How many of the runs before are listed.
const RUNS: usize = 20;

/// The page of the runs of a plan: the one that the address names, or else the last one.
#[component]
pub fn Runner() -> impl IntoView {
    let (live, id) = (live::using(), named_here());
    let plan = reading(move || {
        live.follow(EntityType::Plan);
        let at = format!("/api/plans/{}", encoded(&id.read()));
        async move { api::get::<PlanWhole>(&at).await }
    });
    let without = Without {
        not_there: tr!("planDetail.loadFailed"),
        back: Concept::Plans.name(),
        failed: tr!("planDetail.loadFailed"),
    };
    let title = |it: &PlanWhole| it.plan.title.clone();
    let page = move |id, it| view! { <Whole id=id it=it /> };
    view! { <One of=plan among=Concept::Plans title=title without=without page=page /> }
}

fn at(plan: Uuid) -> String {
    format!("/api/plans/{plan}")
}

/// Its runs, the last one first; and the one that is asked for, however old it is.
async fn runs(plan: Uuid, asked: Option<Uuid>) -> api::Asked<Vec<PlanRunSeen>> {
    let mut all: Vec<PlanRunSeen> = api::get(&format!("{}/runs?limit={RUNS}", at(plan))).await?;
    if let Some(asked) = asked.filter(|id| all.iter().all(|it| it.run_id != *id)) {
        match api::get::<PlanRunSeen>(&format!("/api/runs/{asked}")).await {
            Ok(it) if it.plan_id == plan => all.push(it),
            // An address that names the run of another plan, or none, leads to the last one of this one.
            Ok(_) => {}
            Err(why) if why.is_not_there() => {}
            Err(why) => return Err(why),
        }
    }
    Ok(all)
}

#[component]
fn Whole(id: Uuid, it: Memo<Option<PlanWhole>>) -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let query = use_query_map();
    let asked = Memo::new(move |_| query.read().get("run").and_then(|it| it.parse().ok()));
    let runs = reading(move || {
        live.follow(EntityType::Runner);
        let asked = asked.get();
        async move { runs(id, asked).await }
    });
    let run = Memo::new(move |_| {
        let all = runs.ready()?;
        let named = all.iter().find(|it| Some(it.run_id) == asked.get());
        named.or_else(|| all.first()).cloned()
    });
    let which = Memo::new(move |_| run.read().as_ref().map(|it| it.run_id));
    let goes_on = Memo::new(move |_| run.read().as_ref().is_some_and(PlanRunSeen::is_running));
    // Of the run that is under way, the server that drives it knows more than what is kept of it.
    let now = reading(move || {
        live.follow(EntityType::Runner);
        let goes_on = goes_on.get();
        async move {
            if !goes_on {
                return Ok(None);
            }
            let now: RunNow = api::get(&format!("{}/run/status", at(id))).await?;
            Ok(now.running.then_some((now, now_ms())))
        }
    });
    let order = reading(move || {
        for what in [EntityType::Plan, EntityType::Task] {
            live.follow(what);
        }
        async move { api::get::<Waves>(&format!("{}/waves", at(id))).await }
    });
    let done = reading(move || {
        live.follow(EntityType::Runner);
        let run = which.get();
        async move {
            let Some(run) = run else {
                return Ok(Vec::new());
            };
            let at = format!("/api/runs/{run}/agent-executions");
            let all = api::get::<Vec<Execution>>(&at).await?;
            Ok(all.into_iter().map(|it| (run, it)).collect())
        }
    });
    let all = Memo::new(move |_| {
        let (run, order) = (run.read(), order.ready().unwrap_or_default());
        let run = run.as_ref();
        let now = now.ready().flatten();
        let now = now.as_ref().map(|(now, at)| (now, *at));
        let now = now.filter(|(now, _)| now.run_id.is_some() && now.run_id == which.get());
        // While those of another run come, the ones before are not of this one.
        let done = done.ready().unwrap_or_default().into_iter();
        let done = done.filter(|(of, _): &(Uuid, Execution)| Some(*of) == which.get());
        let done: Vec<Execution> = done.map(|(_, it)| it).collect();
        waves(&order, run, now, &done)
    });
    // The time goes by on its own: what is drawn again is what else has changed.
    let state = Memo::new(move |_| {
        let mut state = now.ready().flatten()?.0;
        for agent in &mut state.active_agents {
            agent.elapsed_secs = 0.0;
        }
        Some(state).filter(|it| it.run_id == which.get())
    });
    let at_work = Memo::new(move |_| {
        let state = state.read();
        let agents = state.iter().flat_map(|it| &it.active_agents);
        let known = agents.filter_map(|it| Some((it.task_id, it.session_id?)));
        known.collect::<Vec<_>>()
    });
    let looks = Callback::new(move |()| now.again());
    let doings = RwSignal::new(Doings::new());
    let again = Callback::new(move |()| {
        runs.again();
        now.again();
        done.again();
        order.again();
    });

    let title = Signal::derive(move || {
        let it = it.read();
        let title = it.as_ref().map(|it| it.plan.title.clone());
        title.unwrap_or_default()
    });
    let slug = move || {
        let project = it.read_untracked().as_ref()?.plan.project_id?;
        let all = here.projects.ready()?;
        Some(all.into_iter().find(|it| it.id == project)?.slug)
    };
    let starts = RwSignal::new(false);
    let plan = here.one(Concept::Plans, id);
    let page = Signal::derive(move || format!("{}/runner", plan.get()));
    let go = StoredValue::new_local(use_navigate());
    // The one that has just started is the last one: the address names it no more.
    let to_the_last = move || {
        if asked.get_untracked().is_some() {
            let to = nav::within(&page.get_untracked()).to_string();
            go.try_with_value(|go| go(&to, NavigateOptions::default()));
        }
        again.run(());
    };
    let started = Callback::new(move |()| to_the_last());

    let stopping = RwSignal::new(None::<Action>);
    let stop = move || stops(notices, id, again);
    let force = move || {
        let force = cancels(notices, id, "force-cancel", again);
        let force = Action::new(tr!("front.run.force"), lu::LuBan, force);
        force.once_sure(tr!("front.run.forceTitle"), tr!("front.run.forceSays"))
    };
    // There is something left to do: a plan whose tasks are all done has nothing to start.
    let is_left = Memo::new(move |_| {
        let all = all.read();
        let mut tasks = all.iter().flat_map(|it| &it.tasks);
        tasks.any(|it| !it.stage.is_done())
    });
    let does = move || {
        let main = match (goes_on.get(), is_left.get()) {
            (true, _) => Some(
                view! {
                    <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| stopping.set(Some(stop()))>
                        {icon(lu::LuSquare)}{tr!("front.run.stop")}
                    </button>
                }
                .into_any(),
            ),
            (false, true) => {
                let says = match which.get() {
                    None => tr!("siteOps.runTargetDialog.launch"),
                    Some(_) => tr!("siteOps.runnerHeader.relaunch"),
                };
                Some(
                    view! {
                        <button type="button" class="vw-bouton vw-bouton--primaire vw-bouton--petit" on:click=move |_| starts.set(true)>
                            {icon(lu::LuPlay)}{says}
                        </button>
                    }
                    .into_any(),
                )
            }
            (false, false) => None,
        };
        let copies = which.get().map(|run| {
            Action::new(
                tr!("siteOps.runnerHeader.copyRunId"),
                lu::LuHash,
                move || {
                    copied(
                        notices,
                        run.to_string(),
                        tr!("siteOps.runnerHeader.runIdCopied"),
                    )
                },
            )
        });
        let force = goes_on.get().then(force);
        let more: Vec<Action> = copies.into_iter().chain(force).collect();
        view! {
            {main}
            {(!more.is_empty()).then(|| view! { <RowMenu of=title actions=more /> })}
        }
    };
    let facts = move || {
        let run = run.get()?;
        let waves = Signal::derive(move || all.read().len());
        Some(view! { <Heading run=run now=state waves=waves /> })
    };
    let order_shape = Memo::new(move |_| match order.get() {
        Answer::Waiting => Some(Err(None)),
        Answer::Failed(why) => Some(Err(Some(why))),
        Answer::Ready(it) => (!it.waves.is_empty()).then_some(Ok(())),
    });
    let numbers = Memo::new(move |_| all.read().iter().map(|it| it.number).collect::<Vec<_>>());
    let can_retry = Signal::derive(move || !goes_on.get());
    let retried = Callback::new(move |()| to_the_last());
    let order = move || match order_shape.get() {
        Some(Err(None)) => view! { <RowsToCome rows=4 /> }.into_any(),
        Some(Err(Some(why))) => {
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        None => view! { <Empty title=tr!("front.run.noTask") says=tr!("front.run.noTaskSays") /> }
            .into_any(),
        Some(Ok(())) => view! {
            <For each=move || numbers.get() key=|n| *n let(n)>
                <OneWave plan=id number=n all=all doings=doings can_retry=can_retry then=retried />
            </For>
        }
        .into_any(),
    };
    let wrong = move || match runs.get() {
        Answer::Failed(why) => Some(wrong_runs(why, again)),
        _ => None,
    };
    let stopped = move || {
        let why = run.read().as_ref()?.stopped_because.clone()?;
        Some(view! { <p class="po-run-error" role="alert"><bdi>{why}</bdi></p> })
    };
    let follows = move || {
        let run = goes_on.get().then(|| which.get()).flatten()?;
        Some(view! { <Follows run=run now=doings at_work=at_work ended=again looks=looks /> })
    };
    view! {
        <article class="po-page">
            <header class="po-thing">
                <div class="po-parents">
                    <a class="po-parent" href=plan>{icon(Concept::Plans.icon())}<bdi>{tr!("siteOps.runnerHeader.openPlan")}</bdi></a>
                </div>
                <div>
                    <h1><bdi>{title}</bdi></h1>
                    <div class="po-thing-does">{does}</div>
                </div>
                <div class="po-row-facts">{facts}</div>
            </header>
            {wrong}
            {stopped}
            <Show when=move || run.read().is_some()><Spends run=run now=state plan=id again=again /></Show>
            <Section title=tr!("siteOps.runnerDashboard.waves") says=tr!("siteOps.runnerDashboard.explainer")
                count=Signal::derive(move || Some(all.read().len()).filter(|n| *n > 0))>
                {order}
            </Section>
            <Section title=tr!("planDetail.runner.history")>
                <History runs=runs which=which page=page />
            </Section>
            {follows}
        </article>
        <OnceSure asked=stopping />
        {move || starts.get().then(|| view! {
            <Start plan=id title=title.get_untracked() project=slug() open=starts on_done=started />
        })}
    }
}

/// Asks that the run of this plan ends, and says how it went.
fn cancels(
    notices: Notices,
    plan: Uuid,
    how: &'static str,
    then: Callback<()>,
) -> impl Fn() + Copy + Send + Sync + 'static {
    move || {
        leptos::task::spawn_local(async move {
            let to = format!("{}/run/{how}", at(plan));
            match api::change(Method::POST, &to, None::<&()>).await {
                Ok(()) => notices.done(tr!("front.run.stopped")),
                Err(why) => notices.failed(why.said()),
            }
            then.run(());
        });
    }
}

/// Stops the run of a plan, once one is sure.
pub fn stops(notices: Notices, plan: Uuid, then: Callback<()>) -> Action {
    let stop = cancels(notices, plan, "cancel", then);
    let stop = Action::new(tr!("front.run.stop"), lu::LuSquare, stop);
    stop.once_sure(tr!("front.run.stopTitle"), tr!("front.run.stopSays"))
}

fn wrong_runs(why: Failure, again: Callback<()>) -> impl IntoView {
    view! { <TryAgain title=tr!("siteOps.runnerDashboard.unavailable") why=why again=again /> }
}

/// Who, or what, started it. Somebody asked for it in a conversation: it opens over the page.
fn by(run: &PlanRunSeen) -> AnyView {
    let says = match run.started_by() {
        "manual" => tr!("front.protocols.by.hand"),
        "chat" => tr!("front.run.by.chat"),
        "schedule" => tr!("front.run.by.schedule"),
        "webhook" => tr!("front.run.by.webhook"),
        "event" => tr!("front.run.by.event"),
        _ => return ().into_any(),
    };
    match run.asked_in() {
        Some(session) => {
            let href = Here::using().leads_to("chat_session", &session.to_string());
            view! { <a class="po-link po-fact" href=move || href.get()>{icon(lu::LuMessageCircle)}<bdi>{says}</bdi></a> }
                .into_any()
        }
        None => view! { <Fact says=says /> }.into_any(),
    }
}

/// How a run stands or went, in a line of a list.
pub fn told(run: &PlanRunSeen) -> impl IntoView + use<> {
    let done = Signal::stored(Some(TasksDone {
        total: run.total_tasks as u32,
        completed: run.completed_tasks.len() as u32,
    }));
    view! {
        {run_stands(&run.status)}
        <Done of=done />
        {failed(run.failed_tasks.len())}
        <Took run=run.clone() />
        {cost(run.cost_usd).map(|says| view! { <Fact drawing=lu::LuCoins says=says /> })}
        {by(run)}
    }
}

/// How long it took, or has taken so far.
#[component]
fn Took(run: PlanRunSeen) -> impl IntoView {
    let from = run.started_at.timestamp_millis();
    match run.completed_at {
        Some(to) => view! { <Fact drawing=lu::LuClock says=lasts(to.timestamp_millis() - from) /> }
            .into_any(),
        None if run.is_running() => view! { <GoesOn from=from /> }.into_any(),
        // Nobody knows when it stopped.
        None => ().into_any(),
    }
}

fn failed(n: usize) -> Option<impl IntoView> {
    (n > 0).then(|| {
        let says = tr!("siteOps.runnerHeader.failed", count = n);
        view! { <span class=format!("po-status {}", Stage::Failed.tone().class())>{says}</span> }
    })
}

/// Where it is, in one line.
#[component]
fn Heading(run: PlanRunSeen, now: Memo<Option<RunNow>>, waves: Signal<usize>) -> impl IntoView {
    let (kept, total) = (run.completed_tasks.len(), run.total_tasks);
    let done = Signal::derive(move || {
        let now = now.read().as_ref().map(|it| it.tasks_completed);
        let completed = now.unwrap_or(kept).max(kept).min(total);
        Some(TasksDone {
            total: total as u32,
            completed: completed as u32,
        })
    });
    let wave = run.current_wave;
    let wave = move || {
        let now = now.read().as_ref().and_then(|it| it.current_wave);
        let wave = now.unwrap_or(wave);
        let is_in = tr!("siteOps.runnerHeader.wave", wave = wave);
        let of = match waves.get() {
            0 => is_in,
            all => format!("{is_in}/{all}"),
        };
        (wave > 0).then(|| view! { <Fact drawing=lu::LuLayers says=of /> })
    };
    let branch = Some(run.git_branch.clone()).filter(|it| !it.is_empty());
    let ms = run.started_at.timestamp_millis();
    view! {
        {run_stands(&run.status)}
        <Done of=done />
        {failed(run.failed_tasks.len())}
        {wave}
        <Took run=run.clone() />
        {by(&run)}
        {branch.map(|says| view! { <Fact drawing=lu::LuGitBranch says=says /> })}
        <RelativeTime ms=ms />
    }
}

/// `12 345`: a space every three digits, that no line breaks.
fn spaced(n: u64) -> String {
    let digits = n.to_string();
    let first = digits.len() % 3;
    let mut said = digits[..first].to_string();
    for (i, digit) in digits[first..].char_indices() {
        if i % 3 == 0 && !said.is_empty() {
            said.push('\u{202f}');
        }
        said.push(digit);
    }
    said
}

/// What it costs: what is spent, of how much, and what one can change of it while it goes on.
#[component]
fn Spends(
    run: Memo<Option<PlanRunSeen>>,
    now: Memo<Option<RunNow>>,
    plan: Uuid,
    again: Callback<()>,
) -> impl IntoView {
    let changes = RwSignal::new(false);
    let most = Memo::new(move |_| {
        let now = now.get()?;
        (now.max_cost_usd > 0.0).then_some(now.max_cost_usd)
    });
    let items = move || {
        let run = run.get()?;
        let now = now.get();
        let spent = now.as_ref().map_or(run.cost_usd, |it| it.cost_usd);
        let notional = now.as_ref().map_or(run.notional_usd, |it| it.notional_usd);
        let tokens = now.as_ref().map_or(run.tokens_used, |it| it.tokens_used);
        // No price is not a price of nothing.
        let is_unknown = spent == 0.0 && (run.unknown_cost_attempts > 0 || tokens > 0);
        let spent = match is_unknown {
            true => tr!("front.run.noPrice"),
            false => format!("${spent:.2}"),
        };
        let of = most.get().map(|most| format!(" / ${most:.2}"));
        let edit = most.get().map(|_| {
            view! {
                <button type="button" class="po-link" on:click=move |_| changes.set(true)>{tr!("siteOps.budgetEditor.edit")}</button>
            }
        });
        let budget = view! { <span class="po-run-spent">{spent}{of}</span>{edit} }.into_any();
        let mut all = vec![(tr!("siteOps.statsRow.budget"), budget)];
        if let Some(says) = cost(notional) {
            all.push((tr!("front.run.notional"), says.into_any()));
        }
        if tokens > 0 {
            let of = now.as_ref().and_then(|it| it.max_tokens);
            let of = of.map(|it| format!(" / {}", spaced(it)));
            let says = format!("{}{}", spaced(tokens), of.unwrap_or_default());
            all.push((tr!("front.run.tokens"), says.into_any()));
        }
        if let Some(cwd) = run.cwd {
            all.push((
                tr!("front.run.where"),
                view! { <code dir="ltr">{cwd}</code> }.into_any(),
            ));
        }
        Some(view! { <Facts items=all /> })
    };
    view! {
        <section class="po-card" aria-label=tr!("siteOps.statsRow.budget")>{items}</section>
        {move || changes.get().then(|| view! { <ChangeBudget plan=plan now=most.get_untracked() open=changes on_done=again /> })}
    }
}

#[component]
fn ChangeBudget(
    plan: Uuid,
    now: Option<f64>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let typed = RwSignal::new(now.map(|it| it.to_string()).unwrap_or_default());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None));
    let save = move || {
        let Ok(Some(max_cost_usd)) = start::amount(filled(typed)) else {
            wrong.set(Some(tr!("front.run.noAmount")));
            return;
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let to = format!("{}/run/budget", at(plan));
            match api::change(Method::PATCH, &to, Some(&Budget { max_cost_usd })).await {
                Ok(()) => {
                    notices.done(tr!("siteOps.runnerDashboard.budgetUpdated"));
                    open.try_set(false);
                    on_done.run(());
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                }
            }
            busy.try_set(false);
        });
    };
    view! {
        <Form title=tr!("siteOps.budgetEditor.edit") save=tr!("siteSkills.common.save") open=open busy=busy on_save=save>
            <Field label=tr!("front.run.budgetUsd") value=typed error=wrong autofocus=true />
            <p class="po-hint">{tr!("front.run.budgetSays")}</p>
        </Form>
    }
}

/// The tasks that are done at the same time. One that is over is folded, and what one folds stays so.
#[component]
fn OneWave(
    plan: Uuid,
    number: usize,
    all: Memo<Vec<Wave>>,
    doings: RwSignal<Doings>,
    can_retry: Signal<bool>,
    then: Callback<()>,
) -> impl IntoView {
    let it = Memo::new(move |before: Option<&Option<Wave>>| {
        let all = all.read();
        let now = all.iter().find(|it| it.number == number).cloned();
        now.or_else(|| before.cloned().flatten())
    });
    let stage = Memo::new(move |_| it.read().as_ref().map_or(Stage::Waits, Wave::stage));
    let is_only = Memo::new(move |_| all.read().len() < 2);
    let folded = RwSignal::new(None::<bool>);
    let is_open = Memo::new(move |_| match folded.get() {
        Some(folded) => !folded,
        None => is_only.get() || !stage.get().is_done(),
    });
    let ids = Memo::new(move |_| {
        let it = it.read();
        let tasks = it.iter().flat_map(|it| &it.tasks);
        tasks.map(|it| it.id).collect::<Vec<_>>()
    });
    let count = Memo::new(move |_| {
        let it = it.read();
        it.as_ref().map_or((0, 0, 0), |it| {
            (
                it.count(Stage::is_done),
                it.tasks.len(),
                it.count(|it| it == Stage::Failed),
            )
        })
    });
    let done = Signal::derive(move || {
        let (completed, total, _) = count.get();
        Some(TasksDone {
            total: total as u32,
            completed: completed as u32,
        })
    });
    let apart = move || {
        let is_apart = it.read().as_ref().is_some_and(|it| it.is_apart);
        is_apart.then(|| view! { <p class="po-hint">{tr!("front.run.apart")}</p> })
    };
    let name = tr!("front.run.wave", n = number);
    let label = name.clone();
    view! {
        <section class="po-wave">
            <h3>
                <button type="button" aria-expanded=move || is_open.get().to_string() on:click=move |_| folded.set(Some(is_open.get_untracked()))>
                    {icon(lu::LuChevronDown)}<b>{name}</b>
                    {move || {
                        let stage = stage.get();
                        let says = match (stage, count.get().2) {
                            (Stage::Failed, n) => tr!("siteOps.runnerHeader.failed", count = n),
                            _ => stage.word(),
                        };
                        view! { <span class=format!("po-status {}", stage.tone().class())>{icon(stage.tone().icon())}{says}</span> }
                    }}
                    <Done of=done />
                </button>
            </h3>
            <Show when=move || is_open.get()>
                {apart}
                <Rows label=label.clone()>
                    <For each=move || ids.get() key=|id| *id let(id)>
                        <OneTask plan=plan id=id wave=it doings=doings can_retry=can_retry then=then />
                    </For>
                </Rows>
            </Show>
        </section>
    }
}

/// A task: how it stands, what its assistant does now, and what was done of it.
#[component]
fn OneTask(
    plan: Uuid,
    id: Uuid,
    wave: Memo<Option<Wave>>,
    doings: RwSignal<Doings>,
    can_retry: Signal<bool>,
    then: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let it = Memo::new(move |before: Option<&Option<Task>>| {
        let wave = wave.read();
        let tasks = wave.iter().flat_map(|it| &it.tasks);
        let now = tasks.clone().find(|it| it.id == id).cloned();
        now.or_else(|| before.cloned().flatten())
    });
    let title = it.with_untracked(|it| it.as_ref().and_then(|it| it.title.clone()));
    let title = title.filter(|it| !it.trim().is_empty());
    let title = title.unwrap_or_else(|| tr!("tasks.list.untitled"));
    let stage = Memo::new(move |_| it.read().as_ref().map_or(Stage::Waits, |it| it.stage));
    let session = Memo::new(move |_| it.read().as_ref()?.session);
    // It is counted from what is read each time: a moment more or less is the same start.
    let since = Memo::new(move |before: Option<&Option<i64>>| {
        let now = it.read().as_ref().and_then(|it| it.since);
        let same = |was: i64, now: i64| (was - now).abs() < 3_000;
        match (before.copied().flatten(), now) {
            (Some(was), Some(now)) if same(was, now) => Some(was),
            _ => now,
        }
    });
    let tries = Memo::new(move |_| it.get().map(|it| it.tries).unwrap_or_default());
    let time = move || match since.get() {
        Some(from) => Some(view! { <GoesOn from=from /> }.into_any()),
        None => {
            let tries = tries.read();
            let spent = tries
                .iter()
                .filter_map(|it| Some(it.completed_at? - it.started_at));
            let spent: i64 = spent.map(|it| it.num_milliseconds().max(0)).sum();
            (spent > 0).then(|| view! { <Fact drawing=lu::LuClock says=lasts(spent) /> }.into_any())
        }
    };
    let made = move || {
        let tries = tries.read();
        let last = tries.last()?;
        let (files, commits) = (last.files_modified.len(), last.commits.len());
        let spent = cost(tries.iter().map(|it| it.cost_usd).sum());
        let files = (files > 0).then(|| {
            trn!(
                "siteOps.waveAgentCard.fileOne",
                "siteOps.waveAgentCard.fileOther",
                files
            )
        });
        let commits = (commits > 0).then(|| {
            trn!(
                "siteOps.waveAgentCard.commitOne",
                "siteOps.waveAgentCard.commitOther",
                commits
            )
        });
        Some(view! {
            {spent.map(|says| view! { <Fact drawing=lu::LuCoins says=says /> })}
            {files.map(|says| view! { <Fact drawing=lu::LuFilePenLine says=says /> })}
            {commits.map(|says| view! { <Fact drawing=lu::LuGitCommitHorizontal says=says /> })}
            {(tries.len() > 1).then(|| view! { <Fact drawing=lu::LuRotateCcw says=tr!("front.run.tries", n = tries.len()) /> })}
        })
    };
    let doing = Memo::new(move |_| {
        let goes_on = stage.get().goes_on();
        doings.read().get(&id).cloned().filter(|_| goes_on)
    });
    let doing = move || {
        let doing = doing.get()?;
        let class = match doing.asks {
            true => "po-run-doing po-tone--warning",
            false => "po-run-doing",
        };
        Some(view! { <p class=class dir="auto">{doing.says()?}</p> })
    };
    let why = move || {
        let why = it.read().as_ref()?.why.clone()?;
        Some(view! { <p class="po-run-why" dir="auto">{why}</p> })
    };
    let unfolded = RwSignal::new(false);
    let talk = move || {
        let href = here.leads_to("chat_session", &session.get()?.to_string());
        Some(view! {
            <a class="po-link" href=move || href.get()>{icon(lu::LuMessageCircle)}<bdi>{tr!("front.now.open")}</bdi></a>
        })
    };
    let details = move || {
        (!tries.read().is_empty()).then(|| view! {
            <button type="button" class="po-link" aria-expanded=move || unfolded.get().to_string() on:click=move |_| unfolded.update(|it| *it = !*it)>
                {icon(lu::LuList)}{move || match unfolded.get() {
                    true => tr!("siteOps.waveAgentCard.hideDetails"),
                    false => tr!("siteOps.waveAgentCard.details"),
                }}
            </button>
        })
    };
    let named = StoredValue::new(title.clone());
    let retries = move || {
        leptos::task::spawn_local(async move {
            let to = format!("{}/run/tasks/{id}/retry", at(plan));
            match api::change(Method::POST, &to, Some(&json!({}))).await {
                Ok(()) => {
                    let title = named.get_value();
                    notices.done(tr!("siteOps.runnerDashboard.retrying", title = title));
                    then.run(());
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let retry = move || {
        (can_retry.get() && stage.get() == Stage::Failed).then(|| view! {
            <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| retries()>
                {icon(lu::LuRotateCcw)}{tr!("siteOps.waveAgentCard.retryTask")}
            </button>
        })
    };
    let href = here.one(Concept::Tasks, id);
    let facts = view! {
        {move || {
            let stage = stage.get();
            view! { <span class=format!("po-status {}", stage.tone().class())>{icon(stage.tone().icon())}{stage.word()}</span> }
        }}
        {time}
        {made}
        {doing}
        {why}
        <div class="po-now-does">{retry}{talk}{details}</div>
        <Show when=move || unfolded.get()>
            <div class="po-run-made">{move || view! { <Executions all=tries.get() /> }}</div>
        </Show>
    };
    let over = Signal::derive(move || stage.get() == Stage::DoneBefore);
    view! {
        <Row title=title href=MaybeProp::derive(move || Some(href.get())) over=over facts=ViewFnOnce::from(move || facts) />
    }
}

/// The runs before, and the one that is looked at.
#[component]
fn History(
    runs: Reading<Vec<PlanRunSeen>>,
    which: Memo<Option<Uuid>>,
    #[prop(into)] page: Signal<String>,
) -> impl IntoView {
    let all = Memo::new(move |_| runs.ready().unwrap_or_default());
    let last = Memo::new(move |_| all.read().first().map(|it| it.run_id));
    let row = move |run: PlanRunSeen| {
        let id = run.run_id;
        let chosen = Signal::derive(move || which.get() == Some(id));
        // The last one is what the page shows by itself.
        let href = MaybeProp::derive(move || {
            let page = page.get();
            Some(match last.get() == Some(id) {
                true => page,
                false => format!("{page}?run={id}"),
            })
        });
        let title = in_full(&Moment::at(run.started_at.timestamp_millis()));
        let facts = told(&run);
        view! { <Row title=title href=href chosen=chosen facts=ViewFnOnce::from(move || facts) /> }
    };
    view! {
        <Show when=move || runs.ready().is_some() fallback=|| view! { <RowsToCome rows=2 /> }>
            <Show when=move || !all.read().is_empty() fallback=|| view! {
                <Empty title=tr!("siteOps.planRunHistory.noRuns") says=tr!("siteOps.planRunHistory.noRunsHint") />
            }>
                <Rows label=tr!("siteOps.planRunHistory.listLabel")><Each of=all row=row /></Rows>
            </Show>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_number_is_read_by_threes() {
        for (n, says) in [
            (0, "0"),
            (999, "999"),
            (1_000, "1 000"),
            (12_345_678, "12 345 678"),
        ] {
            assert_eq!(spaced(n).replace('\u{202f}', " "), says);
        }
    }
}
