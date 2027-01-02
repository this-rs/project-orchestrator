//! The day of whoever reads, and what of this workspace could go in it. A day belongs to an account, not to a
//! workspace: what it holds of the others is counted here, and never lost when it is put in another order.

mod word;

use std::collections::HashSet;

use futures_util::future::join_all;
use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::operations::{Day, SetDay};
use po_contract::plans::PlanSeen;
use po_contract::tasks::{TaskListed, TaskPlace, TaskSeen, TaskStatus, TaskWhole};
use uuid::Uuid;

use self::word::{Ask, InAWord, Planned};
use super::activity::bands::Stopped;
use super::activity::now::Now;
use super::automation::ToStart;
use super::operations::show;
use super::tasks::{Edit, InPlan, TaskRow, at, change, tasks, title_of, to_status};
use crate::api::{self, Asked, Failure, with_query};
use crate::live;
use crate::moment::Moment;
use crate::nav::Concept;
use crate::reading::{Paged, Reading, reading};
use crate::shell::{Here, PageOf};
use crate::ui::{
    Empty, ListGroup, More, Page, Rows, Section, Status, Tone, icon, percent, use_notices,
};
use crate::{tr, trn};

/// How many are read at once, of what is under way and of what waits.
const AT_ONCE: usize = 20;
/// The plans whose next task is looked for: those that matter most.
const PLANS: &str = "20";

/// How much of what is only to be read is there first: none of it waits.
const READ_FIRST: usize = 4;

/// A day, seen from a workspace.
#[derive(Clone, PartialEq)]
struct Seen {
    /// All that it holds, in order.
    ids: Vec<Uuid>,
    /// Those of this workspace, in the same order.
    ours: Vec<TaskListed>,
    /// The others.
    elsewhere: usize,
}

/// `None`: it was deleted since, or its plan was.
fn if_there<T>(asked: Asked<T>) -> Asked<Option<T>> {
    match asked {
        Ok(it) => Ok(Some(it)),
        Err(why) if why.is_not_there() => Ok(None),
        Err(why) => Err(why),
    }
}

/// What a day holds. Two reads for each of its tasks: it costs what the day is long, not what the workspace holds.
async fn seen(date: String, projects: HashSet<Uuid>) -> Asked<Seen> {
    let day: Day = api::get(&with_query("/api/day-plan", &[("date", Some(&*date))])).await?;
    if day.date != date {
        return Err(Failure::Inconsistent);
    }
    let mut planned = day.tasks;
    planned.sort_by_key(|it| it.order);
    let ids: Vec<Uuid> = planned.into_iter().map(|it| it.id).collect();
    let read = ids.iter().map(|id| async move {
        let place = if_there(api::get::<TaskPlace>(&format!("{}/plan", at(*id))).await)?;
        let Some(place) = place else { return Ok(None) };
        let whole = if_there(api::get::<TaskWhole>(&at(*id)).await)?;
        Ok(whole.map(|whole| (whole.task, place)))
    });
    let read = join_all(read)
        .await
        .into_iter()
        .collect::<Asked<Vec<_>>>()?;
    let (mut ours, mut elsewhere) = (Vec::new(), 0);
    for (task, place) in read.into_iter().flatten() {
        if place.project.is_some_and(|it| projects.contains(&it.id)) {
            let (plan_id, plan_title) = (place.plan_id, place.plan_title);
            ours.push(TaskListed {
                task,
                plan_id,
                plan_title,
            });
        } else {
            elsewhere += 1;
        }
    }
    Ok(Seen {
        ids,
        ours,
        elsewhere,
    })
}

/// The whole order, once `id` has traded places with its neighbour among those that are shown.
fn moved(ids: &[Uuid], shown: &[Uuid], id: Uuid, down: bool) -> Option<Vec<Uuid>> {
    let rank = shown.iter().position(|it| *it == id)?;
    let other = if down {
        rank.checked_add(1)?
    } else {
        rank.checked_sub(1)?
    };
    let other = *shown.get(other)?;
    let (a, b) = (
        ids.iter().position(|it| *it == id)?,
        ids.iter().position(|it| *it == other)?,
    );
    let mut ids = ids.to_vec();
    ids.swap(a, b);
    Some(ids)
}

/// Those that can be started now: the next one of each plan in progress.
async fn next(workspace: String) -> Asked<Vec<TaskListed>> {
    let query = [
        ("workspace_slug", Some(&*workspace)),
        ("status", Some("in_progress")),
        ("sort_by", Some("priority")),
        ("limit", Some(PLANS)),
    ];
    let plans: PageOf<PlanSeen> = api::get(&with_query("/api/plans", &query)).await?;
    let read = plans.items.into_iter().map(|plan| async move {
        let at = format!("/api/plans/{}/next-task", plan.id);
        let task = if_there(api::get::<Option<TaskSeen>>(&at).await)?.flatten();
        Ok(task.map(|task| TaskListed {
            task,
            plan_id: plan.id,
            plan_title: plan.title,
        }))
    });
    let read = join_all(read)
        .await
        .into_iter()
        .collect::<Asked<Vec<_>>>()?;
    let mut next: Vec<TaskListed> = read.into_iter().flatten().collect();
    next.sort_by_key(|it| std::cmp::Reverse(it.task.priority));
    Ok(next)
}

/// What is done to the day, and what the lists say of it.
#[derive(Clone, Copy)]
struct Agenda {
    date: StoredValue<String>,
    day: Reading<Seen>,
    /// A write is under way: the next one waits for what this one makes of the day.
    busy: RwSignal<bool>,
    edits: RwSignal<Option<TaskSeen>>,
}

impl Agenda {
    fn write(self, method: Method, at: String, with: Option<SetDay>) {
        if self.busy.get_untracked() {
            return;
        }
        self.busy.set(true);
        let notices = use_notices();
        leptos::task::spawn_local(async move {
            let done = api::change(method, &at, with.as_ref()).await;
            if self.busy.try_set(false).is_some() {
                return;
            }
            if let Err(why) = done {
                notices.failed(why.said());
            }
            self.day.again();
        });
    }

    fn put(self, id: Uuid, there: bool) {
        let method = if there { Method::POST } else { Method::DELETE };
        let date = self.date.get_value();
        let at = format!("/api/day-plan/tasks/{id}");
        self.write(method, with_query(&at, &[("date", Some(&*date))]), None);
    }

    fn carry(self, id: Uuid, down: bool) {
        let Some(day) = self.day.ready() else { return };
        let shown: Vec<Uuid> = day.ours.iter().map(|it| it.task.id).collect();
        let Some(ids) = moved(&day.ids, &shown, id, down) else {
            return;
        };
        let (date, at) = (self.date.get_value(), "/api/day-plan".to_string());
        self.write(Method::PUT, at, Some(SetDay { date, ids }));
    }

    fn holds(self, id: Uuid) -> bool {
        let day = self.day.ready();
        day.is_some_and(|day| day.ids.contains(&id))
    }

    /// A button of a row, whose name says what it is for.
    fn button(self, says: String, drawing: Icon, off: bool, run: impl Fn() + 'static) -> AnyView {
        view! {
            <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit po-fact--leads" aria-label=says.clone()
                title=says disabled=move || off || self.busy.get() on:click=move |_| run()>{icon(drawing)}</button>
        }
        .into_any()
    }

    /// One that is not in the day: it can go there. `why`: what else is known of it.
    fn other(self, it: TaskListed, again: Callback<()>, why: ViewFnOnce) -> impl IntoView {
        let id = it.task.id;
        let (plan, title) = (it.plan_id, it.plan_title);
        view! {
            <TaskRow task=it.task edits=self.edits stands=Callback::new(|_| ()) again=again
                facts=ViewFnOnce::from(move || view! {
                    <InPlan id=plan title=title />
                    {why.run()}
                    <button type="button" class="vw-bouton vw-bouton--petit po-fact--leads" disabled=self.busy
                        on:click=move |_| self.put(id, true)>{icon(lu::LuPlus)}{tr!("front.today.add")}</button>
                }) />
        }
    }
}

fn is_done(it: &TaskListed) -> bool {
    it.task.status == TaskStatus::Completed
}

/// The day itself, in the order that one wants. What is done leaves the list, and stays in the day.
fn planned(agenda: Agenda) -> impl IntoView {
    let count = Signal::derive(move || {
        let left = agenda
            .day
            .ready()?
            .ours
            .into_iter()
            .filter(|it| !is_done(it));
        Some(left.count()).filter(|n| *n > 0)
    });
    let notices = use_notices();
    let begins = move |id: Uuid| {
        let done = tr!("tasks.toast.statusUpdated");
        change(notices, id, to_status(TaskStatus::InProgress), done, || ());
    };
    let body = show(agenda.day, move |day| {
        let elsewhere = (day.elsewhere > 0).then(|| {
            let says = trn!(
                "front.today.elsewhere.one",
                "front.today.elsewhere.other",
                day.elsewhere
            );
            view! { <p class="po-hint">{says}</p> }
        });
        if day.ours.is_empty() {
            return view! {
                <Empty title=tr!("front.today.empty") says=tr!("front.today.emptyHint") />
                {elsewhere}
            }
            .into_any();
        }
        let total = day.ours.len();
        let (done, left): (Vec<_>, Vec<_>) = day.ours.into_iter().partition(is_done);
        let again = Callback::new(move |()| agenda.day.again());
        let (n, last) = (done.len(), left.len());
        // The one to begin with: the first that nobody has begun.
        let next = left
            .iter()
            .find(|it| it.task.status == TaskStatus::Pending)
            .map(|it| it.task.id);
        let row = move |it: TaskListed, moves: ViewFnOnce| {
            let id = it.task.id;
            let (plan, title) = (it.plan_id, it.plan_title);
            let begin = (next == Some(id)).then(|| view! {
                <button type="button" class="vw-bouton vw-bouton--primaire vw-bouton--petit po-fact--leads"
                    on:click=move |_| begins(id)>{icon(lu::LuPlay)}{tr!("front.day.start")}</button>
            });
            view! {
                <TaskRow task=it.task edits=agenda.edits stands=Callback::new(|_| ()) again=again
                    facts=ViewFnOnce::from(move || view! {
                        <InPlan id=plan title=title />
                        <span class="po-day-moves">
                            {begin}
                            {moves.run()}
                            {agenda.button(tr!("front.today.remove"), lu::LuX, false, move || agenda.put(id, false))}
                        </span>
                    }) />
            }
        };
        let rows = left.into_iter().enumerate().map(|(rank, it)| {
            let id = it.task.id;
            let moves = ViewFnOnce::from(move || view! {
                {agenda.button(tr!("front.today.up"), lu::LuArrowUp, rank == 0, move || agenda.carry(id, false))}
                {agenda.button(tr!("front.today.down"), lu::LuArrowDown, rank + 1 == last, move || agenda.carry(id, true))}
            });
            row(it, moves)
        });
        let rows = rows.collect_view();
        let list = match last {
            0 => view! { <p class="po-hint">{tr!("front.day.over")}</p> }.into_any(),
            _ => view! { <Rows label=tr!("front.today.day")>{rows}</Rows> }.into_any(),
        };
        let over = done.into_iter().map(|it| row(it, ViewFnOnce::from(|| ())));
        let over = over.collect_view();
        let filled = format!("width:{}", percent(n as f64 / total as f64));
        view! {
            {(n > 0).then(|| view! {
                <p class="po-day-far">
                    <span class=format!("po-level {}", Tone::Success.class()) aria-hidden="true"><span style=filled></span></span>
                    {tr!("front.today.progress", done = n, total = total)}
                </p>
            })}
            {list}
            {(n > 0).then(|| view! {
                <ListGroup title=TaskStatus::Completed.word() count=n open=Signal::stored(last == 0)>{over}</ListGroup>
            })}
            {elsewhere}
        }
        .into_any()
    });
    view! { <Section title=tr!("front.today.day") count=count>{body}</Section> }
}

/// What a task that cannot go on waits for.
#[component]
fn WaitsFor(id: Uuid) -> impl IntoView {
    let live = live::using();
    let waits = reading(move || {
        live.follow(EntityType::Task);
        async move { api::get::<Vec<TaskSeen>>(&format!("{}/blockers", at(id))).await }
    });
    move || {
        let waits = waits.ready()?;
        let says = if waits.is_empty() {
            tr!("front.today.unknown")
        } else {
            let names = waits.iter().map(title_of).collect::<Vec<_>>().join(", ");
            tr!("front.today.waits", names = names)
        };
        let title = says.clone();
        Some(view! { <span class="po-fact" title=title><bdi>{says}</bdi></span> })
    }
}

/// A list that the day can take from: the tasks of a status, page by page, but for those that the day holds or that are
/// elsewhere on the page.
#[derive(Clone, Copy)]
struct Among {
    list: Paged<TaskListed>,
    there: Memo<Vec<Uuid>>,
    why: fn(&TaskListed) -> ViewFnOnce,
}

impl Among {
    fn read(
        agenda: Agenda,
        status: TaskStatus,
        but: impl Fn(&TaskListed) -> bool + Copy + Send + Sync + 'static,
        why: fn(&TaskListed) -> ViewFnOnce,
    ) -> Self {
        let status = status.to_string();
        let list = tasks(AT_ONCE, move || vec![("status", status.clone())]);
        let there = Memo::new(move |_| {
            let ids = list.ids().into_iter().filter(|id| !agenda.holds(*id));
            let ids = ids.filter(|id| list.one(*id).is_some_and(|it| !but(&it)));
            ids.collect::<Vec<_>>()
        });
        Self { list, there, why }
    }

    /// Those that were read and are elsewhere are not counted twice.
    fn count(self) -> usize {
        let elsewhere = self.list.ids().len() - self.there.read().len();
        let total = self.list.total().unwrap_or_default();
        total.saturating_sub(elsewhere)
    }

    fn rows(self, agenda: Agenda) -> AnyView {
        let list = self.list;
        let again = Callback::new(move |()| list.again());
        let rows = move || {
            let rows = self.there.get().into_iter().filter_map(|id| {
                let it = list.one(id)?;
                let why = (self.why)(&it);
                Some(agenda.other(it, again, why))
            });
            rows.collect_view()
        };
        view! {
            {rows}
            <Show when=move || list.ids().len() < list.total().unwrap_or_default()><More list=list /></Show>
        }
        .into_any()
    }
}

fn nothing_more(_: &TaskListed) -> ViewFnOnce {
    ViewFnOnce::from(|| ())
}

/// The lists of what else there is to do. One is there at a time: together, they are several screens long.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Rest {
    Next,
    Going,
    ToStart,
    Blocked,
    Others,
}

impl Rest {
    const ALL: [Self; 5] = [
        Self::Next,
        Self::Going,
        Self::ToStart,
        Self::Blocked,
        Self::Others,
    ];

    fn title(self) -> String {
        match self {
            Self::Next => tr!("front.today.next"),
            Self::Going => TaskStatus::InProgress.word(),
            Self::ToStart => tr!("pipeline.dashboard.ready"),
            Self::Blocked => TaskStatus::Blocked.word(),
            Self::Others => tr!("front.today.others"),
        }
    }
}

fn schedule(date: String, is_today: bool) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let asked = StoredValue::new(date);
    let now = is_today.then(|| Now::read(true));
    let day = reading(move || {
        live.follow(EntityType::DayPlan);
        live.follow(EntityType::Task);
        live.follow(EntityType::Plan);
        // Whose tasks they are is only known with the projects.
        let projects = here.projects.ready();
        let ids = projects.map(|all| all.into_iter().map(|it| it.id).collect::<HashSet<_>>());
        async move {
            match ids {
                Some(ids) => seen(asked.get_value(), ids).await,
                None => std::future::pending().await,
            }
        }
    });
    let agenda = Agenda {
        date: asked,
        day,
        busy: RwSignal::new(false),
        edits: RwSignal::new(None),
    };
    let plan = Signal::derive(move || {
        let ours = day.ready()?.ours;
        let (done, left): (Vec<_>, Vec<_>) = ours.into_iter().partition(is_done);
        let left = left.into_iter().map(|it| (it.task.id, title_of(&it.task)));
        Some(Planned {
            left: left.collect(),
            done: done.len(),
        })
    });
    // The plans that are carried out, and those that are shown with what stopped: they are not to be started from here too.
    let at_work = Memo::new(move |_| {
        let runs = now.and_then(|now| now.runs.get()).map(|it| it.plan_runs);
        let runs = runs.unwrap_or_default().into_iter();
        runs.map(|it| it.plan_id).collect::<HashSet<_>>()
    });
    let shown = Memo::new(move |_| {
        let stopped = now.map(|now| now.stopped.get()).unwrap_or_default();
        let stopped = stopped.into_iter().filter_map(|it| match it {
            Stopped::Plan(it) => it.plan.map(|it| it.id),
            Stopped::Request(_, from) => from.plan.map(|it| it.0),
        });
        stopped.chain(at_work.get()).collect::<HashSet<_>>()
    });
    let ready = reading(move || {
        live.follow(EntityType::Task);
        live.follow(EntityType::Plan);
        next(here.slug.get())
    });
    let is_next = Memo::new(move |_| {
        let all = ready.ready().unwrap_or_default();
        all.into_iter().map(|it| it.task.id).collect::<HashSet<_>>()
    });
    let why = |it: &TaskListed| {
        let id = it.task.id;
        ViewFnOnce::from(move || view! { <WaitsFor id=id /> })
    };
    let nowhere = |_: &TaskListed| false;
    // One that a plan does now is with that plan.
    let by_a_plan = move |it: &TaskListed| at_work.read().contains(&it.plan_id);
    let going = Among::read(agenda, TaskStatus::InProgress, by_a_plan, nothing_more);
    let blocked = Among::read(agenda, TaskStatus::Blocked, nowhere, why);
    let is_there = move |it: &TaskListed| is_next.read().contains(&it.task.id);
    let others = Among::read(agenda, TaskStatus::Pending, is_there, nothing_more);
    let to_start = ToStart::read(String::new, move |id| shown.read().contains(&id));

    let to_take = Memo::new(move |_| {
        let all = ready.ready().unwrap_or_default();
        let all = all.into_iter().filter(|it| !agenda.holds(it.task.id));
        all.collect::<Vec<_>>()
    });
    let count = move |it: Rest| match it {
        Rest::Next => to_take.read().len(),
        Rest::Going => going.count(),
        Rest::ToStart => to_start.count.get(),
        Rest::Blocked => blocked.count(),
        Rest::Others => others.count(),
    };
    let picked = RwSignal::new(None::<Rest>);
    // Until one picks: what can be begun now, or the first that has something.
    let open = Memo::new(move |_| {
        let has = |it: &Rest| count(*it) > 0;
        let picked = picked.get().filter(has);
        picked.or_else(|| Rest::ALL.into_iter().find(has))
    });
    let picks = move || {
        let one = |it: Rest| {
            let n = count(it);
            let is_open = move || (open.get() == Some(it)).to_string();
            (n > 0).then(|| view! {
                <button type="button" aria-pressed=is_open on:click=move |_| picked.set(Some(it))>
                    {it.title()}<small>{n}</small>
                </button>
            })
        };
        Rest::ALL.map(one).collect_view()
    };
    let taken = Memo::new(move |_| {
        let by = now?.runner.get().busy_with?;
        Some((by.plan_id, by.plan_title))
    });
    let start = move || {
        let by = move || {
            taken.get().map(|(id, title)| {
                let href = here.one(Concept::Plans, id);
                view! { <p class="po-hint">{tr!("front.now.taken")}" "<a class="po-link" href=href><bdi>{title}</bdi></a></p> }
            })
        };
        view! {
            {by}
            <Rows label=Rest::ToStart.title()>{to_start.rows(Signal::derive(move || taken.read().is_some()))}</Rows>
            {to_start.more()}
        }
        .into_any()
    };
    let to_begin = move || {
        let again = Callback::new(move |()| ready.again());
        let rows = to_take.get().into_iter();
        let rows = rows.map(move |it| agenda.other(it, again, ViewFnOnce::from(|| ())));
        rows.collect_view()
    };
    let list = move || match open.get() {
        // Nothing is left to take: either all that is ready is in the day, or nothing is ready.
        None => {
            let says = match is_next.read().is_empty() {
                true => tr!("front.today.nextEmpty"),
                false => tr!("front.today.nextTaken"),
            };
            view! { <p class="po-hint">{says}</p> }.into_any()
        }
        Some(it @ Rest::Next) => view! { <Rows label=it.title()>{to_begin}</Rows> }.into_any(),
        Some(Rest::ToStart) => start(),
        Some(it) => {
            let of = match it {
                Rest::Going => going,
                Rest::Blocked => blocked,
                _ => others,
            };
            view! { <Rows label=it.title()>{of.rows(agenda)}</Rows> }.into_any()
        }
    };
    let rest = show(ready, move |_| {
        view! {
            <div class="po-views po-picks" role="group" aria-label=tr!("front.day.rest")>{picks}</div>
            {list}
        }
        .into_any()
    });
    let lists = Callback::new(move |()| {
        day.again();
        ready.again();
        for it in [going, blocked, others] {
            it.list.again();
        }
    });
    let mine = view! {
        {planned(agenda)}
        <Section title=tr!("front.day.rest")>{rest}</Section>
    };
    let page = match now {
        None => mine.into_any(),
        Some(now) => view! {
            <InAWord now=now planned=plan />
            <Ask />
            <div class="po-day-parts"><div>
                <div>{now.asks()}{mine}</div>
                <div>{now.goes()}{now.reads(READ_FIRST)}</div>
            </div></div>
        }
        .into_any(),
    };
    view! {
        {page}
        {to_start.sheet()}
        {move || agenda.edits.get().map(|task| view! { <Edit task=task edits=agenda.edits on_done=lists /> })}
    }
}

#[component]
pub fn Today() -> impl IntoView {
    let now = Moment::now();
    let local = format!("{:04}-{:02}-{:02}", now.year, now.month.0, now.day);
    let today = StoredValue::new(local.clone());
    let date = use_query_map()
        .get_untracked()
        .get("date")
        .filter(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").is_ok())
        .unwrap_or(local);
    let day = RwSignal::new(date);
    crate::address::keep([("date", day)]);
    let pick = move |event| {
        let picked = event_target_value(&event);
        if !picked.is_empty() {
            day.set(picked);
        }
    };
    let of = move |date: String| {
        let is_today = today.with_value(|it| *it == date);
        schedule(date, is_today)
    };
    view! {
        <Page title=Concept::Today.name() action=ViewFnOnce::from(move || view! {
            <input type="date" class="vw-champ-saisie po-day" aria-label=tr!("front.today.date") prop:value=day on:change=pick />
        })>
            <For each=move || [day.get()] key=String::clone children=of />
        </Page>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_task_trades_places_with_the_one_that_is_shown_next_to_it_and_the_others_stay() {
        let [a, hidden, b, c] = [1, 2, 3, 4].map(Uuid::from_u128);
        let (all, shown) = ([a, hidden, b, c], [a, b, c]);
        assert_eq!(moved(&all, &shown, b, false), Some(vec![b, hidden, a, c]));
        assert_eq!(moved(&all, &shown, b, true), Some(vec![a, hidden, c, b]));
        assert_eq!(moved(&all, &shown, a, false), None);
        assert_eq!(moved(&all, &shown, c, true), None);
        assert_eq!(moved(&all, &shown, hidden, true), None);
    }
}
