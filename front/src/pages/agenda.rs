//! The day of whoever reads, and what of this workspace could go in it. A day belongs to an account, not to a
//! workspace: what it holds of the others is counted here, and never lost when it is put in another order.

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

use super::operations::show;
use super::tasks::{Edit, InPlan, TaskRow, at, tasks, title_of};
use crate::api::{self, Asked, Failure, with_query};
use crate::live;
use crate::moment::Moment;
use crate::nav::Concept;
use crate::reading::{Paged, Reading, reading};
use crate::shell::{Here, PageOf};
use crate::ui::{Empty, More, Page, Rows, Section, Status, icon, use_notices};
use crate::{tr, trn};

/// How many are read at once, of what is under way and of what waits.
const AT_ONCE: usize = 20;
/// The plans whose next task is looked for: those that matter most.
const PLANS: &str = "20";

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

/// The day itself, in the order that one wants.
fn planned(agenda: Agenda) -> impl IntoView {
    let count = Signal::derive(move || agenda.day.ready().map(|day| day.ours.len()));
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
        let done = day
            .ours
            .iter()
            .filter(|it| it.task.status == TaskStatus::Completed)
            .count();
        let again = Callback::new(move |()| agenda.day.again());
        let rows = day.ours.into_iter().enumerate().map(move |(rank, it)| {
            let id = it.task.id;
            let (plan, title) = (it.plan_id, it.plan_title);
            view! {
                <TaskRow task=it.task edits=agenda.edits stands=Callback::new(|_| ()) again=again
                    facts=ViewFnOnce::from(move || view! {
                        <InPlan id=plan title=title />
                        <span class="po-day-moves">
                            {agenda.button(tr!("front.today.up"), lu::LuArrowUp, rank == 0, move || agenda.carry(id, false))}
                            {agenda.button(tr!("front.today.down"), lu::LuArrowDown, rank + 1 == total, move || agenda.carry(id, true))}
                            {agenda.button(tr!("front.today.remove"), lu::LuX, false, move || agenda.put(id, false))}
                        </span>
                    }) />
            }
        });
        let rows = rows.collect_view();
        view! {
            <p class="po-hint">{tr!("front.today.progress", done = done, total = total)}</p>
            <Rows label=tr!("front.today.day")>{rows}</Rows>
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

/// Those of a status, page by page, but for those that the day holds or that `but` has.
fn listed(
    agenda: Agenda,
    title: String,
    list: Paged<TaskListed>,
    but: impl Fn(Uuid) -> bool + Copy + Send + Sync + 'static,
    why: fn(&TaskListed) -> ViewFnOnce,
) -> impl IntoView {
    let again = Callback::new(move |()| list.again());
    let there = Memo::new(move |_| {
        let ids = list.ids().into_iter();
        ids.filter(|id| !agenda.holds(*id) && !but(*id))
            .collect::<Vec<_>>()
    });
    // Those that were read and are elsewhere on the page are not counted twice.
    let count = Signal::derive(move || {
        let elsewhere = list.ids().len() - there.read().len();
        Some(list.total()?.saturating_sub(elsewhere))
    });
    let rows = move || {
        let rows = there.get().into_iter().filter_map(|id| {
            let it = list.one(id)?;
            let why = why(&it);
            Some(agenda.other(it, again, why))
        });
        rows.collect_view()
    };
    let title = StoredValue::new(title);
    view! {
        <Show when=move || count.get().is_some_and(|n| n > 0)>
            <Section title=title.get_value() count=count>
                <Rows label=title.get_value()>{rows}</Rows>
                <Show when=move || list.ids().len() < list.total().unwrap_or_default()><More list=list /></Show>
            </Section>
        </Show>
    }
}

fn nothing_more(_: &TaskListed) -> ViewFnOnce {
    ViewFnOnce::from(|| ())
}

fn schedule(date: String) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let asked = StoredValue::new(date);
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
    let ready = reading(move || {
        live.follow(EntityType::Task);
        live.follow(EntityType::Plan);
        next(here.slug.get())
    });
    let is_next = Memo::new(move |_| {
        let all = ready.ready().unwrap_or_default();
        all.into_iter().map(|it| it.task.id).collect::<HashSet<_>>()
    });
    let of = |status: TaskStatus| {
        let status = status.to_string();
        tasks(AT_ONCE, move || vec![("status", status.clone())])
    };
    let (going, blocked, waiting) = (
        of(TaskStatus::InProgress),
        of(TaskStatus::Blocked),
        of(TaskStatus::Pending),
    );
    let next = show(ready, move |all| {
        let again = Callback::new(move |()| ready.again());
        let none = all.is_empty();
        let all: Vec<_> = all
            .into_iter()
            .filter(|it| !agenda.holds(it.task.id))
            .collect();
        if all.is_empty() && !none {
            return view! { <p class="po-hint">{tr!("front.today.nextTaken")}</p> }.into_any();
        }
        if none {
            return view! { <Empty title=tr!("front.today.nextEmpty") /> }.into_any();
        }
        let rows = all
            .into_iter()
            .map(move |it| agenda.other(it, again, ViewFnOnce::from(|| ())));
        let rows = rows.collect_view();
        view! { <Rows label=tr!("front.today.next")>{rows}</Rows> }.into_any()
    });
    let lists = Callback::new(move |()| {
        day.again();
        ready.again();
        for list in [going, blocked, waiting] {
            list.again();
        }
    });
    let why = |it: &TaskListed| {
        let id = it.task.id;
        ViewFnOnce::from(move || view! { <WaitsFor id=id /> })
    };
    view! {
        {planned(agenda)}
        {listed(agenda, TaskStatus::InProgress.word(), going, |_| false, nothing_more)}
        <Section title=tr!("front.today.next")>{next}</Section>
        {listed(agenda, TaskStatus::Blocked.word(), blocked, |_| false, why)}
        {listed(agenda, tr!("front.today.others"), waiting, move |id| is_next.read().contains(&id), nothing_more)}
        {move || agenda.edits.get().map(|task| view! { <Edit task=task edits=agenda.edits on_done=lists /> })}
    }
}

#[component]
pub fn Today() -> impl IntoView {
    let now = Moment::now();
    let local = format!("{:04}-{:02}-{:02}", now.year, now.month.0, now.day);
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
    view! {
        <Page title=Concept::Today.name() under=ViewFnOnce::from(move || view! {
            <input type="date" class="vw-champ-saisie po-day" aria-label=tr!("front.today.date") prop:value=day on:change=pick />
        })>
            <For each=move || [day.get()] key=String::clone let(date)>{schedule(date)}</For>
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
