//! What goes on around what one reads, in a line each over what one writes: what runs, and what the conversation works on.
//! Unfolded, one line for each: where it is, how long it takes, and how to stop it.

use std::collections::HashMap;

use chrono::DateTime;
use gloo_timers::callback::Interval;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{BesideTask, ConversationSeen, WorkSeen};
use po_contract::events::EntityType;
use po_contract::tasks::TaskStatus;
use uuid::Uuid;

use super::beside::{now_ms, ticks};
use super::heard::Heard;
use super::piece::lasts;
use super::ran::Ran;
use super::row::{cost, short_model};
use super::stops::{Choice, Stop, Stops};
use super::{Chat, at, title};
use crate::api;
use crate::live;
use crate::nav::Concept;
use crate::reading::{Reading, reading};
use crate::shell::Here;
use crate::talk::beside::{Kind, Under, first};
use crate::ui::{RelativeTime, icon, shown, things};
use crate::{tr, trn};

/// What runs, the largest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Who {
    /// A conversation that this one opened.
    Run,
    Workflow,
    Agent,
    Shell,
    Monitor,
}

const EVERYONE: [Who; 5] = [
    Who::Run,
    Who::Workflow,
    Who::Agent,
    Who::Shell,
    Who::Monitor,
];

impl Who {
    pub fn drawing(self) -> Icon {
        match self {
            Self::Run => lu::LuLayers,
            Self::Workflow => lu::LuWorkflow,
            Self::Agent => lu::LuBot,
            Self::Shell => lu::LuTerminal,
            Self::Monitor => lu::LuRadar,
        }
    }

    fn name(self) -> String {
        match self {
            Self::Run => tr!("chatA-activity.kindName.run"),
            Self::Workflow => tr!("chatA-activity.kindName.workflow"),
            Self::Agent => tr!("chatA-activity.kindName.agent"),
            Self::Shell => tr!("chatA-activity.kindName.shell"),
            Self::Monitor => tr!("chatA-activity.kindName.monitor"),
        }
    }

    fn count(self, n: usize) -> String {
        match self {
            Self::Run => trn!(
                "chatA-activity.kindCount.run.one",
                "chatA-activity.kindCount.run.many",
                n
            ),
            Self::Workflow => trn!(
                "chatA-activity.kindCount.workflow.one",
                "chatA-activity.kindCount.workflow.many",
                n
            ),
            Self::Agent => trn!(
                "chatA-activity.kindCount.agent.one",
                "chatA-activity.kindCount.agent.many",
                n
            ),
            Self::Shell => trn!(
                "chatA-activity.kindCount.shell.one",
                "chatA-activity.kindCount.shell.many",
                n
            ),
            Self::Monitor => trn!(
                "chatA-activity.kindCount.monitor.one",
                "chatA-activity.kindCount.monitor.many",
                n
            ),
        }
    }
}

/// One of those that run.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct One {
    pub id: String,
    pub who: Who,
    pub title: String,
    pub began: Option<i64>,
    /// Its agents that are done, and all of them.
    pub far: Option<(usize, usize)>,
    /// The server stops it by its name.
    pub task: bool,
    /// Its own conversation, and the plan that it does.
    pub run: Option<Uuid>,
    pub plan: Option<Uuid>,
    /// It runs elsewhere, and is only shown here.
    pub mirror: bool,
}

impl One {
    /// It can be stopped without the others.
    pub fn stops(&self) -> bool {
        self.task || self.run.is_some() && !self.mirror
    }
}

fn is_streaming(it: &ConversationSeen) -> bool {
    it.session.activity.as_ref().is_some_and(|it| it.streaming)
}

/// All those that run now, the largest first, then the oldest.
fn all(tasks: &[BesideTask], runs: &[ConversationSeen], under: &[Under], now: i64) -> Vec<One> {
    let time = |at: &str| {
        let at = DateTime::parse_from_rfc3339(at).ok();
        at.map(|it| it.timestamp_millis())
    };
    let task = |it: &BesideTask| {
        let who = match it.kind.as_str() {
            "monitor" => Who::Monitor,
            _ => Who::Shell,
        };
        let says = first(&it.description);
        One {
            id: it.id.clone(),
            who,
            title: match says {
                "" => who.name(),
                says => says.to_string(),
            },
            began: time(&it.started_at),
            far: None,
            task: true,
            run: None,
            plan: None,
            mirror: false,
        }
    };
    let run = |it: &ConversationSeen| {
        let by = it.spawned_by.as_ref();
        One {
            id: it.session.id.to_string(),
            who: Who::Run,
            title: title(it),
            began: it.created_at.map(|it| it.timestamp_millis()),
            far: None,
            task: false,
            run: Some(it.session.id),
            plan: by.and_then(|it| it.plan_id.as_deref()?.parse().ok()),
            mirror: it.mirror_of.is_some(),
        }
    };
    let mut all: Vec<One> = tasks.iter().map(task).collect();
    let goes = under.iter().filter(|it| it.until.is_none_or(|it| now < it));
    for it in goes.filter(|it| !tasks.iter().any(|task| task.id == it.id)) {
        let who = match it.kind {
            Kind::Workflow => Who::Workflow,
            _ => Who::Agent,
        };
        // The same agent, by its call and by its conversation.
        let own = runs.iter().find(|run| {
            let call = run
                .spawned_by
                .as_ref()
                .and_then(|by| by.tool_use_id.as_deref());
            call == Some(it.id.as_str())
        });
        all.push(One {
            id: it.id.clone(),
            who,
            title: it.title.clone().unwrap_or_else(|| who.name()),
            began: it.began,
            far: it.far,
            task: false,
            run: own.map(|it| it.session.id),
            plan: None,
            mirror: own.is_some_and(|it| it.mirror_of.is_some()),
        });
    }
    let known: Vec<Uuid> = all.iter().filter_map(|it| it.run).collect();
    let runs = runs.iter().filter(|it| is_streaming(it));
    all.extend(runs.filter(|it| !known.contains(&it.session.id)).map(run));
    all.sort_by(|a, b| (a.who, a.began, &a.id).cmp(&(b.who, b.began, &b.id)));
    all
}

/// Those that it opened. How many there are is said with the conversation: none is asked for when there is none.
pub fn opened(
    id: Uuid,
    heard: Heard,
    seen: Reading<ConversationSeen>,
) -> Reading<Vec<ConversationSeen>> {
    const EVERY_MS: u32 = 5_000;
    let many = Memo::new(move |_| seen.ready().map_or(0, |it| it.children));
    let all = reading(move || {
        let many = many.get();
        // An agent that ended says it by the end of its call, or of the turn.
        heard.works.track();
        async move {
            match many {
                0 => Ok(Vec::new()),
                _ => api::get::<Vec<ConversationSeen>>(&format!("{}/children", at(id))).await,
            }
        }
    });
    // The word of an end can be lost.
    let runs = Memo::new(move |_| all.ready().is_some_and(|all| all.iter().any(is_streaming)));
    let asks = StoredValue::new_local(None::<Interval>);
    Effect::new(move |_| {
        asks.set_value(runs.get().then(|| {
            Interval::new(EVERY_MS, move || {
                if !document().hidden() {
                    all.again();
                }
            })
        }));
    });
    all
}

/// The conversation of each agent that a call of this one started, by the name of the call.
#[derive(Clone, Copy)]
pub struct Where(Memo<HashMap<String, Uuid>>);

impl Where {
    pub fn provide(children: Reading<Vec<ConversationSeen>>) {
        provide_context(Self(Memo::new(move |_| {
            let all = children.ready().unwrap_or_default().into_iter();
            let one = |it: ConversationSeen| {
                let call = it.spawned_by.as_ref()?.tool_use_id.clone()?;
                Some((call, it.session.id))
            };
            all.filter_map(one).collect()
        })));
    }

    /// None: it is not there yet, or this server keeps none of them.
    pub fn of(call: &str) -> Option<Uuid> {
        let known = use_context::<Self>()?;
        known.0.read().get(call).copied()
    }
}

#[component]
pub fn Around(
    id: Uuid,
    heard: Heard,
    seen: Reading<ConversationSeen>,
    children: Reading<Vec<ConversationSeen>>,
    stops: Stops,
) -> impl IntoView {
    // Those that say nothing any more leave by themselves.
    let now = RwSignal::new(now_ms());
    let some = Signal::derive(move || !heard.under.read().is_empty());
    ticks(now, some);
    let ones = Memo::new(move |_| {
        let (tasks, runs) = (heard.runs.get(), children.ready());
        let (mut tasks, runs) = (tasks.unwrap_or_default(), runs.unwrap_or_default());
        // The server calls a command by what was typed; whoever typed it said what it does.
        for task in &mut tasks {
            if let Some(name) = heard.name_of(&task.id) {
                task.description = name;
            }
        }
        all(&tasks, &runs, &heard.under.read(), now.get())
    });
    Effect::new(move |_| ones.with(|all| stops.forgets(all)));
    let over = Memo::new(move |_| {
        let all = children.ready().unwrap_or_default().into_iter();
        let mut all: Vec<_> = all.filter(|it| !is_streaming(it)).collect();
        all.sort_by_key(|it| std::cmp::Reverse(it.created_at));
        all
    });
    let told = move || {
        let each = stops.each.get().into_iter().filter_map(|(id, stop)| {
            let ones = ones.read();
            let one = ones.iter().find(|it| it.id == id)?;
            Some((Some(one.title.clone()), stop))
        });
        let tools = stops.tools.get().map(|stop| (None, stop));
        let all = each.chain(tools).filter_map(|(title, stop)| match stop {
            Stop::Told { says, went } => Some(view! {
                <p class="po-around-told" class:po-around-told--went=went role="status">
                    {icon(if went { lu::LuCheck } else { lu::LuTriangleAlert })}<span>{title.map(|it| view! { <b><bdi>{it}</bdi></b>" " })}{says}</span>
                </p>
            }),
            Stop::Sent => None,
        });
        all.collect_view()
    };
    let is_any = move || !ones.read().is_empty() || !over.read().is_empty();
    view! {
        <div class="po-around">
            <Show when=is_any><Run heard=heard ones=ones over=over stops=stops /></Show>
            {told}
            <Works id=id heard=heard seen=seen />
        </div>
        <Show when=move || stops.chooses.get()>
            <Choice all=ones stops=stops on_close=Callback::new(move |()| stops.chooses.set(false)) />
        </Show>
    }
}

/// What runs now: how many of each, and since when. What ran is there too, for whoever unfolds it.
#[component]
fn Run(
    heard: Heard,
    ones: Memo<Vec<One>>,
    over: Memo<Vec<ConversationSeen>>,
    stops: Stops,
) -> impl IntoView {
    let unfolded = RwSignal::new(false);
    let now = RwSignal::new(now_ms());
    let any = Signal::derive(move || !ones.read().is_empty());
    ticks(now, any);
    let since = move |began: Option<i64>| {
        let ms = now.get() - began?;
        (ms >= 1_000).then(|| lasts(ms / 1_000 * 1_000))
    };
    let counts = move || {
        let ones = ones.read();
        let count = |who: Who| (who, ones.iter().filter(|it| it.who == who).count());
        let all = EVERYONE.map(count).into_iter().filter(|it| it.1 > 0);
        all.collect::<Vec<_>>()
    };
    let says = move || {
        let all: Vec<String> = counts().into_iter().map(|(who, n)| who.count(n)).collect();
        match all.is_empty() {
            true => trn!(
                "chatA-activity.runs.completedOne",
                "chatA-activity.runs.completedMany",
                over.read().len()
            ),
            false => tr!("chatA-activity.bar.runningAria", summary = all.join(", ")),
        }
    };
    let head = move || {
        let all = counts();
        if all.is_empty() {
            return view! { {icon(lu::LuLayers)}<span>{says()}</span> }.into_any();
        }
        let one =
            |(who, n): (Who, usize)| view! { <span>{icon(who.drawing())}{who.count(n)}</span> };
        view! { <i class="po-dot po-dot--works"></i>{all.into_iter().map(one).collect_view()} }
            .into_any()
    };
    let oldest = move || since(ones.read().iter().filter_map(|it| it.began).min());
    let stops_all = move || stops.tools.with(|it| *it == Some(Stop::Sent));
    view! {
        <div class="po-around-part">
            <button type="button" class="po-around-line" aria-expanded=move || unfolded.get().to_string() aria-label=says
                on:click=move |_| unfolded.update(|it| *it = !*it)>
                <span class="po-around-what">{head}</span><span class="po-around-time">{oldest}</span>{icon(lu::LuChevronDown)}
            </button>
            <Show when=move || unfolded.get()>
                <ul class="po-around-all">
                    <For each=move || ones.get() key=|it| it.clone() let(it)><Row it=it heard=heard stops=stops now=now /></For>
                </ul>
                <Show when=move || stops.can.get() && any.get()>
                    <button type="button" class="po-around-stop" disabled=stops_all on:click=move |_| stops.chooses.set(true)>
                        {icon(lu::LuSquare)}{move || if stops_all() { tr!("chatA-activity.cancelAll.sending") } else { tr!("front.chat.stopTools") }}
                    </button>
                </Show>
                <Over over=over ones=ones />
            </Show>
        </div>
    }
}

#[component]
fn Row(it: One, heard: Heard, stops: Stops, now: RwSignal<i64>) -> impl IntoView {
    let (chat, here) = (Chat::using(), Here::using());
    let name = it.title.clone();
    let is_here = heard.has(&it.id).then(|| {
        let (id, label) = (it.id.clone(), tr!("chatA-activity.row.showAria", title = name));
        view! {
            <button type="button" class="po-icon-button" aria-label=label title=tr!("chatA-activity.row.show")
                on:click=move |_| heard.shows_it(id.clone())>{icon(lu::LuCornerRightUp)}</button>
        }
    });
    let opens = it.run.map(|run| {
        let label = tr!("chatA-activity.row.openConversationAria", title = name);
        view! {
            <button type="button" class="po-icon-button" aria-label=label title=tr!("chatA-activity.row.openConversation")
                on:click=move |_| chat.opens(run)>{icon(lu::LuMessageSquare)}</button>
        }
    });
    let plan = it.plan.map(|plan| {
        let to = here.one(Concept::Plans, plan);
        let label = tr!("chatA-activity.work.openPlan", title = name);
        view! { <a class="po-icon-button" href=move || to.get() aria-label=label.clone() title=label>{icon(lu::LuClipboardList)}</a> }
    });
    let key = StoredValue::new(it.id.clone());
    let sent = move || key.with_value(|id| stops.is_sent(id));
    let stop = it.stops().then(|| {
        let label = tr!("chatA-activity.row.stopAria", title = name);
        let one = it.clone();
        view! {
            <button type="button" class="po-icon-button po-icon-button--danger" aria-label=label title=tr!("chatA-activity.row.stop") disabled=sent
                on:click=move |_| stops.one(&one)>{icon(lu::LuSquare)}</button>
        }
    });
    let far = it
        .far
        .map(|(done, all)| tr!("chatA-activity.row.progress", settled = done, total = all));
    let time = move || match sent() {
        true => Some(tr!("chatA-activity.row.stopping")),
        false => {
            let ms = now.get() - it.began?;
            (ms >= 1_000).then(|| lasts(ms / 1_000 * 1_000))
        }
    };
    view! {
        <li data-runs=it.id.clone()>
            <span class="po-around-who" title=it.who.name()>{icon(it.who.drawing())}</span>
            <bdi title=name.clone()>{name.clone()}</bdi>
            {far.map(|it| view! { <span class="po-around-time">{it}</span> })}
            <span class="po-around-time">{time}</span>
            {is_here}{opens}{plan}{stop}
        </li>
    }
}

/// Those that ran and are over: what they cost, and their conversation.
#[component]
fn Over(over: Memo<Vec<ConversationSeen>>, ones: Memo<Vec<One>>) -> impl IntoView {
    let chat = Chat::using();
    let one = move |it: ConversationSeen| {
        let id = it.session.id;
        let at = it.created_at.map(|it| it.timestamp_millis());
        let name = title(&it);
        let run = it.spawned_by.as_ref().and_then(|by| by.run_id.clone());
        let unfolded = RwSignal::new(false);
        let folds = run.is_some().then(|| {
            let label = tr!("front.chat.ran.show", name = name);
            view! {
                <button type="button" class="po-icon-button po-around-folds" aria-expanded=move || unfolded.get().to_string() aria-label=label.clone() title=label
                    on:click=move |_| unfolded.update(|it| *it = !*it)>{icon(lu::LuChevronDown)}</button>
            }
        });
        let ran = run.map(|run| view! { <Show when=move || unfolded.get()><Ran run=run.clone() session=id /></Show> });
        view! {
            <li><span class="po-around-who">{icon(lu::LuLayers)}</span>
                <button type="button" class="po-around-opens" title=name.clone() on:click=move |_| chat.opens(id)><bdi>{name.clone()}</bdi></button>
                <span class="po-around-time">{cost(&it)}</span><span class="po-tag-s">{short_model(&it.model).to_string()}</span>
                {at.map(|at| view! { <span class="po-around-time"><RelativeTime ms=at /></span> })}{folds}{ran}</li>
        }
    };
    let says = move || {
        let n = over.read().len();
        // The line over it says the same when nothing runs.
        (!ones.read().is_empty()).then(|| {
            trn!(
                "chatA-activity.runs.completedOne",
                "chatA-activity.runs.completedMany",
                n
            )
        })
    };
    view! {
        <Show when=move || !over.read().is_empty()>
            {move || says().map(|it| view! { <p class="po-around-name">{it}</p> })}
            <ul class="po-around-all"><For each=move || over.get() key=|it| (it.session.id, it.session.title.clone()) let(it)>{one(it)}</For></ul>
        </Show>
    }
}

/// The plans and the tasks that it is about and that are not over: the one that is under way, and where it is.
#[component]
fn Works(id: Uuid, heard: Heard, seen: Reading<ConversationSeen>) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let linked = Memo::new(move |_| {
        let it = seen.ready()?;
        let all = it.linked_plans.into_iter().chain(it.linked_tasks);
        Some(all.map(|it| it.id).collect::<Vec<_>>())
    });
    let work = reading(move || {
        // Nothing is asked of one that is about nothing.
        let any = linked.read().as_ref().is_some_and(|all| !all.is_empty());
        if any {
            heard.works.track();
            for what in [EntityType::Task, EntityType::Plan, EntityType::Step] {
                live.follow(what);
            }
        }
        async move {
            match any {
                true => api::get::<WorkSeen>(&format!("{}/work", at(id))).await,
                false => Ok(WorkSeen::default()),
            }
        }
    });
    let work = Memo::new(move |_| work.ready().unwrap_or_default());
    let unfolded = RwSignal::new(false);
    let now = Memo::new(move |_| {
        let work = work.read();
        let goes = work
            .tasks
            .iter()
            .find(|it| it.status == TaskStatus::InProgress);
        goes.or(work.tasks.first()).cloned()
    });
    let steps = |done: usize, all: usize| {
        (all > 0).then(|| tr!("chatA-activity.work.steps", done = done, total = all))
    };
    let counts = move || {
        let work = work.read();
        let plans = work.plans.len();
        let plans = (plans > 0).then(|| {
            trn!(
                "chatA-activity.work.plans.one",
                "chatA-activity.work.plans.many",
                plans
            )
        });
        let tasks = work.tasks.len();
        let tasks = (tasks > 0).then(|| {
            trn!(
                "chatA-activity.work.tasks.one",
                "chatA-activity.work.tasks.many",
                tasks
            )
        });
        [plans, tasks]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(", ")
    };
    let says = move || match now.get() {
        Some(it) => tr!(
            "chatA-activity.work.barAriaCurrent",
            summary = counts(),
            title = it.title
        ),
        None => tr!("chatA-activity.work.barAria", summary = counts()),
    };
    let rows = move || {
        let work = work.get();
        let task = move |it: po_contract::conversations::TaskWorked, nested: bool| {
            let to = here.one(Concept::Tasks, it.id);
            let label = tr!("chatA-activity.work.openTask", title = it.title);
            view! {
                <li class:po-around-under=nested><a href=move || to.get() aria-label=label>
                    <span class="po-around-who">{icon(things::drawing_of("task"))}</span>
                    <span class="po-around-task"><bdi>{it.title.clone()}</bdi>{it.step.clone().map(|it| view! { <small dir="auto">{it}</small> })}</span>
                    <span class="po-around-time">{steps(it.done, it.steps)}</span>{shown(&it.status)}</a></li>
            }
        };
        let (mut rows, mut rest) = (Vec::new(), work.tasks);
        for plan in work.plans {
            let to = here.one(Concept::Plans, plan.id);
            let label = tr!("chatA-activity.work.openPlan", title = plan.title);
            rows.push(view! {
                <li><a href=move || to.get() aria-label=label><span class="po-around-who">{icon(things::drawing_of("plan"))}</span>
                    <span class="po-around-task"><bdi>{plan.title.clone()}</bdi></span>{shown(&plan.status)}</a></li>
            }.into_any());
            let (own, others): (Vec<_>, Vec<_>) =
                rest.into_iter().partition(|it| it.plan_id == Some(plan.id));
            rest = others;
            rows.extend(own.into_iter().map(|it| task(it, true).into_any()));
        }
        rows.extend(rest.into_iter().map(|it| task(it, false).into_any()));
        rows
    };
    view! {
        <Show when=move || { let work = work.read(); !work.plans.is_empty() || !work.tasks.is_empty() }>
            <div class="po-around-part">
                <button type="button" class="po-around-line" aria-expanded=move || unfolded.get().to_string() aria-label=says
                    on:click=move |_| unfolded.update(|it| *it = !*it)>
                    <span class="po-around-what">{icon(lu::LuListChecks)}<span>{counts}</span>
                        {move || now.get().map(|it| view! { <bdi>{it.title}</bdi> })}</span>
                    <span class="po-around-time">{move || now.get().and_then(|it| steps(it.done, it.steps))}</span>{icon(lu::LuChevronDown)}
                </button>
                <Show when=move || unfolded.get()><ul class="po-around-all">{rows}</ul></Show>
            </div>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn child(id: u128, streaming: bool, by: serde_json::Value) -> ConversationSeen {
        let said = json!({
            "id": Uuid::from_u128(id), "title": format!("run {id}"), "model": "m", "updated_at": "2026-12-27T10:00:00Z", "spawned_by": by,
            "created_at": "2026-12-27T10:00:00Z", "activity": {"live": true, "streaming": streaming},
        });
        serde_json::from_value(said).unwrap()
    }

    #[test]
    fn what_runs_is_said_once_and_the_largest_first() {
        let task = |id: &str, kind: &str, says: &str| BesideTask {
            id: id.into(),
            kind: kind.into(),
            description: says.into(),
            started_at: "2026-12-27T10:00:00Z".into(),
        };
        let tasks = [
            task("m", "monitor", "watch\nit"),
            task("b", "bash_background", ""),
        ];
        let under = |id: &str, kind: Kind, until: Option<i64>| Under {
            id: id.into(),
            kind,
            title: Some(id.into()),
            began: Some(3),
            far: None,
            until,
        };
        let plan = Uuid::from_u128(9);
        let runs = [
            child(1, true, json!({"type": "runner", "plan_id": plan})),
            child(2, false, json!({"type": "runner"})),
            // The conversation of an agent whose call is here.
            child(3, true, json!({"type": "conversation", "tool_use_id": "a"})),
        ];
        let under = [
            under("a", Kind::Agent, None),
            under("gone", Kind::Agent, Some(10)),
            under("w", Kind::Workflow, Some(1_000)),
            under("m", Kind::Agent, None),
        ];
        let all = all(&tasks, &runs, &under, 100);
        let said: Vec<_> = all
            .iter()
            .map(|it| (it.who, it.id.as_str(), it.stops()))
            .collect();
        let first = runs[0].session.id.to_string();
        assert_eq!(
            said,
            [
                (Who::Run, first.as_str(), true),
                (Who::Workflow, "w", false),
                (Who::Agent, "a", true),
                (Who::Shell, "b", true),
                (Who::Monitor, "m", true),
            ]
        );
        assert_eq!((all[0].plan, all[4].title.as_str()), (Some(plan), "watch"));
        assert_eq!(all[2].run, Some(runs[2].session.id));
        assert_eq!(all[3].began, Some(1_798_365_600_000));
    }
}
