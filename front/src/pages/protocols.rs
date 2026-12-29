//! The protocols of a workspace: the procedures that an assistant follows step by step, how they went last, and those that
//! start by themselves.

pub mod machine;
pub mod runs;
mod write;

use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::protocols::{
    Holds, ProtocolCategory, ProtocolSeen, RunSeen, RunStatus, TriggerMode, TriggerWhen,
};
use serde_json::json;
use uuid::Uuid;

use self::runs::Runs;
use self::write::Write;
use super::notes::with_all;
use super::plans::{ALL, InProject};
use super::proposals::OfProject;
use crate::address::{keep, settle};
use crate::api;
use crate::chat::lasts;
use crate::nav::Concept;
use crate::reading::Paged;
use crate::shell::{Here, listed_at};
use crate::ui::{
    Action, Choice, Empty, Explained, Fact, FilterBar, HowItWorks, Listing, Notices, Page,
    RelativeTime, RemoveAll, Row, RowMenu, Select, Selection, Tick, icon, shown, use_notices,
};
use crate::{tr, trn};

pub use self::write::Rewrite;

/// How many are read at once.
const AT_ONCE: usize = 50;
/// The last runs.
const RUNS: &str = "runs";
/// Those that start by themselves.
const ITSELF: &str = "itself";

pub fn at(id: Uuid) -> String {
    format!("/api/protocols/{id}")
}

pub fn category(of: ProtocolCategory) -> String {
    match of {
        ProtocolCategory::System => tr!("front.protocols.category.system"),
        ProtocolCategory::Business => tr!("front.protocols.category.business"),
    }
}

pub fn mode(of: TriggerMode) -> (Icon, String) {
    match of {
        TriggerMode::Manual => (lu::LuHand, tr!("siteKnowledge.protocol.manual")),
        TriggerMode::Event => (lu::LuRadio, tr!("siteKnowledge.scheduled.modeEvent")),
        TriggerMode::Scheduled => (
            lu::LuCalendarClock,
            tr!("siteKnowledge.scheduled.modeScheduled"),
        ),
        TriggerMode::Auto => (lu::LuZap, tr!("siteKnowledge.scheduled.modeAuto")),
    }
}

/// `post_sync`: after what.
pub fn after(event: &str) -> String {
    match event {
        "post_sync" => tr!("front.protocols.after.sync"),
        "post_import" => tr!("front.protocols.after.import"),
        other => other.to_string(),
    }
}

/// `daily`: how often.
pub fn every(schedule: &str) -> String {
    match schedule {
        "hourly" => tr!("front.protocols.every.hour"),
        "daily" => tr!("front.protocols.every.day"),
        "weekly" => tr!("front.protocols.every.week"),
        other => other.to_string(),
    }
}

/// When it starts by itself: what its mode listens to, of what is told. None: nothing makes it start, and it waits for ever.
fn moments(mode: TriggerMode, when: Option<&TriggerWhen>) -> Option<String> {
    let when = when?;
    let events = when.events.iter().filter(|_| mode.listens_to_events());
    let schedule = when.schedule.as_deref().filter(|_| mode.is_scheduled());
    let all: Vec<String> = events
        .map(|event| after(event))
        .chain(schedule.map(every))
        .collect();
    (!all.is_empty()).then(|| all.join(" · "))
}

/// How it starts and when, in a line.
pub fn starts(protocol: &ProtocolSeen) -> String {
    let of = protocol.trigger_mode;
    let when = moments(of, protocol.trigger_config.as_ref());
    let never = (of != TriggerMode::Manual).then(|| tr!("front.protocols.neverStarts"));
    let how = mode(of).1;
    match when.or(never) {
        Some(when) => format!("{how} · {when}"),
        None => how,
    }
}

/// The same, among what is known of it.
pub fn starts_when(protocol: &ProtocolSeen) -> impl IntoView + use<> {
    let mode_of = protocol.trigger_mode;
    let (drawing, says) = mode(mode_of);
    let when = moments(mode_of, protocol.trigger_config.as_ref());
    let never = when.is_none() && mode_of != TriggerMode::Manual;
    view! {
        <Fact drawing=drawing title=tr!("siteKnowledge.protocols.trigger") says=says />
        {when.map(|says| view! { <Fact says=says /> })}
        {never.then(|| view! {
            <span class="po-fact po-tone--warning">{tr!("front.protocols.neverStarts")}</span>
        })}
    }
}

/// Runs it now. What is done then comes with the run.
pub fn runs_now(
    notices: Notices,
    id: Uuid,
    name: String,
    busy: RwSignal<bool>,
    then: impl FnOnce(RunSeen) + 'static,
) {
    busy.set(true);
    leptos::task::spawn_local(async move {
        let at = format!("{}/runs", at(id));
        match api::write::<RunSeen>(Method::POST, &at, &json!({})).await {
            Ok(run) => {
                notices.done(tr!("siteKnowledge.scheduled.runStarted", name = name));
                then(run);
            }
            Err(why) => notices.failed(why.said()),
        }
        busy.try_set(false);
    });
}

/// It goes, with its runs, once one is sure.
pub fn goes(
    notices: Notices,
    id: Uuid,
    name: String,
    then: impl Fn() + Copy + Send + Sync + 'static,
) -> Action {
    let title = tr!("front.protocols.deleteTitle", name = name.clone());
    let delete = move || {
        let done = tr!("front.protocols.deleted", name = name.clone());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(done);
                    then();
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let sure = tr!("front.protocols.deleteBody");
    Action::new(tr!("siteKnowledge.shared.delete"), lu::LuTrash2, delete).once_sure(title, sure)
}

/// All of them, how they went last, or those that start by themselves.
#[component]
fn Views(view: RwSignal<String>) -> impl IntoView {
    let way = |value: &'static str, says: String| {
        let is_it = move || *view.read() == value;
        view! {
            <button type="button" aria-pressed=move || is_it().to_string() on:click=move |_| view.set(value.to_string())>{says}</button>
        }
    };
    view! {
        <div class="po-views" role="group" aria-label=tr!("siteKnowledge.protocols.viewsAria")>
            {way("", tr!("siteKnowledge.protocols.tabProtocols"))}
            {way(RUNS, tr!("siteKnowledge.protocols.tabRuns"))}
            {way(ITSELF, tr!("front.protocols.tabItself"))}
        </div>
    }
}

#[component]
pub fn Protocols() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, project, of, status, view) = (
        kept("q"),
        kept("project"),
        kept("category"),
        kept("status"),
        kept("view"),
    );
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([
        ("q", looked_for),
        ("project", project),
        ("category", of),
        ("status", status),
        ("view", view),
    ]);
    let count = RwSignal::new(None::<usize>);
    let writes = RwSignal::new(false);
    let no_project = Memo::new(move |_| here.projects.ready().is_some_and(|all| all.is_empty()));
    let new = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                {icon(lu::LuPlus)}{tr!("front.protocols.new")}
            </button>
        }
    };
    let explains = move || match &**view.read() {
        RUNS => tr!("front.protocols.explainRuns"),
        ITSELF => tr!("front.protocols.explainItself"),
        _ => tr!("siteKnowledge.protocols.explainProtocols"),
    };
    let body = move || {
        if no_project.get() {
            return view! {
                <Empty title=tr!("siteKnowledge.protocols.noProjects") says=tr!("siteKnowledge.protocols.noProjectsDescription") />
            }
            .into_any();
        }
        match &**view.read() {
            RUNS => {
                count.set(None);
                view! { <Runs project=project status=status /> }.into_any()
            }
            it => {
                let by_itself = it == ITSELF;
                view! {
                    <Them typed=typed looked_for=looked_for project=project category_of=of by_itself=by_itself count=count new=new />
                }
                .into_any()
            }
        }
    };
    view! {
        <Page title=Concept::Protocols.name() says=tr!("siteKnowledge.protocols.description") count=count
            action=ViewFnOnce::from(move || view! { <Show when=move || !no_project.get()>{new()}</Show> })
            under=ViewFnOnce::from(move || view! {
                <Explained key="protocols" what=tr!("nomenclature.protocols.what") why=tr!("nomenclature.protocols.why")
                    different=tr!("nomenclature.protocols.different") />
                {move || view! { <HowItWorks says=explains() /> }}
                <Views view=view />
            })>
            {body}
        </Page>
        <Show when=move || writes.get()>
            <Write project=project.get_untracked() open=writes />
        </Show>
    }
}

/// The protocols that are of the filters: all, or those that start by themselves.
#[component]
fn Them<N: IntoView + 'static>(
    typed: RwSignal<String>,
    looked_for: RwSignal<String>,
    project: RwSignal<String>,
    category_of: RwSignal<String>,
    by_itself: bool,
    count: RwSignal<Option<usize>>,
    new: impl Fn() -> N + Copy + Send + Sync + 'static,
) -> impl IntoView {
    let here = Here::using();
    // How each went last is told with it.
    let what = vec![EntityType::Protocol, EntityType::ProtocolRun];
    let protocols: Paged<ProtocolSeen> = listed_at(AT_ONCE, what, move || {
        let starts = if by_itself { ITSELF } else { "" };
        let query = vec![
            ("workspace_slug", here.slug.get()),
            ("search", looked_for.read().trim().to_string()),
            ("project_id", project.get()),
            ("category", category_of.get()),
            ("starts", starts.to_string()),
            ("with", "holds".to_string()),
        ];
        ("/api/protocols".to_string(), query)
    });
    Effect::new(move |_| count.set(protocols.total()));
    let categories = [ProtocolCategory::Business, ProtocolCategory::System];
    let categories = categories.map(|it| Choice::new(it.to_string(), category(it)));
    let categories = StoredValue::new(with_all(tr!("front.protocols.allCategories"), categories));
    let on = Signal::derive(move || {
        let of_project = here.project_named(&project.read()).into_iter();
        let of: Option<ProtocolCategory> = category_of.read().parse().ok();
        of_project.chain(of.map(category)).collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| {
        for filter in [project, category_of] {
            filter.set(ALL.to_string());
        }
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };
    let nothing = ViewFn::from(move || {
        if !on.read().is_empty() || !looked_for.read().trim().is_empty() {
            return view! {
                <Empty title=tr!("siteKnowledge.protocols.noMatchTitle") says=tr!("siteKnowledge.protocols.noMatchDescription")
                    action=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton" on:click=everything_again>{tr!("siteKnowledge.shared.clear")}</button>
                    }) />
            }
            .into_any();
        }
        match by_itself {
            true => view! {
                <Empty title=tr!("siteKnowledge.scheduled.emptyTitle") says=tr!("front.protocols.noneByItself") />
            }
            .into_any(),
            false => view! {
                <Empty title=tr!("siteKnowledge.protocols.emptyTitle") says=tr!("siteKnowledge.protocols.emptyDescription")
                    action=ViewFnOnce::from(new) />
            }
            .into_any(),
        }
    });
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        for filter in [looked_for, category_of, project] {
            filter.track();
        }
        ticked.clear();
    });
    let removes = RwSignal::new(Vec::<Uuid>::new());
    let row = move |protocol: ProtocolSeen| {
        view! { <ProtocolRow protocol=protocol protocols=protocols ticked=ticked by_itself=by_itself /> }
    };
    view! {
        <FilterBar words=typed hint=tr!("siteKnowledge.protocols.searchPlaceholder") on=on on_clear=clear>
            <OfProject value=project />
            <Select label=tr!("front.protocols.allCategories") choices=categories.get_value() value=category_of />
        </FilterBar>
        <Listing list=protocols ticked=ticked label=Concept::Protocols.name() nothing=nothing row=row
            how_many=|shown, total| match shown < total {
                true => tr!("plans.loaded", loaded = shown, total = total),
                false => trn!("front.protocols.count.one", "front.protocols.count.other", total),
            }
            on_delete=Callback::new(move |ids| removes.set(ids)) />
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=at
                title=|n| trn!("front.protocols.bulkTitle.one", "front.protocols.bulkTitle.other", n)
                says=|_| tr!("front.protocols.deleteBody")
                gone=|n| trn!("front.protocols.deletedMany.one", "front.protocols.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); protocols.again(); }) />
        </Show>
    }
}

/// What it is made of.
pub fn made_of(it: &Holds) -> impl IntoView + use<> {
    let (states, transitions, inside) = (it.states, it.transitions, it.sub_protocols);
    view! {
        <Fact says=trn!("siteKnowledge.protocols.states.one", "siteKnowledge.protocols.states.other", states) />
        {(transitions > 0).then(|| view! {
            <Fact says=trn!("siteKnowledge.protocols.transitions.one", "siteKnowledge.protocols.transitions.other", transitions) />
        })}
        {(inside > 0).then(|| view! {
            <Fact drawing=lu::LuLayers says=trn!("front.protocols.inside.one", "front.protocols.inside.other", inside) />
        })}
    }
}

#[component]
fn ProtocolRow(
    protocol: ProtocolSeen,
    protocols: Paged<ProtocolSeen>,
    ticked: Selection,
    by_itself: bool,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = protocol.heading.id;
    let name = protocol.heading.name.clone();
    let again = move || protocols.again();
    let busy = RwSignal::new(false);
    let run_of = StoredValue::new(name.clone());
    let run = move || runs_now(notices, id, run_of.get_value(), busy, move |_| again());
    let actions = vec![
        Action::new(tr!("siteKnowledge.shared.run"), lu::LuPlay, run),
        goes(notices, id, name.clone(), again),
    ];
    let owner = protocol.heading.project_id;
    let how = starts_when(&protocol);
    let of = category(protocol.protocol_category);
    let last = protocol.holds.as_ref().and_then(|it| it.last_run.clone());
    let made = protocol.holds.as_ref().map(made_of);
    let last = last.map(|run| {
        let ended = run.completed_at.filter(|_| by_itself);
        let took = ended.map(|at| lasts((at - run.started_at).num_milliseconds()));
        let when = run.started_at.timestamp_millis();
        // A run that goes on is the first thing that one wants to see.
        let says =
            (run.status != RunStatus::Running).then(|| tr!("siteKnowledge.scheduled.latestRun"));
        view! {
            <span class="po-last-run">{says}{shown(&run.status)}<RelativeTime ms=when />
                {took.map(|took| tr!("siteKnowledge.scheduled.took", duration = took))}</span>
        }
    });
    let facts = move || {
        view! {
            {match owner {
                Some(_) => view! { <InProject id=owner /> }.into_any(),
                None => view! { <Fact says=tr!("siteSkills.common.global") /> }.into_any(),
            }}
            <Fact drawing=lu::LuShapes title=tr!("siteKnowledge.protocols.category") says=of />
            {how}
            {made}
            {last}
        }
    };
    let changed = protocol.heading.updated_at;
    let changed = changed.unwrap_or(protocol.heading.created_at);
    let started = protocol.last_triggered_at.map(|at| at.timestamp_millis());
    let trailing = move || match (by_itself, started) {
        (false, _) => view! { <RelativeTime ms=changed.timestamp_millis() /> }.into_any(),
        (true, Some(ms)) => {
            let before = format!("{} ", tr!("siteKnowledge.scheduled.triggered"));
            view! { <RelativeTime ms=ms before=before /> }.into_any()
        }
        (true, None) => {
            view! { <span class="po-when">{tr!("siteKnowledge.scheduled.neverTriggered")}</span> }
                .into_any()
        }
    };
    let (menu_of, tick_of, run_says) = (name.clone(), name.clone(), name.clone());
    let menu = move || {
        view! {
            {by_itself.then(|| view! {
                <button type="button" class="vw-bouton vw-bouton--petit po-row-does" disabled=busy
                    aria-label=tr!("siteKnowledge.scheduled.runAria", name = run_says) on:click=move |_| run()>
                    {icon(lu::LuPlay)}{tr!("siteKnowledge.shared.run")}
                </button>
            })}
            <RowMenu of=menu_of actions=actions />
        }
    };
    view! {
        <Row title=name href=here.one(Concept::Protocols, id) says=protocol.heading.description.unwrap_or_default()
            leading=ViewFnOnce::from(move || view! {
                <Tick id=id of=tick_of selection=ticked shown=Callback::new(move |()| protocols.ids()) />
            })
            trailing=ViewFnOnce::from(trailing)
            facts=ViewFnOnce::from(facts)
            menu=ViewFnOnce::from(menu) />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_its_mode_listens_to_makes_it_start() {
        let when = TriggerWhen {
            events: vec!["post_other".into()],
            schedule: Some("yearly".into()),
            conditions: vec![],
        };
        let of = |mode| moments(mode, Some(&when));
        assert_eq!(of(TriggerMode::Manual), None);
        assert_eq!(of(TriggerMode::Event).unwrap(), "post_other");
        assert_eq!(of(TriggerMode::Scheduled).unwrap(), "yearly");
        assert_eq!(of(TriggerMode::Auto).unwrap(), "post_other · yearly");
        // It listens to nothing: it never starts.
        assert_eq!(moments(TriggerMode::Auto, None), None);
        assert_eq!(
            moments(TriggerMode::Scheduled, Some(&TriggerWhen::default())),
            None
        );
    }
}
