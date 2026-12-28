//! One protocol: its states as a diagram, how each run goes through it, and what makes it start.

use std::collections::{HashMap, HashSet};

use icondata_core::Icon;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::events::EntityType;
use po_contract::protocols::{
    ProtocolWhole, RunSeen, RunStatus, RunTree, StateSeen, StateType, TransitionSeen, TriggerMode,
    Visit,
};
use uuid::Uuid;

use super::one::{One, Without, named_here};
use super::projects::page_of;
use super::protocols::machine::{diagram, in_order};
use super::protocols::runs::{AT_ONCE, Lasts, RunRow, Timeline, by, how_many, mark, stops};
use super::protocols::{Rewrite, at, category, goes, runs_now, starts, starts_when};
use super::relations::Several;
use crate::api;
use crate::chat::lasts;
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept};
use crate::reading::{Answer, Known, Paged, Reading, reading};
use crate::shell::{Here, listed_at};
use crate::ui::{
    Action, Diagram, Empty, Fact, Facts, HowItWorks, Listing, RelativeTime, Row, RowMenu,
    RowsToCome, Section, Tone, TryAgain, copied, icon, shown, use_notices,
};
use crate::{tr, trn};

impl Known for ProtocolWhole {
    fn id(&self) -> Uuid {
        self.protocol.heading.id
    }
}

#[component]
pub fn Protocol() -> impl IntoView {
    let (live, id) = (live::using(), named_here());
    let protocol = reading(move || {
        live.follow(EntityType::Protocol);
        let id = id.get();
        async move { api::get::<ProtocolWhole>(&format!("/api/protocols/{}", api::encoded(&id))).await }
    });
    let without = Without {
        not_there: tr!("siteKnowledge.protocol.notFound"),
        back: Concept::Protocols.name(),
        failed: tr!("siteKnowledge.protocol.loadFailed"),
    };
    let title = |it: &ProtocolWhole| it.protocol.heading.name.clone();
    let page = move |id, it| view! { <Whole id=id it=it protocol=protocol /> };
    view! { <One of=protocol among=Concept::Protocols title=title without=without page=page /> }
}

#[component]
fn Whole(
    id: Uuid,
    it: Memo<Option<ProtocolWhole>>,
    protocol: Reading<ProtocolWhole>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let query = use_query_map();
    let runs: Paged<RunSeen> = listed_at(AT_ONCE, vec![EntityType::ProtocolRun], move || {
        (format!("{}/runs", at(id)), Vec::new())
    });
    let read = Memo::new(move |_| match runs.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    // The one that the address names; or else the one that goes on.
    let asked = Memo::new(move |_| query.read().get("run").and_then(|it| it.parse().ok()));
    let followed = Memo::new(move |_| {
        let going = || {
            let runs = read.read();
            let going = runs.iter().find(|run| run.status == RunStatus::Running);
            going.map(|run| run.id)
        };
        asked.get().or_else(going)
    });
    let run = followed_run(followed);
    let name = Signal::derive(move || {
        let it = it.read();
        let it = it.as_ref();
        it.map(|it| it.protocol.heading.name.clone())
            .unwrap_or_default()
    });
    let (rewrites, busy) = (RwSignal::new(false), RwSignal::new(false));
    let go = StoredValue::new_local(use_navigate());
    let to = move |at: String| {
        go.try_with_value(|go| go(nav::within(&at), Default::default()));
    };
    let to_the_list = move || here.goes_back(&id.to_string(), Concept::Protocols);
    let page = here.one(Concept::Protocols, id);
    let start = move |_| {
        let page = page.get_untracked();
        runs_now(notices, id, name.get_untracked(), busy, move |run| {
            runs.again();
            to(format!("{page}?run={}", run.id));
        });
    };
    let copy = move || {
        copied(
            notices,
            id.to_string(),
            tr!("siteKnowledge.protocol.idCopied"),
        )
    };
    let actions = move || {
        let name_now = name.get();
        let edit = move || rewrites.set(true);
        let all = vec![
            Action::new(tr!("siteKnowledge.shared.edit"), lu::LuPencil, edit),
            Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuCopy, copy),
            goes(notices, id, name_now, to_the_list),
        ];
        view! { <RowMenu of=name actions=all /> }
    };
    let owner = move || {
        let owner = it.read().as_ref()?.protocol.heading.project_id;
        let Some(owner) = owner else {
            return Some(view! { <Fact says=tr!("siteSkills.common.global") /> }.into_any());
        };
        let known = here.projects.ready()?;
        let project = known.into_iter().find(|it| it.id == owner)?;
        let page = page_of(&here.slug.read(), &project.slug);
        Some(view! { <a class="po-fact" href=page>{icon(Concept::Projects.icon())}<bdi>{project.name}</bdi></a> }.into_any())
    };
    let facts = move || {
        let it = it.get()?;
        let changed = it.protocol.heading.updated_at;
        let changed = changed.unwrap_or(it.protocol.heading.created_at);
        let before = format!("{} ", tr!("siteKnowledge.protocol.updatedLabel"));
        Some(view! {
            <Fact drawing=lu::LuShapes title=tr!("siteKnowledge.protocols.category") says=category(it.protocol.protocol_category) />
            {starts_when(&it.protocol)}
            <RelativeTime ms=changed.timestamp_millis() before=before />
        })
    };
    let going = move || {
        let runs = read.read();
        let going = runs.iter().filter(|run| run.status == RunStatus::Running);
        let count = going.count();
        (count > 0).then(|| {
            let says = tr!("siteKnowledge.protocol.activeCount", count = count);
            let tone = Tone::Progress;
            view! { <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span> }
        })
    };
    let says = move || {
        let it = it.read();
        let says = it.as_ref()?.protocol.heading.description.clone();
        let says = says.filter(|it| !it.is_empty())?;
        Some(view! { <p class="po-thing-says"><bdi>{says}</bdi></p> })
    };
    let list = move || Concept::Protocols.at(&here.slug.read());
    let again = Callback::new(move |()| runs.again());
    let done = Callback::new(move |()| protocol.again());
    let machine = NodeRef::<html::Div>::new();
    // One that is chosen in the list, further down, is shown on the diagram: one is brought there.
    Effect::new(move |before: Option<Option<Uuid>>| {
        let asked = asked.get();
        if before.is_some_and(|before| before != asked)
            && asked.is_some()
            && let Some(machine) = machine.get_untracked()
        {
            machine.scroll_into_view();
        }
        asked
    });
    view! {
        <article class="po-page">
            <header class="po-thing">
                <a class="po-parent" href=list>{icon(Concept::Protocols.icon())}{Concept::Protocols.name()}</a>
                <div>
                    <h1><bdi>{name}</bdi></h1>
                    <div class="po-thing-does">
                        <button type="button" class="vw-bouton vw-bouton--primaire vw-bouton--petit" disabled=busy on:click=start>
                            {icon(lu::LuPlay)}{tr!("siteKnowledge.shared.run")}
                        </button>
                        {actions}
                    </div>
                </div>
                {says}
                <div class="po-row-facts">{going}{owner}{facts}</div>
            </header>
            <HowItWorks says=tr!("siteKnowledge.protocols.explainProtocols") />
            <div node_ref=machine class="po-machine">
                <Machine it=it run=run />
                <Followed run=run followed=followed asked=asked page=page again=again />
            </div>
            <Section title=tr!("siteKnowledge.protocol.runs") says=tr!("front.protocols.runsHint") >
                <Listing list=runs label=tr!("siteKnowledge.protocol.runsAria") how_many=how_many
                    nothing=|| view! {
                        <Empty title=tr!("siteKnowledge.protocol.noRuns") says=tr!("siteKnowledge.protocol.noRunsDescription") />
                    }
                    row=move |run: RunSeen| {
                        let id = run.id;
                        let chosen = Signal::derive(move || followed.get() == Some(id));
                        // Chosen again, it is left.
                        let href = Signal::derive(move || match asked.get() == Some(id) {
                            true => page.get(),
                            false => format!("{}?run={id}", page.get()),
                        });
                        view! { <RunRow run=run href=href chosen=chosen of_one=true again=again /> }
                    } />
            </Section>
            <Show when=move || read.read().len().gt(&1)>
                <Section title=tr!("siteKnowledge.protocol.timeline") says=tr!("front.protocols.timelineHint")><Timeline runs=read /></Section>
            </Show>
            <States it=it />
            <Section title=tr!("siteKnowledge.protocol.details")>
                {move || it.get().map(|it| view! { <Facts items=details(here, &it) /> })}
            </Section>
        </article>
        {move || rewrites.get().then(|| {
            let it = it.get_untracked()?;
            Some(view! { <Rewrite protocol=it.protocol open=rewrites on_done=done /> })
        })}
    }
}

/// A run, with those that it waits for. Nothing is asked while none is followed.
fn followed_run(followed: Memo<Option<Uuid>>) -> Reading<Option<RunTree>> {
    let live = live::using();
    reading(move || {
        live.follow(EntityType::ProtocolRun);
        let id = followed.get();
        async move {
            let Some(id) = id else { return Ok(None) };
            let at = format!("/api/protocols/runs/{id}/tree");
            api::get::<RunTree>(&at).await.map(Some)
        }
    })
}

/// The states and how one goes from one to the next; and, over them, where the run that is followed went.
#[component]
fn Machine(it: Memo<Option<ProtocolWhole>>, run: Reading<Option<RunTree>>) -> impl IntoView {
    let there = Memo::new(move |_| it.read().as_ref().is_some_and(|it| !it.states.is_empty()));
    let text = Memo::new(move |_| {
        let (it, run) = (it.read(), run.ready().flatten());
        let it = it.as_ref()?;
        // While another one comes, the one before is not of this protocol.
        let run = run.filter(|run| run.run.protocol_id == it.id());
        Some(diagram(it, run.as_ref().map(|it| &it.run)))
    });
    let text = Signal::derive(move || text.get().unwrap_or_default());
    let name = Signal::derive(move || {
        let it = it.read();
        let name = it.as_ref().map(|it| it.protocol.heading.name.clone());
        name.unwrap_or_default()
    });
    view! {
        <Section title=tr!("siteKnowledge.protocol.stateMachine") says=tr!("front.protocols.machineHint")>
            <Show when=move || there.get() fallback=|| view! {
                <Empty title=tr!("siteKnowledge.protocol.noStates") says=tr!("siteKnowledge.protocol.noStatesDescription") />
            }>
                <Diagram text=text title=name />
            </Show>
        </Section>
    }
}

/// The run that is followed: how it goes, each state that it went through, and the runs that it waits for.
#[component]
fn Followed(
    run: Reading<Option<RunTree>>,
    followed: Memo<Option<Uuid>>,
    asked: Memo<Option<Uuid>>,
    page: Signal<String>,
    again: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let body = move || {
        followed.get()?;
        let tree = match run.get() {
            Answer::Waiting => return Some(view! { <RowsToCome rows=2 /> }.into_any()),
            Answer::Failed(why) => {
                let again = Callback::new(move |()| run.again());
                return Some(view! { <TryAgain title=tr!("siteKnowledge.tree.loadFailedTitle") why=why again=again /> }.into_any());
            }
            Answer::Ready(tree) => tree?,
        };
        let RunTree { run, children } = tree;
        let (id, status) = (run.id, run.status);
        let is_in = run
            .state_name()
            .map(|state| tr!("siteKnowledge.tree.inState", state = state));
        let (timed, by) = (run.clone(), by(&run.triggered_by));
        let ms = run.started_at.timestamp_millis();
        let stops =
            (status == RunStatus::Running).then(|| stops(notices, id, move || again.run(())));
        let called = tr!("siteKnowledge.protocol.runAria", id = mark(id));
        let leave = asked.get().is_some().then(|| {
            view! { <a class="vw-bouton vw-bouton--fantome vw-bouton--petit" href=page>{tr!("front.protocols.leaveRun")}</a> }
        });
        let error = run.error.clone().map(|why| {
            view! { <p class="po-run-error" role="alert"><bdi>{why}</bdi></p> }
        });
        let path = Signal::stored(
            run.states_visited
                .iter()
                .cloned()
                .enumerate()
                .collect::<Vec<_>>(),
        );
        let parent = run
            .parent_run_id
            .map(|parent| view! { <Parent id=parent /> });
        let (menu_of, region) = (called.clone(), called.clone());
        Some(
            view! {
                <div class="po-card po-run" aria-label=region role="region">
                    <header>
                        <h3>{called}</h3>
                        <div>{leave}{stops.map(|stops| view! { <RowMenu of=menu_of actions=vec![stops] /> })}</div>
                    </header>
                    <div class="po-row-facts">
                        {shown(&status)}
                        {is_in.map(|says| view! { <Fact drawing=lu::LuFlag says=says /> })}
                        <Lasts run=timed />
                        <Fact says=by />
                        <RelativeTime ms=ms />
                        {parent}
                    </div>
                    {error}
                    <Several title=tr!("front.protocols.path") of=path row=|(rank, visit)| view! { <Went rank=rank visit=visit /> } />
                    {(!children.is_empty()).then(|| view! {
                        <section class="po-group">
                            <h2>{tr!("siteKnowledge.protocol.runTree")}</h2>
                            {branches(children)}
                        </section>
                    })}
                </div>
            }
            .into_any(),
        )
    };
    view! { {body} }
}

/// A state that the run went through, and what made it come there.
#[component]
fn Went(rank: usize, visit: Visit) -> impl IntoView {
    let took = visit.exited_at.map(|out| {
        let ms = (out - visit.entered_at).num_milliseconds();
        view! { <Fact drawing=lu::LuClock says=lasts(ms) /> }
    });
    let by = visit
        .trigger
        .map(|by| view! { <span class="po-fact">{tr!("siteKnowledge.protocol.on")}" "<code>{by}</code></span> });
    let ms = visit.entered_at.timestamp_millis();
    view! {
        <Row title=visit.state_name
            leading=ViewFnOnce::from(move || view! { <span class="po-rank">{rank + 1}</span> })
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
            facts=ViewFnOnce::from(move || view! { {by}{took} }) />
    }
}

/// The run that waits for this one.
#[component]
fn Parent(id: Uuid) -> impl IntoView {
    let here = Here::using();
    let parent =
        reading(
            move || async move { api::get::<RunSeen>(&format!("/api/protocols/runs/{id}")).await },
        );
    move || {
        let parent = parent.ready()?;
        let page = here.one(Concept::Protocols, parent.protocol_id);
        let href = move || format!("{}?run={id}", page.get());
        Some(
            view! { <a class="po-fact" href=href>{icon(lu::LuCornerLeftUp)}{tr!("front.protocols.parentRun")}</a> },
        )
    }
}

/// The runs that a run waits for, each with its own.
fn branches(all: Vec<RunTree>) -> AnyView {
    let here = Here::using();
    let one = move |RunTree { run, children }: RunTree| {
        let page = here.one(Concept::Protocols, run.protocol_id);
        let id = run.id;
        let href = move || format!("{}?run={id}", page.get());
        let name = run.protocol_name.clone();
        let name = name.unwrap_or_else(|| tr!("siteKnowledge.tree.runFallback"));
        let is_in = run
            .state_name()
            .map(|state| tr!("siteKnowledge.tree.inState", state = state));
        let error = run.error.clone();
        view! {
            <li>
                <div class="po-row-facts">
                    <a class="po-branch-name" href=href><bdi>{name}</bdi></a>
                    {shown(&run.status)}
                    {is_in.map(|says| view! { <Fact says=says /> })}
                    <Lasts run=run />
                </div>
                {error.map(|why| view! { <p class="po-run-error"><bdi>{why}</bdi></p> })}
                {(!children.is_empty()).then(|| branches(children))}
            </li>
        }
    };
    let all = all.into_iter().map(one).collect_view();
    view! { <ul class="po-branches" aria-label=tr!("siteKnowledge.tree.aria")>{all}</ul> }
        .into_any()
}

fn sort(of: StateType) -> (Icon, &'static str, String) {
    match of {
        StateType::Start => (
            lu::LuCirclePlay,
            "po-tone--info",
            tr!("siteKnowledge.protocol.stateStart"),
        ),
        StateType::Intermediate => (
            lu::LuCircle,
            "",
            tr!("siteKnowledge.protocol.stateIntermediate"),
        ),
        StateType::Generator => (
            lu::LuCircleDashed,
            "",
            tr!("siteKnowledge.protocol.stateGenerator"),
        ),
        StateType::Terminal => (
            lu::LuFlag,
            "po-tone--success",
            tr!("siteKnowledge.protocol.stateEnd"),
        ),
    }
}

/// Where one goes from each state.
fn leads(states: &[StateSeen], transitions: &[TransitionSeen]) -> HashMap<Uuid, Vec<String>> {
    let names: HashMap<Uuid, &str> = states.iter().map(|it| (it.id, &*it.name)).collect();
    let mut seen = HashSet::new();
    let mut all: HashMap<Uuid, Vec<String>> = HashMap::new();
    for it in transitions {
        if seen.insert((it.from_state, it.to_state)) {
            let name = named(&names, it.to_state);
            all.entry(it.from_state).or_default().push(name);
        }
    }
    all
}

/// Its name; or the start of its id, when it is not among them.
fn named(names: &HashMap<Uuid, &str>, id: Uuid) -> String {
    names.get(&id).map_or_else(|| mark(id), |it| it.to_string())
}

/// The states and the transitions, in words: what the diagram does not say of them.
#[component]
fn States(it: Memo<Option<ProtocolWhole>>) -> impl IntoView {
    let here = Here::using();
    let states = Signal::derive(move || {
        let it = it.read();
        let Some(it) = it.as_ref() else {
            return Vec::new();
        };
        let leads = leads(&it.states, &it.transitions);
        let states = in_order(&it.states, &it.transitions).into_iter();
        states
            .map(|state| {
                let to = leads.get(&state.id).cloned().unwrap_or_default();
                (state, to)
            })
            .collect::<Vec<_>>()
    });
    let transitions = Signal::derive(move || {
        let it = it.read();
        let Some(it) = it.as_ref() else {
            return Vec::new();
        };
        let names: HashMap<Uuid, &str> = it.states.iter().map(|it| (it.id, &*it.name)).collect();
        // As one goes through them, and not as they were written.
        let states = in_order(&it.states, &it.transitions);
        let rank = |id: Uuid| states.iter().position(|state| state.id == id);
        let mut transitions = it.transitions.clone();
        transitions.sort_by_key(|it| (rank(it.from_state), rank(it.to_state)));
        transitions
            .into_iter()
            .map(|it| {
                let ends = format!(
                    "{} → {}",
                    named(&names, it.from_state),
                    named(&names, it.to_state)
                );
                (ends, it)
            })
            .collect::<Vec<_>>()
    });
    let state = move |(state, to): (StateSeen, Vec<String>)| {
        let (drawing, tone, says) = sort(state.state_type);
        let inside = state.sub_protocol_id;
        let drawing = if inside.is_some() {
            lu::LuLayers
        } else {
            drawing
        };
        let facts = move || {
            view! {
                <Fact says=says />
                {(!to.is_empty()).then(|| view! { <Fact says=format!("→ {}", to.join(", ")) /> })}
                {state.action.map(|does| view! { <code class="po-low">{does}</code> })}
                {inside.map(|inside| {
                    let page = here.one(Concept::Protocols, inside);
                    view! { <a class="po-fact" href=page>{icon(lu::LuLayers)}{tr!("front.protocols.openInside")}</a> }
                })}
            }
        };
        view! {
            <Row title=state.name says=state.description
                leading=ViewFnOnce::from(move || view! { <span class=tone>{icon(drawing)}</span> })
                facts=ViewFnOnce::from(facts) />
        }
    };
    let transition = move |(ends, it): (String, TransitionSeen)| {
        let guard = it.guard.filter(|guard| !guard.trim().is_empty());
        let facts = move || {
            view! {
                <span class="po-fact">{tr!("siteKnowledge.protocol.on")}" "<code>{it.trigger}</code></span>
                {guard.map(|guard| view! { <span class="po-fact">{tr!("siteKnowledge.protocol.ifGuard")}" "<bdi>{guard}</bdi></span> })}
            }
        };
        view! { <Row title=ends facts=ViewFnOnce::from(facts) /> }
    };
    view! {
        <Several title=tr!("siteKnowledge.protocol.states") of=states row=state />
        <Several title=tr!("siteKnowledge.protocol.transitions") of=transitions row=transition />
    }
}

fn details(here: Here, it: &ProtocolWhole) -> Vec<(String, AnyView)> {
    let when =
        |at: chrono::DateTime<chrono::Utc>| in_full(&Moment::at(at.timestamp_millis())).into_any();
    let of = &it.protocol;
    let (states, transitions) = (it.states.len(), it.transitions.len());
    let made_of = format!(
        "{} · {}",
        trn!(
            "siteKnowledge.protocols.states.one",
            "siteKnowledge.protocols.states.other",
            states
        ),
        trn!(
            "siteKnowledge.protocols.transitions.one",
            "siteKnowledge.protocols.transitions.other",
            transitions
        ),
    );
    let mut all = vec![
        (
            tr!("siteKnowledge.protocols.category"),
            category(of.protocol_category).into_any(),
        ),
        (
            tr!("siteKnowledge.protocol.triggerMode"),
            starts(of).into_any(),
        ),
        (
            tr!("siteKnowledge.protocol.stateMachine"),
            made_of.into_any(),
        ),
    ];
    if of.trigger_mode != TriggerMode::Manual {
        let last = of.last_triggered_at.map(when);
        let last = last.unwrap_or_else(|| tr!("siteKnowledge.scheduled.neverTriggered").into_any());
        all.push((tr!("siteKnowledge.protocol.lastTriggered"), last));
    }
    if let Some(skill) = of.skill_id {
        let page = here.one(Concept::Skills, skill);
        let link = view! { <a href=page><code>{mark(skill)}</code></a> };
        all.push((Concept::Skills.name(), link.into_any()));
    }
    all.push((
        tr!("siteKnowledge.protocol.createdLabel"),
        when(of.heading.created_at),
    ));
    if let Some(at) = of.heading.updated_at {
        all.push((tr!("siteKnowledge.protocol.updatedLabel"), when(at)));
    }
    let id = view! { <code>{of.heading.id.to_string()}</code> };
    all.push((tr!("siteKnowledge.protocol.idLabel"), id.into_any()));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_one_goes_from_a_state_is_said_once_by_its_name() {
        let id = Uuid::from_u128;
        let state = |n: u128, name: &str| StateSeen {
            id: id(n),
            name: name.into(),
            description: String::new(),
            state_type: StateType::Intermediate,
            action: None,
            sub_protocol_id: None,
        };
        let goes = |n: u128, from: u128, to: u128| TransitionSeen {
            id: id(n),
            from_state: id(from),
            to_state: id(to),
            trigger: n.to_string(),
            guard: None,
        };
        let states = [state(1, "build"), state(2, "test")];
        let lost = 0x0a1b_2c3d_0000_4000_8000_0000_0000_0000;
        let all = leads(
            &states,
            &[goes(10, 1, 2), goes(11, 1, 2), goes(12, 2, lost)],
        );
        assert_eq!(all[&id(1)], ["test"]);
        assert_eq!(all[&id(2)], ["0a1b2c3d"]);
    }
}
