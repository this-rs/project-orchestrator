//! What the workspace is made of when it runs: which component needs which, and what would stop with one.
//!
//! It is read in the sources of the projects at each sync; what the sources do not say is written by hand.

use std::collections::{HashMap, HashSet, VecDeque};

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::components::{ComponentKind, Needs, PlacedComponent, ReadAgain, Topology};
use po_contract::events::EntityType;
use uuid::Uuid;

use self::drawing::Drawn;
use self::write::{Tie, Write};
use super::operations::show;
use super::parts::takes_away;
use crate::api::{self, encoded};
use crate::live;
use crate::nav::Concept;
use crate::reading::reading;
use crate::shell::Here;
use crate::ui::{
    Action, Empty, Explained, Fact, ListGroup, Page, Row, RowMenu, Rows, Section, Tone, icon,
    use_notices,
};
use crate::{tr, trn};

mod drawing;
mod laid;
mod write;

/// The components, and the links between them by their places.
#[derive(Debug, Clone, Default, PartialEq)]
struct System {
    all: Vec<PlacedComponent>,
    /// Which one needs which one.
    links: Vec<(usize, usize)>,
    /// What each link says.
    says: Vec<Needs>,
}

impl System {
    fn of(it: Topology) -> Self {
        let mut all = it.components;
        // The same drawing each time, whatever the order in which they come.
        all.sort_by_cached_key(|it| {
            (
                it.component.component_type.name(),
                it.component.name.clone(),
            )
        });
        let place: HashMap<Uuid, usize> = all
            .iter()
            .enumerate()
            .map(|(n, it)| (it.component.id, n))
            .collect();
        let (mut links, mut says) = (Vec::new(), Vec::new());
        for (from, it) in all.iter().enumerate() {
            for needs in &it.dependencies {
                // One that is of no workspace, or of another one, is not there.
                if let Some(to) = place.get(&needs.to_id) {
                    links.push((from, *to));
                    says.push(needs.clone());
                }
            }
        }
        Self { all, links, says }
    }

    fn name(&self, at: usize) -> String {
        self.all[at].component.name.clone()
    }
}

/// What a component is tied to, near and far.
#[derive(Debug, Clone, Default, PartialEq)]
struct Touched {
    /// Those that stop with it, the nearest first, and the one through which each does: they need it, or need one that does.
    falls: Vec<(usize, usize)>,
    /// Those that go on without what stopped, with less.
    lessens: Vec<usize>,
    /// All that it needs, near and far.
    needs: HashSet<usize>,
}

fn touched(system: &System, at: usize) -> Touched {
    let links = || system.links.iter().zip(&system.says);
    let (mut falls, mut seen) = (Vec::new(), HashSet::from([at]));
    let mut next = VecDeque::from([at]);
    while let Some(down) = next.pop_front() {
        for (link, says) in links() {
            if link.1 == down && says.required && seen.insert(link.0) {
                falls.push((link.0, down));
                next.push_back(link.0);
            }
        }
    }
    let mut lessens = Vec::new();
    for (link, _) in links() {
        if seen.contains(&link.1) && !seen.contains(&link.0) && !lessens.contains(&link.0) {
            lessens.push(link.0);
        }
    }
    let (mut needs, mut next) = (HashSet::new(), vec![at]);
    while let Some(from) = next.pop() {
        let on = system.links.iter().filter(|it| it.0 == from);
        next.extend(
            on.map(|it| it.1)
                .filter(|to| *to != at && needs.insert(*to)),
        );
    }
    Touched {
        falls,
        lessens,
        needs,
    }
}

/// Where one comes in, then what serves, then what is served from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Tier {
    Entry,
    Gateway,
    Services,
    Libraries,
    Data,
}

impl Tier {
    const ALL: [Self; 5] = [
        Self::Entry,
        Self::Gateway,
        Self::Services,
        Self::Libraries,
        Self::Data,
    ];

    fn of(kind: ComponentKind) -> Self {
        use ComponentKind::*;
        match kind {
            Frontend | Cli => Self::Entry,
            Gateway => Self::Gateway,
            Service | Worker | Other => Self::Services,
            MessageQueue | Cache | Library => Self::Libraries,
            Database | External => Self::Data,
        }
    }

    fn title(self) -> String {
        match self {
            Self::Entry => tr!("architecture.tiers.entry"),
            Self::Gateway => tr!("architecture.tiers.gateway"),
            Self::Services => tr!("architecture.tiers.services"),
            Self::Libraries => tr!("architecture.tiers.libraries"),
            Self::Data => tr!("architecture.tiers.data"),
        }
    }

    /// In the drawing.
    fn class(self) -> &'static str {
        match self {
            Self::Entry => "is-entry",
            Self::Gateway => "is-gateway",
            Self::Services => "is-service",
            Self::Libraries => "is-library",
            Self::Data => "is-data",
        }
    }
}

fn kind_of(kind: ComponentKind) -> String {
    match kind {
        ComponentKind::Frontend => tr!("architecture.componentTypes.frontend"),
        ComponentKind::Cli => tr!("architecture.componentTypes.cli"),
        ComponentKind::Gateway => tr!("architecture.componentTypes.gateway"),
        ComponentKind::Service => tr!("architecture.componentTypes.service"),
        ComponentKind::Worker => tr!("architecture.componentTypes.worker"),
        ComponentKind::MessageQueue => tr!("architecture.componentTypes.message_queue"),
        ComponentKind::Cache => tr!("architecture.componentTypes.cache"),
        ComponentKind::Library => tr!("architecture.componentTypes.library"),
        ComponentKind::Database => tr!("architecture.componentTypes.database"),
        ComponentKind::External => tr!("architecture.componentTypes.external"),
        ComponentKind::Other => tr!("architecture.componentTypes.other"),
    }
}

fn drawing_of(kind: ComponentKind) -> icondata_core::Icon {
    match kind {
        ComponentKind::Frontend => lu::LuMonitor,
        ComponentKind::Cli => lu::LuTerminal,
        ComponentKind::Gateway => lu::LuShield,
        ComponentKind::Service => lu::LuServer,
        ComponentKind::Worker => lu::LuCog,
        ComponentKind::MessageQueue => lu::LuInbox,
        ComponentKind::Cache => lu::LuZap,
        ComponentKind::Library => lu::LuLibrary,
        ComponentKind::Database => lu::LuDatabase,
        ComponentKind::External => lu::LuCloud,
        ComponentKind::Other => lu::LuBox,
    }
}

/// `Service · rust`.
fn what(it: &PlacedComponent) -> String {
    let runtime = it.component.runtime.clone();
    let runtime = runtime.filter(|it| !it.trim().is_empty());
    let kind = kind_of(it.component.component_type);
    std::iter::once(kind)
        .chain(runtime)
        .collect::<Vec<_>>()
        .join(" · ")
}

/// What one asks to write.
#[derive(Clone, PartialEq)]
enum Asked {
    New,
    Again(Box<PlacedComponent>),
    Tie(Uuid),
}

#[component]
pub fn Architecture() -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let read = reading(move || {
        live.follow(EntityType::Project);
        live.follow(EntityType::Component);
        let at = format!("/api/workspaces/{}/topology", encoded(&here.slug.read()));
        async move { api::get::<Topology>(&at).await.map(System::of) }
    });
    let again = Callback::new(move |()| read.again());
    let asked = RwSignal::new(None::<Asked>);
    let (writes, ties) = (RwSignal::new(false), RwSignal::new(false));
    Effect::new(move |_| {
        let (write, tie) = match &*asked.read() {
            None => (false, false),
            Some(Asked::Tie(_)) => (false, true),
            Some(_) => (true, false),
        };
        writes.set(write);
        ties.set(tie);
    });

    // The one that is looked at is in the address: one can send it to somebody.
    let query = use_query_map();
    let on = Memo::new(move |_| query.read().get("on")?.parse::<Uuid>().ok());
    let go = StoredValue::new_local(use_navigate());
    let look = Callback::new(move |id: Option<Uuid>| {
        let page = Concept::Architecture.at(&here.slug.get_untracked());
        let to = id.map_or_else(|| page.clone(), |id| format!("{page}?on={id}"));
        let stays = NavigateOptions {
            scroll: false,
            replace: true,
            ..NavigateOptions::default()
        };
        go.with_value(|go| go(crate::nav::within(&to), stays));
    });

    let busy = RwSignal::new(false);
    let reads_again = move |_| {
        busy.set(true);
        let at = format!(
            "/api/workspaces/{}/topology/derive",
            encoded(&here.slug.read_untracked())
        );
        leptos::task::spawn_local(async move {
            let done = api::write::<ReadAgain>(Method::POST, &at, &serde_json::json!({})).await;
            match done {
                Ok(it) if it.components_written == 0 => {
                    notices.done(tr!("front.architecture.readNothing"));
                }
                Ok(it) => notices.done(trn!(
                    "front.architecture.read.one",
                    "front.architecture.read.other",
                    it.components_written
                )),
                Err(why) => notices.failed(why.said()),
            }
            if busy.try_set(false).is_none() {
                read.again();
            }
        });
    };
    let adds = move |_| asked.set(Some(Asked::New));
    let buttons = move || {
        view! {
            <div class="po-page-does">
                <button type="button" class="vw-bouton vw-bouton--fantome" disabled=busy on:click=reads_again title=tr!("front.architecture.readSays")>
                    {icon(lu::LuRefreshCw)}{tr!("front.architecture.readAgain")}
                </button>
                <button type="button" class="vw-bouton" on:click=adds>{icon(lu::LuPlus)}{tr!("front.architecture.add")}</button>
            </div>
        }
    };

    let body = show(read, move |system| {
        if system.all.is_empty() {
            return view! {
                <Empty title=tr!("architecture.emptyTitle") says=tr!("front.architecture.emptySays") />
            }
            .into_any();
        }
        let system = StoredValue::new(system);
        let picked = Memo::new(move |_| {
            let on = on.get()?;
            system.with_value(|it| it.all.iter().position(|it| it.component.id == on))
        });
        let id_of = move |at: usize| system.with_value(|it| it.all[at].component.id);
        let pick = Callback::new(move |at: Option<usize>| {
            // Once more on the same one: one looks at all of them again.
            let at = at.filter(|at| picked.get_untracked() != Some(*at));
            look.run(at.map(id_of));
        });
        let shown = NodeRef::<html::Div>::new();
        // From the list, under the drawing, to where one sees what it is tied to.
        let brings = Callback::new(move |at: usize| {
            look.run(Some(id_of(at)));
            if let Some(it) = shown.get_untracked() {
                let how = web_sys::ScrollIntoViewOptions::new();
                how.set_block(web_sys::ScrollLogicalPosition::Start);
                how.set_behavior(web_sys::ScrollBehavior::Smooth);
                it.scroll_into_view_with_scroll_into_view_options(&how);
            }
        });
        view! {
            <div class="po-system-top" node_ref=shown>
                <Drawn system=system picked=picked pick=pick />
                <Legend />
            </div>
            {move || picked.get().map(|at| view! { <Picked system=system at=at pick=pick asked=asked again=again /> })}
            <Outline system=system picked=picked brings=brings />
        }
        .into_any()
    });
    let written = Callback::new(move |()| again.run(()));
    // They close by their own signal; what was asked is over then.
    Effect::new(move |was: Option<bool>| {
        let is_open = writes.get() || ties.get();
        if was == Some(true) && !is_open {
            asked.set(None);
        }
        is_open
    });
    let system = move || read.ready().unwrap_or_default();
    let sheet = move || {
        Some(match asked.get()? {
            Asked::New => {
                view! { <Write was=None open=writes on_done=written on_made=look /> }.into_any()
            }
            Asked::Again(it) => {
                view! { <Write was=Some(*it) open=writes on_done=written on_made=look /> }
                    .into_any()
            }
            Asked::Tie(id) => {
                view! { <Tie system=untrack(system) of=id open=ties on_done=written /> }.into_any()
            }
        })
    };
    view! {
        <Page title=Concept::Architecture.name() says=tr!("architecture.description") action=ViewFnOnce::from(buttons)
            under=ViewFnOnce::from(|| view! {
                <Explained key="architecture" what=tr!("nomenclature.architecture.what") why=tr!("nomenclature.architecture.why")
                    different=tr!("nomenclature.architecture.different") />
            })>
            {body}
        </Page>
        {sheet}
    }
}

#[component]
fn Legend() -> impl IntoView {
    let line = |class: &'static str| {
        // Written as it is, Leptos would make this path out of a page, where it is not a drawing.
        let across = "M0 3H24";
        view! { <svg class=format!("po-system-key {class}") width="24" height="6" aria-hidden="true"><path d=across /></svg> }
    };
    view! {
        <ul class="po-system-legend">
            <li>{line("")}{tr!("architecture.legend.required")}</li>
            <li>{line("is-optional")}{tr!("architecture.legend.optional")}</li>
            <li>{tr!("front.architecture.pick")}</li>
        </ul>
    }
}

/// The one that is looked at: what stops with it first, since this is what one comes to know.
#[component]
fn Picked(
    system: StoredValue<System>,
    at: usize,
    pick: Callback<Option<usize>>,
    asked: RwSignal<Option<Asked>>,
    again: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let it = system.with_value(|system| system.all[at].clone());
    let touched = system.with_value(|system| touched(system, at));
    let (id, name) = (it.component.id, it.component.name.clone());
    let read_in = it.component.read_in();

    let one = move |other: usize, facts: AnyView| {
        let it = system.with_value(|system| system.all[other].clone());
        let kind = it.component.component_type;
        view! {
            <Row title=it.component.name.clone() says=what(&it) leading=ViewFnOnce::from(move || icon(drawing_of(kind)))
                facts=ViewFnOnce::from(move || facts)
                menu=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton vw-bouton--petit po-row-does" on:click=move |_| pick.run(Some(other))>
                        {icon(lu::LuEye)}{tr!("front.code.look")}
                    </button>
                }) />
        }
    };
    let falls = touched.falls.iter().map(|(other, through)| {
        let through = (*through != at).then(|| system.with_value(|it| it.name(*through)));
        let facts = through.map(|name| {
            let says = tr!("front.architecture.through", name = name);
            view! { <Fact drawing=lu::LuCornerDownRight says=says /> }
        });
        one(*other, facts.into_any())
    });
    let falls = falls.collect_view();
    let lessens = touched.lessens.iter().map(|it| one(*it, ().into_any()));
    let lessens = lessens.collect_view();
    let needs = system.with_value(|system| {
        let its = system.links.iter().zip(&system.says);
        let its = its.filter(|(link, _)| link.0 == at);
        its.map(|(link, says)| (link.1, says.clone()))
            .collect::<Vec<_>>()
    });
    let many = [touched.falls.len(), touched.lessens.len(), needs.len()];
    let needs = needs.into_iter().map(|(other, says)| {
        let to = system.with_value(|system| system.name(other));
        let done = tr!("front.architecture.untied", from = name, to = to);
        let away = format!("/api/components/{id}/dependencies/{}", says.to_id);
        let cuts = move || takes_away(notices, away.clone(), done.clone(), again);
        let facts = view! {
            {says.protocol.filter(|it| !it.is_empty()).map(|says| view! { <Fact drawing=lu::LuCable says=says /> })}
            {(!says.required).then(|| view! { <Fact says=tr!("architecture.panel.optional") /> })}
            <button type="button" class="po-link" on:click=move |_| cuts()>{tr!("front.architecture.untie")}</button>
        };
        one(other, facts.into_any())
    });
    let needs = needs.collect_view();
    let part = |title: String, says: String, n: usize, none: String, rows: AnyView| {
        let rows = match n {
            0 => view! { <p class="po-hint">{none}</p> }.into_any(),
            _ => view! { <Rows label=title.clone()>{rows}</Rows> }.into_any(),
        };
        let says = if n > 0 { says } else { String::new() };
        view! { <Section title=title says=says count=Signal::stored(Some(n).filter(|n| *n > 0))>{rows}</Section> }
    };

    let project = it.project_name.clone().map(|name| {
        let known = here.projects.ready().unwrap_or_default();
        let slug = known.into_iter().find(|it| it.name == name);
        match slug.map(|it| it.slug) {
            Some(slug) => {
                let href = move || Concept::Projects.one_at(&here.slug.read(), &slug);
                view! { <a class="po-link" href=href>{name}</a> }.into_any()
            }
            None => view! { <span>{name}</span> }.into_any(),
        }
    });
    let tags = it.component.tags.clone().into_iter();
    let tags = tags.map(|says| view! { <Fact drawing=lu::LuHash says=says /> });
    let tags = tags.collect_view();
    let from = read_in.clone().map(|it| {
        let place = match it.line {
            0 => it.file,
            line => format!("{}:{line}", it.file),
        };
        let place = match it.package.is_empty() {
            true => place,
            false => format!("{place} · {}", it.package),
        };
        view! { <p class="po-hint">{tr!("front.architecture.readIn", place = place)}</p> }
    });
    // What was read in the sources is written again by the next sync: it is changed there.
    let mut can = vec![Action::new(
        tr!("front.architecture.tie"),
        lu::LuLink,
        move || asked.set(Some(Asked::Tie(id))),
    )];
    if read_in.is_none() {
        let (again_it, gone) = (Box::new(it.clone()), name.clone());
        can.push(Action::new(
            tr!("projects.common.edit"),
            lu::LuPencil,
            move || asked.set(Some(Asked::Again(again_it.clone()))),
        ));
        let done = tr!("front.architecture.gone", name = name);
        let away = move || {
            let at = format!("/api/components/{id}");
            takes_away(notices, at, done.clone(), again);
        };
        can.push(
            Action::new(tr!("projects.common.delete"), lu::LuTrash2, away).once_sure(
                tr!("front.architecture.removeTitle", name = gone),
                tr!("front.architecture.removeSays"),
            ),
        );
    }
    let kind = it.component.component_type;
    let says = it.component.description.clone();
    let says = says.filter(|it| !it.trim().is_empty());
    let tone = match many[0] {
        0 => Tone::Success,
        _ => Tone::Danger,
    };
    let verdict = match many[0] {
        0 => tr!("front.architecture.fallsNone"),
        n => trn!(
            "front.architecture.falls.one",
            "front.architecture.falls.other",
            n
        ),
    };
    view! {
        <section class="po-system-one" aria-live="polite" aria-label=tr!("architecture.panel.details", name = name)>
            <header>
                {icon(drawing_of(kind))}
                <h2 dir="auto">{name.clone()}</h2>
                <span>{what(&it)}</span>
                {project}
                <span class="po-system-does">
                    <RowMenu of=name.clone() actions=can />
                    <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--icone" aria-label=tr!("architecture.panel.close")
                        on:click=move |_| pick.run(None)>{icon(lu::LuX)}</button>
                </span>
            </header>
            {says.map(|says| view! { <p dir="auto">{says}</p> })}
            <p class=format!("po-system-verdict {}", tone.class())>{icon(tone.icon())}{verdict}</p>
            {(many[0] > 0).then(|| part(tr!("front.architecture.stops"), tr!("front.architecture.stopsSays"), many[0], String::new(), falls.into_any()))}
            {(many[1] > 0).then(|| part(tr!("front.architecture.lessens"), tr!("front.architecture.lessensSays"), many[1], String::new(), lessens.into_any()))}
            {part(tr!("front.architecture.needs"), String::new(), many[2], tr!("architecture.panel.dependsOnNothing"), needs.into_any())}
            {(!it.component.tags.is_empty()).then(|| view! { <p class="po-system-tags">{tags}</p> })}
            {from}
        </section>
    }
}

/// The same, in words: for whoever goes through it with the keyboard, or hears it.
#[component]
fn Outline(
    system: StoredValue<System>,
    picked: Memo<Option<usize>>,
    brings: Callback<usize>,
) -> impl IntoView {
    let group = move |tier: Tier| {
        let its: Vec<usize> = system.with_value(|system| {
            let all = system.all.iter().enumerate();
            all.filter(|(_, it)| Tier::of(it.component.component_type) == tier)
                .map(|(n, _)| n)
                .collect()
        });
        let n = its.len();
        let row = move |at: usize| {
            let (it, on) = system.with_value(|system| {
                let on = system.links.iter().filter(|link| link.0 == at);
                let on: Vec<_> = on.map(|link| system.name(link.1)).collect();
                (system.all[at].clone(), on.join(", "))
            });
            let kind = it.component.component_type;
            let says = [Some(what(&it)), it.project_name.clone()];
            let says = says.into_iter().flatten().collect::<Vec<_>>().join(" · ");
            view! {
                <Row title=it.component.name.clone() says=says chosen=Signal::derive(move || picked.get() == Some(at))
                    leading=ViewFnOnce::from(move || icon(drawing_of(kind)))
                    facts=ViewFnOnce::from(move || (!on.is_empty()).then(|| view! {
                        <Fact drawing=lu::LuArrowRight title=tr!("front.architecture.needs") says=on />
                    }))
                    menu=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton vw-bouton--petit po-row-does" on:click=move |_| brings.run(at)>
                            {icon(lu::LuEye)}{tr!("front.code.look")}
                        </button>
                    }) />
            }
        };
        let rows = its.into_iter().map(row).collect_view();
        (n > 0).then(|| view! { <ListGroup title=tier.title() count=n>{rows}</ListGroup> })
    };
    view! { <div class="po-system-outline" aria-label=tr!("architecture.outline") role="group">{Tier::ALL.map(group).collect_view()}</div> }
}

#[cfg(test)]
mod tests {
    use super::*;
    use po_contract::components::ComponentSeen;

    /// `(which, which one it needs, whether it can do without)`.
    fn system(names: &[&str], links: &[(usize, usize, bool)]) -> System {
        let id = |n: usize| Uuid::from_u128(n as u128 + 1);
        let one = |(n, name): (usize, &&str)| PlacedComponent {
            component: ComponentSeen {
                id: id(n),
                name: name.to_string(),
                component_type: ComponentKind::Service,
                description: None,
                runtime: None,
                tags: Vec::new(),
                config: serde_json::Value::Null,
            },
            project_name: None,
            dependencies: links
                .iter()
                .filter(|it| it.0 == n)
                .map(|it| Needs {
                    to_id: id(it.1),
                    protocol: None,
                    required: it.2,
                })
                .collect(),
        };
        let components = names.iter().enumerate().map(one).collect();
        System::of(Topology { components })
    }

    #[test]
    fn what_needs_one_stops_with_it_and_what_can_do_without_goes_on() {
        // The page needs the server, which needs the base, and can do without the search; the watch can do without the server.
        let names = ["a-page", "b-server", "c-base", "d-search", "e-watch"];
        let links = [(0, 1, true), (1, 2, true), (1, 3, false), (4, 1, false)];
        let system = system(&names, &links);
        let base = touched(&system, 2);
        assert_eq!(base.falls, [(1, 2), (0, 1)]);
        assert_eq!(base.lessens, [4]);
        assert!(base.needs.is_empty());
        let search = touched(&system, 3);
        assert_eq!((search.falls.len(), search.lessens), (0, vec![1]));
        let page = touched(&system, 0);
        assert_eq!((page.falls.len(), page.lessens.len()), (0, 0));
        assert_eq!(page.needs, HashSet::from([1, 2, 3]));
    }

    #[test]
    fn a_circle_ends() {
        let system = system(&["a", "b"], &[(0, 1, true), (1, 0, true)]);
        let it = touched(&system, 0);
        assert_eq!((it.falls, it.needs), (vec![(1, 0)], HashSet::from([1])));
    }

    #[test]
    fn a_link_to_one_that_is_not_there_is_not_drawn() {
        let system = system(&["a", "b"], &[(0, 1, true), (0, 7, true)]);
        assert_eq!(system.links, [(0, 1)]);
        assert_eq!(system.says.len(), 1);
    }
}
