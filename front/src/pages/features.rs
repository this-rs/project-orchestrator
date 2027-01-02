//! The features of a workspace: for each, the part of the code that makes it.

mod made;
pub mod said;
mod write;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::features::FeatureGraphSeen;
use po_contract::workspaces::ProjectProfile;
use uuid::Uuid;

use self::write::{From, Write};
use super::plans::{ALL, InProject};
use super::proposals::OfProject;
use crate::address::{keep, settle};
use crate::api;
use crate::nav::Concept;
use crate::reading::{Known, Paged};
use crate::shell::{Here, listed};
use crate::ui::{
    Action, Choice, Empty, Explained, Fact, FilterBar, Listing, Notices, Page, RelativeTime,
    RemoveAll, Row, RowMenu, Select, Selection, Tick, icon, use_notices, words,
};
use crate::{tr, trn};

pub use self::made::{Scene, Seen, Words, scene};
pub use self::write::Include;

/// How many are read at once.
const AT_ONCE: usize = 50;
const LIST: &str = "/api/feature-graphs";

pub fn at(id: Uuid) -> String {
    format!("{LIST}/{id}")
}

impl Known for FeatureGraphSeen {
    fn id(&self) -> Uuid {
        self.heading.id
    }
}

/// What it is called: a name of the code is said in words.
pub fn called(it: &FeatureGraphSeen) -> String {
    let name = &it.heading.name;
    match words::is_code(name) {
        true => words::of_code(name),
        false => name.clone(),
    }
}

/// The name as it is in the code, when the title says it in words and nothing else on the page writes it.
pub fn as_written(it: &FeatureGraphSeen) -> Option<String> {
    let name = &it.heading.name;
    let begins = it.entry_function.as_deref() == Some(&**name);
    (words::is_code(name) && !begins).then(|| name.clone())
}

/// What it says of itself; or else where it begins.
fn says(it: &FeatureGraphSeen) -> String {
    let said = it.heading.description.clone();
    if let Some(said) = said.filter(|it| !it.trim().is_empty()) {
        return said;
    }
    let Some(function) = it.entry_function.as_deref().filter(|it| !it.is_empty()) else {
        return String::new();
    };
    let name = words::of_code(function);
    match it.build_depth {
        None | Some(0) => tr!("featureGraphs.list.startsFrom", name = name),
        Some(1) => tr!("featureGraphs.list.startsFromDepthOne", name = name, n = 1),
        Some(n) => tr!(
            "featureGraphs.list.startsFromDepthOther",
            name = name,
            n = n
        ),
    }
}

/// It goes, once one is sure. The code stays.
pub fn goes(
    notices: Notices,
    id: Uuid,
    name: String,
    then: impl Fn() + Copy + Send + Sync + 'static,
) -> Action {
    let sure = tr!("featureGraphs.list.deleteDescription", name = name);
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("featureGraphs.list.deleted"));
                    then();
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    Action::new(tr!("featureGraphs.list.delete"), lu::LuTrash2, delete)
        .once_sure(tr!("featureGraphs.list.deleteTitle"), sure)
}

#[component]
pub fn FeatureGraphs() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, project, sort) = (kept("q"), kept("project"), kept("sort"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([("q", looked_for), ("project", project), ("sort", sort)]);
    let graphs: Paged<FeatureGraphSeen> =
        listed(LIST, AT_ONCE, EntityType::FeatureGraph, move || {
            vec![
                ("search", looked_for.read().trim().to_string()),
                ("project_id", project.get()),
                ("sort_by", sort.get()),
            ]
        });
    let count = Signal::derive(move || graphs.total());
    let sorts = [
        ("", tr!("featureGraphs.list.sort.recent")),
        ("name", tr!("featureGraphs.list.sort.name")),
        ("entities", tr!("featureGraphs.list.sort.entities")),
    ];
    let sorts = StoredValue::new(sorts.map(|(value, says)| Choice::new(value, says)).to_vec());
    let on = Signal::derive(move || {
        let of_project = here.project_named(&project.read()).into_iter();
        let sort = sort.read();
        let sorts = sorts.read_value();
        let sorted = sorts
            .iter()
            .find(|it| !sort.is_empty() && it.value == *sort);
        of_project
            .chain(sorted.map(|it| it.label.clone()))
            .collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| {
        for filter in [project, sort] {
            filter.set(ALL.to_string());
        }
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };
    // Only software has code.
    let no_code = Memo::new(move |_| {
        let known = here.projects.ready();
        known.is_some_and(|all| !all.iter().any(|it| it.profile == ProjectProfile::Software))
    });
    let writes = RwSignal::new(None::<From>);
    let new = move || {
        view! {
            <button type="button" class="vw-bouton" on:click=move |_| writes.set(Some(From::Function))>
                {icon(lu::LuSparkles)}{tr!("featureGraphs.list.autoBuild")}
            </button>
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(Some(From::Nothing))>
                {icon(lu::LuPlus)}{tr!("featureGraphs.list.newGraph")}
            </button>
        }
    };
    let nothing = ViewFn::from(move || {
        if no_code.get() {
            return view! { <Empty title=tr!("front.catalog.software") /> }.into_any();
        }
        if looked_for.read().trim().is_empty() && project.read().is_empty() {
            return view! {
                <Empty title=tr!("featureGraphs.list.emptyTitle") says=tr!("featureGraphs.list.emptyDescription")
                    action=ViewFnOnce::from(move || view! { <div class="po-page-does">{new()}</div> }) />
            }
            .into_any();
        }
        view! {
            <Empty title=tr!("featureGraphs.list.noMatchTitle") says=tr!("featureGraphs.list.noMatchDescription")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("featureGraphs.list.clear")}</button>
                }) />
        }
        .into_any()
    });
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        for filter in [looked_for, project] {
            filter.track();
        }
        ticked.clear();
    });
    let removes = RwSignal::new(Vec::<Uuid>::new());
    let row = move |graph: FeatureGraphSeen| view! { <GraphRow graph=graph graphs=graphs ticked=ticked /> };
    view! {
        <Page title=Concept::FeatureGraphs.name() says=tr!("featureGraphs.description") count=count
            action=ViewFnOnce::from(move || view! {
                <Show when=move || !no_code.get()><div class="po-page-does">{new()}</div></Show>
            })
            under=ViewFnOnce::from(|| view! {
                <Explained key="featureGraphs" what=tr!("nomenclature.featureGraphs.what") why=tr!("nomenclature.featureGraphs.why")
                    different=tr!("nomenclature.featureGraphs.different") />
            })>
            <FilterBar words=typed hint=tr!("featureGraphs.list.searchPlaceholder") on=on on_clear=clear>
                <OfProject value=project />
                <Select label=tr!("front.features.sort") choices=sorts.get_value() value=sort />
            </FilterBar>
            <Listing list=graphs ticked=ticked label=Concept::FeatureGraphs.name() nothing=nothing row=row
                how_many=|shown, total| match shown < total {
                    true => tr!("plans.loaded", loaded = shown, total = total),
                    false => trn!("front.features.count.one", "front.features.count.other", total),
                }
                on_delete=Callback::new(move |ids| removes.set(ids)) />
        </Page>
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=at
                title=|n| trn!("front.features.bulkTitle.one", "front.features.bulkTitle.other", n)
                says=|_| tr!("front.features.bulkBody")
                gone=|n| trn!("front.features.deletedMany.one", "front.features.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); graphs.again(); }) />
        </Show>
        {move || writes.get().map(|from| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { writes.set(None) });
            view! { <Write project=project.get_untracked() from=from open=open /> }
        })}
    }
}

#[component]
fn GraphRow(
    graph: FeatureGraphSeen,
    graphs: Paged<FeatureGraphSeen>,
    ticked: Selection,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = graph.heading.id;
    let (title, says) = (called(&graph), says(&graph));
    let name = graph.heading.name.clone();
    let as_written = as_written(&graph);
    let actions = vec![goes(notices, id, name, move || graphs.again())];
    let changed = graph.heading.updated_at;
    let changed = changed.unwrap_or(graph.heading.created_at);
    let owner = graph.heading.project_id;
    let function = graph.entry_function.filter(|it| !it.is_empty());
    let many = graph.entity_count.and_then(|n| usize::try_from(n).ok());
    let facts = move || {
        view! {
            <InProject id=owner />
            {as_written.map(|name| view! { <code class="po-low">{name}</code> })}
            {function.map(|name| {
                let whole = tr!("featureGraphs.list.entryFunction", name = name.clone());
                view! { <span class="po-fact" title=whole>{icon(lu::LuPlay)}<code>{name}</code></span> }
            })}
            {graph.build_depth.filter(|n| *n > 0).map(|n| view! {
                <Fact drawing=lu::LuLayers title=tr!("featureGraphs.list.buildDepth") says=tr!("featureGraphs.list.depth", n = n) />
            })}
            {many.map(|n| view! {
                <Fact drawing=lu::LuBoxes says=trn!("featureGraphs.counts.entity.one", "featureGraphs.counts.entity.other", n) />
            })}
        }
    };
    let (menu_of, tick_of) = (title.clone(), title.clone());
    view! {
        <Row title=title href=here.one(Concept::FeatureGraphs, id) says=says
            leading=ViewFnOnce::from(move || view! {
                <Tick id=id of=tick_of selection=ticked shown=Callback::new(move |()| graphs.ids()) />
            })
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=changed.timestamp_millis() /> })
            facts=ViewFnOnce::from(facts)
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}
