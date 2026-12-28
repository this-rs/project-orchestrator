//! The feature graphs of a project: the code entities that make a feature.

mod editor;

use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::catalog::{FeatureGraphSeen, FeatureGraphsSeen};
use po_contract::events::EntityType;
use po_contract::workspaces::ProjectProfile;
use uuid::Uuid;

use self::editor::{Include, Write};
use super::one::{One, Without, named_here};
use super::parts::AddButton;
use super::projects::page_of;
use crate::address::{keep, settle};
use crate::api::{self, Asked, Failure, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Answer, Known, Shape, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Choice, Each, Empty, Fact, Facts, Page, RelativeTime, Row, Rows, RowsToCome, Search, Section,
    Select, TryAgain,
};

const AT: &str = "/api/feature-graphs";

impl Known for FeatureGraphSeen {
    fn id(&self) -> Uuid {
        self.heading.id
    }
}

fn matches(it: &FeatureGraphSeen, words: &str) -> bool {
    let says = |text: &str| text.to_lowercase().contains(words);
    let description = it.heading.description.as_deref();
    words.is_empty() || says(&it.heading.name) || description.is_some_and(says)
}

/// Only software has them.
fn accepts(profile: ProjectProfile) -> bool {
    profile == ProjectProfile::Software
}

async fn list(project: Uuid) -> Asked<Vec<FeatureGraphSeen>> {
    let id = project.to_string();
    let at = with_query(AT, &[("project_id", Some(id.as_str()))]);
    let mut graphs = api::get::<FeatureGraphsSeen>(&at).await?.feature_graphs;
    let mut ids = std::collections::HashSet::new();
    graphs.retain(|it| it.heading.project_id == Some(project) && ids.insert(it.id()));
    Ok(graphs)
}

#[component]
pub fn FeatureGraphs() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let selected = RwSignal::new(asked.get("project").unwrap_or_default());
    let typed = RwSignal::new(asked.get("q").unwrap_or_default());
    let words = RwSignal::new(typed.get_untracked());
    settle(typed, words);
    keep([("project", selected), ("q", words)]);
    let projects = Memo::new(move |_| match here.projects.get() {
        Answer::Ready(all) => Answer::Ready(
            all.into_iter()
                .filter(|p| accepts(p.profile))
                .map(|p| (p.id, p.slug, p.name))
                .collect::<Vec<_>>(),
        ),
        Answer::Failed(why) => Answer::Failed(why),
        Answer::Waiting => Answer::Waiting,
    });
    let current = Memo::new(move |_| {
        let chosen = selected.get();
        let Answer::Ready(all) = &*projects.read() else {
            return None;
        };
        let project = if chosen.is_empty() {
            all.first()
        } else {
            all.iter().find(|(_, slug, _)| slug == &chosen)
        };
        project.cloned()
    });
    // The form's project is fixed when opened. Never retarget an invalid link to a different project.
    Effect::new(move |_| {
        if let Some((_, slug, _)) = current.get()
            && selected.read().is_empty()
        {
            selected.set(slug);
        }
    });
    let choices = Signal::derive(move || {
        let mut choices = Vec::new();
        if current.read().is_none() {
            choices.push(Choice::new(selected.get(), tr!("forms.noProject")));
        }
        if let Answer::Ready(all) = projects.get() {
            choices.extend(
                all.into_iter()
                    .map(|(_, slug, name)| Choice::new(slug, name)),
            );
        }
        choices
    });
    let action = RwSignal::new(false);
    let count = RwSignal::new(None);
    let content = move || {
        action.set(false);
        count.set(None);
        match projects.get() {
            Answer::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
            Answer::Failed(why) => view! {
                <TryAgain title=tr!("projects.common.failedTitle") why=why again=Callback::new(move |()| here.projects.again()) />
            }.into_any(),
            Answer::Ready(_) => match current.get() {
                None => view! { <Empty title=tr!("front.catalog.software") /> }.into_any(),
                Some((project, _, name)) => view! {
                    <Entries project=project name=name words=words open=action count=count />
                }.into_any(),
            }
        }
    };
    view! {
        <Page title=Concept::FeatureGraphs.name() count=count
            action=ViewFnOnce::from(move || view! {
                <Show when=move || current.read().is_some()>
                    <AddButton says=tr!("ui.create") on_press=move || action.set(true) />
                </Show>
            })
            under=ViewFnOnce::from(move || view! {
                <div class="po-filters-line">
                    <Search words=typed hint=tr!("front.catalog.search") />
                    <Select label=tr!("forms.field.project") choices=choices value=selected />
                </div>
            })>
            {content}
        </Page>
    }
}

#[component]
fn Entries(
    project: Uuid,
    name: String,
    words: RwSignal<String>,
    open: RwSignal<bool>,
    count: RwSignal<Option<usize>>,
) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let found = reading(move || {
        live.follow(EntityType::FeatureGraph);
        list(project)
    });
    let shown = Memo::new(move |_| {
        let words = words.read().trim().to_lowercase();
        found
            .ready()
            .unwrap_or_default()
            .into_iter()
            .filter(|it| matches(it, &words))
            .collect::<Vec<_>>()
    });
    let shape = Memo::new(move |_| {
        found
            .state
            .with(|state| Shape::of(state, |_| shown.read().is_empty()))
    });
    Effect::new(move |_| {
        count.set(match shape.get() {
            Shape::Something | Shape::Nothing => Some(shown.read().len()),
            _ => None,
        });
    });
    let row = move |it: FeatureGraphSeen| {
        let code = tr!("intelDashboard.stats.codeEntities");
        let holds = it.entity_count.map(|n| format!("{n} {code}"));
        view! {
            <Row title=it.heading.name.clone() says=it.heading.description.clone().unwrap_or_default()
                href=here.one(Concept::FeatureGraphs, it.id())
                facts=ViewFnOnce::from(move || holds.map(|says| view! { <Fact says=says /> })) />
        }
    };
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Shape::Failed(why) => view! {
            <TryAgain title=tr!("projects.common.failedTitle") why=why again=Callback::new(move |()| found.again()) />
        }.into_any(),
        Shape::Nothing => view! { <Empty title=tr!("front.catalog.empty") /> }.into_any(),
        Shape::Something => view! { <Rows label=Concept::FeatureGraphs.name()><Each of=shown row=row /></Rows> }.into_any(),
    }
    };
    let done = Callback::new(move |()| found.again());
    view! {
        {list}
        {move || open.get().then(|| view! {
            <Write project=project project_name=name.clone() open=open done=done />
        })}
    }
}

fn unavailable() -> Failure {
    Failure::Refused {
        status: 404,
        why: String::new(),
        code: None,
        fault: None,
    }
}

#[component]
pub fn FeatureGraph() -> impl IntoView {
    let (here, address) = (Here::using(), named_here());
    let scope = Memo::new(move |_| match here.projects.get() {
        Answer::Ready(projects) => Answer::Ready(
            projects
                .into_iter()
                .filter(|p| accepts(p.profile))
                .map(|p| p.id)
                .collect::<Vec<_>>(),
        ),
        Answer::Waiting => Answer::Waiting,
        Answer::Failed(why) => Answer::Failed(why),
    });
    // Scope and route changes must retire the old reading, including any open editor.
    move || {
        match scope.get() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => view! {
            <TryAgain title=tr!("projects.common.failedTitle") why=why again=Callback::new(move |()| here.projects.again()) />
        }.into_any(),
        Answer::Ready(projects) => {
            let id = Uuid::parse_str(&address.read()).ok();
            let live = live::using();
            let found = reading(move || {
                live.follow(EntityType::FeatureGraph);
                let projects = projects.clone();
                async move {
                    let id = id.ok_or_else(unavailable)?;
                    let item: FeatureGraphSeen = api::get(&format!("{AT}/{id}")).await?;
                    let of = item.heading.project_id;
                    if item.id() != id || !of.is_some_and(|of| projects.contains(&of)) {
                        return Err(unavailable());
                    }
                    Ok(item)
                }
            });
            let without = Without {
                not_there: tr!("front.catalog.unavailable"),
                back: Concept::FeatureGraphs.name(),
                failed: tr!("projects.common.failedTitle"),
            };
            let page = move |_, it: Memo<Option<FeatureGraphSeen>>| {
                let open = RwSignal::new(false);
                let done = Callback::new(move |()| found.again());
                let body = move || it.get().map(|item| {
                    let facts = facts(here, &item);
                    view! {
                        <Page title=item.heading.name.clone() says=item.heading.description.clone().unwrap_or_default()
                            action=ViewFnOnce::from(move || view! {
                                <AddButton says=tr!("taskDetail.dialog.add") on_press=move || open.set(true) />
                            })>
                            <Section title=tr!("planDetail.details.title")><Facts items=facts /></Section>
                            {entities(item)}
                        </Page>
                    }
                });
                let editor = move || {
                    if !open.get() { return None; }
                    let item = it.get_untracked()?;
                    let project = item.heading.project_id?;
                    let project_name = here.project_named(&project.to_string())?;
                    Some(view! { <Include id=item.id() project_name=project_name open=open done=done /> })
                };
                view! { {body}{editor} }
            };
            view! { <One of=found among=Concept::FeatureGraphs title=|it: &FeatureGraphSeen| it.heading.name.clone() without=without page=page /> }.into_any()
        }
    }
    }
}

fn facts(here: Here, item: &FeatureGraphSeen) -> Vec<(String, AnyView)> {
    let heading = &item.heading;
    let project = heading.project_id.map(|id| {
        let known = here.projects.ready().unwrap_or_default();
        let project = known.into_iter().find(|p| p.id == id);
        project.map(|project| {
            let into = page_of(&here.slug.read(), &project.slug);
            view! { <a href=into>{project.name}</a> }
        })
    });
    let mut facts = vec![(tr!("forms.field.project"), project.into_any())];
    if let Some(entry) = &item.entry_function {
        facts.push((tr!("forms.entityType.function"), entry.clone().into_any()));
    }
    let time = |ms| view! { <RelativeTime ms=ms /> }.into_any();
    facts.push((
        tr!("taskDetail.details.created"),
        time(heading.created_at.timestamp_millis()),
    ));
    if let Some(updated) = heading.updated_at {
        facts.push((
            tr!("taskDetail.details.updated"),
            time(updated.timestamp_millis()),
        ));
    }
    facts
}

fn entities(graph: FeatureGraphSeen) -> impl IntoView {
    let count = graph.entities.len();
    let entries = graph
        .entities
        .into_iter()
        .map(|entity| {
            let name = entity.name.unwrap_or(entity.entity_id);
            let description = [entity.signature, entity.file_path]
                .into_iter()
                .flatten()
                .filter(|s| s != &name)
                .collect::<Vec<_>>()
                .join(" · ");
            view! { <Row title=name says=description facts=ViewFnOnce::from(move || view! {
                <Fact says=entity.entity_type />
                {entity.role.map(|role| view! { <Fact says=role /> })}
            }) /> }
        })
        .collect_view();
    view! {
        <Section title=tr!("intelDashboard.stats.codeEntities") count=Signal::stored(Some(count))>
            <Rows label=tr!("intelDashboard.stats.codeEntities")>{entries}</Rows>
        </Section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_graph_is_found_by_what_it_says() {
        let graph: FeatureGraphSeen = serde_json::from_value(json!({
            "id": Uuid::from_u128(1), "project_id": Uuid::from_u128(2),
            "name": "Deploy", "description": "Publish a Release",
            "created_at": "2026-03-01T00:00:00Z", "entity_count": 3,
        }))
        .unwrap();
        assert!(matches(&graph, "deploy") && matches(&graph, "release") && matches(&graph, ""));
        assert!(!matches(&graph, "review"));
        assert!(accepts(ProjectProfile::Software) && !accepts(ProjectProfile::Work));
    }
}
