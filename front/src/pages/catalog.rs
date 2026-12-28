//! Project catalogs share the same scope, navigation, live reads and editor.
//! Their wire types and detail sections differ.

mod editor;

use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::catalog::{
    FeatureGraphSeen, FeatureGraphsSeen, Heading, PersonaSeen, ProtocolSeen,
};
use po_contract::events::EntityType;
use po_contract::skills::SkillSeen;
use po_contract::workspaces::ProjectProfile;
use serde::Serialize;
use uuid::Uuid;

use self::editor::{Edit, Include};
use super::one::{One, Without, named_here};
use super::parts::AddButton;
use super::projects::page_of;
use crate::address::{keep, settle};
use crate::api::{self, Asked, Failure, with_query};
use crate::live;
use crate::nav::{self, Concept};
use crate::reading::{Answer, Known, Shape, reading};
use crate::shell::{Here, all_of};
use crate::tr;
use crate::ui::{
    Choice, Each, Empty, Fact, Facts, Page, RelativeTime, Row, Rows, RowsToCome, Search, Section,
    Select, TryAgain,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Catalog {
    Skills,
    Personas,
    Protocols,
    FeatureGraphs,
}

#[derive(Clone, PartialEq, Serialize)]
enum Item {
    Skill(SkillSeen),
    Persona(PersonaSeen),
    Protocol(ProtocolSeen),
    Graph(FeatureGraphSeen),
}

impl Known for Item {
    fn id(&self) -> Uuid {
        self.heading().id
    }
}

impl Item {
    fn heading(&self) -> &Heading {
        match self {
            Self::Skill(it) => &it.heading,
            Self::Persona(it) => &it.heading,
            Self::Protocol(it) => &it.heading,
            Self::Graph(it) => &it.heading,
        }
    }

    fn title(&self) -> String {
        self.heading().name.clone()
    }

    fn matches(&self, words: &str) -> bool {
        let it = self.heading();
        words.is_empty()
            || it.name.to_lowercase().contains(words)
            || it
                .description
                .as_ref()
                .is_some_and(|text| text.to_lowercase().contains(words))
    }

    fn summary(&self) -> String {
        match self {
            Self::Skill(it) => format!("{} · v{} · {}", it.status, it.version, it.tags.join(", "))
                .trim_end_matches(" · ")
                .to_owned(),
            Self::Persona(it) => format!(
                "{} · {}",
                it.status,
                it.model_preference.as_ref().unwrap_or(&it.origin)
            ),
            Self::Protocol(it) => format!("{} · {}", it.protocol_category, it.trigger_mode),
            Self::Graph(it) => it
                .entity_count
                .map(|n| format!("{n} {}", tr!("intelDashboard.stats.codeEntities")))
                .unwrap_or_default(),
        }
    }
}

impl Catalog {
    fn concept(self) -> Concept {
        match self {
            Self::Skills => Concept::Skills,
            Self::Personas => Concept::Personas,
            Self::Protocols => Concept::Protocols,
            Self::FeatureGraphs => Concept::FeatureGraphs,
        }
    }

    fn event(self) -> EntityType {
        match self {
            Self::Skills => EntityType::Skill,
            Self::Personas => EntityType::Persona,
            Self::Protocols => EntityType::Protocol,
            Self::FeatureGraphs => EntityType::FeatureGraph,
        }
    }

    fn path(self) -> &'static str {
        match self {
            Self::Skills => "/api/skills",
            Self::Personas => "/api/personas",
            Self::Protocols => "/api/protocols",
            Self::FeatureGraphs => "/api/feature-graphs",
        }
    }

    fn accepts(self, profile: ProjectProfile) -> bool {
        self != Self::FeatureGraphs || profile == ProjectProfile::Software
    }

    fn in_scope(self, owner: Option<Uuid>, mut projects: impl Iterator<Item = Uuid>) -> bool {
        match owner {
            Some(id) => projects.any(|project| id == project),
            None => self != Self::FeatureGraphs,
        }
    }

    async fn list(self, project: Uuid) -> Asked<Vec<Item>> {
        let id = project.to_string();
        let query = [("project_id", Some(id.as_str()))];
        let at = self.path();
        let mut items: Vec<Item> = match self {
            Self::Skills => all_of(at, &query)
                .await?
                .into_iter()
                .map(Item::Skill)
                .collect(),
            Self::Personas => {
                // Skills and protocols already include global entries. Personas expose a separate route.
                let mut people = all_of::<PersonaSeen>(at, &query).await?;
                let global = api::get::<Vec<PersonaSeen>>("/api/personas/global").await?;
                people.extend(
                    global
                        .into_iter()
                        .filter(|it| it.heading.project_id.is_none()),
                );
                people.into_iter().map(Item::Persona).collect()
            }
            Self::Protocols => all_of(at, &query)
                .await?
                .into_iter()
                .map(Item::Protocol)
                .collect(),
            Self::FeatureGraphs => {
                let graphs: FeatureGraphsSeen = api::get(&with_query(at, &query)).await?;
                graphs.feature_graphs.into_iter().map(Item::Graph).collect()
            }
        };
        let mut ids = std::collections::HashSet::new();
        items.retain(|it| {
            self.in_scope(it.heading().project_id, std::iter::once(project)) && ids.insert(it.id())
        });
        Ok(items)
    }

    async fn one(self, id: Uuid) -> Asked<Item> {
        let at = format!("{}/{id}", self.path());
        match self {
            Self::Skills => api::get(&at).await.map(Item::Skill),
            Self::Personas => api::get(&at).await.map(Item::Persona),
            Self::Protocols => api::get(&at).await.map(Item::Protocol),
            Self::FeatureGraphs => api::get(&at).await.map(Item::Graph),
        }
    }
}

#[component]
pub fn Skills() -> impl IntoView {
    catalog(Catalog::Skills)
}
#[component]
pub fn Skill() -> impl IntoView {
    detail(Catalog::Skills)
}
#[component]
pub fn Personas() -> impl IntoView {
    catalog(Catalog::Personas)
}
#[component]
pub fn Persona() -> impl IntoView {
    detail(Catalog::Personas)
}
#[component]
pub fn Protocols() -> impl IntoView {
    catalog(Catalog::Protocols)
}
#[component]
pub fn Protocol() -> impl IntoView {
    detail(Catalog::Protocols)
}
#[component]
pub fn FeatureGraphs() -> impl IntoView {
    catalog(Catalog::FeatureGraphs)
}
#[component]
pub fn FeatureGraph() -> impl IntoView {
    detail(Catalog::FeatureGraphs)
}

fn catalog(kind: Catalog) -> impl IntoView {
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
                .filter(|p| kind.accepts(p.profile))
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
            Answer::Ready(all) => match current.get() {
                None => {
                    let title = if kind == Catalog::FeatureGraphs { tr!("front.catalog.software") }
                        else if all.is_empty() { tr!("projects.list.emptyTitle") } else { tr!("forms.noProject") };
                    view! { <Empty title=title /> }.into_any()
                }
                Some((project, _, name)) => view! {
                    <Entries kind=kind project=project name=name words=words open=action count=count />
                }.into_any(),
            }
        }
    };
    view! {
        <Page title=kind.concept().name() count=count
            action=ViewFnOnce::from(move || view! {
                <Show when=move || current.read().is_some()>
                    <AddButton says=tr!("ui.create") on_press=move || action.set(true) />
                </Show>
            })
            under=ViewFnOnce::from(move || view! {
                <div class="po-filters-line">
                    <a class="vw-bouton" href=move || kind.concept().manage_at(&here.slug.read())>{tr!("front.catalog.manage")}</a>
                    {(kind == Catalog::Skills).then(|| view! {
                        <a class="vw-bouton" href=move || nav::explore_skills(&here.slug.read())>{tr!("siteSkills.skills.tabs.label")}</a>
                    })}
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
    kind: Catalog,
    project: Uuid,
    name: String,
    words: RwSignal<String>,
    open: RwSignal<bool>,
    count: RwSignal<Option<usize>>,
) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let found = reading(move || {
        live.follow(kind.event());
        kind.list(project)
    });
    let shown = Memo::new(move |_| {
        let words = words.read().trim().to_lowercase();
        found
            .ready()
            .unwrap_or_default()
            .into_iter()
            .filter(|it| it.matches(&words))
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
    let row = move |it: Item| {
        let head = it.heading();
        let global = head.project_id.is_none();
        let summary = it.summary();
        view! {
            <Row title=it.title() says=head.description.clone().unwrap_or_default() href=here.one(kind.concept(), it.id())
                facts=ViewFnOnce::from(move || view! {
                    {global.then(|| view! { <Fact says=tr!("forms.globalProject") /> })}
                    {(!summary.is_empty()).then(|| view! { <Fact says=summary /> })}
                }) />
        }
    };
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Shape::Failed(why) => view! {
            <TryAgain title=tr!("projects.common.failedTitle") why=why again=Callback::new(move |()| found.again()) />
        }.into_any(),
        Shape::Nothing => view! { <Empty title=tr!("front.catalog.empty") /> }.into_any(),
        Shape::Something => view! { <Rows label=kind.concept().name()><Each of=shown row=row /></Rows> }.into_any(),
    }
    };
    let done = Callback::new(move |()| found.again());
    view! {
        {list}
        {move || open.get().then(|| view! {
            <Edit kind=kind project=project project_name=name.clone() open=open done=done />
        })}
    }
}

pub(super) fn unavailable() -> Failure {
    Failure::Refused {
        status: 404,
        why: String::new(),
        code: None,
        fault: None,
    }
}

fn detail(kind: Catalog) -> impl IntoView {
    let (here, address) = (Here::using(), named_here());
    let scope = Memo::new(move |_| match here.projects.get() {
        Answer::Ready(projects) => Answer::Ready(
            projects
                .into_iter()
                .filter(|p| kind.accepts(p.profile))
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
                live.follow(kind.event());
                let projects = projects.clone();
                async move {
                    let id = id.ok_or_else(unavailable)?;
                    let item = kind.one(id).await?;
                    if item.id() != id || !kind.in_scope(item.heading().project_id, projects.into_iter()) {
                        return Err(unavailable());
                    }
                    Ok(item)
                }
            });
            let without = Without {
                not_there: tr!("front.catalog.unavailable"),
                back: kind.concept().name(),
                failed: tr!("projects.common.failedTitle"),
            };
            let page = move |_, it: Memo<Option<Item>>| {
                let open = RwSignal::new(false);
                let done = Callback::new(move |()| found.again());
                let body = move || it.get().map(|item| {
                    let heading = item.heading();
                    let action = heading.project_id.map(move |_| {
                        if kind == Catalog::FeatureGraphs {
                            view! { <AddButton says=tr!("taskDetail.dialog.add") on_press=move || open.set(true) /> }.into_any()
                        } else {
                            view! {
                                <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| open.set(true)>
                                    {tr!("projects.common.edit")}
                                </button>
                            }.into_any()
                        }
                    });
                    let explore = (kind == Catalog::Skills).then(|| {
                        let id = item.id();
                        view! {
                            <a class="vw-bouton" href=move || nav::explore_skill(&here.slug.read(), id)>{tr!("siteSkills.skillDetail.sections.details")}</a>
                        }
                    });
                    let facts = facts(here, &item);
                    view! {
                        <Page title=item.title() says=heading.description.clone().unwrap_or_default()
                            action=ViewFnOnce::from(move || view! { {explore}{action} })>
                            <Section title=tr!("planDetail.details.title")><Facts items=facts /></Section>
                            {match item {
                                Item::Protocol(protocol) => workflow(protocol).into_any(),
                                Item::Graph(graph) => entities(graph).into_any(),
                                _ => ().into_any(),
                            }}
                        </Page>
                    }
                });
                let editor = move || {
                    if !open.get() { return None; }
                    let item = it.get_untracked()?;
                    let project = item.heading().project_id?;
                    let project_name = here.project_named(&project.to_string())?;
                    Some(if kind == Catalog::FeatureGraphs {
                        view! { <Include id=item.id() project_name=project_name open=open done=done /> }.into_any()
                    } else {
                        view! { <Edit kind=kind project=project project_name=project_name before=item.heading().clone() open=open done=done /> }.into_any()
                    })
                };
                view! { {body}{editor} }
            };
            view! { <One of=found among=kind.concept() title=Item::title without=without page=page /> }.into_any()
        }
    }
    }
}

fn facts(here: Here, item: &Item) -> Vec<(String, AnyView)> {
    let heading = item.heading();
    let project = match heading.project_id {
        None => tr!("forms.globalProject").into_any(),
        Some(id) => {
            let project = here
                .projects
                .ready()
                .unwrap_or_default()
                .into_iter()
                .find(|p| p.id == id);
            project
                .map(|project| {
                    let into = page_of(&here.slug.read(), &project.slug);
                    view! { <a href=into>{project.name}</a> }
                })
                .into_any()
        }
    };
    let mut facts = vec![(tr!("forms.field.project"), project)];
    let activity = |status: &str, energy: f64, count: i64| {
        [
            (
                tr!("planDetail.details.status"),
                status.to_owned().into_any(),
            ),
            (
                tr!("siteKnowledge.note.energy"),
                format!("{energy:.2}").into_any(),
            ),
            (
                tr!("front.catalog.activations"),
                count.to_string().into_any(),
            ),
        ]
    };
    match item {
        Item::Skill(it) => {
            facts.extend(activity(
                &it.status.to_string(),
                it.energy,
                it.activation_count,
            ));
            facts.extend([
                (
                    tr!("forms.field.version"),
                    it.version.to_string().into_any(),
                ),
                (Concept::Notes.name(), it.note_count.to_string().into_any()),
                (
                    Concept::Decisions.name(),
                    it.decision_count.to_string().into_any(),
                ),
            ]);
            if !it.tags.is_empty() {
                facts.push((tr!("forms.field.tags"), it.tags.join(", ").into_any()));
            }
        }
        Item::Persona(it) => {
            facts.extend(activity(&it.status, it.energy, it.activation_count));
            facts.push((tr!("anchors.role.origin"), it.origin.clone().into_any()));
            if let Some(model) = &it.model_preference {
                facts.push((tr!("front.catalog.model"), model.clone().into_any()));
            }
        }
        Item::Protocol(it) => {
            facts.push((
                tr!("forms.field.type"),
                it.protocol_category.clone().into_any(),
            ));
            facts.push((
                tr!("front.catalog.trigger"),
                it.trigger_mode.clone().into_any(),
            ));
            if let Some(skill) = it.skill_id {
                let link =
                    view! { <a href=here.one(Concept::Skills, skill)>{skill.to_string()}</a> };
                facts.push((tr!("forms.entityType.skill"), link.into_any()));
            }
        }
        Item::Graph(it) => {
            if let Some(entry) = &it.entry_function {
                facts.push((tr!("forms.entityType.function"), entry.clone().into_any()));
            }
        }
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

fn workflow(protocol: ProtocolSeen) -> impl IntoView {
    let states = protocol.states;
    let names = |id: Uuid| {
        states
            .iter()
            .find(|state| state.id == id)
            .map(|state| state.name.clone())
            .unwrap_or_else(|| id.to_string())
    };
    let transitions = protocol
        .transitions
        .into_iter()
        .map(|link| {
            let title = format!("{} → {}", names(link.from_state), names(link.to_state));
            view! { <Row title=title says=link.guard.unwrap_or_default()
            facts=ViewFnOnce::from(move || view! { <Fact says=link.trigger /> }) /> }
        })
        .collect_view();
    let states = states.into_iter().map(|state| view! {
        <Row title=state.name says=state.description facts=ViewFnOnce::from(move || view! { <Fact says=state.state_type /> }) />
    }).collect_view();
    view! {
        <Section title=tr!("front.catalog.states") count=Signal::stored(Some(states.len()))>
            <Rows label=tr!("front.catalog.states")>{states}</Rows>
        </Section>
        <Section title=tr!("front.catalog.transitions") count=Signal::stored(Some(transitions.len()))>
            <Rows label=tr!("front.catalog.transitions")>{transitions}</Rows>
        </Section>
    }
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
    fn catalogs_enforce_workspace_membership_and_graph_profile() {
        let here = Uuid::from_u128(1);
        let elsewhere = Uuid::from_u128(2);
        for kind in [
            Catalog::Skills,
            Catalog::Personas,
            Catalog::Protocols,
            Catalog::FeatureGraphs,
        ] {
            assert!(kind.accepts(ProjectProfile::Software));
            assert!(kind.in_scope(Some(here), [here].into_iter()));
            assert!(!kind.in_scope(Some(elsewhere), [here].into_iter()));
            assert_eq!(
                kind.in_scope(None, [here].into_iter()),
                kind != Catalog::FeatureGraphs
            );
            assert_eq!(
                kind.accepts(ProjectProfile::Work),
                kind != Catalog::FeatureGraphs
            );
        }
    }

    #[test]
    fn protocol_search_and_detail_use_the_same_flat_contract() {
        let mut data = json!({
            "id": Uuid::from_u128(1), "project_id": null,
            "name": "Deploy", "description": "Publish a Release",
            "created_at": "2026-03-01T00:00:00Z", "protocol_category": "business", "trigger_mode":"manual"
        });
        let item = Item::Protocol(serde_json::from_value(data.clone()).unwrap());
        assert!(item.matches("deploy"));
        assert!(item.matches("release"));
        assert!(!item.matches("review"));
        let start = Uuid::from_u128(2);
        let done = Uuid::from_u128(3);
        data["states"] = json!([
            {"id":start,"name":"start","description":"","state_type":"start"},
            {"id":done,"name":"done","description":"","state_type":"terminal"}
        ]);
        data["transitions"] = json!([{"from_state":start,"to_state":done,"trigger":"ship"}]);
        let detail: ProtocolSeen = serde_json::from_value(data).unwrap();
        assert_eq!(item.heading(), &detail.heading);
        assert_eq!(detail.transitions[0].to_state, detail.states[1].id);
    }
}
