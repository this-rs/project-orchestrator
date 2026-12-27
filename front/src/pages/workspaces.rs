use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::events::EntityType;
use po_contract::workspaces::{
    CreateWorkspaceRequest, UpdateWorkspaceRequest, WorkspaceNode, WorkspaceOverview,
};

use super::parts::filled;
use super::projects;
use crate::api::{self, encoded};
use crate::nav::{self, Concept};
use crate::reading::{Answer, reading};
use crate::shell::{Here, workspaces};
use crate::tr;
use crate::ui::{
    Empty, Field, Form, Page, Row, Rows, RowsToCome, Section, Status, TextArea, TryAgain,
};

#[component]
pub fn Workspaces() -> impl IntoView {
    crate::live::provide();
    let all = workspaces();
    let landing = nav::landing();
    let open = RwSignal::new(false);
    let list = move || match all.get() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| all.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(all) if all.is_empty() => view! {
            <Empty title=tr!("front.workspace.empty") />
        }
        .into_any(),
        Answer::Ready(all) => view! {
            <Rows>
                {all.into_iter().map(|it| {
                    let at = landing.at(&it.slug);
                    view! { <Row title=it.name href=at says=it.description.unwrap_or_default() /> }
                }).collect_view()}
            </Rows>
        }
        .into_any(),
    };
    view! {
        <main class="po-alone">
            <Page title=tr!("nav.workspaces") action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| open.set(true)>
                    {tr!("nav.newWorkspace")}
                </button>
            })>
                {nav::standalone().then(||view!{
                    <nav class="po-thing-does" aria-label=tr!("front.settings.title")>
                        <a class="vw-bouton" href="/next/settings">{tr!("front.settings.title")}</a>
                        <a class="vw-bouton" href="/next/providers">{tr!("front.settings.providers")}</a>
                        <a class="vw-bouton" href="/next/vault">{tr!("front.explore.vault")}</a>
                    </nav>
                })}
                {list}
            </Page>
            <Show when=move || open.get()>
                <Write open=open saved=Callback::new(move |()| all.again()) />
            </Show>
        </main>
    }
}

#[component]
fn Write(
    #[prop(optional)] workspace: Option<WorkspaceNode>,
    open: RwSignal<bool>,
    saved: Callback<()>,
) -> impl IntoView {
    let name = RwSignal::new(
        workspace
            .as_ref()
            .map(|it| it.name.clone())
            .unwrap_or_default(),
    );
    let slug = RwSignal::new(String::new());
    let description = RwSignal::new(
        workspace
            .as_ref()
            .and_then(|it| it.description.clone())
            .unwrap_or_default(),
    );
    let was = workspace.map(|it| it.slug);
    let create = was.is_none();
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None);
    let save = move || {
        let Some(name) = filled(name) else {
            return error.set(Some(tr!("forms.error.name")));
        };
        let (was, slug, description) = (was.clone(), filled(slug), filled(description));
        busy.set(true);
        error.set(None);
        leptos::task::spawn_local(async move {
            let answer: api::Asked<WorkspaceNode> = match was {
                None => {
                    let slug =
                        slug.or_else(|| Some(projects::slug_of(&name)).filter(|s| !s.is_empty()));
                    let new = CreateWorkspaceRequest {
                        name,
                        slug,
                        description,
                        metadata: Default::default(),
                    };
                    api::write(Method::POST, "/api/workspaces", &new).await
                }
                Some(original) => {
                    // Neither rename the URL of an existing workspace nor replace its metadata.
                    let at = format!("/api/workspaces/{}", encoded(&original));
                    let edit = UpdateWorkspaceRequest {
                        name: Some(name),
                        description: Some(description.unwrap_or_default()),
                        metadata: None,
                        slug: None,
                    };
                    api::write(Method::PATCH, &at, &edit).await
                }
            };
            match answer {
                Ok(_) => {
                    saved.try_run(());
                    open.try_set(false);
                }
                Err(why) => {
                    busy.try_set(false);
                    error.try_set(Some(why.said()));
                }
            }
        });
    };
    let title = if create {
        tr!("nav.newWorkspace")
    } else {
        tr!("front.workspace.edit")
    };
    let button = if create {
        tr!("ui.create")
    } else {
        tr!("siteKnowledge.note.save")
    };
    view! {
        <Form title=title save=button open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=name error=error autofocus=true />
            {create.then(|| view! { <Field label=tr!("forms.field.slug") value=slug /> })}
            <TextArea label=tr!("forms.field.description") value=description />
        </Form>
    }
}

#[component]
pub fn Overview() -> impl IntoView {
    let here = Here::using();
    let live = crate::live::using();
    let overview = reading(move || {
        use EntityType::*;
        for entity in [Workspace, Project, WorkspaceMilestone, Resource, Component] {
            live.follow(entity);
        }
        let at = format!("/api/workspaces/{}/overview", encoded(&here.slug.read()));
        async move { api::get::<WorkspaceOverview>(&at).await }
    });
    let editing = RwSignal::new(None::<WorkspaceNode>);
    let show = move || match overview.get() {
        Answer::Ready(data) if data.workspace.slug == here.slug.get() => {
            let workspace = data.workspace;
            let of = workspace.slug.clone();
            let title = workspace.name.clone();
            let says = workspace.description.clone().unwrap_or_default();
            let action = ViewFnOnce::from(move || {
                view! {
                    <button type="button" class="vw-bouton" on:click=move |_| editing.set(Some(workspace.clone()))>
                        {tr!("front.workspace.edit")}
                    </button>
                }
            });
            let project_link = Concept::Projects.at(&of);
            let objectives = Concept::Objectives.at(&of);
            let projects = data
                .projects
                .into_iter()
                .map(|it| {
                    let at = projects::page_of(&of, &it.slug);
                    view! { <Row title=it.name href=at says=it.root_path /> }
                })
                .collect_view();
            let goals = data
                .milestones
                .into_iter()
                .map(|it| {
                    let at = Concept::Objectives.one_at(&of, &it.id.to_string());
                    view! { <Row title=it.title href=at says=it.status.word() /> }
                })
                .collect_view();
            view! {
                <Page title=title says=says action=action>
                    <Section title=Concept::Projects.name() action=ViewFnOnce::from(move || view! {
                        <a class="vw-bouton" href=project_link>{tr!("projects.list.newProject")}</a>
                    })><Rows>{projects}</Rows></Section>
                    <Section title=Concept::Objectives.name() action=ViewFnOnce::from(move || view! {
                        <a class="vw-bouton" href=objectives>{tr!("projects.workspace.addObjective")}</a>
                    })><Rows>{goals}</Rows></Section>
                    {(!data.resources.is_empty()).then(|| view! {
                        <Section title=tr!("front.workspace.resources")><Rows>
                            {data.resources.into_iter().map(|it| view! {
                                <Row title=it.name says=format!("{} · {}", it.resource_type, it.file_path) />
                            }).collect_view()}
                        </Rows></Section>
                    })}
                    {(!data.components.is_empty()).then(|| view! {
                        <Section title=tr!("front.workspace.components")><Rows>
                            {data.components.into_iter().map(|it| view! {
                                <Row title=it.name says=it.description.unwrap_or(it.component_type) />
                            }).collect_view()}
                        </Rows></Section>
                    })}
                </Page>
            }.into_any()
        }
        Answer::Failed(why) => {
            let again = Callback::new(move |()| overview.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        _ => view! { <RowsToCome rows=4 /> }.into_any(),
    };
    view! {
        {show}
        {move || editing.get().filter(|w| w.slug == here.slug.get()).map(|workspace| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { editing.set(None) });
            let saved = Callback::new(move |()| { overview.again(); here.all.again(); });
            view! { <Write workspace=workspace open=open saved=saved /> }
        })}
    }
}
