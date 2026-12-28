use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::workspaces::{
    CreateWorkspaceRequest, UpdateWorkspaceRequest, WorkspaceNode, slug_of,
};

use super::projects;
use super::{WorkspaceAssets, parts::AddButton};
use crate::api::{self, encoded};
use crate::nav::{self, Concept};
use crate::reading::{Answer, reading};
use crate::shell::{Here, workspaces};
use crate::tr;
use crate::ui::{
    Action, Empty, Field, Form, Page, Row, RowMenu, Rows, RowsToCome, TextArea, TryAgain,
    use_notices,
};
use crate::ui::{Section, Status};
use po_contract::events::EntityType;
use po_contract::workspaces::WorkspaceOverview;

#[component]
pub fn WorkspaceSettings() -> impl IntoView {
    let here = Here::using();
    // Changing the active workspace must also dispose any draft scoped to the old one.
    view! {
        <Page title=tr!("front.spaces.manage")>
            {move || view! { <WorkspaceAssets slug=here.slug.get() /> }}
        </Page>
    }
}

#[component]
pub fn Workspaces() -> impl IntoView {
    crate::live::provide();
    let landing = nav::landing();
    let all = workspaces();
    let saved = Callback::new(move |()| all.again());
    let writes = RwSignal::new(false);
    let edits = RwSignal::new(None::<WorkspaceNode>);
    let list = move || {
        match all.get() {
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
                    let of = it.name.clone();
                    let edited = it.clone();
                    let actions = vec![Action::new(tr!("projects.common.edit"), lu::LuPencil,
                        move || edits.set(Some(edited.clone())))];
                    view! {
                        <Row title=it.name href=at says=it.description.unwrap_or_default()
                            menu=ViewFnOnce::from(move || view! { <RowMenu of=of actions=actions /> }) />
                    }
                }).collect_view()}
            </Rows>
        }
        .into_any(),
    }
    };
    view! {
        <main class="po-alone">
            <Page title=tr!("nav.workspaces") action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("nav.newWorkspace") on_press=move || writes.set(true) />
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

        </main>
        <Show when=move || writes.get()><Write open=writes saved=saved /></Show>
        {move || edits.get().map(|workspace| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { edits.set(None) });
            view! { <Write workspace=workspace open=open saved=saved /> }
        })}
    }
}

fn at(slug: &str) -> String {
    format!("/api/workspaces/{}", encoded(slug))
}

#[derive(Debug, PartialEq)]
enum Invalid {
    Name,
    Slug,
}

#[derive(Debug)]
struct Draft {
    name: String,
    slug: String,
    automatic: bool,
    description: String,
}

impl Draft {
    fn new(name: &str, slug: &str, description: &str, editing: bool) -> Result<Self, Invalid> {
        let name = name.trim().to_owned();
        if name.is_empty() {
            return Err(Invalid::Name);
        }
        let slug = slug.trim();
        let automatic = !editing && slug.is_empty();
        let slug = if automatic {
            slug_of(&name)
        } else {
            slug.to_owned()
        };
        if !(2..=64).contains(&slug.len())
            || slug.starts_with('-')
            || slug.ends_with('-')
            || !slug
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(Invalid::Slug);
        }
        Ok(Self {
            name,
            slug,
            automatic,
            description: description.trim().to_owned(),
        })
    }

    fn create(&self) -> CreateWorkspaceRequest {
        CreateWorkspaceRequest {
            name: self.name.clone(),
            slug: (!self.automatic).then(|| self.slug.clone()),
            description: (!self.description.is_empty()).then(|| self.description.clone()),
            metadata: serde_json::Value::Null,
        }
    }

    fn changes(&self, old: &WorkspaceNode) -> UpdateWorkspaceRequest {
        UpdateWorkspaceRequest {
            name: (self.name != old.name).then(|| self.name.clone()),
            slug: (self.slug != old.slug).then(|| self.slug.clone()),
            description: (self.description != old.description.as_deref().unwrap_or_default())
                .then(|| self.description.clone()),
            metadata: None,
        }
    }

    fn matches(
        &self,
        old: Option<&WorkspaceNode>,
        saved: &WorkspaceNode,
        seen: &WorkspaceNode,
    ) -> bool {
        !saved.id.is_nil()
            && saved.id == seen.id
            && old.is_none_or(|old| old.id == seen.id && old.metadata == seen.metadata)
            && self.slug == seen.slug
            && self.name == seen.name
            && self.description == seen.description.as_deref().unwrap_or_default()
    }

    async fn save(&self, old: Option<&WorkspaceNode>) -> api::Asked<bool> {
        let saved: WorkspaceNode = match old {
            Some(old) => api::write(Method::PATCH, &at(&old.slug), &self.changes(old)).await?,
            None => api::write(Method::POST, "/api/workspaces", &self.create()).await?,
        };
        // A failed read is inconclusive. Never repeat a successful write automatically.
        let seen = api::get::<WorkspaceNode>(&at(&self.slug)).await;
        Ok(seen.is_ok_and(|seen| self.matches(old, &saved, &seen)))
    }
}

#[component]
fn Write(
    open: RwSignal<bool>,
    saved: Callback<()>,
    #[prop(optional)] workspace: Option<WorkspaceNode>,
) -> impl IntoView {
    let notices = use_notices();
    let editing = workspace.is_some();
    let before = workspace.as_ref();
    let name = RwSignal::new(before.map(|it| it.name.clone()).unwrap_or_default());
    let slug = RwSignal::new(before.map(|it| it.slug.clone()).unwrap_or_default());
    let description = RwSignal::new(
        before
            .and_then(|it| it.description.clone())
            .unwrap_or_default(),
    );
    let (unnamed, wrong, busy) = (
        RwSignal::new(None),
        RwSignal::new(None),
        RwSignal::new(false),
    );
    let save = move || {
        unnamed.set(None);
        wrong.set(None);
        let draft = match Draft::new(
            &name.read_untracked(),
            &slug.read_untracked(),
            &description.read_untracked(),
            editing,
        ) {
            Ok(it) => it,
            Err(Invalid::Name) => return unnamed.set(Some(tr!("forms.error.name"))),
            Err(Invalid::Slug) => return wrong.set(Some(tr!("front.spaces.slug"))),
        };
        if workspace
            .as_ref()
            .is_some_and(|it| draft.changes(it) == UpdateWorkspaceRequest::default())
        {
            open.set(false);
            return;
        }
        busy.set(true);
        let old = workspace.clone();
        leptos::task::spawn_local(async move {
            let result = draft.save(old.as_ref()).await;
            busy.try_set(false);
            match result {
                Err(why @ api::Failure::Refused { .. }) => notices.failed(why.said()),
                result => {
                    open.try_set(false);
                    saved.try_run(());
                    if matches!(result, Ok(true)) {
                        notices.done(tr!("front.spaces.saved"));
                    } else {
                        notices.but(tr!("front.spaces.unconfirmed"));
                    }
                }
            }
        });
    };
    let title = if editing {
        tr!("front.spaces.edit")
    } else {
        tr!("nav.newWorkspace")
    };
    let submit = if editing {
        tr!("siteKnowledge.note.save")
    } else {
        tr!("ui.create")
    };
    view! {
        <Form title=title save=submit open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=name error=unnamed autofocus=true />
            <Field label=tr!("forms.field.slug") value=slug error=wrong />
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json, to_value};

    fn old() -> WorkspaceNode {
        from_value(json!({"name":"Before","slug":"kept","description":"old",
            "created_at":"2026-12-01T10:00:00Z","id":"ff03c567-469c-4990-a1b1-d4361831c6b3",
            "metadata":{"other":true}}))
        .unwrap()
    }

    #[test]
    fn create_matches_name_only_and_explicit_slug() {
        let draft = Draft::new(" New Space ", "", " ", false).unwrap();
        assert_eq!(draft.slug, "new-space");
        let body = to_value(draft.create()).unwrap();
        assert_eq!(body, json!({"name":"New Space"}));
        let decoded: CreateWorkspaceRequest = from_value(body).unwrap();
        assert!(decoded.metadata.is_null());
        let custom = Draft::new("Équipe", "custom", " doc ", false).unwrap();
        assert_eq!(
            to_value(custom.create()).unwrap(),
            json!({"name":"Équipe","slug":"custom","description":"doc"})
        );
    }

    #[test]
    fn invalid_slugs_never_write() {
        for slug in [
            "a",
            "-ab",
            "ab-",
            "a b",
            "a/b",
            "Éé",
            "UPPER",
            &"a".repeat(65),
        ] {
            assert_eq!(
                Draft::new("name", slug, "", false).unwrap_err(),
                Invalid::Slug
            );
        }
        assert!(Draft::new("name", &"a".repeat(64), "", true).is_ok());
        assert_eq!(Draft::new("name", "", "", true).unwrap_err(), Invalid::Slug);
        assert_eq!(
            Draft::new("   ", "aa", "", false).unwrap_err(),
            Invalid::Name
        );
        assert_eq!(
            Draft::new("Équipe", "", "", false).unwrap_err(),
            Invalid::Slug
        );
    }

    #[test]
    fn clear_and_rename_are_independent() {
        let old = old();
        for (name, slug, desc, expected) in [
            ("Before", "kept", "old", json!({})),
            ("After", "kept", "old", json!({"name":"After"})),
            ("Before", "kept", " ", json!({"description":""})),
            ("Before", "next", "old", json!({"slug":"next"})),
        ] {
            let draft = Draft::new(name, slug, desc, true).unwrap();
            let req = draft.changes(&old);
            assert_eq!(to_value(&req).unwrap(), expected);
            assert_eq!(from_value::<UpdateWorkspaceRequest>(expected).unwrap(), req);
        }
        assert_eq!(at("kept"), "/api/workspaces/kept");
    }

    #[test]
    fn readback_requires_same_workspace_and_untouched_metadata() {
        let old = old();
        let draft = Draft::new("After", "next", "", true).unwrap();
        let mut seen = WorkspaceNode {
            name: "After".into(),
            slug: "next".into(),
            description: None,
            ..old.clone()
        };
        let saved = seen.clone();
        assert!(draft.matches(Some(&old), &saved, &seen));
        assert!(!draft.matches(Some(&old), &saved, &old));
        seen.metadata = json!({});
        assert!(!draft.matches(Some(&old), &saved, &seen));
        seen.metadata = old.metadata.clone();
        seen.id = uuid::Uuid::from_u128(22);
        assert!(!draft.matches(Some(&old), &saved, &seen));
        assert!(!draft.matches(Some(&old), &seen, &seen));
    }
}
