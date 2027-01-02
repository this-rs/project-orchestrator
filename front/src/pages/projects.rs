use std::collections::HashMap;

use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::plans::TasksDone;
use po_contract::projects::{AddProjectRequest, CreateProjectRequest, UpdateProjectRequest};
use po_contract::workspaces::{ProjectProfile, ProjectSeen};
use uuid::Uuid;

use super::plans::{Done, how_far, of_it};
use crate::address::{keep, settle};
use crate::api::{self, encoded};
use crate::nav::{self, Concept, in_workspace};
use crate::reading::{Known, Reading, Shape};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, Field, Form, Page, RelativeTime, Row, RowMenu,
    Rows, RowsToCome, Search, Select, TextArea, Tone, TryAgain, icon, use_notices, words,
};

impl Known for ProjectSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

pub fn at(slug: &str) -> String {
    format!("/api/projects/{}", encoded(slug))
}

/// Its page, from the workspace that is looked at.
pub fn page_of(workspace: &str, slug: &str) -> String {
    let rest = format!("projects/{}", encoded(slug));
    in_workspace(Concept::Projects.is_here(), workspace, &rest)
}

/// Where its code is, when it has some.
pub fn folder(project: &ProjectSeen) -> Option<&str> {
    let folder = project.root_path.as_deref();
    folder.filter(|it| !it.trim().is_empty())
}

pub fn word_of(profile: ProjectProfile) -> String {
    match profile {
        ProjectProfile::Software => tr!("forms.projectProfile.software.label"),
        ProjectProfile::Work => tr!("forms.projectProfile.work.label"),
    }
}

pub fn drawing_of(profile: ProjectProfile) -> Icon {
    match profile {
        ProjectProfile::Software => lu::LuCode,
        ProjectProfile::Work => lu::LuFiles,
    }
}

/// When its code was read, or that it never was: a list that says nothing of it looks as if it was. Nothing without code.
#[component]
pub fn Read(project: ProjectSeen) -> impl IntoView {
    (project.profile == ProjectProfile::Software).then(|| match project.last_synced {
        Some(at) => {
            let before = format!("{} ", tr!("projects.common.synced"));
            view! { <RelativeTime ms=at.timestamp_millis() before=before /> }.into_any()
        }
        None => view! {
            <span class=format!("po-status {}", Tone::Warning.class())>
                {icon(Tone::Warning.icon())}{tr!("projects.common.neverSynced")}
            </span>
        }
        .into_any(),
    })
}

/// Removes a project, once one is sure.
pub fn delete(of: &ProjectSeen, run: impl Fn() + Send + Sync + 'static) -> Action {
    let sure = tr!("front.projects.deleteBody", name = of.name);
    Action::new(tr!("projects.common.delete"), lu::LuTrash2, run)
        .once_sure(tr!("projects.list.deleteTitle"), sure)
}

#[component]
pub fn Projects() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked().get("q");
    let typed = RwSignal::new(asked.unwrap_or_default());
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([("q", looked_for)]);

    let projects = here.projects;
    let in_sight = Memo::new(move |_| {
        let words = looked_for.read().trim().to_lowercase();
        let holds = |text: &str| text.to_lowercase().contains(&words);
        let mut all = projects.ready().unwrap_or_default();
        all.retain(|it| {
            let says = [it.description.as_deref(), folder(it)];
            holds(&it.name) || holds(&it.slug) || says.into_iter().flatten().any(holds)
        });
        all
    });
    let total = Memo::new(move |_| projects.ready().map(|all| all.len()));
    let ids = Memo::new(move |_| {
        let all = projects.ready().unwrap_or_default();
        all.iter().map(Known::id).collect::<Vec<_>>()
    });
    let done = how_far("project", move || ids.get());
    let (writes, edits) = (RwSignal::new(false), RwSignal::new(None::<ProjectSeen>));
    let write = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                {icon(lu::LuPlus)}{tr!("projects.list.newProject")}
            </button>
        }
    };
    let row =
        move |project: ProjectSeen| view! { <ProjectRow project=project done=done edits=edits /> };
    let shape = Memo::new(move |_| {
        projects
            .state
            .with(|answer| Shape::of(answer, |_| in_sight.read().is_empty()))
    });
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| projects.again());
            view! { <TryAgain title=tr!("projects.common.failedTitle") why=why again=again /> }
                .into_any()
        }
        Shape::Nothing if total.get().is_some_and(|n| n != 0) => view! {
            <Empty title=tr!("projects.list.noMatchTitle") says=tr!("projects.list.noMatchDescription")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=move |_| typed.set(String::new())>
                        {tr!("projects.list.clearSearch")}
                    </button>
                }) />
        }
        .into_any(),
        Shape::Nothing => view! {
            <Empty title=tr!("projects.list.emptyTitle") says=tr!("projects.list.emptyDescription") action=ViewFnOnce::from(write) />
        }
        .into_any(),
        Shape::Something => {
            view! { <Rows label=Concept::Projects.name()><Each of=in_sight row=row /></Rows> }
                .into_any()
        }
    }
    };
    // Among a few, one sees it without looking for it.
    let many = Memo::new(move |_| total.get().is_some_and(|n| n > 5) || !typed.read().is_empty());
    view! {
        <Page title=Concept::Projects.name() says=tr!("nomenclature.projects.description") count=total
            action=ViewFnOnce::from(write)
            under=ViewFnOnce::from(move || view! {
                <Explained key="projects" what=tr!("nomenclature.projects.what") why=tr!("nomenclature.projects.why")
                    different=tr!("nomenclature.projects.different") />
                <Show when=move || many.get()>
                    <div class="po-filters"><div class="po-filters-line">
                        <Search words=typed hint=tr!("projects.list.searchPlaceholder") />
                    </div></div>
                </Show>
            })>
            {list}
        </Page>
        <Show when=move || writes.get()><Write open=writes /></Show>
        {move || edits.get().map(|project| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { edits.set(None) });
            view! { <Write project=project open=open /> }
        })}
    }
}

#[component]
fn ProjectRow(
    project: ProjectSeen,
    done: Reading<HashMap<Uuid, TasksDone>>,
    edits: RwSignal<Option<ProjectSeen>>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let remove = {
        let at = at(&project.slug);
        move || {
            let at = at.clone();
            leptos::task::spawn_local(async move {
                match api::change(Method::DELETE, &at, None::<&()>).await {
                    Ok(()) => {
                        here.projects.again();
                        notices.done(tr!("projects.list.deleted"));
                    }
                    Err(why) => notices.failed(why.said()),
                }
            });
        }
    };
    let edited = project.clone();
    let actions = vec![
        Action::new(tr!("projects.common.edit"), lu::LuPencil, move || {
            edits.set(Some(edited.clone()))
        }),
        delete(&project, remove),
    ];
    let (slug, menu_of) = (project.slug.clone(), project.name.clone());
    let href = Signal::derive(move || page_of(&here.slug.read(), &slug));
    let says = project.description.as_deref().map(words::gist);
    let (id, profile) = (project.id, project.profile);
    let place = folder(&project).map(str::to_string);
    let read = project.clone();
    view! {
        <Row title=project.name href=href says=says.unwrap_or_default()
            leading=ViewFnOnce::from(move || icon(drawing_of(profile)))
            facts=ViewFnOnce::from(move || view! {
                <Done of=of_it(done, id) />
                <Fact says=word_of(profile) />
                {place.map(|place| view! { <Fact drawing=lu::LuFolder says=place /> })}
                <Read project=read />
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

/// The part of an address that a name gives, until somebody writes another.
pub(super) fn slug_of(name: &str) -> String {
    let kept = |c: char| if c.is_ascii_alphanumeric() { c } else { '-' };
    let name: String = name.to_lowercase().chars().map(plain).map(kept).collect();
    let words: Vec<&str> = name.split('-').filter(|word| !word.is_empty()).collect();
    words.join("-")
}

/// A letter without its accent, for those of the languages that the screens speak in this alphabet.
fn plain(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'ç' => 'c',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ñ' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        c => c,
    }
}

/// One to write, or to write again. One that is new opens.
#[component]
pub fn Write(
    #[prop(optional)] project: Option<ProjectSeen>,
    open: RwSignal<bool>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let go = StoredValue::new_local(use_navigate());
    let was = project.as_ref().map(|it| it.slug.clone());
    let is_new = was.is_none();
    let profile = project.as_ref().map(|it| it.profile).unwrap_or_default();
    let profile = RwSignal::new(profile.as_str().to_string());
    let said = |of: Option<&str>| RwSignal::new(of.unwrap_or_default().to_string());
    let name = said(project.as_ref().map(|it| &*it.name));
    let place = said(project.as_ref().and_then(folder));
    let description = said(project.as_ref().and_then(|it| it.description.as_deref()));
    // What is written in the address follows the name, until one writes it.
    let slug = RwSignal::new(String::new());
    let followed = StoredValue::new(String::new());
    Effect::new(move |_| {
        let of_name = slug_of(&name.read());
        if *slug.read_untracked() == followed.get_value() {
            slug.set(of_name.clone());
        }
        followed.set_value(of_name);
    });
    let with_code = Memo::new(move |_| *profile.read() == ProjectProfile::Software.as_str());
    let (unnamed, nowhere, busy) = (
        RwSignal::new(None),
        RwSignal::new(None),
        RwSignal::new(false),
    );
    let save = move || {
        let said = |of: RwSignal<String>| of.read_untracked().trim().to_string();
        let (called, folder, says) = (said(name), said(place), said(description));
        let with_code = with_code.get_untracked();
        let (no_name, no_folder) = (called.is_empty(), with_code && folder.is_empty());
        unnamed.set(no_name.then(|| tr!("forms.error.name")));
        nowhere.set(no_folder.then(|| tr!("forms.projectProfile.folder.required")));
        if no_name || no_folder {
            return;
        }
        busy.set(true);
        let folder = if with_code { folder } else { String::new() };
        let profile = profile.read_untracked().parse().ok();
        let says = Some(says).filter(|it| !it.is_empty());
        let (was, slug) = (was.clone(), said(slug));
        let workspace = here.slug.get_untracked();
        leptos::task::spawn_local(async move {
            let written = match was {
                Some(slug) => {
                    let changed = UpdateProjectRequest {
                        name: Some(called),
                        description: Some(says),
                        root_path: Some(folder),
                        profile,
                    };
                    let changed = api::change(Method::PATCH, &at(&slug), Some(&changed)).await;
                    changed.map(|()| None)
                }
                None => {
                    let new = CreateProjectRequest {
                        name: called,
                        slug: Some(slug).filter(|it| !it.is_empty()),
                        root_path: Some(folder).filter(|it| !it.is_empty()),
                        description: says,
                        profile,
                    };
                    create(&workspace, new).await.map(Some)
                }
            };
            match written {
                Ok(new) => {
                    here.projects.again();
                    open.try_set(false);
                    match new {
                        None => notices.done(tr!("projects.list.updated")),
                        Some(project) => {
                            notices.done(tr!("projects.list.created"));
                            let to = page_of(&workspace, &project.slug);
                            go.try_with_value(|go| go(nav::within(&to), Default::default()));
                        }
                    }
                }
                Err(why) => {
                    unnamed.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    let title = match is_new {
        true => tr!("projects.list.createTitle"),
        false => tr!("projects.list.editTitle"),
    };
    let saves = match is_new {
        true => tr!("ui.create"),
        false => tr!("siteKnowledge.note.save"),
    };
    let profiles: Vec<Choice> = [ProjectProfile::Software, ProjectProfile::Work]
        .map(|it| Choice::new(it.as_str(), word_of(it)))
        .into();
    let means = move || match with_code.get() {
        true => tr!("forms.projectProfile.software.description"),
        false => tr!("forms.projectProfile.work.description"),
    };
    view! {
        <Form title=title save=saves open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") hint=tr!("forms.placeholder.projectNameNew") value=name error=unnamed autofocus=true />
            {is_new.then(|| view! {
                <Field label=tr!("forms.field.slug") hint=tr!("forms.placeholder.projectSlugNew") value=slug />
            })}
            <div>
                <Select label=tr!("forms.field.type") choices=profiles value=profile titled=true />
                <p class="po-hint">{means}</p>
            </div>
            <Show when=move || with_code.get()>
                <Field label=tr!("forms.projectProfile.folder.label") hint=tr!("forms.projectProfile.folder.placeholder")
                    value=place error=nowhere />
            </Show>
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.optionalDescription") value=description />
        </Form>
    }
}

/// Creates a project in a workspace. One that could not be put there is taken back: nobody would find it.
async fn create(workspace: &str, new: CreateProjectRequest) -> api::Asked<ProjectSeen> {
    let project: ProjectSeen = api::write(Method::POST, "/api/projects", &new).await?;
    let to = format!("/api/workspaces/{}/projects", encoded(workspace));
    let with = AddProjectRequest {
        project_id: project.id.to_string(),
    };
    if let Err(why) = api::change(Method::POST, &to, Some(&with)).await {
        let _ = api::change(Method::DELETE, &at(&project.slug), None::<&()>).await;
        return Err(why);
    }
    Ok(project)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_gives_the_part_of_an_address() {
        assert_eq!(slug_of("My Project"), "my-project");
        assert_eq!(slug_of("  L'été à Antibes ! "), "l-ete-a-antibes");
        assert_eq!(slug_of("计划"), "");
    }
}
