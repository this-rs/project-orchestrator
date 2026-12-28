//! Where a conversation that begins works: in the whole workspace, in one of its projects, or nowhere.

use leptos::prelude::*;
use po_contract::workspaces::ProjectSeen;
use uuid::Uuid;

use super::Chat;
use super::row::short_path;
use crate::nav::Concept;
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Select, icon};

const NOWHERE: &str = "none";

/// What the first message says of it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Place {
    pub cwd: String,
    pub workspace: Option<String>,
    pub project: Option<String>,
}

fn folder(it: &ProjectSeen) -> Option<&str> {
    let path = it.root_path.as_deref()?.trim();
    (!path.is_empty()).then_some(path)
}

/// Without a folder, the server makes one that is nobody's. A workspace that has no project yet still holds the
/// conversation: one that belongs to nothing could only read.
fn place(workspace: &str, projects: &[ProjectSeen], chosen: &str) -> Place {
    let of_the_workspace = |cwd: Option<&str>| Place {
        cwd: cwd.unwrap_or_default().to_string(),
        workspace: Some(workspace.to_string()),
        project: None,
    };
    let one = projects.iter().find(|it| it.id.to_string() == chosen);
    match (one, chosen) {
        (Some(one), _) => Place {
            cwd: folder(one).unwrap_or_default().to_string(),
            workspace: None,
            project: Some(one.slug.clone()),
        },
        (None, NOWHERE) if !projects.is_empty() => Place::default(),
        _ => of_the_workspace(projects.iter().find_map(folder)),
    }
}

/// Where one opens: in `project`, or where one chose. `None`: the projects are not known yet, and it would open elsewhere
/// than where one asks.
pub fn asked(chat: Chat, here: Here, project: Option<Uuid>) -> Option<Place> {
    let projects = match here.projects.state.get_untracked() {
        crate::reading::Answer::Waiting => return None,
        crate::reading::Answer::Ready(all) => all,
        crate::reading::Answer::Failed(_) => Vec::new(),
    };
    let slug = here.slug.get_untracked();
    let project = project.map(|it| it.to_string());
    let chosen = project.unwrap_or_else(|| chat.scope.get_untracked());
    Some(place(&slug, &projects, &chosen))
}

#[component]
pub fn Scope() -> impl IntoView {
    let (chat, here) = (Chat::using(), Here::using());
    let projects = move || here.projects.ready().unwrap_or_default();
    // Another workspace has other projects.
    Effect::new(move |_| {
        let Some(all) = here.projects.ready() else {
            return;
        };
        let known = |it: &str| {
            it.is_empty() || it == NOWHERE || all.iter().any(|one| one.id.to_string() == it)
        };
        if !chat.scope.with(|it| known(it)) {
            chat.scope.set(String::new());
        }
    });
    let choices = Signal::derive(move || {
        let mut all = vec![
            Choice::new("", tr!("front.chat.scope.all")),
            Choice::new(NOWHERE, tr!("anchors.neutral.option")),
        ];
        all.extend(
            projects()
                .into_iter()
                .map(|it| Choice::new(it.id.to_string(), it.name)),
        );
        all
    });
    let path = move || {
        let chosen = chat.scope.get();
        let all = projects();
        let one = all.iter().find(|it| it.id.to_string() == chosen)?;
        let path = short_path(folder(one)?);
        Some(view! { <p class="po-scope-path">{path}</p> })
    };
    let workspace = move || {
        let slug = here.slug.get();
        let all = here.all.ready().unwrap_or_default();
        let known = all.into_iter().find(|it| it.slug == slug);
        known.map_or(slug, |it| it.name)
    };
    let any = Memo::new(move |_| here.projects.ready().map(|all| !all.is_empty()));
    view! {
        <Show when=move || any.get() == Some(true)>
            <div class="po-scope">
                <p class="po-scope-head"><span>{tr!("front.chat.scope.title")}</span><b>{icon(icondata_lu::LuArchive)}{workspace}</b></p>
                <Select label=tr!("front.chat.scope.title") choices=choices value=chat.scope />
                {path}
            </div>
        </Show>
        <Show when=move || any.get() == Some(false)>
            <p class="po-scope po-scope--none">
                {tr!("front.chat.scope.none")}" "
                <a class="po-link" href=move || Concept::Projects.at(&here.slug.read())>{tr!("anchors.neutral.addProject")}</a>
            </p>
        </Show>
        <Show when=move || any.get() == Some(true) && *chat.scope.read() == NOWHERE>
            <p class="po-scope po-scope--none">{tr!("anchors.neutral.notice")}</p>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(id: u128, slug: &str, root: Option<&str>) -> ProjectSeen {
        serde_json::from_value(serde_json::json!({
            "id": uuid::Uuid::from_u128(id), "name": slug, "slug": slug, "root_path": root,
            "created_at": "2026-01-01T12:00:00Z",
        }))
        .unwrap()
    }

    #[test]
    fn it_opens_where_one_chose() {
        let all = [
            project(1, "life", None),
            project(2, "po", Some("/srv/po")),
            project(3, "this", Some("/srv/this")),
        ];
        let id = |n: usize| all[n].id.to_string();
        let whole = place("here", &all, "");
        // One that has no code has no folder to work in.
        assert_eq!(
            (&*whole.cwd, whole.workspace.as_deref()),
            ("/srv/po", Some("here"))
        );
        let one = place("here", &all, &id(2));
        assert_eq!(
            (&*one.cwd, one.project.as_deref()),
            ("/srv/this", Some("this"))
        );
        assert_eq!(one.workspace, None);
        let life = place("here", &all, &id(0));
        assert_eq!((&*life.cwd, life.project.as_deref()), ("", Some("life")));
        assert_eq!(place("here", &all, NOWHERE), Place::default());
        // A project that is gone: the workspace is there.
        assert_eq!(place("here", &all, "gone"), whole);
        // It has none yet: it is the workspace that holds it.
        assert_eq!(
            place("here", &[], NOWHERE).workspace.as_deref(),
            Some("here")
        );
    }
}
