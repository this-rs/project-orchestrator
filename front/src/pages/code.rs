//! The code of a workspace: what one looks for in it, how it is laid out, seen from above and in words, what of it is to be
//! watched, what holds together, and what comes from what. One file has its own page, at the same address.

mod above;
mod file;
mod found;
mod groups;
mod types;
mod watch;

use std::borrow::Cow;

use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::workspaces::{ProjectProfile, ProjectSeen};

use self::above::Above;
use self::file::OneFile;
use self::found::Found;
use self::groups::Groups;
use self::types::Types;
use self::watch::Watch;
use crate::address::{keep, settle};
use crate::nav::{self, Concept};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Empty, Explained, FilterBar, Page, Row, Rows, Select, icon};

/// How many rows of a list are read first, and how many more each time that one asks.
const AT_ONCE: usize = 10;

/// What is seen of the code when one looks for nothing in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum View {
    #[default]
    Above,
    Watch,
    Groups,
    Types,
}

impl View {
    const ALL: [Self; 4] = [Self::Above, Self::Watch, Self::Groups, Self::Types];

    /// As it is written in the address.
    fn name(self) -> &'static str {
        match self {
            Self::Above => "",
            Self::Watch => "health",
            Self::Groups => "groups",
            Self::Types => "types",
        }
    }

    /// The names of the React screens lead here too.
    fn named(name: &str) -> Self {
        match name {
            "health" | "sante" => Self::Watch,
            "groups" => Self::Groups,
            "types" => Self::Types,
            _ => Self::Above,
        }
    }

    fn title(self) -> String {
        match self {
            Self::Above => tr!("code.architectureTab.overview"),
            Self::Watch => tr!("front.code.watch"),
            Self::Groups => tr!("front.code.groups"),
            Self::Types => tr!("front.code.types"),
        }
    }
}

/// The project that is looked at, and where its code is.
#[derive(Debug, Clone, PartialEq, Default)]
struct Of {
    slug: String,
    name: String,
    root: String,
}

impl From<&ProjectSeen> for Of {
    fn from(it: &ProjectSeen) -> Self {
        Self {
            slug: it.slug.clone(),
            name: it.name.clone(),
            root: it.root_path.clone().unwrap_or_default(),
        }
    }
}

/// A path from the directory of its project. `root` can begin with `~`, that the graph writes whole.
fn inside<'a>(path: &'a str, root: &str) -> &'a str {
    let tail = root.trim_start_matches('~').trim_end_matches('/');
    if tail.len() < 2 {
        return path;
    }
    let within = path.split_once(tail).map(|(_, rest)| rest);
    let within = within.and_then(|rest| rest.strip_prefix('/'));
    within.filter(|it| !it.is_empty()).unwrap_or(path)
}

/// The name of a file, and the folder that it is in.
fn split(path: &str) -> (&str, &str) {
    let (folder, name) = path.rsplit_once('/').unwrap_or(("", path));
    match name {
        "" => (path, ""),
        name => (name, folder),
    }
}

/// The page of a file.
fn file_at(here: Here, project: &str, path: &str) -> String {
    nav::file_of(&here.slug.read(), project, path)
}

/// A file, in a list: its name, then where it is. `project`: said when the list has those of several.
#[component]
fn FileRow(
    of: Of,
    path: String,
    #[prop(optional)] project: Option<Option<String>>,
    #[prop(optional)] tone: Option<crate::ui::Tone>,
    #[prop(optional, into)] trailing: ViewFnOnce,
    #[prop(optional, into)] facts: ViewFnOnce,
) -> impl IntoView {
    let here = Here::using();
    let (name, folder) = split(inside(&path, &of.root));
    let folder = match project.flatten() {
        Some(project) if !folder.is_empty() => format!("{project} · {folder}"),
        Some(project) => project,
        None => folder.to_string(),
    };
    let (name, slug) = (name.to_string(), of.slug);
    let href = Signal::derive(move || Some(file_at(here, &slug, &path)));
    let href = MaybeProp::derive(move || href.get());
    match tone {
        Some(tone) => view! { <Row title=name href=href says=folder tone=Signal::stored(tone) trailing=trailing facts=facts /> }.into_any(),
        None => view! { <Row title=name href=href says=folder trailing=trailing facts=facts /> }.into_any(),
    }
}

/// `n` of a list were read: the others come when one asks for them.
fn more(shown: usize, total: usize, limit: RwSignal<usize>) -> impl IntoView {
    let left = total.saturating_sub(shown);
    (left > 0).then(|| {
        let says = tr!("code.common.showMore", remaining = left);
        view! {
            <button type="button" class="vw-bouton vw-bouton--petit po-more" on:click=move |_| limit.update(|n| *n += 2 * AT_ONCE)>{says}</button>
        }
    })
}

/// What is measured of a project is measured of one: which one.
#[component]
fn PickOne(
    projects: Vec<Of>,
    picked: RwSignal<String>,
    #[prop(into)] says: String,
) -> impl IntoView {
    let row = move |it: Of| {
        let slug = it.slug.clone();
        view! {
            <Row title=it.name says=it.root leading=ViewFnOnce::from(|| icon(Concept::Projects.icon()))
                menu=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton vw-bouton--petit po-row-does" on:click=move |_| picked.set(slug.clone())>
                        {icon(lu::LuEye)}{tr!("front.code.look")}
                    </button>
                }) />
        }
    };
    let rows = projects.into_iter().map(row).collect_view();
    view! {
        <p class="po-hint">{says}</p>
        <Rows label=tr!("code.common.selectProject")>{rows}</Rows>
    }
}

/// All of the code: what one looks for, or one of the ways to see it.
#[component]
fn All() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, project, tab) = (kept("q"), kept("project"), kept("tab"));
    let words = RwSignal::new(typed.get_untracked());
    settle(typed, words);
    keep([("q", words), ("project", project), ("tab", tab)]);
    let view = Memo::new(move |_| View::named(&tab.read()));

    let projects = Memo::new(move |_| {
        let all = here.projects.ready()?.into_iter();
        let with_code = all.filter(|it| it.profile == ProjectProfile::Software);
        Some(with_code.map(|it| Of::from(&it)).collect::<Vec<_>>())
    });
    // The one that is asked for, or the only one there is.
    let one = Memo::new(move |_| {
        let all = projects.get()?;
        let asked = all.iter().find(|it| it.slug == *project.read());
        asked.or(all.first().filter(|_| all.len() == 1)).cloned()
    });
    let choices = move || {
        let all = projects.get().unwrap_or_default();
        (all.len() > 1).then(|| {
            let every = Choice::new("", tr!("code.page.wholeWorkspace"));
            let all = all.into_iter().map(|it| Choice::new(it.slug, it.name));
            let choices: Vec<_> = std::iter::once(every).chain(all).collect();
            view! { <Select label=tr!("code.common.selectProject") choices=choices value=project /> }
        })
    };
    let clear = Callback::new(move |()| project.set(String::new()));
    let on = Signal::derive(move || {
        let named = one.get().filter(|_| !project.read().is_empty());
        named.into_iter().map(|it| it.name).collect::<Vec<_>>()
    });
    let views = move || {
        let one = |it: View| {
            let is_it = move || (view.get() == it).to_string();
            view! { <button type="button" aria-pressed=is_it on:click=move |_| tab.set(it.name().to_string())>{it.title()}</button> }
        };
        View::ALL.map(one).collect_view()
    };
    let part = move || {
        let all = projects.get()?;
        if all.is_empty() {
            let says = tr!("front.code.noProjectSays");
            return Some(
                view! { <Empty title=tr!("front.code.noProject") says=says /> }.into_any(),
            );
        }
        let view = view.get();
        if view == View::Types {
            return Some(view! { <Types of=one.get() projects=all /> }.into_any());
        }
        if view == View::Above {
            return Some(view! { <Above of=one.get() projects=all picked=project /> }.into_any());
        }
        Some(match (one.get(), view) {
            (None, _) => {
                view! { <PickOne projects=all picked=project says=tr!("front.code.oneOnly") /> }
                    .into_any()
            }
            (Some(of), View::Watch) => view! { <Watch of=of /> }.into_any(),
            (Some(of), _) => view! { <Groups of=of /> }.into_any(),
        })
    };
    let is_looking = Memo::new(move |_| !words.read().trim().is_empty());
    view! {
        <Page title=Concept::Code.name() says=tr!("code.page.description")
            under=ViewFnOnce::from(move || view! {
                <Explained key="code" what=tr!("nomenclature.code.what") why=tr!("nomenclature.code.why")
                    different=tr!("nomenclature.code.different") />
                <FilterBar words=typed hint=tr!("code.explorer.placeholder") on=on on_clear=clear>{choices}</FilterBar>
            })>
            <Show when=move || is_looking.get() fallback=move || view! {
                <div class="po-views" role="group" aria-label=tr!("code.page.sections")>{views}</div>
                {part}
            }>
                <Found words=words one=one projects=projects />
            </Show>
        </Page>
    }
}

#[component]
pub fn Code() -> impl IntoView {
    let asked = use_query_map();
    // A file is of the project that the address says, when it says one.
    let file = Memo::new(move |_| {
        let asked = asked.read();
        let path = asked.get("file").filter(|it| !it.is_empty())?;
        Some((asked.get("project").unwrap_or_default(), path))
    });
    move || match file.get() {
        Some((project, path)) => view! { <OneFile project=project path=path /> }.into_any(),
        None => view! { <All /> }.into_any(),
    }
}

/// A name of the code, as it is written there.
fn code(name: impl Into<Cow<'static, str>>) -> impl IntoView {
    view! { <code dir="ltr">{name.into()}</code> }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_said_from_the_directory_of_its_project() {
        let whole = "/Users/one/projects/po/backend/src/main.rs";
        for root in [
            "/Users/one/projects/po/backend",
            "/Users/one/projects/po/backend/",
            "~/projects/po/backend",
        ] {
            assert_eq!(inside(whole, root), "src/main.rs");
        }
        // Another project, a project that says nothing, one whose name begins the same way.
        for root in ["/Users/one/other", "", "~", "/", "~/projects/po/back"] {
            assert_eq!(inside(whole, root), whole, "{root}");
        }
        assert_eq!(inside("src/main.rs", "~/projects/po"), "src/main.rs");
    }

    #[test]
    fn a_file_has_a_name_and_a_folder() {
        assert_eq!(split("src/api/mod.rs"), ("mod.rs", "src/api"));
        assert_eq!(split("build.rs"), ("build.rs", ""));
        assert_eq!(split("src/"), ("src/", ""));
    }

    #[test]
    fn a_view_has_the_name_that_leads_to_it() {
        for it in View::ALL {
            assert_eq!(View::named(it.name()), it);
        }
        assert_eq!(View::named("sante"), View::Watch);
        assert_eq!(View::named("architecture"), View::Above);
    }
}
