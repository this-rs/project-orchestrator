//! What is around every screen of a workspace: the menu, where one is, and whether what is shown is live.

use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::components::Outlet;
use leptos_router::hooks::{use_location, use_navigate, use_params_map};
use po_contract::events::EntityType;
use po_contract::workspaces::{ProjectSeen, WorkspaceNode};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use uuid::Uuid;

use crate::api::{self, encoded, with_query};
use crate::chat::{self, Chat};
use crate::live::{self, Line};
use crate::nav::{self, BASE, Concept, GROUPS, Group};
use crate::reading::{Answer, Known, Paged, Pages, Reading, paged, reading};
use crate::session::{self, Session};
use crate::texts::{self, LANGUAGES};
use crate::tr;
use crate::ui::{Figures, Menu, MenuItem, WideFigure, icon};

/// The workspace that is looked at, and what the menu knows of it.
#[derive(Clone, Copy)]
pub struct Here {
    pub slug: Memo<String>,
    pub all: Reading<Vec<WorkspaceNode>>,
    pub projects: Reading<Vec<ProjectSeen>>,
    /// What the thing that is shown is called, at the end of the path. The page says it.
    pub thing: RwSignal<Option<String>>,
    /// The address of the page that is shown.
    pub path: Memo<String>,
    /// Goes to an address of these screens.
    pub go: Goes,
}

pub type Goes = StoredValue<Box<dyn Fn(&str)>, LocalStorage>;

impl Here {
    pub fn using() -> Self {
        expect_context()
    }

    /// Where one of them is, from the workspace that is looked at.
    pub fn one(&self, of: Concept, id: Uuid) -> Signal<String> {
        let slug = self.slug;
        Signal::derive(move || of.one_at(&slug.read(), &id.to_string()))
    }

    /// To the list, from the page of a thing that was deleted: `last` is how its address ends. Its page may be gone already:
    /// that it was deleted is told to every screen, sometimes before the answer comes. Whoever went elsewhere stays there.
    pub fn goes_back(&self, last: &str, list: Concept) {
        let is_there = |path: String| path.trim_end_matches('/').rsplit('/').next() == Some(last);
        if !self.path.try_get_untracked().is_some_and(is_there) {
            return;
        }
        let list = list.at(&self.slug.get_untracked());
        self.go.try_with_value(|go| go(nav::within(&list)));
    }

    /// Where a thing is, by its kind on the wire. None: it has no screen.
    pub fn leads_to(&self, kind: &str, id: &str) -> Signal<Option<String>> {
        let (slug, kind, id) = (self.slug, kind.to_string(), id.to_string());
        Signal::derive(move || nav::of_entity(&slug.read(), &kind, &id))
    }

    /// What a project of the workspace is called, by its id. None: there is no such project, or one does not know yet.
    pub fn project_named(&self, id: &str) -> Option<String> {
        self.projects.state.with(|state| match state {
            Answer::Ready(all) => {
                let known = all.iter().find(|it| it.id.to_string() == id);
                known.map(|it| it.name.clone())
            }
            _ => None,
        })
    }

    /// What it is called: by its address, until the workspaces are read.
    fn name(&self) -> String {
        let slug = self.slug.get();
        let known = self
            .all
            .ready()
            .and_then(|all| all.into_iter().find(|it| it.slug == slug));
        known.map_or(slug, |it| it.name)
    }
}

/// A page of a list of the server.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PageOf<T> {
    pub items: Vec<T>,
    #[serde(default)]
    pub total: usize,
}

/// A list of what the workspace has, page by page, read again when one of `what` changes. A filter that is empty keeps
/// everything.
pub fn listed<T>(
    at: &'static str,
    at_once: usize,
    what: EntityType,
    kept: impl Fn() -> Vec<(&'static str, String)> + 'static,
) -> Paged<T>
where
    T: Known + DeserializeOwned + Clone + PartialEq + Send + Sync + 'static,
{
    let here = Here::using();
    listed_at(at_once, vec![what], move || {
        let mut query = vec![("workspace_slug", here.slug.get())];
        query.extend(kept());
        (at.to_string(), query)
    })
}

/// [`listed`], at an address and with a query that `asked` gives.
pub fn listed_at<T>(
    at_once: usize,
    what: Vec<EntityType>,
    asked: impl Fn() -> (String, Vec<(&'static str, String)>) + 'static,
) -> Paged<T>
where
    T: Known + DeserializeOwned + Clone + PartialEq + Send + Sync + 'static,
{
    let live = live::using();
    paged(at_once, move || {
        for what in &what {
            live.follow(what.clone());
        }
        let (at, mut query) = asked();
        query.retain(|(_, value)| !value.is_empty());
        move |offset: usize, limit: usize| {
            let (offset, limit) = (offset.to_string(), limit.to_string());
            let query = query.iter().map(|(name, value)| (*name, Some(&**value)));
            let page = [("offset", Some(&*offset)), ("limit", Some(&*limit))];
            let at = with_query(&at, &query.chain(page).collect::<Vec<_>>());
            async move { api::get(&at).await }
        }
    })
}

impl Known for WorkspaceNode {
    fn id(&self) -> Uuid {
        self.id
    }
}

impl Known for po_contract::skills::SkillSeen {
    fn id(&self) -> Uuid {
        self.heading.id
    }
}

impl Known for po_contract::personas::PersonaSeen {
    fn id(&self) -> Uuid {
        self.heading.id
    }
}

impl Known for po_contract::protocols::ProtocolSeen {
    fn id(&self) -> Uuid {
        self.heading.id
    }
}

/// Read the whole list with the same consistency checks as a visible prefix.
/// Older endpoints supply no revision, but still have offsets, totals and unique IDs.
pub async fn all_of<T: Known + DeserializeOwned>(
    at: &str,
    query: &[(&str, Option<&str>)],
) -> api::Asked<Vec<T>> {
    let ask = |offset: usize, limit: usize| {
        let (after, limit) = (offset.to_string(), limit.to_string());
        let page = [("offset", Some(&*after)), ("limit", Some(&*limit))];
        let at = with_query(at, &[query, &page].concat());
        async move { api::get::<Pages<T>>(&at).await }
    };
    let all = crate::reading::until(usize::MAX, ask, || true).await?;
    Ok(all.items)
}

pub fn workspaces() -> Reading<Vec<WorkspaceNode>> {
    let live = use_context::<live::Live>();
    reading(move || {
        if let Some(live) = live {
            live.follow(EntityType::Workspace);
        }
        async {
            all_of(
                "/api/workspaces",
                &[("sort_by", Some("name")), ("sort_order", Some("asc"))],
            )
            .await
        }
    })
}

/// Before one knows who looks: the mark, and what goes wrong.
#[component]
pub fn Splash(#[prop(optional)] notice: Option<(String, String)>) -> impl IntoView {
    let busy = notice.is_none();
    view! {
        <main class="po-splash" aria-busy=busy.to_string()>
            <img src=format!("{BASE}/logo-192.png") alt="Project Orchestrator" width="56" height="56" />
            {notice.map(|(title, why)| view! {
                <h1>{title}</h1>
                <p>{why}</p>
                <button type="button" class="vw-bouton vw-bouton--primaire"
                    on:click=move |_| leptos::task::spawn_local(session::open())>
                    {tr!("ui.retry")}
                </button>
            })}
        </main>
    }
}

#[component]
pub fn Workspace() -> impl IntoView {
    let params = use_params_map();
    let slug = Memo::new(move |_| params.read().get("slug").unwrap_or_default());
    // The conversation that one reads is not lost when one goes to look at another workspace.
    Chat::provide();
    // The parent route survives a change of workspace. Keep its child owner only for
    // this slug: previous readings, editors and the socket must all end together.
    view! {
        <For each=move || [slug.get()] key=String::clone let(workspace)>
            <WorkspaceContent workspace=workspace />
        </For>
    }
}

#[component]
fn WorkspaceContent(workspace: String) -> impl IntoView {
    let live = live::provide();
    let slug = Memo::new(move |_| workspace.clone());
    let projects = reading(move || {
        live.follow(EntityType::Project);
        live.follow(EntityType::Workspace);
        let at = format!("/api/workspaces/{}/projects", encoded(&slug.read()));
        async move { api::get::<Vec<ProjectSeen>>(&at).await }
    });
    let (all, thing) = (workspaces(), RwSignal::new(None));
    provide_context(Here {
        slug,
        all,
        projects,
        thing,
        path: use_location().pathname,
        go: {
            let go = use_navigate();
            StoredValue::new_local(Box::new(move |to: &str| go(to, Default::default())))
        },
    });

    // On a phone, the menu is over the page until one goes somewhere.
    let is_open = RwSignal::new(false);
    let path = use_location().pathname;
    Effect::new(move |_| {
        path.track();
        is_open.set(false);
    });
    let (chat, figures) = (Chat::using(), Figures::provide());
    chat::listens_to_the_page(chat, Here::using());
    let presses = move |event: web_sys::MouseEvent| {
        chat::opens_what_is_pressed(chat, &event);
        figures.is_pressed(&event);
    };
    view! {
        <div class="po-shell" class:po-shell--menu=is_open on:click=presses>
            <Aside />
            <div class="po-veil" on:click=move |_| is_open.set(false)></div>
            <div class="po-main">
                <header class="po-top">
                    <button type="button" class="po-icon-button po-top-menu" aria-label=tr!("nav.aria.menu")
                        aria-expanded=move || is_open.get().to_string() on:click=move |_| is_open.set(true)>
                        {icon(lu::LuMenu)}
                    </button>
                    <LineState line=live.line />
                    <WhereOneIs />
                    <chat::Toggle />
                </header>
                <main class="po-content"><Outlet /></main>
            </div>
            <chat::Panel />
            <chat::AskHere />
            <WideFigure figures=figures />
        </div>
    }
}

/// Whether what is shown follows what happens. The colour says it, and the words do for whoever stops on it.
#[component]
fn LineState(line: RwSignal<Line>) -> impl IntoView {
    let class = move || match line.get() {
        Line::Open => "po-line po-line--open",
        Line::Opening => "po-line",
        Line::Cut => "po-line po-line--cut",
    };
    let says = move || match line.get() {
        Line::Open => tr!("front.live.open"),
        Line::Opening => tr!("front.live.opening"),
        Line::Cut => tr!("front.live.cut"),
    };
    view! { <span class=class role="img" aria-label=says title=says></span> }
}

/// `Workspace / Decisions / An index for each domain`.
#[component]
fn WhereOneIs() -> impl IntoView {
    let here = Here::using();
    let path = use_location().pathname;
    let steps = move || nav::shown_at(&path.read());
    view! {
        <nav class="po-where">
            <a href=move || if nav::standalone() {
                Concept::Overview.at(&here.slug.read())
            } else {
                nav::in_workspace(false, &here.slug.read(), "today")
            }>{move || here.name()}</a>
            {move || {
                let (concept, in_one) = steps();
                concept.map(|concept| view! {
                    <span aria-hidden="true">"/"</span>
                    <a href=concept.at(&here.slug.read()) aria-current=(!in_one).then_some("page")>{concept.name()}</a>
                })
            }}
            {move || here.thing.get().filter(|_| steps().1).map(|name| view! {
                <span aria-hidden="true">"/"</span>
                <bdi class="po-where-thing" aria-current="page">{name}</bdi>
            })}
        </nav>
    }
}

#[component]
fn Aside() -> impl IntoView {
    view! {
        <aside class="po-aside">
            <WorkspaceChoice />
            <nav class="po-nav" aria-label=tr!("nav.aria.workspace")>
                {GROUPS.iter().map(|group| view! { <NavGroup group=group /> }).collect_view()}
            </nav>
            {(!nav::standalone()).then(|| view! { <p class="po-partly">{tr!("front.partly")}</p> })}
            <footer class="po-aside-foot"><Person /><LanguageChoice /></footer>
        </aside>
    }
}

#[component]
fn WorkspaceChoice() -> impl IntoView {
    let here = Here::using();
    let others = move || {
        let slug = here.slug.get();
        let all = here.all.ready().unwrap_or_default();
        all.into_iter()
            .filter(|it| it.slug != slug)
            .collect::<Vec<_>>()
    };
    let go = leptos_router::hooks::use_navigate();
    let go = StoredValue::new_local(go);
    view! {
        <div class="po-workspace">
            <a href=if nav::standalone() { "/next/" } else { "/today" }
                aria-label=if nav::standalone() { tr!("nav.workspaces") } else { tr!("nomenclature.today.plural") }>
                <img src=format!("{BASE}/logo-192.png") alt="" width="28" height="28" />
            </a>
            <Menu label=Signal::derive(|| tr!("shell.switchWorkspace")) class="po-workspace-choice"
                face=move || view! { <span>{move || here.name()}</span>{icon(lu::LuChevronDown)} }>
                <For each=others key=|it| it.id let(it)>
                    <MenuItem on_choice={
                        let page = if nav::standalone() { "overview" } else { "decisions" };
                        let to = format!("/workspace/{}/{page}", encoded(&it.slug));
                        move || go.with_value(|go| go(&to, Default::default()))
                    }>{it.name.clone()}</MenuItem>
                </For>
                <Show when=move || others().is_empty()>
                    <p class="po-menu-says">{tr!("shell.noOtherWorkspaces")}</p>
                </Show>
            </Menu>
        </div>
    }
}

#[component]
fn NavGroup(group: &'static Group) -> impl IntoView {
    let here = Here::using();
    let path = use_location().pathname;
    let kept_at = format!("po.nav.{}.open", group.id);
    let store = || window().local_storage().ok().flatten();
    let was_open = store().and_then(|kept| kept.get_item(&kept_at).ok()?);
    let opened = RwSignal::new(was_open.as_deref() == Some("1"));
    let is_on = move |concept: nav::Concept| nav::shown_at(&path.read()).0 == Some(concept);
    let items = move || {
        let profiles = here.projects.ready();
        let profiles = profiles.map(|all| all.into_iter().map(|it| it.profile).collect::<Vec<_>>());
        nav::shown(group, profiles.as_deref())
    };
    let is_open = move || !group.folded || opened.get() || group.items.iter().any(|it| is_on(*it));
    let fold = move |_| {
        opened.update(|it| *it = !*it);
        if let Some(store) = store() {
            let _ = store.set_item(&kept_at, if opened.get_untracked() { "1" } else { "0" });
        }
    };
    let title = if group.folded {
        view! {
            <button type="button" class="po-nav-title" aria-expanded=move || is_open().to_string() on:click=fold>
                {group.title()}{icon(lu::LuChevronDown)}
            </button>
        }
        .into_any()
    } else {
        view! { <h2 class="po-nav-title">{group.title()}</h2> }.into_any()
    };
    view! {
        <section hidden=move || items().is_empty()>
            {title}
            <ul hidden=move || !is_open()>
                <For each=items key=|it| it.segment() let(concept)>
                    <li>
                        <a href=move || concept.at(&here.slug.read()) aria-current=move || is_on(concept).then_some("page")>
                            {icon(concept.icon())}<span>{concept.name()}</span>
                        </a>
                    </li>
                </For>
            </ul>
        </section>
    }
}

/// Who looks, and how to leave. Nothing where one does not sign in.
#[component]
fn Person() -> impl IntoView {
    let session = session::using();
    let who = move || match session.get() {
        Session::In(who) => who,
        _ => None,
    };
    let initials = |name: &str| {
        let letters = name
            .split_whitespace()
            .filter_map(|word| word.chars().next());
        letters
            .take(2)
            .flat_map(char::to_uppercase)
            .collect::<String>()
    };
    // What is of the whole server is not in a workspace: one goes there from here.
    let go = StoredValue::new_local(use_navigate());
    let leads = move |to: &'static str, drawing: Icon, says: String| {
        let goes = move || go.with_value(|go| go(to, Default::default()));
        view! { <MenuItem on_choice=goes>{icon(drawing)}<span>{says}</span></MenuItem> }
    };
    move || {
        who().map(|who| {
            let (label, name) = (tr!("auth.menu.accountFor", name = who.name), who.name.clone());
            let letters = initials(&who.name);
            view! {
                <Menu label=Signal::stored(label) class="po-person"
                    face=move || view! { <span class="po-person-mark" aria-hidden="true">{letters}</span><span>{name}</span> }>
                    <p class="po-menu-says">{who.email}</p>
                    {leads("/providers", lu::LuCpu, tr!("front.settings.providers"))}
                    {leads("/vault", lu::LuKeyRound, tr!("vault.title"))}
                    {leads("/settings", lu::LuSettings, tr!("front.settings.title"))}
                    <MenuItem on_choice=|| leptos::task::spawn_local(session::sign_out())>
                        {icon(lu::LuLogOut)}<span>{tr!("auth.menu.signOut")}</span>
                    </MenuItem>
                </Menu>
            }
        })
    }
}

#[component]
fn LanguageChoice() -> impl IntoView {
    let mine = texts::current().language;
    view! {
        <Menu label=Signal::stored(mine.name.to_string()) class="po-icon-button" face=|| icon(lu::LuGlobe)>
            {LANGUAGES.into_iter().map(|language| view! {
                <MenuItem chosen=Signal::stored(language == mine) on_choice=move || texts::choose(language)>
                    <span lang=language.tag>{language.name}</span>
                </MenuItem>
            }).collect_view()}
        </Menu>
    }
}
