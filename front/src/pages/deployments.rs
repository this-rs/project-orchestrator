//! Where each project runs, and what was put there: how the last ones went, and all of them for one place.

use futures_util::future::try_join_all;
use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::deployments::{
    Deployment, DeploymentStatus, Environment, EnvironmentKind, MatrixEntry, Settled,
};
use po_contract::events::EntityType;
use po_contract::workspaces::ProjectSeen;
use uuid::Uuid;

use self::write::{Record, Write};
use super::operations::show;
use super::parts::takes_away;
use crate::api;
use crate::live;
use crate::moment::{Moment, Recency, by_recency};
use crate::nav::Concept;
use crate::reading::{Answer, Known, Paged, reading};
use crate::shell::{Here, listed_at};
use crate::ui::{
    Action, Empty, Explained, Fact, ListGroup, More, Notices, Page, RelativeTime, Row, RowMenu,
    RowsToCome, Section, Status, Tone, TryAgain, icon, shown, use_notices,
};
use crate::{tr, trn};

mod write;

/// How many are read at once, of what was put in one place.
const AT_ONCE: usize = 30;

impl Known for Deployment {
    fn id(&self) -> Uuid {
        self.id
    }
}

fn kind_of(kind: EnvironmentKind) -> String {
    match kind {
        EnvironmentKind::Dev => tr!("deployments.kind.dev"),
        EnvironmentKind::Staging => tr!("deployments.kind.staging"),
        EnvironmentKind::Production => tr!("deployments.kind.production"),
        EnvironmentKind::Other => tr!("deployments.kind.other"),
    }
}

/// What one asks to write.
#[derive(Clone, PartialEq)]
enum Asked {
    /// A new place, for one of these.
    New,
    Again(Box<Environment>),
    /// Something was put there.
    Record(Box<Environment>),
}

/// What is asked, and what opens and closes for it.
#[derive(Clone, Copy)]
struct Asks {
    asked: RwSignal<Option<Asked>>,
    open: RwSignal<bool>,
}

impl Asks {
    fn new() -> Self {
        let (asked, open) = (RwSignal::new(None), RwSignal::new(false));
        Effect::watch(
            move || open.get(),
            move |is_open, _, _| {
                if !is_open {
                    asked.set(None);
                }
            },
            false,
        );
        Self { asked, open }
    }

    fn ask(self, it: Asked) {
        self.asked.set(Some(it));
        self.open.set(true);
    }

    /// The form that is asked for.
    fn shown(self, on_done: Callback<()>) -> impl IntoView {
        let here = Here::using();
        move || {
            let projects = move || untrack(|| here.projects.ready()).unwrap_or_default();
            Some(match self.asked.get()? {
                Asked::New => {
                    view! { <Write was=None projects=projects() open=self.open on_done=on_done /> }
                        .into_any()
                }
                Asked::Again(it) => view! {
                    <Write was=Some(*it) projects=projects() open=self.open on_done=on_done />
                }
                .into_any(),
                Asked::Record(it) => {
                    view! { <Record on=*it open=self.open on_done=on_done /> }.into_any()
                }
            })
        }
    }
}

/// Says how a deployment went, without a form.
fn settle(notices: Notices, id: Uuid, status: DeploymentStatus, again: Callback<()>) {
    leptos::task::spawn_local(async move {
        let at = format!("/api/deployments/{id}");
        match api::change(Method::PATCH, &at, Some(&Settled { status })).await {
            Ok(()) => {
                let status = status.word().to_lowercase();
                notices.done(tr!("deployments.page.marked", status = status));
            }
            Err(why) => notices.failed(why.said()),
        }
        again.try_run(());
    });
}

/// What can still be said of one: how it went while it is open, and that one went back on it once it had gone well.
fn may_say(notices: Notices, it: &Deployment, again: Callback<()>) -> Vec<Action> {
    let id = it.id;
    let says = move |status: DeploymentStatus, label: String, drawing| {
        Action::new(label, drawing, move || settle(notices, id, status, again))
    };
    match it.status {
        status if status.is_open() => vec![
            says(
                DeploymentStatus::Succeeded,
                tr!("deployments.page.markSucceeded"),
                lu::LuCircleCheck,
            ),
            says(
                DeploymentStatus::Failed,
                tr!("deployments.page.markFailed"),
                lu::LuCircleX,
            ),
        ],
        DeploymentStatus::Succeeded => vec![says(
            DeploymentStatus::RolledBack,
            tr!("front.deployments.rolledBack"),
            lu::LuUndo2,
        )],
        _ => Vec::new(),
    }
}

/// How the last ones went, the latest at the end: a point each, whose colour is said in words.
fn went(statuses: &[DeploymentStatus]) -> impl IntoView + use<> {
    let words = statuses.iter().rev().map(Status::word).collect::<Vec<_>>();
    let says = format!(
        "{} : {}",
        tr!("deployments.lastN", count = statuses.len()),
        words.join(", ")
    );
    let points = statuses.iter().rev().map(|it| it.tone().class());
    let points = points.map(|class| view! { <i class=class></i> });
    let points = points.collect_view();
    (statuses.len() > 1).then(|| view! {
        <span class="po-marks" role="img" aria-label=says.clone() title=says><span>{points}</span></span>
    })
}

/// An address of the web, without what begins it.
fn on_the_web(url: &str) -> Option<&str> {
    let ways = ["https://", "http://"];
    let rest = ways.iter().find_map(|way| url.strip_prefix(way))?;
    Some(rest.trim_end_matches('/')).filter(|it| !it.is_empty())
}

/// `app.example.com`, that leads there. Only an address of the web does.
fn leads(url: &str) -> Option<impl IntoView + use<>> {
    let (says, href) = (on_the_web(url)?.to_string(), url.to_string());
    Some(view! {
        <a class="po-link po-place" href=href target="_blank" rel="noopener noreferrer">
            <bdi>{says}</bdi>{icon(lu::LuExternalLink)}
        </a>
    })
}

fn short(sha: &str) -> String {
    sha.chars().take(7).collect()
}

/// The version, the commit, or both.
fn what(it: &Deployment) -> impl IntoView + use<> {
    let version = it.version.clone();
    let version = version.map(|says| view! { <Fact drawing=lu::LuTag says=says /> });
    let commit = it.commit_sha.clone();
    let commit = commit.map(|sha| view! { <code dir="ltr" title=sha.clone()>{short(&sha)}</code> });
    view! { {version}{commit} }
}

/// Something that calls whoever looks is marked at its edge.
fn calls(status: DeploymentStatus) -> Option<Tone> {
    match status {
        DeploymentStatus::Running | DeploymentStatus::Failed | DeploymentStatus::RolledBack => {
            Some(status.tone())
        }
        DeploymentStatus::Pending | DeploymentStatus::Succeeded => None,
    }
}

#[component]
pub fn Deployments() -> impl IntoView {
    let asked = use_query_map();
    let one = Memo::new(move |_| asked.read().get("env")?.parse::<Uuid>().ok());
    move || match one.get() {
        Some(id) => view! { <One id=id /> }.into_any(),
        None => view! { <All /> }.into_any(),
    }
}

/// The address of a place, among these screens.
fn at_one(here: Here, id: Uuid) -> String {
    format!("{}?env={id}", Concept::Deployments.at(&here.slug.read()))
}

#[component]
fn All() -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let asks = Asks::new();
    let every = reading(move || {
        live.follow(EntityType::Environment);
        live.follow(EntityType::Deployment);
        let projects = here.projects.ready();
        async move {
            let Some(projects) = projects else {
                return Ok(None);
            };
            let one = |it: ProjectSeen| async move {
                let at = format!("/api/projects/{}/deployment-matrix", it.id);
                let mut places = api::get::<Vec<MatrixEntry>>(&at).await?;
                places.sort_by_cached_key(|it| {
                    (it.environment.kind, it.environment.name.to_lowercase())
                });
                Ok::<_, api::Failure>((it, places))
            };
            try_join_all(projects.into_iter().map(one)).await.map(Some)
        }
    });
    let again = Callback::new(move |()| every.again());
    let new = move || {
        let has_projects = here.projects.ready().is_some_and(|all| !all.is_empty());
        has_projects.then(|| {
            view! {
                <button type="button" class="vw-bouton" on:click=move |_| asks.ask(Asked::New)>
                    {icon(lu::LuPlus)}{tr!("deployments.page.newEnvironment")}
                </button>
            }
        })
    };
    let place = move |it: MatrixEntry| {
        let env = it.environment;
        let (id, name) = (env.id, env.name.clone());
        let mut can = vec![{
            let env = Box::new(env.clone());
            Action::new(tr!("deployments.page.record"), lu::LuRocket, move || {
                asks.ask(Asked::Record(env.clone()));
            })
        }];
        if let Some(latest) = &it.latest_deployment {
            can.extend(may_say(notices, latest, again));
        }
        can.extend(may_change(asks, notices, &env, again));
        let tone = it.latest_deployment.as_ref();
        let tone = tone.and_then(|it| calls(it.status));
        let when = it.latest_deployment.as_ref();
        let when = when.map(|it| it.finished_at.unwrap_or(it.started_at).timestamp_millis());
        let latest = it.latest_deployment;
        let facts = move || {
            let stands = match &latest {
                Some(it) => shown(&it.status).into_any(),
                None => view! { <Fact says=tr!("deployments.page.neverDeployed") /> }.into_any(),
            };
            view! {
                {stands}{latest.as_ref().map(what)}<Fact says=kind_of(env.kind) />
                {went(&it.recent_statuses)}{env.url.as_deref().and_then(leads)}
            }
        };
        let href = Signal::derive(move || Some(at_one(here, id)));
        let menu = {
            let name = name.clone();
            move || view! { <RowMenu of=name actions=can /> }
        };
        view! {
            <Row title=name href=MaybeProp::derive(move || href.get()) says=env.description.clone().unwrap_or_default()
                tone=Signal::stored(tone.unwrap_or(Tone::Neutral))
                trailing=ViewFnOnce::from(move || when.map(|ms| view! { <RelativeTime ms=ms /> }))
                facts=ViewFnOnce::from(facts) menu=ViewFnOnce::from(menu) />
        }
    };
    let body = show(every, move |all| {
        let Some(all) = all else {
            return view! { <RowsToCome rows=4 /> }.into_any();
        };
        let without = all.iter().filter(|it| it.1.is_empty()).count();
        if without == all.len() {
            return view! {
                <Empty title=tr!("deployments.page.emptyTitle") says=tr!("deployments.page.emptyBody") action=ViewFnOnce::from(new) />
            }
            .into_any();
        }
        let group = |(project, places): (ProjectSeen, Vec<MatrixEntry>)| {
            let n = places.len();
            let rows = places.into_iter().map(place).collect_view();
            view! { <ListGroup title=project.name count=n>{rows}</ListGroup> }
        };
        let groups = all.into_iter().filter(|it| !it.1.is_empty()).map(group);
        let groups = groups.collect_view();
        let left = (without > 0).then(|| {
            let says = trn!(
                "front.deployments.without.one",
                "front.deployments.without.other",
                without
            );
            view! { <p class="po-hint">{says}</p> }
        });
        view! { {groups}{left} }.into_any()
    });
    view! {
        <Page title=Concept::Deployments.name() says=tr!("deployments.description") action=ViewFnOnce::from(move || new)
            under=ViewFnOnce::from(|| view! {
                <Explained key="deployments" what=tr!("nomenclature.deployments.what") why=tr!("nomenclature.deployments.why")
                    different=tr!("nomenclature.deployments.different") />
            })>
            {body}
        </Page>
        {asks.shown(again)}
    }
}

/// To write a place again, or to take it away with all that was put there.
fn may_change(asks: Asks, notices: Notices, env: &Environment, gone: Callback<()>) -> [Action; 2] {
    let (id, name) = (env.id, env.name.clone());
    let again = Box::new(env.clone());
    let done = tr!("deployments.page.deleted", name = name);
    let away = move || {
        let at = format!("/api/environments/{id}");
        takes_away(notices, at, done.clone(), gone);
    };
    [
        Action::new(tr!("deployments.page.edit"), lu::LuPencil, move || {
            asks.ask(Asked::Again(again.clone()));
        }),
        Action::new(tr!("deployments.page.delete"), lu::LuTrash2, away).once_sure(
            tr!("deployments.page.deleteTitle", name = name),
            tr!("deployments.page.deleteBody"),
        ),
    ]
}

/// What was written of it, as one reads it.
fn spread(config: &str) -> String {
    let read = serde_json::from_str::<serde_json::Value>(config);
    let spread = read.and_then(|it| serde_json::to_string_pretty(&it));
    spread.unwrap_or_else(|_| config.to_string())
}

/// One place, once it is read.
#[component]
fn One(id: Uuid) -> impl IntoView {
    let live = live::using();
    let env = reading(move || {
        live.follow(EntityType::Environment);
        async move { api::get::<Environment>(&format!("/api/environments/{id}")).await }
    });
    let all: Paged<Deployment> = listed_at(AT_ONCE, vec![EntityType::Deployment], move || {
        (format!("/api/environments/{id}/deployments"), Vec::new())
    });
    let asks = Asks::new();
    let again = Callback::new(move |()| {
        env.again();
        all.again();
    });
    view! {
        {show(env, move |it| view! { <Place it=it all=all asks=asks again=again /> }.into_any())}
        {asks.shown(again)}
    }
}

/// Where it is, how it is made, and all that was put there.
#[component]
fn Place(
    it: Environment,
    all: Paged<Deployment>,
    asks: Asks,
    again: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let back = move || Concept::Deployments.at(&here.slug.read());
    let gone = Callback::new(move |()| {
        // It is no longer there to be looked at.
        let to = untrack(back);
        here.go.try_with_value(|go| go(crate::nav::within(&to)));
    });
    let row = move |it: Deployment| {
        let can = may_say(notices, &it, again);
        let when = it.finished_at.unwrap_or(it.started_at).timestamp_millis();
        let commit = it.commit_sha.as_deref().map(short);
        let title = it.version.clone().or_else(|| commit.clone());
        let title = title.unwrap_or_else(|| it.status.word());
        let commit = commit.filter(|it| *it != title);
        let commit = commit.map(|says| view! { <code dir="ltr">{says}</code> });
        let status = it.status;
        let by = tr!("front.deployments.by", name = it.created_by);
        let menu = {
            let name = title.clone();
            move || (!can.is_empty()).then(|| view! { <RowMenu of=name actions=can /> })
        };
        view! {
            <Row title=title says=it.notes.unwrap_or_default() tone=Signal::stored(calls(status).unwrap_or(Tone::Neutral))
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
                facts=ViewFnOnce::from(move || view! { {shown(&status)}{commit}<Fact says=by /> })
                menu=ViewFnOnce::from(menu) />
        }
    };
    let history = move || {
        match all.state.get() {
        Answer::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| all.again());
            view! { <TryAgain title=tr!("deployments.page.loadFailed") why=why again=again /> }
                .into_any()
        }
        Answer::Ready(pages) if pages.items.is_empty() => {
            view! { <Empty title=tr!("deployments.page.neverDeployed") says=tr!("deployments.deployDialog.intro") /> }
                .into_any()
        }
        Answer::Ready(pages) => {
            let now = Moment::now();
            let when =
                |it: &Deployment| Recency::of(&Moment::at(it.started_at.timestamp_millis()), &now);
            let group = |(when, all): (Recency, Vec<Deployment>)| {
                let n = all.len();
                let rows = all.into_iter().map(row).collect_view();
                view! { <ListGroup title=when.title() count=n>{rows}</ListGroup> }
            };
            let groups = by_recency(pages.items, when).into_iter().map(group);
            groups.collect_view().into_any()
        }
    }
    };
    let project = it.project_id.to_string();
    let project = move || {
        let name = here.project_named(&project)?;
        Some(view! { <Fact drawing=lu::LuBox says=name /> })
    };
    let config = it.config.as_deref().filter(|it| !it.trim().is_empty());
    let config = config.map(spread);
    let config = config.map(|it| {
        view! {
            <Section title=tr!("deployments.envDialog.config")><pre class="po-config" dir="ltr" tabindex="0">{it}</pre></Section>
        }
    });
    let place = it.url.as_deref().and_then(leads);
    let (record, kind) = (Box::new(it.clone()), kind_of(it.kind));
    let can = may_change(asks, notices, &it, gone).to_vec();
    let name = it.name.clone();
    let actions = move || {
        view! {
            <div class="po-page-does">
                <a class="vw-bouton vw-bouton--fantome" href=back>{icon(lu::LuArrowLeft)}{Concept::Deployments.name()}</a>
                <button type="button" class="vw-bouton" on:click=move |_| asks.ask(Asked::Record(record.clone()))>
                    {icon(lu::LuRocket)}{tr!("deployments.page.record")}
                </button>
                <RowMenu of=name actions=can />
            </div>
        }
    };
    view! {
        <Page title=it.name says=it.description.unwrap_or_default() action=ViewFnOnce::from(actions)>
            <p class="po-place-facts"><Fact says=kind />{project}{place}</p>
            {config}
            <Section title=tr!("front.deployments.history")>{history}</Section>
            <Show when=move || all.ids().len() < all.total().unwrap_or_default()><More list=all /></Show>
        </Page>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_config_is_spread_and_what_is_not_one_is_left() {
        assert_eq!(spread(r#"{"port":8080}"#), "{\n  \"port\": 8080\n}");
        assert_eq!(spread("launchd"), "launchd");
    }

    #[test]
    fn only_an_address_of_the_web_leads_somewhere() {
        assert_eq!(
            on_the_web("https://app.example.com/"),
            Some("app.example.com")
        );
        assert_eq!(
            on_the_web("http://127.0.0.1:8080/x"),
            Some("127.0.0.1:8080/x")
        );
        for url in [
            "javascript:alert(1)",
            "app.example.com",
            "ftp://x",
            "https://",
            "",
        ] {
            assert_eq!(on_the_web(url), None, "{url}");
        }
    }
}
