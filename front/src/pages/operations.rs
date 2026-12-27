//! Workspace operations. Project-bound reads start only after membership
//! is known. A different project owns a different reading and its retries.
use gloo_net::http::Method;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::{
    events::EntityType,
    operations as op,
    plans::{PlanSeen, PlanWhole},
    workspaces::{ProjectProfile, ProjectSeen},
};
use serde::de::DeserializeOwned;

use super::plans::{Done, how_far, of_it};
use crate::address::{keep, settle};
use crate::api::{self, encoded, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Answer, Reading, reading};
use crate::shell::{Here, listed};
use crate::tr;
use crate::ui::{
    Choice, Empty, More, Page, RelativeTime, Row, Rows, RowsToCome, Search, Section, Select,
    Status, TryAgain, use_notices,
};

fn load<T>(at: String, events: &'static [EntityType]) -> Reading<T>
where
    T: Clone + DeserializeOwned + PartialEq + Send + Sync + 'static,
{
    let events_for = live::using();
    reading(move || {
        for what in events {
            events_for.follow(what.clone());
        }
        let at = at.clone();
        async move { api::get(&at).await }
    })
}

pub(super) fn show<T: Clone + Send + Sync + 'static>(
    read: Reading<T>,
    render: impl Fn(T) -> AnyView + Send + 'static,
) -> impl IntoView {
    move || match read.get() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| read.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(data) => render(data),
    }
}

pub(super) fn rows<T: Send + 'static, V: IntoView + 'static>(
    items: Vec<T>,
    draw: impl Fn(T) -> V + Send + 'static,
) -> AnyView {
    if items.is_empty() {
        return view! { <Empty title=tr!("front.catalog.empty") /> }.into_any();
    }
    view! {<Rows>{items.into_iter().map(draw).collect_view()}</Rows>}.into_any()
}

fn refresh<T: Clone + Send + Sync + 'static>(read: Reading<T>) -> impl IntoView {
    view! { <button class="vw-bouton" type="button" on:click=move |_| read.again()>{tr!("front.chat.refresh")}</button> }
}

#[component]
pub fn Trajectory() -> impl IntoView {
    let here = Here::using();
    let plans = listed::<PlanSeen>("/api/plans", 50, EntityType::Plan, Vec::new);
    let done = how_far("plan", move || plans.ids());
    let show = move || match plans.state.get() {
        Answer::Waiting => view! {<RowsToCome rows=5 />}.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| plans.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(pages) => {
            let mut plans = pages.items;
            plans.sort_by_key(|p| std::cmp::Reverse((p.created_at, p.id)));
            rows(plans, move |plan| {
                let id = plan.id;
                let when = plan.created_at.timestamp_millis();
                view! {
                    <Row title=plan.title href=here.one(Concept::Plans,id) says=plan.status.word()
                        trailing=ViewFnOnce::from(move ||view!{ <RelativeTime ms=when /> })
                        facts=ViewFnOnce::from(move ||view!{ <Done of=of_it(done,id) /> }) />
                }
            })
        }
    };
    view! {<Page title=Concept::Trajectory.name()>{show}<More list=plans /></Page>}
}

const RUNS: usize = 50;
#[component]
pub fn Automation() -> impl IntoView {
    let here = Here::using();
    let offset = RwSignal::new(0usize);
    let live = live::using();
    let read = reading(move || {
        live.follow(EntityType::Plan);
        live.follow(EntityType::Runner);
        let start = offset.get();
        let at = format!(
            "/api/runs?workspace_slug={}&limit={}&offset={start}",
            encoded(&here.slug.read()),
            RUNS + 1
        );
        async move { Ok((start, api::get::<Vec<op::Run>>(&at).await?)) }
    });
    let results = show(read, move |(start, mut runs)| {
        let more = runs.len() > RUNS;
        runs.truncate(RUNS);
        let list = run_rows(here, runs);
        view!{
            {list}
            <button type="button" class="vw-bouton" disabled=start==0 on:click=move |_| offset.set(start.saturating_sub(RUNS))>{tr!("front.ops.previous")}</button>
            <button type="button" class="vw-bouton" disabled=!more on:click=move |_| offset.set(start+RUNS)>{tr!("front.ops.next")}</button>
        }.into_any()
    });
    view! { <Page title=Concept::Automation.name() action=ViewFnOnce::from(move ||refresh(read))>{results}</Page> }
}

#[component]
pub fn Code() -> impl IntoView {
    let here = Here::using();
    let query = use_query_map().get_untracked();
    let terms = query
        .get("q")
        .or_else(|| query.get("file"))
        .unwrap_or_default();
    let typed = RwSignal::new(terms.clone());
    let q = RwSignal::new(terms);
    settle(typed, q);
    keep([("q", q)]);
    let live = live::using();
    let matches = reading(move || {
        live.follow(EntityType::Project);
        let words = q.get();
        let at = with_query(
            "/api/code/search",
            &[
                ("workspace_slug", Some(&here.slug.read())),
                ("q", Some(words.trim())),
                ("limit", Some("100")),
            ],
        );
        async move {
            if words.trim().is_empty() {
                return Ok(None);
            }
            Ok(Some((words, api::get::<op::CodeMatches>(&at).await?)))
        }
    });
    let results = show(matches, move |found| {
        let Some((words, result)) = found else {
            return ().into_any();
        };
        // A failed new search can leave the last successful reading available.
        // Never label that previous answer as a match for the new query.
        if words != q.get() {
            return view! {<RowsToCome rows=3 />}.into_any();
        }
        rows(result.hits, move |hit| {
            let file = hit.document;
            let info = format!("{} · {}", file.project_slug, file.language);
            let symbols = if file.signatures.is_empty() {
                file.symbols
            } else {
                file.signatures
            };
            view! {<Row title=file.path says=info facts=ViewFnOnce::from(move ||view!{
                <code>{symbols.join(" · ")}</code>
            }) />}
        })
    });
    view! {<Page title=Concept::Code.name()>
        <Search words=typed hint=tr!("front.catalog.entity") />
        {results}
    </Page>}
}

fn counts(files: usize, functions: usize) -> String {
    format!(
        "{} {} · {} {}",
        files,
        tr!("front.projects.files"),
        functions,
        tr!("front.ops.functions")
    )
}

#[component]
pub fn Architecture() -> impl IntoView {
    let here = Here::using();
    let live = live::using();
    let read = reading(move || {
        live.follow(EntityType::Project);
        let at = format!(
            "/api/code/architecture?workspace_slug={}",
            encoded(&here.slug.read())
        );
        async move { api::get::<op::Architecture>(&at).await }
    });
    let body = show(read, move |result| {
        let languages = rows(
            result.languages,
            |it| view! { <Row title=it.language says=counts(it.file_count,it.function_count) /> },
        );
        let modules = rows(
            result.modules,
            |it| view! { <Row title=it.path says=counts(it.files,it.functions) /> },
        );
        let orphans = rows(result.orphan_files, move |file| {
            let at = format!(
                "{}?file={}",
                Concept::Code.at(&here.slug.read()),
                encoded(&file)
            );
            view! { <Row title=file href=at /> }
        });
        view!{
           <Section title=tr!("front.projects.files") count=Signal::stored(Some(result.total_files))>{languages}</Section>
           <Section title=tr!("front.ops.modules")>{modules}</Section>
           <Section title=tr!("intelDashboard.attention.orphansTerm") count=Signal::stored(Some(result.total_orphan_files))>{orphans}</Section>
        }.into_any()
    });
    view! { <Page title=Concept::Architecture.name() action=ViewFnOnce::from(move ||refresh(read))>{body}</Page> }
}

/// For a bookmarked project, neither an unknown slug nor an empty workspace
/// may turn a scoped operation into an operation on the first project.
fn scope(all: &[ProjectSeen], wanted: &str) -> Option<ProjectSeen> {
    if wanted.is_empty() {
        all.first()
    } else {
        all.iter().find(|it| it.slug == wanted)
    }
    .cloned()
}

fn project_page(page: Concept, render: fn(ProjectSeen) -> AnyView) -> impl IntoView {
    let here = Here::using();
    let picked = RwSignal::new(
        use_query_map()
            .get_untracked()
            .get("project")
            .unwrap_or_default(),
    );
    keep([("project", picked)]);
    let body = show(here.projects, move |mut all| {
        if page == Concept::Deployments {
            all.retain(|p| p.profile == ProjectProfile::Software);
        }
        if all.is_empty() {
            return view! { <Empty title=tr!("projects.list.emptyTitle") /> }.into_any();
        }
        let choices = all
            .iter()
            .map(|p| Choice::new(&p.slug, &p.name))
            .collect::<Vec<_>>();
        let current = scope(&all, &picked.get_untracked());
        if let Some(first) = current.filter(|_| picked.get_untracked().is_empty()) {
            picked.set(first.slug);
        }
        let content = move || match scope(&all, &picked.get()) {
            Some(project) => render(project),
            None => view! { <Empty title=tr!("front.catalog.unavailable") /> }.into_any(),
        };
        view! {
            <Select choices=choices value=picked label=tr!("forms.field.project") titled=true />
            {content}
        }
        .into_any()
    });
    view! { <Page title=page.name()>{body}</Page> }
}

mod records;

#[component]
pub fn Deployments() -> impl IntoView {
    project_page(Concept::Deployments, |p| records::matrix(p.id))
}

fn on(enabled: bool) -> String {
    if enabled {
        tr!("front.ops.enabled")
    } else {
        tr!("front.ops.disabled")
    }
}

/// Re-read the server after a command. Do not infer success from the click.
fn switch<T: Clone + Send + Sync + 'static>(
    read: Reading<T>,
    base: String,
    enabled: bool,
) -> impl IntoView {
    let busy = RwSignal::new(false);
    let notices = use_notices();
    let action = if enabled { "disable" } else { "enable" };
    let label = if enabled {
        tr!("front.ops.disable")
    } else {
        tr!("front.ops.enable")
    };
    let clicked = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        let at = format!("{base}/{action}");
        leptos::task::spawn_local(async move {
            let result = api::change(Method::POST, &at, None::<&()>).await;
            if busy.is_disposed() {
                return;
            }
            busy.set(false);
            if let Err(why) = result {
                notices.failed(why.said());
            }
            read.again();
        });
    };
    view! { <button class="vw-bouton" type="button" disabled=busy on:click=clicked>{label}</button> }
}

#[component]
pub fn Triggers() -> impl IntoView {
    project_page(Concept::Triggers, |p| {
        let at = format!("/api/event-triggers?project_id={}", p.id);
        let read = load::<Vec<op::Trigger>>(at, &[EntityType::Trigger]);
        let body = show(read, move |mut items| {
            items.retain(|t| t.project_scope.is_none_or(|id| id == p.id));
            rows(items, move |t| {
                let global = t.project_scope.is_none();
                let who = t.entity_type_pattern.as_deref().unwrap_or("*");
                let when = t.action_pattern.as_deref().unwrap_or("*");
                let info = format!("{} · {who} / {when} · {} s", on(t.enabled), t.cooldown_secs);
                let action = (!global)
                    .then(|| switch(read, format!("/api/event-triggers/{}", t.id), t.enabled));
                view! { <Row title=t.name says=info facts=ViewFnOnce::from(move ||view!{
                    {global.then(||tr!("front.ops.global"))} {action}
                }) /> }
            })
        });
        let here = Here::using();
        view! {
            <a class="vw-bouton" href=move || Concept::Triggers.manage_at(&here.slug.read())>{tr!("front.catalog.manage")}</a>
            {refresh(read)} {body}
        }.into_any()
    })
}

#[component]
pub fn Sharing() -> impl IntoView {
    project_page(Concept::Sharing, |p| {
        let at = format!("/api/projects/{}/sharing", encoded(&p.slug));
        let read = load::<op::Sharing>(at, &[EntityType::Project]);
        let body = show(read, move |sharing| {
            let status = format!("{} · {}", on(sharing.enabled), sharing.policy.mode);
            let name = p.name.clone();
            view! { <Rows><Row title=name says=status /></Rows> }.into_any()
        });
        view! {{refresh(read)} {body}}.into_any()
    })
}

#[component]
pub fn NeuralRouting() -> impl IntoView {
    let read = load::<op::Routing>("/api/neural-routing/status".into(), &[EntityType::Project]);
    let body = show(read, move |config| {
        let enabled = config.enabled;
        let status = format!("{} · {}", config.mode, on(enabled));
        view! {<Rows>
            <Row title=status says=tr!("front.ops.global") facts=ViewFnOnce::from(move ||view!{
                {config.cpu_guard_paused.then(||tr!("front.ops.paused"))}
                {switch(read,"/api/neural-routing".into(),enabled)}
            }) />
            <Row title=tr!("front.ops.collecting") says=on(config.collecting) />
        </Rows>}
        .into_any()
    });
    view! { <Page title=Concept::NeuralRouting.name() action=ViewFnOnce::from(move ||refresh(read))>{body}
        {super::settings::administrator().then(move ||view!{<search_settings::RouterSettings status=read />})}
    </Page> }
}

#[component]
pub fn McpFederation() -> impl IntoView {
    let read =
        load::<Vec<op::Server>>("/api/mcp-federation/servers".into(), &[EntityType::Project]);
    let body = show(read, |all| {
        rows(all, |server| {
            let info = format!(
                "{} · {} · {} {}",
                server.transport_type,
                server.status,
                server.tool_count,
                tr!("front.ops.tools")
            );
            view! { <Row title=server.display_name says=info /> }
        })
    });
    view! { <Page title=Concept::McpFederation.name() says=tr!("front.ops.global") action=ViewFnOnce::from(move ||refresh(read))>{body}
        {super::settings::administrator().then(move ||view!{<federation::Connect read=read />})}
    </Page> }
}

mod backfill;
mod code_analysis;
mod federation;
mod run;
mod search_settings;
mod upkeep;

#[component]
pub fn Admin() -> impl IntoView {
    use super::project::{Sync, Watch};
    let here = Here::using();
    let list = show(here.projects, move |projects| {
        rows(projects, move |p| {
            let slug = StoredValue::new(p.slug.clone());
            let again = Callback::new(move |()| here.projects.again());
            let its = p.slug.clone();
            let href = Signal::derive(move || super::projects::page_of(&here.slug.read(), &its));
            view! { <Row title=p.name href=href facts=ViewFnOnce::from(move ||view!{
                {super::settings::administrator().then(||view!{<upkeep::Upkeep project=p.id />})}
                {(p.profile==ProjectProfile::Software).then(||view!{<Watch project=p.id /><Sync slug=slug directory_of=p.id on_done=again />
                    {super::settings::administrator().then(||view!{<code_analysis::CodeAnalysis slug=slug />})}})}
            }) /> }
        })
    });
    view! { <Page title=Concept::Admin.name()>
        <Section title=Concept::Projects.name()>{list}</Section>
        {backfill::job("Embeddings".into(),"embeddings")}
        {backfill::job(tr!("intelDashboard.stats.synapses"),"synapses")}
        {super::settings::administrator().then(||view!{<search_settings::SearchEngines />})}
    </Page> }
}

fn run_rows(here: Here, runs: Vec<op::Run>) -> AnyView {
    rows(runs, move |run| {
        let progress = format!(
            "{} · {}/{} · {} {}",
            run.status,
            run.completed_tasks.len(),
            run.total_tasks,
            run.failed_tasks.len(),
            tr!("ui.status.failed")
        );
        let when = run.started_at.timestamp_millis();
        let limits = run.limits.map(|limits| {
            let session = limits.session_max_tokens.map(|cap| view! {
                <span data-run-session-limit="">{tr!("front.runForm.tokens")}" "{cap}</span>
            });
            view! {
                <span data-run-usd-limit="">{tr!("front.catalogPolicy.runUsd")}" "{limits.budget.max_cost_usd}</span>
                " "{session}
            }
        });
        view! {
            <Row title=run.plan_title href=here.one(Concept::Plans,run.plan_id) says=run.current_task_title.unwrap_or_default()
            trailing=ViewFnOnce::from(move ||view!{ <RelativeTime ms=when /> })
            facts=ViewFnOnce::from(move ||view!{
                <span data-run-id=run.run_id.to_string()>{progress}" "{limits}</span>
            }) />
        }
    })
}

#[component]
pub fn Runner() -> impl IntoView {
    let here = Here::using();
    let id = super::one::named_here();
    let live = live::using();
    // A live update can replace the rows while the POST is still in flight.
    let sending = RwSignal::new(false);
    let read = reading(move || {
        live.follow(EntityType::Plan);
        live.follow(EntityType::Runner);
        live.follow(EntityType::Task);
        let wanted = id.get();
        async move {
            let whole =
                match api::get::<PlanWhole>(&format!("/api/plans/{}", encoded(&wanted))).await {
                    Ok(whole) => whole,
                    Err(why) if why.is_not_there() => return Ok(None),
                    Err(why) => return Err(why),
                };
            let plan = &whole.plan;
            if wanted.parse::<uuid::Uuid>().ok() != Some(plan.id) {
                return Err(api::Failure::Inconsistent);
            }
            let at = format!("/api/plans/{}/runs?limit=200", plan.id);
            let mut runs = api::get::<Vec<op::Run>>(&at).await?;
            if runs.iter().any(|it| it.plan_id != plan.id) {
                return Err(api::Failure::Inconsistent);
            }
            for run in &mut runs {
                run.plan_title.clone_from(&plan.title);
            }
            Ok(Some((wanted, whole, runs)))
        }
    });
    let reload = Callback::new(move |()| read.again());
    let body = show(read, move |answer| {
        let Some((wanted, whole, runs)) = answer else {
            return view! {<Empty title=tr!("planDetail.loadFailed") />}.into_any();
        };
        if id.get() != wanted {
            return view! {<RowsToCome rows=2 />}.into_any();
        }
        let href = Concept::Plans.one_at(&here.slug.read(), &wanted);
        let title = whole.plan.title.clone();
        let start = (whole.plan.status == po_contract::plans::PlanStatus::Approved
            && !whole.tasks.is_empty())
        .then(move || {
            view! {
                <run::Start whole=whole sending=sending refresh=reload />
            }
        });
        let history = run_rows(here, runs);
        view! { <a class="po-parent" href=href>{title}</a>{start}{history} }.into_any()
    });
    view! { <Page title=Concept::Automation.name() action=ViewFnOnce::from(move ||refresh(read))>{body}</Page> }
}
