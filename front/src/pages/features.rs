//! Feature graphs. Each list request belongs to one project of the current workspace.
use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::events::EntityType;
use serde_json::Value;
use uuid::Uuid;

mod wire;
use wire::{AT, Build, Detail, Graph, Invalid, KINDS, List, ROLES, Request, Statistics};

use super::notes::with_all;
use crate::api;
use crate::live;
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Action, Choice, Field, Form, Page, Row, RowMenu, Rows, RowsToCome, Select, Sheet, TextArea,
    TryAgain, icon, use_notices,
};

fn kind_name(kind: &str) -> String {
    match kind.to_ascii_lowercase().as_str() {
        "function" => tr!("forms.entityType.function"),
        "file" => tr!("forms.entityType.file"),
        "struct" => tr!("front.featureForm.struct"),
        "trait" => tr!("front.featureForm.trait"),
        "enum" => tr!("front.featureForm.enum"),
        _ => kind.to_string(),
    }
}

fn role_name(role: &str) -> String {
    match role {
        "entry_point" => tr!("front.featureForm.entry_point"),
        "core_logic" => tr!("front.featureForm.core_logic"),
        "data_model" => tr!("front.featureForm.data_model"),
        "trait_contract" => tr!("front.featureForm.trait_contract"),
        "api_surface" => tr!("front.featureForm.api_surface"),
        "support" => tr!("front.featureForm.support"),
        _ => role.to_string(),
    }
}

#[derive(Clone)]
enum Goal {
    Create,
    Build,
    Add(Graph),
}

#[component]
pub fn Features() -> impl IntoView {
    let here = Here::using();
    let scope = RwSignal::new(String::new());
    let open = RwSignal::new(false);
    let goal = RwSignal::new(Goal::Create);
    let shown = RwSignal::new(None::<Detail>);
    let reload = Trigger::new();
    let start = Callback::new(move |what| {
        shown.set(None);
        goal.set(what);
        open.set(true);
    });
    let selected = move || {
        let project = scope.get_untracked();
        if !project.is_empty() {
            return project;
        }
        here.projects
            .ready()
            .and_then(|list| list.first().map(|p| p.id.to_string()))
            .unwrap_or_default()
    };
    let filter = Signal::derive(move || {
        let projects = here.projects.ready().unwrap_or_default().into_iter();
        with_all(
            tr!("siteKnowledge.shared.allProjects"),
            projects.map(|p| Choice::new(p.id.to_string(), p.name)),
        )
    });
    let content = move || match here.projects.get() {
        Answer::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Answer::Failed(why) => view! { <TryAgain title=tr!("ui.errorState.title") why=why
        again=Callback::new(move |()| here.projects.again()) /> }
        .into_any(),
        Answer::Ready(projects) => {
            let at = scope.get();
            let ids = projects
                .into_iter()
                .map(|p| p.id)
                .filter(|id| at.is_empty() || id.to_string() == at)
                .collect::<Vec<_>>();
            view! { <Graphs ids=ids reload=reload start=start shown=shown /> }.into_any()
        }
    };
    let saved = Callback::new(move |(project, detail): (Uuid, Option<Detail>)| {
        let at = scope.get_untracked();
        if !at.is_empty() && at != project.to_string() {
            scope.set(project.to_string());
        } else {
            reload.notify();
        }
        shown.set(detail);
    });
    view! {
        <Page title=tr!("nav.concepts.featureGraphs") says=tr!("front.featureForm.description")
            action=ViewFnOnce::from(move || view! {
                <div class="po-thing-does">
                    <button type="button" class="vw-bouton" on:click=move |_| start.run(Goal::Build)>
                        {tr!("front.featureForm.autoBuild")}
                    </button>
                    <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| start.run(Goal::Create)>
                        {icon(lu::LuPlus)}{tr!("front.featureForm.newGraph")}
                    </button>
                </div>
            })
            under=ViewFnOnce::from(move || view! {
                <Select label=tr!("forms.field.project") choices=filter value=scope titled=true />
            })>
            {content}
        </Page>
        <Show when=move || open.get()>
            <Editor open=open goal=goal.get_untracked() project=selected() saved=saved />
        </Show>
        {move || shown.get().map(|detail| view! {
            <Contents detail=detail close=Callback::new(move |()| shown.set(None)) start=start />
        })}
    }
}

#[component]
fn Graphs(
    ids: Vec<Uuid>,
    reload: Trigger,
    start: Callback<Goal>,
    shown: RwSignal<Option<Detail>>,
) -> impl IntoView {
    let (here, notices, live) = (Here::using(), use_notices(), live::using());
    let list = reading(move || {
        live.follow(EntityType::FeatureGraph);
        reload.track();
        let projects = ids.clone();
        async move {
            let mut rows = vec![];
            for id in projects {
                let at = format!("{AT}?project_id={id}");
                let list: List = api::get(&at).await?;
                if list.count != list.feature_graphs.len()
                    || list.feature_graphs.iter().any(|g| g.project_id != id)
                {
                    return Err(api::Failure::Unreadable { what: at });
                }
                rows.extend(list.feature_graphs);
            }
            Ok(rows)
        }
    });
    let row = move |it: Graph| {
        let (id, project, name) = (it.id, it.project_id, it.name.clone());
        let project_name = here.project_named(&project.to_string()).unwrap_or_default();
        let mut words = vec![project_name];
        if let Some(text) = &it.description {
            words.push(text.clone());
        }
        let show = move || {
            leptos::task::spawn_local(async move {
                match api::get::<Detail>(&format!("{AT}/{id}")).await {
                    Ok(detail) if detail.graph.id == id && detail.graph.project_id == project => {
                        shown.try_set(Some(detail));
                    }
                    Ok(_) => notices.failed(tr!("front.featureForm.loadFailed")),
                    Err(why) => notices.failed(why.said()),
                }
            });
        };
        let actions = vec![
            Action::new(tr!("front.featureForm.entities"), lu::LuList, show),
            Action::new(tr!("front.featureForm.addEntity"), lu::LuPlus, move || {
                start.run(Goal::Add(it.clone()))
            }),
        ];
        view! { <Row title=name.clone() says=words.join(" · ")
        menu=ViewFnOnce::from(move || view! { <RowMenu of=name actions=actions /> }) /> }
    };
    move || match list.get() {
        Answer::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Answer::Failed(why) => view! { <TryAgain title=tr!("front.featureForm.loadFailed") why=why
        again=Callback::new(move |()| list.again()) /> }
        .into_any(),
        Answer::Ready(items) if items.is_empty() => {
            view! { <p class="po-hint">{tr!("front.featureForm.emptyTitle")}</p> }.into_any()
        }
        Answer::Ready(items) => {
            view! { <Rows>{items.into_iter().map(row).collect_view()}</Rows> }.into_any()
        }
    }
}

#[component]
fn Contents(detail: Detail, close: Callback<()>, start: Callback<Goal>) -> impl IntoView {
    let title = detail.graph.name.clone();
    let add = move |_| start.run(Goal::Add(detail.graph.clone()));
    let empty = detail.entities.is_empty();
    let rows = detail
        .entities
        .into_iter()
        .map(|entity| {
            let mut facts = vec![kind_name(&entity.entity_type)];
            if let Some(role) = entity.role {
                facts.push(role_name(&role));
            }
            view! { <Row title=entity.entity_id says=facts.join(" · ") /> }
        })
        .collect_view();
    view! {
        <Sheet title=title on_close=close actions=move || view! {
            <button type="button" class="vw-bouton" on:click=move |_| close.run(())>{tr!("ui.close")}</button>
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=add>{tr!("front.featureForm.addEntity")}</button>
        }>
            <div class="po-form">
                {empty.then(|| view! { <p class="po-hint">{tr!("front.featureForm.noEntities")}</p> })}
                <Rows label=tr!("front.featureForm.entities")>{rows}</Rows>
            </div>
        </Sheet>
    }
}

async fn check(sent: &Request, response: &Value) -> Result<Detail, String> {
    let unverified = || tr!("front.featureForm.unverified");
    let id = sent.graph_id(response).ok_or_else(unverified)?;
    let path = format!("{AT}/{id}");
    let failed = |why: api::Failure| format!("{} {}", unverified(), why.said());
    let read = api::get::<Detail>(&path).await.map_err(failed)?;
    let stats = api::get::<Statistics>(&format!("{path}/statistics"))
        .await
        .map_err(failed)?;
    sent.verified(response, &read, &stats)
        .then_some(read)
        .ok_or_else(unverified)
}

#[component]
fn Editor(
    open: RwSignal<bool>,
    goal: Goal,
    project: String,
    saved: Callback<(Uuid, Option<Detail>)>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let (heading, label, automatic, target) = match goal {
        Goal::Create => (
            tr!("front.featureForm.newTitle"),
            tr!("ui.create"),
            false,
            None,
        ),
        Goal::Build => (
            tr!("front.featureForm.autoBuildTitle"),
            tr!("front.featureForm.build"),
            true,
            None,
        ),
        Goal::Add(graph) => (
            tr!("front.featureForm.addEntity"),
            tr!("front.featureForm.addEntity"),
            false,
            Some(graph),
        ),
    };
    let adding = target.is_some();
    let project = RwSignal::new(project);
    let projects = Signal::derive(move || {
        let known = here.projects.ready().unwrap_or_default().into_iter();
        known
            .map(|it| Choice::new(it.id.to_string(), it.name))
            .collect::<Vec<_>>()
    });
    let name = RwSignal::new(String::new());
    let description = RwSignal::new(String::new());
    let entry = RwSignal::new(String::new());
    let depth = RwSignal::new("2".to_string());
    let depths: Vec<_> = (1..=5)
        .map(|d| Choice::new(d.to_string(), d.to_string()))
        .collect();
    let included = [true, true, false, false].map(RwSignal::new);
    let relations = [
        tr!("front.featureForm.calls"),
        tr!("front.featureForm.imports"),
        tr!("front.featureForm.extends"),
        tr!("front.featureForm.implements"),
    ];
    let community = RwSignal::new(true);
    let kind = RwSignal::new("function".to_string());
    let kinds: Vec<_> = KINDS.map(|it| Choice::new(it, kind_name(it))).into();
    let role = RwSignal::new(String::new());
    let roles = with_all(
        tr!("front.featureForm.autoDetect"),
        ROLES.map(|it| Choice::new(it, role_name(it))),
    );
    let entity = RwSignal::new(String::new());
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let submit = move || {
        error.set(None);
        let sent = if let Some(graph) = &target {
            wire::add(
                graph,
                &kind.read_untracked(),
                &entity.read_untracked(),
                &role.read_untracked(),
            )
        } else {
            let selected = project.get_untracked();
            let project_id = match selected.parse::<Uuid>() {
                Ok(id) if here.project_named(&selected).is_some() => id,
                _ => return error.set(Some(tr!("front.featureForm.projectRequired"))),
            };
            let (entry, depth) = (entry.get_untracked(), depth.get_untracked());
            let how = automatic.then(|| Build {
                entry: &entry,
                depth: &depth,
                included: included.map(|it| it.get_untracked()),
                community: community.get_untracked(),
            });
            wire::create(
                project_id,
                &name.read_untracked(),
                &description.read_untracked(),
                how,
            )
        };
        let sent = match sent {
            Ok(sent) => sent,
            Err(why) => {
                return error.set(Some(match why {
                    Invalid::Name => tr!("forms.error.name"),
                    Invalid::Entry => tr!("front.featureForm.entryRequired"),
                    Invalid::Depth => tr!("forms.error.required"),
                    Invalid::Entity => tr!("front.featureForm.entityIdRequired"),
                }));
            }
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let answer = api::write::<Value>(Method::POST, &sent.path, &sent.body).await;
            let response = match answer {
                Err(why) => {
                    error.try_set(Some(why.said()));
                    busy.try_set(false);
                    return;
                }
                Ok(now) => now,
            };
            // An acknowledged POST is not retried on a failed or inconsistent read.
            let checked = check(&sent, &response).await;
            let detail = match checked {
                Ok(detail) => {
                    notices.done(if adding {
                        tr!("front.featureForm.entityAdded")
                    } else {
                        tr!("front.featureForm.created")
                    });
                    Some(detail)
                }
                Err(why) => {
                    notices.failed(why);
                    None
                }
            };
            saved.try_run((sent.project, detail));
            open.try_set(false);
        });
    };
    view! {
        <Form title=heading save=label open=open busy=busy on_save=submit>
            {(!adding).then(|| view! {
                <Select label=tr!("forms.field.project") choices=projects value=project titled=true />
                <Field label=tr!("forms.field.name") value=name autofocus=true />
                <TextArea label=tr!("forms.field.description") value=description />
            })}
            {automatic.then(|| view! {
                <Field label=tr!("front.featureForm.entryFunction") hint="handle_request" value=entry />
                <Select label=tr!("front.featureForm.depth") value=depth choices=depths titled=true />
                <h3>{tr!("front.featureForm.relations")}</h3>
                <div class="po-form-pair">
                    {relations.into_iter().zip(included).map(|(text, checked)| view! {
                        <label class="po-sheet-text"><input type="checkbox" prop:checked=checked
                            on:change=move |ev| checked.set(event_target_checked(&ev)) />{text}</label>
                    }).collect_view()}
                </div>
                <label class="po-sheet-text"><input type="checkbox" prop:checked=community
                    on:change=move |ev| community.set(event_target_checked(&ev)) />{tr!("front.featureForm.community")}</label>
            })}
            {adding.then(|| view! {
                <Select label=tr!("front.featureForm.entityType") value=kind choices=kinds titled=true />
                {move || {
                    let label = if kind.read().as_str()=="file" { tr!("front.featureForm.filePath") } else { tr!("front.featureForm.symbolName") };
                    view! { <Field label=label value=entity autofocus=true /> }
                }}
                <Select label=tr!("front.featureForm.role") value=role choices=roles titled=true />
            })}
            {move || error.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}
