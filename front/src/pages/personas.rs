//! Personas for one workspace project, or those shared across projects.
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::events::EntityType;
use serde::Deserialize;
use uuid::Uuid;

mod wire;
use wire::{Edited, Kind, Links, Persona, Problem};

use super::notes::with_all;
use crate::api;
use crate::live;
use crate::reading::{Answer, reading};
use crate::shell::{Here, all_of};
use crate::tr;
use crate::ui::{
    Action, Choice, Field, Form, Page, Row, RowMenu, Rows, RowsToCome, Select, Sheet, TextArea,
    TryAgain, icon, use_notices,
};

fn projects(here: Here, first: String) -> Signal<Vec<Choice>> {
    Signal::derive(move || {
        let known = here.projects.ready().unwrap_or_default().into_iter();
        with_all(
            first.clone(),
            known.map(|it| Choice::new(it.id.to_string(), it.name)),
        )
    })
}

#[component]
pub fn Personas() -> impl IntoView {
    let here = Here::using();
    let scope = RwSignal::new(String::new());
    let open = RwSignal::new(false);
    let initial = RwSignal::new(None::<Persona>);
    let links = RwSignal::new(None::<(Uuid, String)>);
    let reload = Trigger::new();
    let write = Callback::new(move |it| {
        initial.set(it);
        open.set(true);
    });
    let saved = Callback::new(move |project: Option<Uuid>| {
        let next = project.map(|id| id.to_string()).unwrap_or_default();
        if next == scope.get_untracked() {
            reload.notify();
        } else {
            scope.set(next);
        }
    });
    view! {
        <Page title=tr!("nav.concepts.personas")
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| write.run(None)>
                    {icon(lu::LuPlus)}{tr!("front.personaForm.new")}
                </button>
            })
            under=ViewFnOnce::from(move || view! {
                <Select label=tr!("forms.field.project") choices=projects(here, tr!("forms.globalProject")) value=scope titled=true />
                {move || if let Answer::Failed(why) = here.projects.get() {
                    Some(view! { <TryAgain title=tr!("ui.errorState.title") why=why again=Callback::new(move |()| here.projects.again()) /> })
                } else { None }}
            })>
            // A failed request in another scope must never leave the old project's rows actionable.
            {move || view! { <People project=scope.get() reload=reload write=write links=links /> }}
        </Page>
        <Show when=move || open.get()>
            <Editor open=open initial=initial.get_untracked() project=scope.get_untracked() saved=saved />
        </Show>
        {move || links.get().map(|(id, name)| view! {
            <Knowledge id=id name=name close=Callback::new(move |()| links.set(None)) />
        })}
    }
}

#[component]
fn People(
    project: String,
    reload: Trigger,
    write: Callback<Option<Persona>>,
    links: RwSignal<Option<(Uuid, String)>>,
) -> impl IntoView {
    let live = live::using();
    let people = reading(move || {
        live.follow(EntityType::Persona);
        reload.track();
        let project = project.clone();
        async move {
            if project.is_empty() {
                api::get::<Vec<Persona>>("/api/personas/global").await
            } else {
                all_of("/api/personas", &[("project_id", Some(&project))]).await
            }
        }
    });
    let row = move |it: Persona| {
        let (id, name, description) = (it.id, it.name.clone(), it.description.clone());
        let title = name.clone();
        let actions = vec![
            Action::new(tr!("siteKnowledge.shared.edit"), lu::LuPencil, move || {
                write.run(Some(it.clone()))
            }),
            Action::new(tr!("front.personaForm.links"), lu::LuLink2, move || {
                links.set(Some((id, title.clone())))
            }),
        ];
        view! { <Row title=name.clone() says=description
        menu=ViewFnOnce::from(move || view! { <RowMenu of=name actions=actions /> }) /> }
    };
    move || match people.get() {
        Answer::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Answer::Failed(why) => view! { <TryAgain title=tr!("ui.errorState.title") why=why
        again=Callback::new(move |()| people.again()) /> }
        .into_any(),
        Answer::Ready(all) if all.is_empty() => {
            view! { <p class="po-hint">{tr!("front.personaForm.empty")}</p> }.into_any()
        }
        Answer::Ready(all) => {
            view! { <Rows>{all.into_iter().map(row).collect_view()}</Rows> }.into_any()
        }
    }
}

#[component]
fn Knowledge(id: Uuid, name: String, close: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let load =
        move || async move { api::get::<Links>(&format!("/api/personas/{id}/subgraph")).await };
    let known = reading(load);
    let busy = RwSignal::new(false);
    let remove = move |kind: Kind, code: String| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        let sent = kind.remove(id, &code);
        leptos::task::spawn_local(async move {
            let removed = api::change(sent.method, &sent.path, Some(&sent.body)).await;
            let checked = match removed {
                Ok(()) => load().await,
                Err(why) => Err(why),
            };
            if busy.try_get_untracked().is_none() {
                return;
            }
            busy.set(false);
            match checked {
                Ok(graph) => {
                    let still_here = kind.all(&graph).iter().any(|it| it.entity_id == code);
                    known.amend(|it| *it = graph);
                    if still_here {
                        notices.failed(tr!("front.personaForm.notVerified"));
                    } else {
                        notices.done(tr!("front.personaForm.unlinked"));
                    }
                }
                Err(why) => {
                    notices.failed(why.said());
                    known.again();
                }
            }
        });
    };
    let group = move |kind: Kind, graph: &Links| {
        let what = match kind {
            Kind::File => tr!("forms.entityType.file"),
            Kind::Function => tr!("forms.entityType.function"),
        };
        let row = move |code: String| {
            let name = code.clone();
            let action = Action::new(tr!("front.personaForm.unlink"), lu::LuLink2, move || {
                remove(kind, name.clone())
            })
            .once_sure(tr!("front.personaForm.confirm"), code.clone());
            view! { <Row title=code.clone()
            menu=ViewFnOnce::from(move || view! { <RowMenu of=code actions=vec![action] /> }) /> }
        };
        let rows = kind
            .all(graph)
            .iter()
            .map(|it| row(it.entity_id.clone()))
            .collect_view();
        (!kind.all(graph).is_empty()).then(|| view! { <h3>{what}</h3><Rows>{rows}</Rows> })
    };
    let content = move || match known.get() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => view! { <TryAgain title=tr!("ui.errorState.title") why=why
        again=Callback::new(move |()| known.again()) /> }
        .into_any(),
        Answer::Ready(it) if it.files.is_empty() && it.functions.is_empty() => {
            view! { <p class="po-hint">{tr!("front.personaForm.noLinks")}</p> }.into_any()
        }
        Answer::Ready(it) => {
            view! { {group(Kind::File, &it)}{group(Kind::Function, &it)} }.into_any()
        }
    };
    view! {
        <Sheet title=name on_close=close actions=move || view! {
            <button type="button" class="vw-bouton" on:click=move |_| close.run(())>{tr!("ui.close")}</button>
        }>
            <div class="po-form" aria-busy=move || busy.get().to_string()>{content}</div>
        </Sheet>
    }
}

#[derive(Deserialize)]
struct Receipt {
    // POST /import also returns the existing persona when conflict_strategy is skip.
    #[serde(alias = "persona_id")]
    id: Uuid,
}

fn message(problem: Problem) -> String {
    match problem {
        Problem::Name => tr!("forms.error.name"),
        Problem::Required => tr!("forms.error.required"),
        Problem::Number => tr!("front.personaForm.number"),
        Problem::ClearNumber => tr!("front.personaForm.clear"),
        Problem::Package => tr!("front.personaForm.invalidPackage"),
    }
}

#[component]
fn Editor(
    open: RwSignal<bool>,
    initial: Option<Persona>,
    project: String,
    saved: Callback<Option<Uuid>>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let editing = initial.is_some();
    let (heading, label) = if editing {
        (
            tr!("front.personaForm.edit"),
            tr!("siteKnowledge.note.save"),
        )
    } else {
        (tr!("front.personaForm.new"), tr!("ui.create"))
    };
    let project = RwSignal::new(project);
    let mode = RwSignal::new("manual".to_string());
    let modes = vec![
        Choice::new("manual", tr!("front.personaForm.manual")),
        Choice::new("pattern", tr!("front.personaForm.pattern")),
        Choice::new("entry", tr!("front.personaForm.entry")),
        Choice::new("import", tr!("front.personaForm.import")),
    ];
    let import = move || mode.read().as_str() == "import";
    let entry = RwSignal::new(String::new());
    let pattern = RwSignal::new(String::new());
    let package = RwSignal::new(String::new());
    let replace = RwSignal::new(false);
    let depth = RwSignal::new("3".to_string());
    let fields = initial.as_ref().map(Edited::from).unwrap_or_default();
    let name = RwSignal::new(fields.name);
    let description = RwSignal::new(fields.description);
    let status = RwSignal::new(fields.status);
    let model = RwSignal::new(fields.model);
    let complexity = RwSignal::new(fields.complexity);
    let timeout = RwSignal::new(fields.timeout);
    let cost = RwSignal::new(fields.cost);
    let prompt = RwSignal::new(fields.prompt);
    let energy = RwSignal::new(fields.energy);
    let cohesion = RwSignal::new(fields.cohesion);
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let submit = move || {
        error.set(None);
        let project_id = match &initial {
            Some(it) => it.project_id,
            None => {
                let selected = project.get_untracked();
                match selected.parse::<Uuid>() {
                    Ok(id) if here.project_named(&selected).is_some() => Some(id),
                    _ => return error.set(Some(tr!("front.personaForm.choose"))),
                }
            }
        };
        let request = match &initial {
            Some(it) => Edited {
                name: name.get_untracked(),
                description: description.get_untracked(),
                status: status.get_untracked(),
                model: model.get_untracked(),
                complexity: complexity.get_untracked(),
                timeout: timeout.get_untracked(),
                cost: cost.get_untracked(),
                prompt: prompt.get_untracked(),
                energy: energy.get_untracked(),
                cohesion: cohesion.get_untracked(),
            }
            .update(it),
            None => {
                let how = mode.get_untracked();
                let source = match how.as_str() {
                    "import" => package,
                    "entry" => entry,
                    _ => pattern,
                };
                wire::create(
                    project_id.expect("selected project"),
                    &how,
                    &name.read_untracked(),
                    &description.read_untracked(),
                    &source.read_untracked(),
                    &depth.read_untracked(),
                    replace.get_untracked(),
                )
                .map(Some)
            }
        };
        let sent = match request {
            Err(why) => return error.set(Some(message(why))),
            Ok(None) => return open.set(false),
            Ok(Some(sent)) => sent,
        };
        let previous = initial.as_ref().map(|it| it.id);
        let importing = mode.get_untracked() == "import";
        busy.set(true);
        leptos::task::spawn_local(async move {
            let receipt = api::write::<Receipt>(sent.method, &sent.path, &sent.body).await;
            let id = match receipt {
                Err(why) => {
                    error.try_set(Some(why.said()));
                    busy.try_set(false);
                    return;
                }
                Ok(receipt) => receipt.id,
            };
            let checked = api::get::<Persona>(&format!("/api/personas/{id}")).await;
            let confirmed = checked.is_ok_and(|it| {
                it.id == id
                    && it.project_id == project_id
                    && previous.is_none_or(|before| before == it.id)
            });
            // An acknowledged POST must not be repeated because a subsequent read failed.
            saved.try_run(project_id);
            open.try_set(false);
            if !confirmed {
                notices.failed(tr!("front.personaForm.notVerified"));
            } else if importing {
                notices.done(tr!("front.personaForm.loaded"));
            } else {
                notices.done(tr!("front.personaForm.saved"));
            }
        });
    };
    view! {
        <Form title=heading save=label open=open busy=busy on_save=submit>
            {(!editing).then(|| view! {
                <Select label=tr!("forms.field.project") choices=projects(here, tr!("front.personaForm.choose")) value=project titled=true />
                <Select label=tr!("front.personaForm.mode") choices=modes value=mode titled=true />
            })}
            <Show when=move || !import()>
                <Field label=tr!("forms.field.name") value=name autofocus=true />
                <TextArea label=tr!("forms.field.description") value=description />
            </Show>
            <Show when=move || mode.read().as_str() == "pattern">
                <Field label=tr!("front.personaForm.pattern") value=pattern hint="src/*.rs" />
            </Show>
            <Show when=move || mode.read().as_str() == "entry">
                <Field label=tr!("front.personaForm.entry") value=entry />
                <Field label=tr!("front.personaForm.depth") value=depth kind="number" />
            </Show>
            <Show when=import>
                <TextArea label=tr!("front.personaForm.package") value=package rows=9 />
                <label class="po-sheet-text">
                    <input type="checkbox" prop:checked=replace on:change=move |ev| replace.set(event_target_checked(&ev)) />
                    {tr!("front.personaForm.replace")}
                </label>
            </Show>
            {editing.then(|| view! {
                <div class="po-form-pair">
                    <Select label=tr!("taskDetail.details.status") value=status titled=true choices=vec![
                        Choice::new("emerging", tr!("front.personaForm.emerging")),
                        Choice::new("active", tr!("ui.status.active")),
                        Choice::new("dormant", tr!("front.personaForm.dormant")),
                        Choice::new("archived", tr!("ui.status.archived")),
                    ] />
                    <Select label=tr!("front.personaForm.complexity") value=complexity titled=true choices=vec![
                        Choice::new("", tr!("forms.default")),
                        Choice::new("simple", tr!("front.personaForm.simple")),
                        Choice::new("complex", tr!("front.personaForm.complex")),
                        Choice::new("creative", tr!("front.personaForm.creative")),
                    ] />
                </div>
                <Field label=tr!("front.personaForm.model") value=model />
                <div class="po-form-pair">
                    <Field label=tr!("front.personaForm.timeout") value=timeout kind="number" />
                    <Field label=tr!("front.personaForm.cost") value=cost />
                    <Field label=tr!("front.personaForm.energy") value=energy />
                    <Field label=tr!("front.personaForm.cohesion") value=cohesion />
                </div>
                <TextArea label=tr!("front.personaForm.prompt") value=prompt rows=5 />
            })}
            {move || error.get().map(|what| view! { <p class="vw-champ-erreur" role="alert">{what}</p> })}
        </Form>
    }
}

impl crate::reading::Known for Persona {
    fn id(&self) -> Uuid {
        self.id
    }
}
