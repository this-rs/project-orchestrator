//! Compose protocols in one project. Simulation scores an existing protocol only.
mod wire;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::events::EntityType;
use serde::Deserialize;
use uuid::Uuid;

use super::notes::with_all;
use super::parts::AddButton;
use crate::api;
use crate::live;
use crate::reading::{Answer, reading};
use crate::shell::{Here, all_of};
use crate::tr;
use crate::ui::{
    Action, Choice, Field, Form, Page, Row, RowMenu, Rows, RowsToCome, Select, TextArea, TryAgain,
    icon, percent, use_notices,
};
use wire::{
    AT, Binding, COMPOSE, Compose, Created, Detail, Members, Protocol, SIMULATE, Simulate,
    Simulation, State, Transition, Vector,
};

#[component]
pub fn Protocols() -> impl IntoView {
    let here = Here::using();
    let scope = RwSignal::new(String::new());
    let composing = RwSignal::new(false);
    let projects = Signal::derive(move || {
        with_all(
            tr!("front.protocolForm.choose"),
            here.projects
                .ready()
                .unwrap_or_default()
                .into_iter()
                .map(|p| Choice::new(p.id.to_string(), p.name)),
        )
    });
    let content = move || {
        match here.projects.get(){
        Answer::Waiting=>view!{<RowsToCome rows=4 />}.into_any(),
        Answer::Failed(why)=>view!{<TryAgain title=tr!("ui.errorState.title") why=why again=Callback::new(move |()| here.projects.again()) />}.into_any(),
        Answer::Ready(projects)=>{
            let chosen=scope.get();
            let project=projects.into_iter().find(|p|p.id.to_string()==chosen);
            match project {
                Some(p)=>view!{<Catalog project=p.id composing=composing />}.into_any(),
                None=>view!{<p class="po-hint">{tr!("front.protocolForm.choose")}</p>}.into_any(),
            }
        }
    }
    };
    view! {
        <Page title=tr!("nav.concepts.protocols")
            action=ViewFnOnce::from(move ||view!{
                <button type="button" class="vw-bouton vw-bouton--primaire"
                    disabled=move ||here.project_named(&scope.get()).is_none()
                    on:click=move |_|composing.set(true)>
                    {icon(lu::LuPlus)}{tr!("front.protocolForm.compose")}
                </button>
            })
            under=ViewFnOnce::from(move ||view!{
                <Select label=tr!("forms.field.project") choices=projects value=scope titled=true />
            })>
            {content}
        </Page>
    }
}

#[component]
fn Catalog(project: Uuid, composing: RwSignal<bool>) -> impl IntoView {
    let live = live::using();
    let list = reading(move || {
        live.follow(EntityType::Protocol);
        async move {
            let id = project.to_string();
            let mut items = all_of::<Protocol>(AT, &[("project_id", Some(&id))]).await?;
            items.retain(|p| p.project_id.is_none_or(|id| id == project));
            Ok(items)
        }
    });
    let target = RwSignal::new(None::<Protocol>);
    let testing = RwSignal::new(false);
    let row = move |p: Protocol| {
        let name = p.name.clone();
        let about = if p.project_id.is_some() {
            p.description.clone()
        } else {
            format!("{} · {}", tr!("forms.globalProject"), p.description)
        };
        let actions = vec![Action::new(
            tr!("front.protocolForm.testActivation"),
            lu::LuList,
            move || {
                target.set(Some(p.clone()));
                testing.set(true);
            },
        )];
        view! { <Row title=name.clone() says=about menu=ViewFnOnce::from(move ||view!{
            <RowMenu of=name actions=actions />
        }) /> }
    };
    let rows = move || {
        match list.get(){
        Answer::Waiting=>view!{<RowsToCome rows=4 />}.into_any(),
        Answer::Failed(why)=>view!{<TryAgain title=tr!("ui.errorState.title") why=why again=Callback::new(move |()|list.again()) />}.into_any(),
        Answer::Ready(items) if items.is_empty()=>view!{<p class="po-hint">{tr!("front.protocolForm.saveFirstSimulate")}</p>}.into_any(),
        Answer::Ready(items)=>view!{<Rows>{items.into_iter().map(row).collect_view()}</Rows>}.into_any(),
    }
    };
    view! {
        {rows}
        <Show when=move ||composing.get()>
            <Composer project=project open=composing saved=Callback::new(move |()|list.again()) />
        </Show>
        <Show when=move ||testing.get()>
            {target.get_untracked().map(|protocol|view!{<TestActivation open=testing protocol=protocol />})}
        </Show>
    }
}

type Controls = [RwSignal<f64>; 5];

#[component]
fn Dimensions(fields: Controls) -> impl IntoView {
    let labels = [
        tr!("front.protocolForm.phase"),
        tr!("front.protocolForm.structure"),
        tr!("front.protocolForm.domain"),
        tr!("front.protocolForm.resource"),
        tr!("front.protocolForm.lifecycle"),
    ];
    labels
        .into_iter()
        .zip(fields)
        .map(|(label, value)| {
            view! {
                <label class="po-sheet-text">{label}
                    <input type="range" min="0" max="1" step="0.01"
                        prop:value=move ||value.get().to_string()
                        on:input=move |ev| {
                            if let Ok(v) = event_target_value(&ev).parse::<f64>() {
                                value.set(v)
                            }
                        } />
                    {move ||percent(value.get())}
                </label>
            }
        })
        .collect_view()
}

#[component]
fn TestActivation(open: RwSignal<bool>, protocol: Protocol) -> impl IntoView {
    let busy = RwSignal::new(false);
    let result = RwSignal::new(None::<Result<Simulation, String>>);
    let fields = protocol
        .relevance_vector
        .map(Vector::values)
        .unwrap_or([0.5; 5])
        .map(RwSignal::new);
    let submit = move || {
        let sent = Simulate {
            protocol_id: protocol.id,
            context: Vector::from_values(fields.map(|f| f.get_untracked())),
        };
        result.set(None);
        busy.set(true);
        leptos::task::spawn_local(async move {
            let reply = match api::write::<Simulation>(Method::POST, SIMULATE, &sent).await {
                Ok(answer) if answer.matches(&sent) => Ok(answer),
                Ok(_) => Err(tr!("front.protocolForm.simulationFailed")),
                Err(why) => Err(why.said()),
            };
            result.try_set(Some(reply));
            busy.try_set(false);
        });
    };
    view! {
        <Form title=protocol.name save=tr!("front.protocolForm.testActivation") open=open busy=busy on_save=submit>
            <Dimensions fields=fields />
            {move || {
                let current=Vector::from_values(fields.map(|f|f.get()));
                result.get().and_then(|reply|match reply{
                    Ok(reply) if reply.context_used.matches(current)=>{
                        let label=if reply.would_activate{tr!("front.protocolForm.wouldActivate")}else{tr!("front.protocolForm.wouldNotActivate")};
                        Some(view!{<p role="status"><strong>{label}" · "{percent(reply.score)}</strong>" "{reply.explanation}</p>}.into_any())
                    },
                    Ok(_)=>None,
                    Err(why)=>Some(view!{<p class="vw-champ-erreur" role="alert">{why}</p>}.into_any()),
                })
            }}
        </Form>
    }
}

// Rows keep local keys so that renaming a state keeps its transitions and notes attached.
#[derive(Clone, Copy)]
struct StateRow {
    key: usize,
    name: RwSignal<String>,
    kind: RwSignal<String>,
    description: RwSignal<String>,
    action: RwSignal<String>,
}
#[derive(Clone, Copy)]
struct EdgeRow {
    from: RwSignal<String>,
    to: RwSignal<String>,
    trigger: RwSignal<String>,
    guard: RwSignal<String>,
}
#[derive(Clone, Copy)]
struct LinkRow {
    note: RwSignal<String>,
    state: RwSignal<String>,
}
#[derive(Clone, PartialEq, Deserialize)]
struct Note {
    id: Uuid,
    project_id: Option<Uuid>,
    content: String,
}

fn empty() -> RwSignal<String> {
    RwSignal::new(String::new())
}
fn trimmed(field: RwSignal<String>) -> String {
    field.read_untracked().trim().to_string()
}
fn optional(field: RwSignal<String>) -> Option<String> {
    let s = trimmed(field);
    (!s.is_empty()).then_some(s)
}

async fn check(sent: &Compose, ack: &Created) -> Result<(), String> {
    let at = format!("{AT}/{}", ack.protocol_id);
    let saved: Detail = api::get(&at).await.map_err(|why| why.said())?;
    let at = format!("/api/skills/{}/members", ack.skill_id);
    let members: Members = api::get(&at).await.map_err(|why| why.said())?;
    sent.confirmed(ack, &saved, &members)
        .then_some(())
        .ok_or_else(|| tr!("front.protocolForm.unverified"))
}

#[component]
fn Composer(project: Uuid, open: RwSignal<bool>, saved: Callback<()>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let (name, description) = (empty(), empty());
    let category = RwSignal::new("business".to_string());
    let categories = vec![
        Choice::new("business", tr!("front.protocolForm.business")),
        Choice::new("system", tr!("front.protocolForm.system")),
    ];
    let enabled = RwSignal::new(false);
    let fields = [0.5; 5].map(RwSignal::new);
    let states = RwSignal::new(Vec::<StateRow>::new());
    let edges = RwSignal::new(Vec::<EdgeRow>::new());
    let links = RwSignal::new(Vec::<LinkRow>::new());
    let next = StoredValue::new(0usize);
    let add_state = move || {
        let key = next.get_value();
        next.set_value(key + 1);
        states.update(|rows| {
            let kind = match rows.len() {
                0 => "start",
                1 => "terminal",
                _ => "intermediate",
            };
            rows.push(StateRow {
                key,
                name: empty(),
                kind: RwSignal::new(kind.to_string()),
                description: empty(),
                action: empty(),
            });
        });
    };
    let state_choices = Signal::derive(move || {
        with_all(
            tr!("siteKnowledge.rfc.state"),
            states.get().into_iter().filter_map(|s| {
                let name = s.name.get();
                let name = name.trim();
                (!name.is_empty()).then(|| Choice::new(s.key.to_string(), name.to_string()))
            }),
        )
    });
    let add_edge = move || {
        edges.update(|rows| {
            rows.push(EdgeRow {
                from: empty(),
                to: empty(),
                trigger: empty(),
                guard: empty(),
            })
        })
    };
    let add_link = move || {
        links.update(|rows| {
            rows.push(LinkRow {
                note: empty(),
                state: empty(),
            })
        })
    };
    let notes = reading(move || async move {
        let id = project.to_string();
        let mut items = all_of::<Note>("/api/notes", &[("project_id", Some(&id))]).await?;
        items.retain(|note| note.project_id == Some(project));
        Ok(items)
    });
    let note_choices = Signal::derive(move || {
        with_all(
            tr!("nomenclature.notes.singular"),
            notes.ready().unwrap_or_default().into_iter().map(|n| {
                Choice::new(
                    n.id.to_string(),
                    n.content.chars().take(85).collect::<String>(),
                )
            }),
        )
    });
    let submit = move || {
        error.set(None);
        if here.project_named(&project.to_string()).is_none() {
            return error.set(Some(tr!("front.protocolForm.choose")));
        }
        if trimmed(name).is_empty() {
            return error.set(Some(tr!("front.protocolForm.nameRequired")));
        }
        let rows = states.get_untracked();
        if rows.is_empty() {
            return error.set(Some(tr!("front.protocolForm.stateRequired")));
        }
        let state_name = |key: RwSignal<String>| {
            let selected = key.get_untracked();
            rows.iter()
                .find(|s| s.key.to_string() == selected)
                .map(|s| trimmed(s.name))
                .unwrap_or_default()
        };
        let mut bindings = vec![];
        for link in links.get_untracked() {
            let Ok(note_id) = link.note.get_untracked().parse::<Uuid>() else {
                return error.set(Some(tr!("forms.error.required")));
            };
            if !notes
                .ready()
                .is_some_and(|items| items.iter().any(|n| n.id == note_id))
            {
                return error.set(Some(tr!("forms.error.required")));
            }
            bindings.push(Binding {
                note_id,
                state_name: state_name(link.state),
            });
        }
        let sent = Compose {
            project_id: project,
            name: trimmed(name),
            description: optional(description),
            category: category.get_untracked(),
            states: rows
                .iter()
                .map(|s| State {
                    name: trimmed(s.name),
                    state_type: s.kind.get_untracked(),
                    description: optional(s.description),
                    action: optional(s.action),
                })
                .collect(),
            transitions: edges
                .get_untracked()
                .iter()
                .map(|e| Transition {
                    from_state: state_name(e.from),
                    to_state: state_name(e.to),
                    trigger: trimmed(e.trigger),
                    guard: optional(e.guard),
                })
                .collect(),
            notes: bindings,
            relevance_vector: enabled
                .get_untracked()
                .then(|| Vector::from_values(fields.map(|v| v.get_untracked()))),
        };
        if !sent.valid() {
            return error.set(Some(tr!("front.protocolForm.invalid")));
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            match api::write::<Created>(Method::POST, COMPOSE, &sent).await {
                Err(why) => {
                    error.try_set(Some(why.said()));
                    busy.try_set(false);
                }
                Ok(ack) => {
                    match check(&sent, &ack).await {
                        Ok(()) => notices.done(tr!("front.protocolForm.created")),
                        Err(why) => notices.failed(why),
                    }
                    saved.try_run(());
                    open.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=tr!("front.protocolForm.compose") save=tr!("ui.create") open=open busy=busy on_save=submit>
            <Field label=tr!("forms.field.name") value=name autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description />
            <Select label=tr!("front.protocolForm.category") choices=categories value=category titled=true />
            <h3>{tr!("front.protocolForm.states")}</h3>
            <For each=move ||states.get() key=|s|s.key let(s)>
                <div class="po-card po-form">
                    <Field label=tr!("front.protocolForm.stateName") value=s.name />
                    <Select label=tr!("forms.field.type") value=s.kind titled=true choices=vec![
                        Choice::new("start",tr!("front.protocolForm.start")),Choice::new("intermediate",tr!("front.protocolForm.intermediate")),Choice::new("terminal",tr!("front.protocolForm.terminal"))
                    ] />
                    <Field label=tr!("forms.field.description") value=s.description />
                    <Field label=tr!("front.protocolForm.action") value=s.action />
                    <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_|{
                        let key=s.key.to_string();
                        edges.update(|all|all.retain(|e|e.from.get_untracked()!=key && e.to.get_untracked()!=key));
                        links.update(|all|all.retain(|l|l.state.get_untracked()!=key));
                        states.update(|all|all.retain(|i|i.key!=s.key));
                    }>{tr!("front.protocolForm.deleteState")}</button>
                </div>
            </For>
            <AddButton says=tr!("front.protocolForm.addState") on_press=add_state />
            <h3>{tr!("front.protocolForm.transitions")}</h3>
            <For each=move ||edges.get() key=|e|e.from let(e)>
                <div class="po-card po-form">
                    <div class="po-form-pair">
                        <Select label=format!("{} →",tr!("siteKnowledge.rfc.state")) choices=state_choices value=e.from titled=true />
                        <Select label=format!("→ {}",tr!("siteKnowledge.rfc.state")) choices=state_choices value=e.to titled=true />
                    </div>
                    <Field label=tr!("front.protocolForm.trigger") value=e.trigger />
                    <Field label=tr!("front.protocolForm.guard") value=e.guard />
                    <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_|edges.update(|all|all.retain(|i|i.from!=e.from))>{tr!("ui.delete")}</button>
                </div>
            </For>
            <AddButton says=tr!("front.protocolForm.addTransition") on_press=add_edge />
            <h3>{tr!("front.protocolForm.notesBound")}</h3>
            <p class="po-hint">{tr!("front.protocolForm.skillOnly")}</p>
            {move ||if let Answer::Failed(why)=notes.get(){
                Some(view!{<TryAgain title=tr!("ui.errorState.title") why=why again=Callback::new(move |()|notes.again()) />})
            }else{None}}
            <For each=move ||links.get() key=|l|l.note let(l)>
                <div class="po-card po-form">
                    <Select label=tr!("nomenclature.notes.singular") choices=note_choices value=l.note titled=true />
                    <Select label=tr!("siteKnowledge.rfc.state") choices=state_choices value=l.state titled=true />
                    <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_|links.update(|all|all.retain(|i|i.note!=l.note))>{tr!("ui.delete")}</button>
                </div>
            </For>
            <AddButton says=tr!("siteKnowledge.decision.add") on_press=add_link />
            <label class="po-sheet-text"><input type="checkbox" prop:checked=enabled on:change=move |ev|enabled.set(event_target_checked(&ev)) />{tr!("front.protocolForm.vector")}</label>
            <Show when=move ||enabled.get()><Dimensions fields=fields /></Show>
            {move ||error.get().map(|why|view!{<p class="vw-champ-erreur" role="alert">{why}</p>})}
        </Form>
    }
}

impl crate::reading::Known for Protocol {
    fn id(&self) -> Uuid {
        self.id
    }
}

impl crate::reading::Known for Note {
    fn id(&self) -> Uuid {
        self.id
    }
}
