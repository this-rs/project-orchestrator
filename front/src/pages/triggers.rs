//! Configure persistent event triggers. Nothing here starts a protocol.
mod contract;

use std::cmp::Reverse;
use std::collections::HashSet;

use leptos::prelude::*;
use po_contract::events::EntityType;
use po_contract::workspaces::ProjectSeen;
use serde::Deserialize;
use uuid::Uuid;

use self::contract::{AT, Draft, GLOBAL, Invalid, Saved, Trigger as EventTrigger};
use crate::api;
use crate::live;
use crate::reading::{Answer, reading};
use crate::shell::{Here, all_of};
use crate::tr;
use crate::ui::{
    Choice, Empty, Fact, Field, Form, Page, Row, Rows, RowsToCome, Select, TextArea, Tone,
    TryAgain, use_notices,
};

#[derive(Deserialize)]
struct Protocol {
    id: Uuid,
    name: String,
    project_id: Option<Uuid>,
}

#[derive(Clone, PartialEq, Default)]
struct Catalog {
    projects: Vec<Choice>,
    protocols: Vec<Choice>,
    triggers: Vec<EventTrigger>,
}

fn label(choices: &[Choice], id: Uuid) -> String {
    let value = id.to_string();
    choices
        .iter()
        .find(|it| it.value == value)
        .map(|it| it.label.clone())
        .unwrap_or(value)
}

/// Each project read also contains the global entries. Reject an unexpected
/// owner before deduplicating so it cannot hide a valid entry read later.
#[derive(Default)]
struct Scope {
    protocols: HashSet<Uuid>,
    triggers: HashSet<Uuid>,
}

impl Scope {
    fn include(
        &mut self,
        catalog: &mut Catalog,
        project: Uuid,
        protocols: Vec<Protocol>,
        triggers: Vec<EventTrigger>,
    ) {
        for protocol in protocols {
            if protocol.project_id.is_some_and(|id| id != project)
                || !self.protocols.insert(protocol.id)
            {
                continue;
            }
            let name = match protocol.project_id {
                Some(owner) => format!("{} · {}", protocol.name, label(&catalog.projects, owner)),
                None => protocol.name,
            };
            catalog
                .protocols
                .push(Choice::new(protocol.id.to_string(), name));
        }
        catalog.triggers.extend(triggers.into_iter().filter(|t| {
            t.fields.project_scope.is_none_or(|id| id == project) && self.triggers.insert(t.id)
        }));
    }
}

async fn catalog(projects: Vec<ProjectSeen>) -> api::Asked<Catalog> {
    let mut result = Catalog::default();
    let mut scope = Scope::default();
    for project in projects {
        let id = project.id.to_string();
        result.projects.push(Choice::new(id.clone(), project.name));
        // No project means no request. A bare GET on AT returns every workspace.
        let query = [("project_id", Some(id.as_str()))];
        let at = api::with_query(AT, &query);
        let (protocols, triggers) = futures_util::future::try_join(
            all_of::<Protocol>("/api/protocols", &query),
            api::get::<Vec<EventTrigger>>(&at),
        )
        .await?;
        scope.include(&mut result, project.id, protocols, triggers);
    }
    result.protocols.sort_by(|a, b| a.label.cmp(&b.label));
    // Keep the API's newest-first order across project boundaries.
    result
        .triggers
        .sort_by_key(|t| Reverse((t.created_at, t.id)));
    Ok(result)
}

#[component]
pub fn Triggers() -> impl IntoView {
    let here = Here::using();
    move || {
        match here.projects.get() {
        Answer::Waiting => view! {<Page title=tr!("nav.concepts.triggers")><RowsToCome /></Page>}.into_any(),
        Answer::Failed(why) => view! {
            <Page title=tr!("nav.concepts.triggers")>
                <TryAgain title=tr!("ui.errorState.title") why=why again=Callback::new(move |()| here.projects.again()) />
            </Page>
        }.into_any(),
        Answer::Ready(projects) => view! { <Dashboard projects=projects /> }.into_any(),
    }
    }
}

#[component]
fn Dashboard(projects: Vec<ProjectSeen>) -> impl IntoView {
    let live = live::using();
    let data = reading(move || {
        live.follow(EntityType::Trigger);
        live.follow(EntityType::Protocol);
        catalog(projects.clone())
    });
    let open = RwSignal::new(false);
    let selected = RwSignal::new(None::<EventTrigger>);
    let start = move |original| {
        selected.set(original);
        open.set(true);
    };
    let nothing = move || {
        data.state
            .with(|state| !matches!(state, Answer::Ready(all) if !all.protocols.is_empty()))
    };
    let refresh = Callback::new(move |()| data.again());
    let show = move |all: Catalog| {
        let row = move |trigger: EventTrigger| {
            let f = &trigger.fields;
            let name = f.name.clone();
            let protocol = label(&all.protocols, f.protocol_id);
            let scope = f
                .project_scope
                .map(|id| label(&all.projects, id))
                .unwrap_or_else(|| tr!("forms.globalProject"));
            let entity = f.entity_type_pattern.as_deref().unwrap_or("*");
            let action = f.action_pattern.as_deref().unwrap_or("*");
            let pattern = format!("{entity} · {action}");
            let (tone, status) = if f.enabled {
                (Tone::Success, tr!("front.triggerForm.enabled"))
            } else {
                (Tone::Muted, tr!("front.triggerForm.disabled"))
            };
            view! {
                <Row title=name says=protocol tone=Signal::stored(tone)
                    facts=ViewFnOnce::from(move || view! {
                        <span class=format!("po-status {}", tone.class())>{status}</span>
                        <Fact says=scope /><Fact says=pattern />
                    })
                    menu=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton vw-bouton--petit"
                            on:click=move |_| start(Some(trigger.clone()))>{tr!("tasks.actions.edit")}</button>
                    }) />
            }
        };
        let empty = all.triggers.is_empty();
        view! {
            {nothing().then(|| view! {<p class="po-hint">{tr!("front.triggerForm.noProtocols")}</p>})}
            {if empty {
                view! {<Empty title=tr!("front.triggerForm.empty") />}.into_any()
            } else {
                view! {<Rows>{all.triggers.into_iter().map(row).collect_view()}</Rows>}.into_any()
            }}
        }
    };
    view! {
        <Page title=tr!("nav.concepts.triggers") says=tr!("front.triggerForm.description")
            count=Signal::derive(move || data.state.with(|state| match state {
                Answer::Ready(all) => Some(all.triggers.len()),
                _ => None,
            }))
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--primaire" disabled=nothing
                    on:click=move |_| start(None)>{tr!("front.triggerForm.new")}</button>
            })>
            {move || match data.get() {
                Answer::Waiting => view! { <RowsToCome /> }.into_any(),
                Answer::Failed(why) => view! {
                    <TryAgain title=tr!("ui.errorState.title") why=why
                        again=refresh />
                }.into_any(),
                Answer::Ready(all) => show(all).into_any(),
            }}
            {move || if open.get() {
                let Answer::Ready(all) = data.state.get_untracked() else { return None };
                Some(view! {
                    <Edit original=selected.get_untracked() protocols=all.protocols projects=all.projects
                        open=open refresh=refresh />
                })
            } else { None }}
        </Page>
    }
}

#[component]
fn Edit(
    original: Option<EventTrigger>,
    protocols: Vec<Choice>,
    projects: Vec<Choice>,
    open: RwSignal<bool>,
    refresh: Callback<()>,
) -> impl IntoView {
    let (mut protocols, mut projects) = (protocols, projects);
    let notices = use_notices();
    let draft = Draft::from_fields(original.as_ref().map(|it| &it.fields));
    let name = RwSignal::new(draft.name);
    let protocol = RwSignal::new(draft.protocol);
    let scope = RwSignal::new(draft.scope);
    let entity = RwSignal::new(draft.entity);
    let action = RwSignal::new(draft.action);
    let conditions = RwSignal::new(draft.conditions);
    let cooldown = RwSignal::new(draft.cooldown);
    let enabled = RwSignal::new(draft.enabled);
    let confirmed = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let busy = RwSignal::new(false);
    let immutable = original
        .as_ref()
        .map(|it| label(&protocols, it.fields.protocol_id));
    let (title, button) = if original.is_some() {
        (
            tr!("front.triggerForm.edit"),
            tr!("siteKnowledge.note.save"),
        )
    } else {
        (tr!("front.triggerForm.new"), tr!("ui.create"))
    };
    protocols.insert(0, Choice::new("", tr!("forms.error.required")));
    projects.insert(0, Choice::new(GLOBAL, tr!("forms.globalProject")));
    if original.is_none() {
        projects.insert(0, Choice::new("", tr!("forms.error.required")));
    }
    let submit = move || {
        let draft = Draft {
            name: name.get_untracked(),
            protocol: protocol.get_untracked(),
            scope: scope.get_untracked(),
            entity: entity.get_untracked(),
            action: action.get_untracked(),
            conditions: conditions.get_untracked(),
            cooldown: cooldown.get_untracked(),
            enabled: enabled.get_untracked(),
        };
        let old = original.clone();
        let checked = draft.validate(old.as_ref().map(|it| &it.fields), confirmed.get_untracked());
        let wanted = match checked {
            Ok(valid) => valid,
            Err(why) => {
                return error.set(Some(match why {
                    Invalid::Name => tr!("forms.error.name"),
                    Invalid::Required => tr!("front.triggerForm.required"),
                    Invalid::Conditions => tr!("front.triggerForm.json"),
                    Invalid::Cooldown => tr!("front.triggerForm.delay"),
                    Invalid::Confirmation => tr!("front.triggerForm.confirm"),
                }));
            }
        };
        busy.set(true);
        error.set(None);
        leptos::task::spawn_local(async move {
            let result = contract::save(old.as_ref(), wanted).await;
            refresh.try_run(());
            if busy.is_disposed() {
                return;
            }
            match result {
                Ok(Saved::Verified) => notices.done(tr!("front.triggerForm.saved")),
                Ok(Saved::Unverified) => notices.but(tr!("front.triggerForm.unverified")),
                Ok(Saved::Stale) => notices.but(tr!("front.triggerForm.stale")),
                Err(reason) => {
                    error.set(Some(reason.said()));
                    busy.set(false);
                    return;
                }
            }
            open.try_set(false);
        });
    };
    view! {
        <Form title=title save=button open=open busy=busy on_save=submit>
            <Field label=tr!("forms.field.name") value=name autofocus=true />
            {match immutable {
                Some(name) => view! { <p class="po-hint">{tr!("forms.entityType.protocol")}" · "<bdi>{name}</bdi></p> }.into_any(),
                None => view! { <Select label=tr!("forms.entityType.protocol") choices=protocols value=protocol titled=true /> }.into_any(),
            }}
            <Select label=tr!("forms.field.project") choices=projects value=scope titled=true />
            <div class="po-form-pair">
                <Field label=tr!("forms.field.entityType") value=entity hint="task" />
                <Field label=tr!("front.triggerForm.action") value=action hint="updated" />
            </div>
            <TextArea label=tr!("front.triggerForm.conditions") value=conditions />
            <p class="po-hint">{tr!("front.triggerForm.optional")}</p>
            <Field label=tr!("front.triggerForm.cooldown") value=cooldown kind="number" />
            <label>
                <input type="checkbox" prop:checked=enabled on:change=move |event| {
                    enabled.set(event_target_checked(&event)); confirmed.set(false);
                } />
                {tr!("front.triggerForm.enabled")}
            </label>
            <Show when=move || enabled.get()>
                <label>
                    <input type="checkbox" prop:checked=confirmed
                        on:change=move |event| confirmed.set(event_target_checked(&event)) />
                    {tr!("front.triggerForm.confirm")}
                </label>
            </Show>
            {move || error.get().map(|message| view! {<p class="vw-champ-erreur" role="alert">{message}</p>})}
        </Form>
    }
}

impl crate::reading::Known for Protocol {
    fn id(&self) -> Uuid {
        self.id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn protocol(id: u128, owner: Option<Uuid>) -> Protocol {
        Protocol {
            id: Uuid::from_u128(id),
            name: format!("Protocol {id}"),
            project_id: owner,
        }
    }

    fn trigger(id: u128, scope: Option<Uuid>) -> EventTrigger {
        serde_json::from_value(json!({
            "id": Uuid::from_u128(id), "name": format!("Trigger {id}"),
            "protocol_id": Uuid::from_u128(10), "project_scope": scope,
            "created_at": "2026-01-02T03:04:05Z", "cooldown_secs": 0, "enabled": false
        }))
        .unwrap()
    }

    #[test]
    fn empty_workspace_does_not_read_the_global_catalog() {
        use futures_util::FutureExt;
        let result = catalog(Vec::new()).now_or_never().unwrap().unwrap();
        assert!(result.protocols.is_empty());
        assert!(result.triggers.is_empty());
    }

    #[test]
    fn only_the_requested_project_and_globals_are_kept_once() {
        let (a, b, foreign) = (Uuid::from_u128(1), Uuid::from_u128(2), Uuid::from_u128(3));
        let mut scope = Scope::default();
        let mut catalog = Catalog::default();
        scope.include(
            &mut catalog,
            a,
            vec![
                protocol(10, None),
                protocol(11, Some(a)),
                protocol(12, Some(foreign)),
            ],
            vec![
                trigger(20, None),
                trigger(21, Some(a)),
                trigger(22, Some(foreign)),
            ],
        );
        scope.include(
            &mut catalog,
            b,
            vec![protocol(10, None), protocol(12, Some(b))],
            vec![trigger(20, None), trigger(22, Some(b))],
        );
        assert_eq!(catalog.protocols.len(), 3);
        assert!(catalog.protocols[2].label.contains(&b.to_string()));
        assert_eq!(catalog.triggers.len(), 3);
        assert_eq!(catalog.triggers[0].fields.project_scope, None);
        assert_eq!(catalog.triggers[1].fields.project_scope, Some(a));
        assert_eq!(catalog.triggers[2].fields.project_scope, Some(b));
    }
}
