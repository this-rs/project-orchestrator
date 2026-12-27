use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::catalog::{Heading, IncludeEntity, NewInProject, NewProtocol, Rename};
use uuid::Uuid;

use super::super::parts::{filled, sends};
use super::Catalog;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, TextArea, use_notices};

#[component]
pub(super) fn Edit(
    kind: Catalog,
    project: Uuid,
    project_name: String,
    #[prop(optional)] before: Option<Heading>,
    open: RwSignal<bool>,
    done: Callback<()>,
) -> impl IntoView {
    let name = RwSignal::new(
        before
            .as_ref()
            .map(|it| it.name.clone())
            .unwrap_or_default(),
    );
    let description = RwSignal::new(
        before
            .as_ref()
            .and_then(|it| it.description.clone())
            .unwrap_or_default(),
    );
    let trigger = RwSignal::new("complete".to_owned());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let notices = use_notices();
    let editing = before.map(|it| it.id);
    let initial = kind == Catalog::Protocols && editing.is_none();
    let save = move || {
        let Some(name) = filled(name) else {
            return wrong.set(Some(tr!("forms.error.name")));
        };
        let fields = Rename {
            name,
            description: description.get_untracked().trim().to_owned(),
        };
        let saved = move || {
            done.try_run(());
            notices.done(tr!("front.catalog.saved"));
        };
        let at = kind.path();
        if let Some(id) = editing {
            sends(
                fields,
                Method::PUT,
                format!("{at}/{id}"),
                open,
                busy,
                wrong,
                saved,
            );
        } else {
            let item = NewInProject {
                project_id: project,
                fields,
            };
            if initial {
                let Some(trigger) = filled(trigger) else {
                    return wrong.set(Some(tr!("forms.error.required")));
                };
                sends(
                    NewProtocol::with_trigger(item, trigger),
                    Method::POST,
                    at.into(),
                    open,
                    busy,
                    wrong,
                    saved,
                );
            } else {
                sends(item, Method::POST, at.into(), open, busy, wrong, saved);
            }
        }
    };
    let label = if editing.is_some() {
        tr!("siteKnowledge.decision.save")
    } else {
        tr!("ui.create")
    };
    view! {
        <Form title=kind.concept().name() save=label open=open busy=busy on_save=save>
            <p class="po-hint">{tr!("forms.field.project")} " · " {project_name}</p>
            <Field label=tr!("forms.field.name") value=name error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description />
            {initial.then(|| view! {
                <p class="po-hint"><code>"start → done"</code></p>
                <Field label=tr!("front.catalog.trigger") value=trigger />
            })}
        </Form>
    }
}

#[component]
pub(super) fn Include(
    id: Uuid,
    project_name: String,
    open: RwSignal<bool>,
    done: Callback<()>,
) -> impl IntoView {
    let choices = vec![
        Choice::new("file", tr!("forms.entityType.file")),
        Choice::new("function", tr!("forms.entityType.function")),
        Choice::new("struct", tr!("forms.entityType.struct")),
        Choice::new("trait", tr!("forms.entityType.trait")),
        Choice::new("enum", "enum"),
    ];
    let (kind, name) = (
        RwSignal::new("file".to_owned()),
        RwSignal::new(String::new()),
    );
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let notices = use_notices();
    let save = move || {
        let Some(entity_id) = filled(name) else {
            return wrong.set(Some(tr!("forms.error.required")));
        };
        let entity = IncludeEntity {
            entity_id,
            entity_type: kind.get_untracked(),
        };
        let at = format!("/api/feature-graphs/{id}/entities");
        sends(entity, Method::POST, at, open, busy, wrong, move || {
            done.try_run(());
            notices.done(tr!("front.catalog.saved"));
        });
    };
    view! {
        <Form title=tr!("intelDashboard.stats.codeEntities") save=tr!("taskDetail.dialog.add") open=open busy=busy on_save=save>
            <p class="po-hint">{tr!("forms.field.project")} " · " {project_name}</p>
            <Select label=tr!("forms.field.entityType") choices=choices value=kind titled=true />
            <Field label=tr!("front.catalog.entity") value=name error=wrong autofocus=true />
        </Form>
    }
}
