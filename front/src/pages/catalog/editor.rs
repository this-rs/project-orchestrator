use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::catalog::{IncludeEntity, NewInProject, Rename};
use uuid::Uuid;

use super::super::parts::{filled, sends};
use super::AT;
use crate::nav::Concept;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, TextArea, use_notices};

#[component]
pub(super) fn Write(
    project: Uuid,
    project_name: String,
    open: RwSignal<bool>,
    done: Callback<()>,
) -> impl IntoView {
    let (name, description) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let notices = use_notices();
    let save = move || {
        let Some(name) = filled(name) else {
            return wrong.set(Some(tr!("forms.error.name")));
        };
        let fields = Rename {
            name,
            description: filled(description).unwrap_or_default(),
        };
        let new = NewInProject {
            project_id: project,
            fields,
        };
        sends(new, Method::POST, AT.into(), open, busy, wrong, move || {
            done.try_run(());
            notices.done(tr!("front.catalog.saved"));
        });
    };
    view! {
        <Form title=Concept::FeatureGraphs.name() save=tr!("ui.create") open=open busy=busy on_save=save>
            <p class="po-hint">{tr!("forms.field.project")} " · " {project_name}</p>
            <Field label=tr!("forms.field.name") value=name error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description />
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
