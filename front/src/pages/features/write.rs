//! To make a feature: an empty one, or one that a function begins; and to add something of the code to it.

use gloo_net::http::Method;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::catalog::{NewInProject, Rename};
use po_contract::features::{FeatureAround, FeatureGraphWhole, IncludeEntity};
use po_contract::workspaces::ProjectProfile;

use super::said::{Kind, Role};
use super::{LIST, at};
use crate::api::{self, Asked};
use crate::nav::{self, Concept};
use crate::pages::parts::{filled, sends};
use crate::shell::Here;
use crate::ui::{Choice, Field, Form, Select, TextArea, use_notices, words};
use crate::{tr, trn};

/// How far the calls are followed.
const DEPTHS: std::ops::RangeInclusive<u32> = 1..=5;

/// Those that have code.
fn with_code(here: Here) -> Vec<Choice> {
    let known = here.projects.ready().unwrap_or_default().into_iter();
    known
        .filter(|it| it.profile == ProjectProfile::Software)
        .map(|it| Choice::new(it.id.to_string(), it.name))
        .collect()
}

/// The one that is looked at, or the first.
fn first_of(here: Here, looked_at: &str) -> RwSignal<String> {
    let known = untrack(|| with_code(here));
    let asked = known.iter().find(|it| it.value == looked_at);
    let first = asked.or(known.first()).map(|it| it.value.clone());
    RwSignal::new(first.unwrap_or_default())
}

/// What one makes a feature of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum From {
    Nothing,
    Function,
}

#[component]
pub fn Write(project: String, from: From, open: RwSignal<bool>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let project = first_of(here, &project);
    let choices = Signal::derive(move || with_code(here));
    let text = || RwSignal::new(String::new());
    let (name, description, function) = (text(), text(), text());
    let [no_name, no_function] = [(); 2].map(|()| RwSignal::new(None::<String>));
    let depth = RwSignal::new("2".to_string());
    let (imports, types, near) = (
        RwSignal::new(true),
        RwSignal::new(true),
        RwSignal::new(true),
    );
    let busy = RwSignal::new(false);
    let go = StoredValue::new_local(use_navigate());
    // The function gives its name to a feature that has none of its own.
    Effect::new(move |before: Option<String>| {
        let suggested = words::of_code(&function.read());
        if *name.read_untracked() == before.unwrap_or_default() {
            name.set(suggested.clone());
        }
        suggested
    });
    let save = move || {
        let (named, function) = (filled(name), filled(function));
        if named.is_none() {
            no_name.set(Some(tr!("forms.error.name")));
        }
        if from == From::Function && function.is_none() {
            no_function.set(Some(tr!("forms.error.entryFunction")));
            return;
        }
        let Some(name) = named else { return };
        // The projects of a workspace that one has just come to are not known yet.
        let Ok(project_id) = project.read_untracked().parse() else {
            return no_name.set(Some(tr!("forms.error.project")));
        };
        let description = filled(description);
        let slug = here.slug.get_untracked();
        let relations = [
            (imports, &["imports"][..]),
            (types, &["implements_trait", "implements_for"][..]),
        ];
        let relations = relations.into_iter().filter(|(on, _)| on.get_untracked());
        // The calls are always followed. To follow them alone is to say so.
        let relations =
            std::iter::once("calls").chain(relations.flat_map(|(_, all)| all.iter().copied()));
        let around = function.map(|entry_function| FeatureAround {
            name: name.clone(),
            description: description.clone(),
            project_id,
            entry_function,
            depth: depth.read_untracked().parse().unwrap_or(2),
            include_relations: relations.map(String::from).collect(),
            filter_community: near.get_untracked(),
        });
        busy.set(true);
        leptos::task::spawn_local(async move {
            let made: Asked<FeatureGraphWhole> = match &around {
                Some(around) => {
                    api::write(Method::POST, &format!("{LIST}/auto-build"), around).await
                }
                None => {
                    let fields = Rename {
                        name,
                        description: description.unwrap_or_default(),
                    };
                    let new = NewInProject { project_id, fields };
                    api::write(Method::POST, LIST, &new).await
                }
            };
            match made {
                Ok(it) => {
                    let many = it.entities.len();
                    notices.done(match around {
                        Some(_) => trn!(
                            "front.features.built.one",
                            "front.features.built.other",
                            many
                        ),
                        None => tr!("featureGraphs.list.created"),
                    });
                    open.try_set(false);
                    let page =
                        Concept::FeatureGraphs.one_at(&slug, &it.graph.heading.id.to_string());
                    go.try_with_value(|go| go(nav::within(&page), Default::default()));
                }
                Err(why) => {
                    let wrong = match around {
                        Some(_) => no_function,
                        None => no_name,
                    };
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    let depths = DEPTHS.map(|n| {
        let says = match n {
            1 => tr!("forms.autoBuild.depthFocused"),
            5 => tr!("forms.autoBuild.depthBroad"),
            n => n.to_string(),
        };
        Choice::new(n.to_string(), says)
    });
    let depths = depths.collect::<Vec<_>>();
    let far = move || match depth.read().parse().unwrap_or(2) {
        ..=2 => tr!("forms.autoBuild.depthHintLow"),
        3 => tr!("forms.autoBuild.depthHintMid"),
        _ => tr!("forms.autoBuild.depthHintHigh"),
    };
    let tick = |is: RwSignal<bool>, says: String| {
        view! {
            <label class="po-tick-line">
                <input type="checkbox" prop:checked=is on:change=move |event| is.set(event_target_checked(&event)) />
                <span>{says}</span>
            </label>
        }
    };
    let (title, label) = match from {
        From::Nothing => (tr!("featureGraphs.list.newTitle"), tr!("ui.create")),
        From::Function => (
            tr!("featureGraphs.list.autoBuildTitle"),
            tr!("featureGraphs.list.build"),
        ),
    };
    let around = (from == From::Function).then(|| view! {
        <p class="po-hint">{tr!("forms.autoBuild.intro")}</p>
        <Field label=tr!("forms.autoBuild.entryFunction") hint=tr!("forms.autoBuild.entryPlaceholder") value=function error=no_function
            autofocus=true />
        <p class="po-hint">{tr!("forms.autoBuild.entryHelp")}</p>
        <Select label=tr!("forms.autoBuild.depth") choices=depths value=depth titled=true />
        <p class="po-hint">{far}</p>
        <fieldset class="po-ticks">
            <legend class="vw-champ-label">{tr!("front.features.follows")}</legend>
            {tick(imports, tr!("front.features.followsImports"))}
            {tick(types, tr!("front.features.followsTypes"))}
            {tick(near, tr!("front.features.staysNear"))}
        </fieldset>
    });
    view! {
        <Form title=title save=label open=open busy=busy on_save=save>
            <Select label=tr!("forms.field.project") choices=choices value=project titled=true />
            {around}
            <Field label=tr!("forms.field.name") hint=tr!("forms.placeholder.featureGraphName") value=name error=no_name
                autofocus=from == From::Nothing />
            <TextArea label=tr!("forms.field.description") value=description rows=2 />
        </Form>
    }
}

/// Something of the code that the feature does not have yet.
#[component]
pub fn Include(id: uuid::Uuid, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let kinds = Kind::ALL
        .map(|it| Choice::new(it.wire(), it.word()))
        .to_vec();
    let roles = Role::ALL.into_iter().filter(|it| *it != Role::None);
    let roles = roles.map(|it| Choice::new(it.wire(), it.word()));
    let none = Choice::new("", tr!("front.features.noRole"));
    let roles: Vec<Choice> = std::iter::once(none).chain(roles).collect();
    let kind = RwSignal::new(Kind::Function.wire().to_string());
    let (name, role) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let notices = use_notices();
    let save = move || {
        let Some(entity_id) = filled(name) else {
            return wrong.set(Some(tr!("featureGraphs.detail.entityIdRequired")));
        };
        let entity = IncludeEntity {
            entity_id,
            entity_type: kind.get_untracked(),
            role: filled(role),
        };
        let to = format!("{}/entities", at(id));
        sends(entity, Method::POST, to, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("featureGraphs.detail.entityAdded"));
        });
    };
    let is_file = move || *kind.read() == Kind::File.wire();
    let field = move || {
        let (label, hint) = match is_file() {
            true => (tr!("featureGraphs.detail.filePath"), "src/api/handlers.rs"),
            false => (tr!("featureGraphs.detail.symbolName"), "handle_request"),
        };
        view! { <Field label=label hint=hint value=name error=wrong autofocus=true /> }
    };
    view! {
        <Form title=tr!("featureGraphs.detail.addEntity") save=tr!("taskDetail.dialog.add") open=open busy=busy on_save=save>
            <p class="po-hint">{tr!("featureGraphs.detail.addHint")}</p>
            <Select label=tr!("featureGraphs.detail.entityType") choices=kinds value=kind titled=true />
            {field}
            <Select label=tr!("featureGraphs.detail.role") choices=roles value=role titled=true />
        </Form>
    }
}
