//! Only write environment metadata and deployment history. No runner is invoked.
use super::{load, refresh, rows, show};
use crate::api;
use crate::reading::Reading;
use crate::tr;
use crate::ui::{Choice, Field, Form, RelativeTime, Row, Select, TextArea, use_notices};
use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::{
    events::EntityType,
    operations::{Deployment, Environment, MatrixEntry},
};
use serde_json::{Value, json};
use uuid::Uuid;

#[derive(Clone)]
enum Edit {
    Environment(Option<Environment>),
    Record(Uuid, Option<Deployment>),
}

type Matrix = Reading<Vec<MatrixEntry>>;

pub(super) fn matrix(project: Uuid) -> AnyView {
    let at = format!("/api/projects/{project}/deployment-matrix");
    let read = load::<Vec<MatrixEntry>>(at, &[EntityType::Environment, EntityType::Deployment]);
    // The form is owned by this project, outside the reactive row list. A
    // refresh cannot discard a draft or retarget it to another latest record.
    let editing = RwSignal::new(None::<Edit>);
    let body = show(read, move |entries| {
        rows(
            entries
                .into_iter()
                .filter(|e| e.environment.project_id == project)
                .collect(),
            move |entry: MatrixEntry| {
                let env = entry.environment;
                let name = format!("{} · {}", env.name, env.kind);
                let id = env.id;
                let description = env.description.clone().unwrap_or_default();
                let latest = entry.latest_deployment.filter(|d| d.environment_id == id).map(move |d| {
                let what = d.version.clone().or_else(|| d.commit_sha.clone()).unwrap_or_default();
                let status = d.status.clone();
                view!{
                    <span>{status}" "{what}</span><RelativeTime ms=d.started_at.timestamp_millis() />
                    <button class="vw-bouton" type="button" on:click=move |_| editing.set(Some(Edit::Record(id, Some(d.clone()))))>
                        {tr!("front.history.editRecord")}
                    </button>
                }
            });
                view! { <Row title=name says=description facts=ViewFnOnce::from(move ||view!{
                    {latest} <span>{entry.recent_statuses.join(" · ")}</span>
                    <button class="vw-bouton" type="button" on:click=move |_| editing.set(Some(Edit::Environment(Some(env.clone()))))>
                        {tr!("front.history.editEnv")}
                    </button>
                    <button class="vw-bouton" type="button" on:click=move |_| editing.set(Some(Edit::Record(id, None)))>
                        {tr!("front.history.addRecord")}
                    </button>
                }) /> }
            },
        )
    });
    view!{
        <div class="po-thing-does">
            {refresh(read)}
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| editing.set(Some(Edit::Environment(None)))>
                {tr!("front.history.addEnv")}
            </button>
        </div>
        {body}
        {move || editing.get().map(|edit| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { editing.set(None) });
            editor(project, read, edit, open)
        })}
    }.into_any()
}

// Send only edited fields. Preserve optional metadata (including config,
// created_by, commit SHA and end time) that the user did not edit.
fn patch(before: Value, mut after: Value) -> Option<Value> {
    let fields = after.as_object_mut()?;
    fields.retain(|key, value| before.get(key) != Some(value));
    (!fields.is_empty()).then_some(after)
}

fn editor(project: Uuid, read: Matrix, edit: Edit, open: RwSignal<bool>) -> impl IntoView {
    let notices = use_notices();
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None);
    let (title, initial, selected, details, choices) = match &edit {
        Edit::Environment(old) => (
            if old.is_some() {
                tr!("front.history.editEnv")
            } else {
                tr!("front.history.addEnv")
            },
            old.as_ref().map(|e| e.name.clone()).unwrap_or_default(),
            old.as_ref().map_or("dev", |e| &e.kind),
            old.as_ref().and_then(|e| e.description.clone()),
            &["dev", "staging", "production", "other"][..],
        ),
        Edit::Record(_, old) => (
            if old.is_some() {
                tr!("front.history.editRecord")
            } else {
                tr!("front.history.addRecord")
            },
            old.as_ref()
                .and_then(|d| d.version.clone())
                .unwrap_or_default(),
            old.as_ref().map_or("pending", |d| &d.status),
            old.as_ref().and_then(|d| d.notes.clone()),
            &["pending", "running", "succeeded", "failed", "rolled_back"][..],
        ),
    };
    let writing_env = matches!(edit, Edit::Environment(_));
    let name = RwSignal::new(initial);
    let kind = RwSignal::new(selected.to_owned());
    let description = RwSignal::new(details.unwrap_or_default());
    let choices = choices
        .iter()
        .map(|&v| Choice::new(v, v))
        .collect::<Vec<_>>();
    let editable = !matches!(edit, Edit::Record(_, Some(_)));
    let save = move || {
        let title = name.read_untracked().trim().to_owned();
        if editable && title.is_empty() {
            return error.set(Some(if writing_env {
                tr!("forms.error.name")
            } else {
                tr!("forms.error.version")
            }));
        }
        error.set(None);
        let kind = kind.get_untracked();
        let text = description.get_untracked();
        let (method, at, body) = match &edit {
            Edit::Environment(old) => {
                let data = json!({"name":title,"kind":kind,"description":text});
                match old {
                    Some(e) => (
                        Method::PATCH,
                        format!("/api/environments/{}", e.id),
                        patch(
                            json!({"name":e.name,"kind":e.kind,"description":e.description.as_deref().unwrap_or_default()}),
                            data,
                        ),
                    ),
                    None => (
                        Method::POST,
                        format!("/api/projects/{project}/environments"),
                        Some(data),
                    ),
                }
            }
            Edit::Record(env, None) => (
                Method::POST,
                format!("/api/environments/{env}/deployments"),
                Some(json!({"version":title,"status":kind,"notes":text})),
            ),
            Edit::Record(_, Some(d)) => (
                Method::PATCH,
                format!("/api/deployments/{}", d.id),
                patch(
                    json!({"status":d.status,"notes":d.notes.as_deref().unwrap_or_default()}),
                    json!({"status":kind,"notes":text}),
                ),
            ),
        };
        let Some(body) = body else {
            open.set(false);
            return;
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let result = api::change(method, &at, Some(&body)).await;
            busy.try_set(false);
            match result {
                Err(why) => notices.failed(why.said()),
                Ok(()) => {
                    open.try_set(false);
                    if !read.state.is_disposed() {
                        read.again()
                    }
                    notices.done(tr!("front.catalog.saved"));
                }
            }
        });
    };
    let what = if writing_env {
        tr!("forms.field.name")
    } else {
        tr!("forms.field.version")
    };
    let label = if writing_env {
        tr!("forms.field.type")
    } else {
        tr!("planDetail.details.status")
    };
    view! {
        <Form title=title save=tr!("siteKnowledge.note.save") open=open busy=busy on_save=save>
            {editable.then(|| view!{<Field label=what value=name error=error autofocus=true />})}
            <Select label=label choices=choices value=kind titled=true />
            <TextArea label=tr!("forms.field.description") value=description />
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_edited_fields_are_sent() {
        let old = json!({"status":"running","notes":"keep"});
        assert_eq!(patch(old.clone(), old.clone()), None);
        assert_eq!(
            patch(old.clone(), json!({"status":"failed","notes":"keep"})),
            Some(json!({"status":"failed"}))
        );
        assert_eq!(
            patch(old, json!({"status":"running","notes":""})),
            Some(json!({"notes":""}))
        );
    }
}
