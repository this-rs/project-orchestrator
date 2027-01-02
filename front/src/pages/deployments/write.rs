//! A place where a project runs, and what was put there: what one writes of them.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::deployments::{
    DeploymentStatus, Environment, EnvironmentKind, NewDeployment, WrittenEnvironment,
};
use po_contract::workspaces::ProjectSeen;

use super::kind_of;
use crate::pages::parts::{filled, sends};
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, Status, TextArea, use_notices};

#[component]
pub fn Write(
    /// The one that is written again. None: it is new.
    was: Option<Environment>,
    /// Those where one can make it.
    projects: Vec<ProjectSeen>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let text = |it: Option<String>| RwSignal::new(it.unwrap_or_default());
    let kind = was.as_ref().map_or(EnvironmentKind::Dev, |it| it.kind);
    let kind = RwSignal::new(kind.to_string());
    let name = text(was.as_ref().map(|it| it.name.clone()));
    let url = text(was.as_ref().and_then(|it| it.url.clone()));
    let says = text(was.as_ref().and_then(|it| it.description.clone()));
    let config = text(was.as_ref().and_then(|it| it.config.clone()));
    let project = text(projects.first().map(|it| it.id.to_string()));
    let (unnamed, unread) = (RwSignal::new(None), RwSignal::new(None));
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let title = match &was {
        Some(it) => tr!("deployments.envDialog.editTitle", name = it.name),
        None => tr!("deployments.envDialog.newTitle"),
    };
    let id = was.map(|it| it.id);

    let kinds = EnvironmentKind::ALL.map(|it| Choice::new(it.to_string(), kind_of(it)));
    let kinds = kinds.to_vec();
    let of = projects.into_iter();
    let of: Vec<_> = of
        .map(|it| Choice::new(it.id.to_string(), it.name))
        .collect();
    let save = move || {
        let called = filled(name);
        unnamed.set(
            called
                .is_none()
                .then(|| tr!("deployments.envDialog.nameRequired")),
        );
        let config = filled(config).unwrap_or_default();
        let is_read =
            config.is_empty() || serde_json::from_str::<serde_json::Value>(&config).is_ok();
        unread.set((!is_read).then(|| tr!("deployments.envDialog.configInvalid")));
        let Some(name) = called.filter(|_| is_read) else {
            return;
        };
        let chosen = kind.get_untracked();
        let chosen = EnvironmentKind::ALL
            .into_iter()
            .find(|it| it.to_string() == chosen);
        let with = WrittenEnvironment {
            name: name.clone(),
            kind: chosen.unwrap_or(EnvironmentKind::Other),
            url: filled(url).unwrap_or_default(),
            description: filled(says).unwrap_or_default(),
            config,
        };
        let (method, at, said) = match id {
            Some(id) => (
                Method::PATCH,
                format!("/api/environments/{id}"),
                tr!("deployments.envDialog.updated", name = name),
            ),
            None => (
                Method::POST,
                format!("/api/projects/{}/environments", project.read_untracked()),
                tr!("deployments.envDialog.created", name = name),
            ),
        };
        let done = move || {
            notices.done(said);
            on_done.run(());
        };
        wrong.set(None);
        sends(with, method, at, open, busy, wrong, done);
    };
    let save_says = match id {
        Some(_) => tr!("deployments.envDialog.save"),
        None => tr!("deployments.envDialog.create"),
    };
    view! {
        <Form title=title save=save_says open=open busy=busy on_save=save>
            {id.is_none().then(|| view! {
                <Select label=tr!("deployments.envDialog.project") choices=of value=project titled=true />
            })}
            <div class="po-form-pair">
                <Field label=tr!("deployments.envDialog.name") value=name error=unnamed autofocus=true hint="production" />
                <Select label=tr!("deployments.envDialog.kind") choices=kinds value=kind titled=true />
            </div>
            <Field label=tr!("deployments.envDialog.url") value=url hint="https://app.example.com" />
            <Field label=tr!("deployments.envDialog.description") value=says hint=tr!("deployments.envDialog.descriptionPlaceholder") />
            <TextArea label=tr!("deployments.envDialog.config") value=config error=unread rows=3 hint="{ \"host\": \"launchd\", \"port\": 8080 }" />
            <p class="po-hint">{tr!("deployments.envDialog.configHint")}</p>
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

/// What was put there, and how it went.
#[component]
pub fn Record(on: Environment, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let text = || RwSignal::new(String::new());
    let (version, commit, notes) = (text(), text(), text());
    let status = RwSignal::new(DeploymentStatus::Succeeded.to_string());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let all = DeploymentStatus::ALL.map(|it| Choice::new(it.to_string(), it.word()));
    let all = all.to_vec();
    let (id, name) = (on.id, on.name.clone());
    let save = move || {
        let chosen = status.get_untracked();
        let chosen = DeploymentStatus::ALL
            .into_iter()
            .find(|it| it.to_string() == chosen);
        let with = NewDeployment {
            status: chosen.unwrap_or(DeploymentStatus::Succeeded),
            created_by: "ui",
            version: filled(version),
            commit_sha: filled(commit),
            notes: filled(notes),
        };
        let said = tr!("deployments.deployDialog.recorded", name = name);
        let done = move || {
            notices.done(said);
            on_done.run(());
        };
        wrong.set(None);
        let at = format!("/api/environments/{id}/deployments");
        sends(with, Method::POST, at, open, busy, wrong, done);
    };
    view! {
        <Form title=tr!("deployments.deployDialog.title", name = on.name) save=tr!("deployments.deployDialog.submit")
            open=open busy=busy on_save=save>
            <p class="po-hint">{tr!("deployments.deployDialog.intro")}</p>
            <div class="po-form-pair">
                <Field label=tr!("deployments.deployDialog.version") value=version autofocus=true hint="v0.0.15" />
                <Field label=tr!("deployments.deployDialog.commit") value=commit hint="94c04bc" />
            </div>
            <Select label=tr!("deployments.deployDialog.status") choices=all value=status titled=true />
            <TextArea label=tr!("deployments.deployDialog.notes") value=notes rows=2 hint=tr!("deployments.deployDialog.notesPlaceholder") />
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}
