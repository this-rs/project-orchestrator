//! An existing thread keeps its id. Changing the provider sends a message
//! and may forward history, so it requires a fresh, explicit confirmation.
use crate::api::{self, Asked, Failure, encoded};
use crate::reading::reading;
use crate::tr;
use crate::ui::{Choice, Form, Select, TextArea, use_notices};
use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::settings::{ProvidersSeen, Selection};
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Thread {
    id: Uuid,
    workspace_slug: Option<String>,
    project_slug: Option<String>,
    mirror_of: Option<String>,
    updated_at: String,
    provider_id: Option<String>,
    model: String,
    routing_mode: Option<String>,
    routing_pool: Option<Vec<Selection>>,
}

impl Thread {
    fn provider(&self) -> &str {
        self.provider_id.as_deref().unwrap_or("claude-code")
    }

    fn belongs_to(&self, id: Uuid, workspace: &str) -> bool {
        self.id == id
            && self.mirror_of.is_none()
            && self.workspace_slug.as_deref() == Some(workspace)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Target {
    id: String,
    origin: Option<String>,
    models: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct Options {
    thread: Thread,
    targets: Vec<Target>,
}

async fn load(id: Uuid, workspace: &str) -> Asked<Options> {
    let thread: Thread = api::get(&format!("/api/chat/sessions/{id}")).await?;
    if !thread.belongs_to(id, workspace) {
        return Err(Failure::Inconsistent);
    }
    let mut path = "/api/chat/providers".to_owned();
    if let Some(slug) = &thread.project_slug {
        path.push_str("?project_slug=");
        path.push_str(&encoded(slug));
    }
    let providers: ProvidersSeen = api::get(&path).await?;
    let targets = providers
        .providers
        .into_iter()
        .filter(|p| p.allowed_for_project == Some(true))
        .map(|p| Target {
            id: p.id,
            origin: p.endpoint_origin.filter(|url| !url.is_empty()),
            models: p
                .models
                .into_iter()
                .map(|m| m.id)
                .filter(|m| !m.is_empty())
                .collect(),
        })
        .collect();
    Ok(Options { thread, targets })
}

enum Change {
    Auto,
    Pin(String),
    Switch { to: Selection, message: String },
}

impl Options {
    fn choose(
        &self,
        mode: &str,
        id: &str,
        model: String,
        message: String,
        confirmed: bool,
    ) -> Option<Change> {
        if mode == "auto" {
            return Some(Change::Auto);
        }
        let target = self
            .targets
            .iter()
            .find(|t| t.id == id && t.models.contains(&model))?;
        match mode {
            "primary" if id == self.thread.provider() => Some(Change::Pin(model)),
            "switch"
                if id != self.thread.provider()
                    && target.origin.is_some()
                    && confirmed
                    && !message.trim().is_empty() =>
            {
                Some(Change::Switch {
                    to: Selection {
                        provider: id.to_owned(),
                        model,
                    },
                    message,
                })
            }
            _ => None,
        }
    }
}

#[derive(Deserialize)]
struct Moved {
    session_id: Uuid,
}

async fn apply(before: &Options, change: Change) -> Asked<bool> {
    let old = &before.thread;
    let id = old.id;
    let workspace = old.workspace_slug.as_deref().ok_or(Failure::Inconsistent)?;
    let path = format!("/api/chat/sessions/{id}");
    // Check both the thread and the reviewed provider origins again. This
    // detects an existing conflict. These endpoints have no atomic If-Match.
    if &load(id, workspace).await? != before {
        return Ok(false);
    }
    let (destination, model, mode) = match change {
        Change::Switch { to, message } => {
            let body = json!({"provider": to.provider, "model":to.model, "message":message});
            let moved: Moved =
                api::write(Method::POST, &format!("{path}/switch-provider"), &body).await?;
            if moved.session_id != id {
                return Ok(false);
            }
            (to.provider, Some(to.model), None)
        }
        Change::Auto => {
            api::change(
                Method::PUT,
                &format!("{path}/routing"),
                Some(&json!({"auto":true})),
            )
            .await?;
            (old.provider().to_owned(), None, Some("full"))
        }
        Change::Pin(model) => {
            let body =
                json!({"auto":false,"routing_pool":[{"provider":old.provider(),"model":model}]});
            api::change(Method::PUT, &format!("{path}/routing"), Some(&body)).await?;
            (old.provider().to_owned(), Some(model), Some("primary"))
        }
    };
    let after: Thread = api::get(&path).await?;
    Ok(after.belongs_to(id, workspace)
        && after.project_slug == old.project_slug
        && after.provider() == destination
        && model.is_none_or(|m| m == after.model)
        && after.routing_mode.as_deref() == mode
        && after.routing_pool.is_none())
}

#[component]
pub(crate) fn Actions(id: Uuid, workspace: String, done: Callback<()>) -> impl IntoView {
    let open = RwSignal::new(false);
    view! {
        <button type="button" class="vw-bouton vw-bouton--petit" data-session-settings=id.to_string()
            on:click=move |_| open.set(true)>{tr!("front.session.route")}</button>
        {move || open.get().then(|| {
            let workspace = workspace.clone();
            let options = reading(move || {
                let workspace = workspace.clone();
                async move { load(id,&workspace).await }
            });
            super::operations::show(options,move |before| view! {<Editor open=open before=before done=done />}.into_any())
        })}
    }
}

#[component]
fn Editor(open: RwSignal<bool>, before: Options, done: Callback<()>) -> impl IntoView {
    let old = before.thread.provider().to_owned();
    let mut modes = vec![
        Choice::new("", "—"),
        Choice::new("auto", tr!("front.routingForm.auto")),
        Choice::new("primary", tr!("front.session.pin")),
    ];
    let mut providers = vec![Choice::new("", "—")];
    for t in &before.targets {
        if t.id != old
            && !t.models.is_empty()
            && let Some(origin) = &t.origin
        {
            providers.push(Choice::new(t.id.clone(), format!("{} · {origin}", t.id)));
        }
    }
    if providers.len() > 1 {
        modes.push(Choice::new("switch", tr!("front.session.switch")));
    }
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let mode = RwSignal::new(String::new());
    let provider = RwSignal::new(String::new());
    let model = RwSignal::new(String::new());
    let confirmed = RwSignal::new(false);
    let message = RwSignal::new(String::new());
    let notices = use_notices();
    let current = format!(
        "{} · {} · {}",
        old,
        before.thread.model,
        before.thread.routing_mode.as_deref().unwrap_or("—")
    );
    let targets = before.targets.clone();
    let save = move || {
        let kind = mode.get_untracked();
        let id = if kind == "primary" {
            before.thread.provider().to_owned()
        } else {
            provider.get_untracked()
        };
        let Some(change) = before.choose(
            &kind,
            &id,
            model.get_untracked(),
            message.get_untracked(),
            confirmed.get_untracked(),
        ) else {
            error.set(Some(tr!("front.session.required")));
            return;
        };
        let before = before.clone();
        busy.set(true);
        error.set(None);
        confirmed.set(false);
        leptos::task::spawn_local(async move {
            let result = apply(&before, change).await;
            busy.try_set(false);
            match result {
                Ok(true) => {
                    open.try_set(false);
                    notices.done(tr!("front.catalog.saved"));
                    done.try_run(());
                }
                Ok(false) => {
                    error.try_set(Some(tr!("front.sharing.changed")));
                }
                Err(why) => {
                    error.try_set(Some(why.said()));
                }
            }
        });
    };
    view! {
        <Form title=tr!("front.session.route") save=tr!("siteKnowledge.note.save") open=open busy=busy on_save=save>
            <strong>{current}</strong>
            <div data-session-mode="" on:change=move |_| {provider.set(String::new()); model.set(String::new());confirmed.set(false);message.set(String::new());}>
                <Select label=tr!("front.routingForm.mode") choices=modes value=mode titled=true />
            </div>
            {move || (mode.get()=="switch").then(|| view!{
                <div data-session-provider="" on:change=move |_| {model.set(String::new());confirmed.set(false);}>
                    <Select label=tr!("front.settings.pilot") choices=providers.clone() value=provider titled=true />
                </div>
            })}
            {move || {
                let kind=mode.get();
                let id=if kind=="primary" {old.clone()}else if kind=="switch"{provider.get()}else{return None};
                let selected=targets.iter().find(|t| t.id==id)?;
                let mut models=vec![Choice::new("", "—")];
                models.extend(selected.models.iter().map(|m| Choice::new(m.clone(),m.clone())));
                Some(view!{
                    <div data-session-model="" on:change=move |_| confirmed.set(false)>
                        <Select label=tr!("front.catalog.model") choices=models value=model titled=true />
                    </div>
                })
            }}
            {move || (mode.get()=="switch").then(|| view!{
                <div on:input=move |_| confirmed.set(false)>
                    <TextArea label=tr!("front.chat.message") value=message />
                </div>
                <label><input type="checkbox" prop:checked=confirmed on:change=move |e| confirmed.set(event_target_checked(&e)) />
                    {tr!("front.session.forward")}</label>
            })}
            {move || error.get().map(|why|view!{<p role="alert">{why}</p>})}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_reviewed_handoff_can_forward_history() {
        let id = Uuid::nil();
        let thread: Thread = serde_json::from_value(json!({
            "id":id,"workspace_slug":"here","provider_id":"first","model":"small","updated_at":"1"
        }))
        .unwrap();
        assert!(!thread.belongs_to(id, "other"));
        let mut options = Options {
            thread,
            targets: vec![Target {
                id: "second".to_string(),
                origin: Some("https://example.test".to_owned()),
                models: vec!["next".to_owned()],
            }],
        };
        let change = |o: &Options, model: &str, yes: bool| {
            o.choose(
                "switch",
                "second",
                model.to_owned(),
                "hello".to_owned(),
                yes,
            )
        };
        assert!(change(&options, "next", true).is_some());
        assert!(change(&options, "next", false).is_none());
        assert!(change(&options, "unknown", true).is_none());
        assert!(
            options
                .choose("primary", "second", "next".into(), String::new(), false)
                .is_none()
        );
        options.targets[0].origin = None;
        assert!(change(&options, "next", true).is_none());
    }
}
