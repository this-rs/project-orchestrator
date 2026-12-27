//! Both endpoints read live defaults. The server also tries to save them in
//! config.yaml when a file is configured. A GET cannot confirm that disk write.
use gloo_net::http::Method;
use leptos::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{save_button, show};
use crate::api;
use crate::reading::reading;
use crate::tr;
use crate::ui::{Choice, Facts, Field, Form, Section, Select, TextArea, use_notices};

const PERMISSIONS: &str = "/api/chat/config/permissions";
const CONFIG: &str = "/api/chat/config";

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
struct Settings {
    mode: String,
    allowed_tools: Vec<String>,
    disallowed_tools: Vec<String>,
    default_model: String,
    process_path: Option<String>,
    claude_cli_path: Option<String>,
    auto_update_cli: Option<bool>,
    auto_update_app: Option<bool>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

fn body(at: &str, before: &Settings, after: &Settings) -> Value {
    // PUT replaces all three fields. Omitting either list would install a
    // server default, potentially granting tools that had been removed.
    if at == PERMISSIONS {
        return json!({
            "mode": after.mode,
            "allowed_tools": after.allowed_tools,
            "disallowed_tools": after.disallowed_tools,
        });
    }
    // PATCH ignores null. Only an explicit empty string removes a path.
    let old = json!(before);
    let next = json!(after);
    let mut changes = Map::new();
    for key in [
        "mode",
        "allowed_tools",
        "disallowed_tools",
        "auto_update_cli",
        "auto_update_app",
        "process_path",
        "claude_cli_path",
    ] {
        if old[key] != next[key] {
            let value = match &next[key] {
                Value::Null if matches!(key, "process_path" | "claude_cli_path") => json!(""),
                value => value.clone(),
            };
            changes.insert(key.to_owned(), value);
        }
    }
    Value::Object(changes)
}

async fn apply(at: &'static str, before: Settings, after: Settings) -> Result<(), String> {
    let get = || async { api::get::<Settings>(at).await.map_err(|e| e.said()) };
    // These routes do not implement If-Match. Check both sides of the write.
    if get().await? != before {
        return Err(tr!("front.catalogPolicy.stale"));
    }
    if before == after {
        return Ok(());
    }
    let data = body(at, &before, &after);
    let method = if at == PERMISSIONS {
        Method::PUT
    } else {
        Method::PATCH
    };
    let reply = api::write::<Value>(method, at, &data)
        .await
        .map_err(|e| e.said())?;
    // The PUT response omits default_model, which must survive in both GETs.
    let agreed = if at == PERMISSIONS {
        reply == data
    } else {
        serde_json::from_value::<Settings>(reply).is_ok_and(|value| value == after)
    };
    if get().await? != after || !agreed {
        return Err(tr!("front.catalogPolicy.unverified"));
    }
    Ok(())
}

fn patterns(original: &[String], edited: &str) -> Vec<String> {
    if edited == original.join("\n") {
        return original.to_vec();
    }
    edited
        .lines()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

fn modes(current: &str) -> Vec<Choice> {
    let mut choices = vec![
        Choice::new("default", tr!("front.chatPolicy.ask")),
        Choice::new("plan", tr!("front.chatPolicy.plan")),
        Choice::new("acceptEdits", tr!("front.chatPolicy.edits")),
        Choice::new("bypassPermissions", tr!("front.chatPolicy.trust")),
    ];
    // Keep an alias from a different server version verbatim.
    if !choices.iter().any(|c| c.value == current) {
        choices.push(Choice::new(current, current));
    }
    choices
}

#[component]
fn Toggle(label: String, value: RwSignal<Option<bool>>) -> impl IntoView {
    value.get_untracked().map(|_| {
        view! {
            <label><input type="checkbox" prop:checked=move || value.get() == Some(true)
                on:change=move |e| value.set(Some(event_target_checked(&e))) />
                {label}
            </label>
        }
    })
}

#[component]
fn Edit(
    title: String,
    open: RwSignal<bool>,
    at: &'static str,
    current: Settings,
    done: Callback<()>,
) -> impl IntoView {
    let choices = modes(&current.mode);
    let mode = RwSignal::new(current.mode.clone());
    let allow = RwSignal::new(current.allowed_tools.join("\n"));
    let deny = RwSignal::new(current.disallowed_tools.join("\n"));
    let path = RwSignal::new(current.process_path.clone().unwrap_or_default());
    let cli = RwSignal::new(current.claude_cli_path.clone().unwrap_or_default());
    let app_updates = RwSignal::new(current.auto_update_app);
    let cli_updates = RwSignal::new(current.auto_update_cli);
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let notices = use_notices();
    let save = move || {
        let before = current.clone();
        let mut after = before.clone();
        after.mode = mode.get_untracked();
        after.allowed_tools = patterns(&before.allowed_tools, &allow.read_untracked());
        after.disallowed_tools = patterns(&before.disallowed_tools, &deny.read_untracked());
        if at == CONFIG {
            let changed = |old: &Option<String>, input: RwSignal<String>| {
                let value = input.get_untracked();
                if value == old.as_deref().unwrap_or_default() {
                    old.clone()
                } else {
                    Some(value).filter(|s| !s.is_empty())
                }
            };
            after.process_path = changed(&before.process_path, path);
            after.claude_cli_path = changed(&before.claude_cli_path, cli);
            after.auto_update_cli = cli_updates.get_untracked();
            after.auto_update_app = app_updates.get_untracked();
        }
        error.set(None);
        busy.set(true);
        leptos::task::spawn_local(async move {
            let result = apply(at, before, after).await;
            busy.try_set(false);
            match result {
                Ok(()) => {
                    open.try_set(false);
                    done.try_run(());
                    notices.done(tr!("front.chatPolicy.applied"));
                }
                Err(why) => {
                    error.try_set(Some(why));
                }
            }
        });
    };
    view! {
        <Form title=title open=open busy=busy save=tr!("siteKnowledge.decision.save") on_save=save>
            <p class="po-hint">{tr!("front.chatPolicy.scope")}</p>
            <fieldset disabled=busy>
                <Select label=tr!("front.chatPolicy.mode") value=mode choices=choices titled=true />
                <p class="po-hint">{tr!("front.chatPolicy.lines")}</p>
                <TextArea label=tr!("front.chatPolicy.allow") value=allow />
                <TextArea label=tr!("front.chatPolicy.deny") value=deny />
                {(at == CONFIG).then(|| view! {
                    <Field label=tr!("front.chatPolicy.path") value=path />
                    <Field label=tr!("front.chatPolicy.cli") value=cli />
                    <p class="po-hint">{tr!("front.chatPolicy.clear")}</p>
                    <Toggle label=tr!("front.chatPolicy.updateCli") value=cli_updates />
                    <Toggle label=tr!("front.chatPolicy.updateApp") value=app_updates />
                })}
            </fieldset>
            {move || error.get().map(|why| view! {<p class="vw-champ-erreur" role="alert">{why}</p>})}
        </Form>
    }
}

#[component]
pub(super) fn ChatPolicy() -> impl IntoView {
    let permissions = reading(|| api::get::<Settings>(PERMISSIONS));
    let config = reading(|| api::get::<Settings>(CONFIG));
    let done = Callback::new(move |()| {
        permissions.again();
        config.again();
    });
    let panels = [
        (
            PERMISSIONS,
            permissions,
            tr!("front.chatPolicy.permissions"),
        ),
        (CONFIG, config, tr!("front.chatPolicy.config")),
    ];
    panels.into_iter().map(move |(at, source, name)| {
        show(source, move |current| {
            let open = RwSignal::new(false);
            let title = name.clone();
            let items = if at == PERMISSIONS {
                vec![
                    (tr!("front.chatPolicy.mode"),current.mode.clone().into_any()),
                    (tr!("front.chatPolicy.allow"),current.allowed_tools.join(", ").into_any()),
                    (tr!("front.chatPolicy.deny"),current.disallowed_tools.join(", ").into_any()),
                ]
            } else {
                vec![(tr!("front.catalog.model"),current.default_model.clone().into_any())]
            };
            view! {
                <Section title=name.clone() action=ViewFnOnce::from(move || save_button(open))>
                    <p class="po-hint">{tr!("front.chatPolicy.scope")}</p>
                    <Facts items=items />
                    {move || open.get().then(||view! {
                        <Edit title=title.clone() open=open at=at current=current.clone() done=done />
                    })}
                </Section>
            }.into_any()
        })
    }).collect_view()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn initial() -> Settings {
        serde_json::from_value(json!({
            "mode": "ask", "allowed_tools": [], "disallowed_tools": ["example(foo, bar)"],
            "default_model": "local", "process_path": "/example", "claude_cli_path": null,
            "auto_update_cli": false, "auto_update_app": true, "unknown": 19,
        }))
        .unwrap()
    }

    #[test]
    fn permission_replacement_includes_empty_allow_and_excludes_other_settings() {
        let before = initial();
        let mut after = before.clone();
        after.mode = "plan".into();
        assert_eq!(
            body(PERMISSIONS, &before, &after),
            json!({
                "mode":"plan","allowed_tools":[],"disallowed_tools":["example(foo, bar)"]
            })
        );
    }

    #[test]
    fn partial_edit_sends_only_changed_fields_and_resets_paths_explicitly() {
        let before = initial();
        assert_eq!(body(CONFIG, &before, &before), json!({}));
        let mut after = before.clone();
        after.process_path = None;
        after.auto_update_app = Some(false);
        assert_eq!(
            body(CONFIG, &before, &after),
            json!({"process_path":"","auto_update_app":false})
        );
        assert_eq!(
            patterns(&before.disallowed_tools, "example(foo, bar)\n\nother"),
            ["example(foo, bar)", "other"]
        );
    }
}
