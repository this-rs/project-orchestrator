//! Two different operations. The preview only consults the server's cached
//! facts. Testing a draft can send one or more requests to the chosen endpoint.
use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::settings::{ModelSeen, Selection};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::json;

use super::filled;
use crate::api;
use crate::tr;
use crate::ui::{Choice, Field, Form, Section, Select, TextArea};

const PREVIEW: &str = "/api/chat/effective-capabilities/preview";
const TEST: &str = "/api/chat/providers/test";

#[derive(Clone, Deserialize)]
struct Capabilities {
    images: Images,
}

#[derive(Clone, Deserialize)]
struct Images {
    value: bool,
    source: String,
    cause: String,
    #[serde(default)]
    via: Vec<Selection>,
    #[serde(default)]
    unavailable_reasons: Vec<String>,
}

#[derive(Clone, Deserialize)]
struct Report {
    ok: bool,
    health: Health,
    #[serde(default)]
    models: Vec<ModelSeen>,
    probe: Option<Probe>,
}

#[derive(Clone, Deserialize)]
struct Health {
    state: String,
    code: Option<String>,
}

#[derive(Clone, Deserialize)]
struct Probe {
    tools: bool,
    context_window: Option<u64>,
}

#[derive(Serialize)]
struct Draft {
    provider_id: String,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    project_slug: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    routing_mode: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    routing_pool: Vec<Selection>,
    explicit_model: bool,
    provider_imposed: bool,
}

fn pool(text: &str) -> Option<Vec<Selection>> {
    let mut list = Vec::new();
    for line in text.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let (provider, model) = line.split_once(char::is_whitespace)?;
        let item = Selection {
            provider: provider.into(),
            model: model.trim().into(),
        };
        if !list.contains(&item) {
            list.push(item);
        }
    }
    Some(list)
}

// Both forms keep their results only while the matching draft is open.
// Changing any field clears the previous verdict.
#[component]
fn Check<R: Clone + DeserializeOwned + Send + Sync + 'static>(
    open: RwSignal<bool>,
    title: String,
    action: String,
    at: &'static str,
    request: impl Fn() -> Result<serde_json::Value, String> + Send + 'static,
    render: fn(R) -> AnyView,
    children: Children,
) -> impl IntoView {
    let busy = RwSignal::new(false);
    let response = RwSignal::new(None::<Result<R, String>>);
    let submit = move || {
        let body = match request() {
            Ok(body) => body,
            Err(why) => {
                response.set(Some(Err(why)));
                return;
            }
        };
        response.set(None);
        busy.set(true);
        leptos::task::spawn_local(async move {
            let result = api::write::<R>(Method::POST, at, &body).await;
            response.try_set(Some(result.map_err(|why| why.said())));
            busy.try_set(false);
        });
    };
    view! {
        <Form title=title open=open save=action busy=busy on_save=submit>
            <fieldset disabled=busy on:input=move |_| response.set(None) on:change=move |_| response.set(None)>
                {children()}
            </fieldset>
            {move || response.get().map(|result| match result {
                Ok(data) => render(data),
                Err(message) => view! {<p role="alert" class="vw-champ-erreur">{message}</p>}.into_any(),
            })}
        </Form>
    }
}

#[component]
fn Preview(open: RwSignal<bool>) -> impl IntoView {
    let field = || RwSignal::new(String::new());
    let (project, provider, model, mode, pairs) = (field(), field(), field(), field(), field());
    let explicit = RwSignal::new(false);
    let imposed = RwSignal::new(false);
    let modes = vec![
        Choice::new("", tr!("forms.default")),
        Choice::new("primary", tr!("front.routingForm.primary")),
        Choice::new("mixed", tr!("front.checks.mixed")),
        Choice::new("full", tr!("front.routingForm.full")),
    ];
    let request = move || {
        let (Some(provider_id), Some(model)) = (filled(provider), filled(model)) else {
            return Err(tr!("forms.error.required"));
        };
        let routing_pool = pool(&pairs.get_untracked()).ok_or_else(|| tr!("front.checks.pool"))?;
        Ok(json!(Draft {
            provider_id,
            model,
            project_slug: filled(project),
            routing_mode: filled(mode),
            routing_pool,
            explicit_model: explicit.get_untracked(),
            provider_imposed: imposed.get_untracked(),
        }))
    };
    let render = |data: Capabilities| {
        let images = data.images;
        // A cold or unavailable pool cannot prove a lack of image support.
        let verdict = if images.value {
            tr!("front.checks.images")
        } else {
            tr!("front.checks.unknown")
        };
        let routes = images
            .via
            .iter()
            .map(|s| format!("{} · {}", s.provider, s.model))
            .collect::<Vec<_>>()
            .join(", ");
        view! {
            <div role="status">
                <strong>{verdict}</strong>
                <p><code>{images.source}</code>" · "<code>{images.cause}</code></p>
                <p>{routes}</p>
                <p>{images.unavailable_reasons.join(", ")}</p>
            </div>
        }
        .into_any()
    };
    view! {
        <Check title=tr!("front.checks.capabilities") open=open action=tr!("front.checks.preview") at=PREVIEW request=request render=render>
            <Field label=tr!("front.settings.id") value=provider autofocus=true />
            <Field label=tr!("front.catalog.model") value=model />
            <Field label=tr!("front.checks.project") value=project />
            <Select label=tr!("front.routingForm.mode") choices=modes value=mode titled=true />
            <TextArea label=tr!("front.checks.pool") value=pairs />
            <label><input type="checkbox" prop:checked=explicit on:change=move |e| explicit.set(event_target_checked(&e)) />
                {tr!("front.checks.pinModel")}
            </label>
            <label><input type="checkbox" prop:checked=imposed on:change=move |e| imposed.set(event_target_checked(&e)) />
                {tr!("front.checks.pinProvider")}
            </label>
        </Check>
    }
}

#[component]
fn TryDraft(open: RwSignal<bool>) -> impl IntoView {
    let origin = RwSignal::new(String::new());
    let model = RwSignal::new(String::new());
    let request = move || {
        let (Some(base_url), Some(default_model)) = (filled(origin), filled(model)) else {
            return Err(tr!("forms.error.required"));
        };
        // Same URL contract as creating an instance. Never copy a saved
        // credential reference, CLI settings, messages or project context.
        let safe = web_sys::Url::new(&base_url).is_ok_and(|at| {
            matches!(at.protocol().as_str(), "http:" | "https:")
                && at.username().is_empty()
                && at.password().is_empty()
                && at.search().is_empty()
                && at.hash().is_empty()
        });
        if !safe {
            return Err(tr!("front.settings.invalid"));
        }
        Ok(json!({
            "kind": "openai_compatible",
            "base_url": base_url,
            "default_model": default_model,
            "credential_ref": "none"
        }))
    };
    let render = |data: Report| {
        let models = data
            .models
            .into_iter()
            .map(|m| m.id)
            .collect::<Vec<_>>()
            .join(", ");
        let tools = data.probe.as_ref().is_some_and(|p| p.tools);
        let window = data.probe.and_then(|p| p.context_window);
        let success = data.ok && data.health.state == "ok" && tools;
        let verdict = if success {
            tr!("front.checks.passed")
        } else {
            tr!("front.checks.failed")
        };
        view! {
            <div role=if success { "status" } else { "alert" }>
                <strong>{verdict}</strong>
                <p><code>{data.health.state}</code>" "<code>{data.health.code}</code></p>
                <p>{models}</p>
                {window.map(|n| view! { <p>{tr!("front.checks.window")}" "{n}</p> })}
            </div>
        }
        .into_any()
    };
    view! {
        <Check title=tr!("front.checks.provider") open=open action=tr!("front.checks.test") at=TEST request=request render=render>
            <p class="po-hint">{tr!("front.checks.warning")}</p>
            <Field label=tr!("front.settings.base") value=origin kind="url" autofocus=true />
            <Field label=tr!("front.catalog.model") value=model />
        </Check>
    }
}

#[component]
pub(super) fn Checks() -> impl IntoView {
    let preview = RwSignal::new(false);
    let test = RwSignal::new(false);
    view! {
        <Section title=tr!("front.checks.capabilities") action=ViewFnOnce::from(move || view! {
            <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| preview.set(true)>
                {tr!("front.checks.preview")}
            </button>
        })>
            <p class="po-hint">{tr!("front.checks.readOnly")}</p>
            {move || preview.get().then(|| view! { <Preview open=preview /> })}
        </Section>
        <Section title=tr!("front.checks.provider") action=ViewFnOnce::from(move || view! {
            <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| test.set(true)>
                {tr!("front.checks.test")}
            </button>
        })>
            <p class="po-hint">{tr!("front.checks.warning")}</p>
            {move || test.get().then(|| view! { <TryDraft open=test /> })}
        </Section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_pair_per_line_and_no_implicit_provider() {
        let parsed = pool(" local model-a\ncloud vendor/model-b\nlocal model-a ").unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].provider, "local");
        assert_eq!(parsed[1].model, "vendor/model-b");
        assert!(pool("only-provider").is_none());
        assert_eq!(pool("  \n"), Some(vec![]));
    }
}
