//! Declaring a search engine neither runs a search nor grants access. Neural
//! routing parameters belong to the running server, not to the project.
use super::super::parts::{AddButton, filled, sends};
use super::*;
use crate::ui::{Field, Form};
use serde::Deserialize;
use serde_json::{Value, json};

const ENGINES: &str = "/api/chat/search-engines";
const CONFIG: &str = "/api/neural-routing/config";

#[derive(Clone, PartialEq, Deserialize)]
struct Engine {
    id: String,
    engine: String,
    origin: Option<String>,
}

#[component]
pub(super) fn SearchEngines() -> impl IntoView {
    let list = reading(|| api::get::<Vec<Engine>>(ENGINES));
    let open = RwSignal::new(false);
    let add = ViewFnOnce::from(move || {
        view! {
            <AddButton says=tr!("front.searchSettings.add") on_press=move || open.set(true) />
            {refresh(list)}
        }
    });
    view! {
        <Section title=tr!("front.searchSettings.engines") action=add>
            <p>{tr!("front.ops.global")}</p>
            {show(list, |all| rows(all, |item| {
                let info = item.origin.map_or_else(||item.engine.clone(), |origin|format!("{} · {origin}",item.engine));
                view! {<Row title=item.id says=info />}
            }))}
            <Show when=move ||open.get()><Register open=open list=list /></Show>
        </Section>
    }
}

// Ask for metadata only when Brave is selected. There is deliberately no
// free-text credential field, and no unlock or grant action.
#[derive(Clone, PartialEq, Deserialize)]
struct Names {
    secrets: Vec<Name>,
}

#[derive(Clone, PartialEq, Deserialize)]
struct Name {
    name: String,
}

#[component]
fn VaultName(selected: RwSignal<String>) -> impl IntoView {
    let names = reading(|| api::get::<Names>("/api/vault"));
    show(names, move |names| {
        let mut choices = vec![Choice::new("", tr!("front.anchorForm.choose"))];
        choices.extend(
            names
                .secrets
                .into_iter()
                .map(|n| Choice::new(n.name.clone(), n.name)),
        );
        view! {<Select label=tr!("front.searchSettings.reference") choices=choices value=selected titled=true />}.into_any()
    })
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 48
        && !id.starts_with('-')
        && id != "obscura-builtin"
        && id
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

#[component]
fn Register(open: RwSignal<bool>, list: Reading<Vec<Engine>>) -> impl IntoView {
    let kind = RwSignal::new("searxng".to_owned());
    let choices = vec![
        Choice::new("searxng", "SearXNG"),
        Choice::new("obscura", "Obscura"),
        Choice::new("brave", "Brave"),
    ];
    let id = RwSignal::new(String::new());
    let url = RwSignal::new(String::new());
    let key = RwSignal::new(String::new());
    let error = RwSignal::new(None::<String>);
    let busy = RwSignal::new(false);
    let notices = use_notices();
    let save = move || {
        let Some(id) = filled(id).filter(|s| valid_id(s)) else {
            return error.set(Some(tr!("front.searchSettings.idHint")));
        };
        let engine = kind.get_untracked();
        let mut draft = json!({"engine":engine, "id":id});
        match engine.as_str() {
            "searxng" => {
                let Some(base) = filled(url).filter(|s| {
                    web_sys::Url::new(s).is_ok_and(|at| {
                        matches!(at.protocol().as_str(), "http:" | "https:")
                            && at.username().is_empty()
                            && at.password().is_empty()
                            && at.search().is_empty()
                            && at.hash().is_empty()
                    })
                }) else {
                    return error.set(Some(tr!("front.settings.invalid")));
                };
                draft["base_url"] = json!(base);
            }
            "brave" => {
                let Some(name) = filled(key) else {
                    return error.set(Some(tr!("forms.error.required")));
                };
                draft["credential_ref"] = json!(format!("vault:{name}"));
            }
            "obscura" => (),
            _ => return error.set(Some(tr!("forms.error.required"))),
        }
        error.set(None);
        sends(
            draft,
            Method::POST,
            ENGINES.into(),
            open,
            busy,
            error,
            move || {
                list.again();
                notices.done(tr!("front.catalog.saved"));
            },
        );
    };
    view! {
        <Form title=tr!("front.searchSettings.add") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <p>{tr!("front.searchSettings.scope")}</p>
            <Field label=tr!("front.searchSettings.id") value=id autofocus=true />
            <p class="po-hint">{tr!("front.searchSettings.idHint")}</p>
            <Select label=tr!("front.searchSettings.engine") choices=choices value=kind titled=true />
            <Show when=move ||kind.read().as_str()=="searxng">
                <Field label=tr!("front.settings.base") value=url />
            </Show>
            <Show when=move ||kind.read().as_str()=="brave"><VaultName selected=key /></Show>
            {move ||error.get().map(|why|view!{<p role="alert">{why}</p>})}
        </Form>
    }
}

// GET nests these settings. PUT takes a flat partial update. Leave the master
// switch to the existing enable/disable action and never resubmit other fields.
#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Config {
    mode: String,
    inference: Inference,
    collection: Collection,
    nn: Neighbors,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Inference {
    timeout_ms: u64,
    nn_fallback: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Collection {
    enabled: bool,
    buffer_size: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Neighbors {
    top_k: u32,
    min_similarity: f32,
    max_route_age_days: u32,
}

async fn config() -> api::Asked<Config> {
    #[derive(Deserialize)]
    struct Response {
        config: Config,
    }
    Ok(api::get::<Response>(CONFIG).await?.config)
}

impl Config {
    fn fields(&self) -> Value {
        json!({
            "mode": self.mode,
            "inference_timeout_ms": self.inference.timeout_ms,
            "nn_fallback": self.inference.nn_fallback,
            "collection_enabled": self.collection.enabled,
            "collection_buffer_size": self.collection.buffer_size,
            "nn_top_k": self.nn.top_k,
            "nn_min_similarity": self.nn.min_similarity,
            "nn_max_route_age_days": self.nn.max_route_age_days,
        })
    }

    fn changes(&self, before: &Self) -> Value {
        let mut changes = self.fields();
        let old = before.fields();
        if let Value::Object(ref mut fields) = changes {
            fields.retain(|key, value| old[key] != *value);
        }
        changes
    }
}

async fn apply(before: Config, next: Config) -> Result<(), String> {
    if config().await.map_err(|e| e.said())? != before {
        return Err(tr!("front.routingForm.stale"));
    }
    let changes = next.changes(&before);
    let result: Value = api::write(Method::PUT, CONFIG, &changes)
        .await
        .map_err(|e| e.said())?;
    if result["ok"] != true || config().await.map_err(|e| e.said())? != next {
        return Err(tr!("front.routingForm.unconfirmed"));
    }
    Ok(())
}

#[component]
pub(super) fn RouterSettings(status: Reading<op::Routing>) -> impl IntoView {
    let open = RwSignal::new(false);
    view! {
        <button type="button" class="vw-bouton" on:click=move |_| open.set(true)>{tr!("front.searchSettings.config")}</button>
        <Show when=move ||open.get()>
            {show(reading(config), move |before| view!{<Edit open=open before=before status=status />}.into_any())}
        </Show>
    }
}

fn positive<T: std::str::FromStr + Default + PartialOrd>(field: RwSignal<String>) -> Option<T> {
    filled(field)?
        .parse::<T>()
        .ok()
        .filter(|n| *n > T::default())
}

#[component]
fn Edit(open: RwSignal<bool>, before: Config, status: Reading<op::Routing>) -> impl IntoView {
    let mode = RwSignal::new(before.mode.clone());
    let choices = vec![
        Choice::new("nn", tr!("front.searchSettings.nearest")),
        Choice::new("full", tr!("front.searchSettings.full")),
    ];
    let timeout = RwSignal::new(before.inference.timeout_ms.to_string());
    let fallback = RwSignal::new(before.inference.nn_fallback);
    let collect = RwSignal::new(before.collection.enabled);
    let buffer = RwSignal::new(before.collection.buffer_size.to_string());
    let top = RwSignal::new(before.nn.top_k.to_string());
    let similarity = RwSignal::new(before.nn.min_similarity.to_string());
    let age = RwSignal::new(before.nn.max_route_age_days.to_string());
    let draft = move || {
        let mode = mode.get_untracked();
        if !matches!(mode.as_str(), "nn" | "full") {
            return None;
        }
        let score = filled(similarity)?.replace(',', ".").parse::<f32>().ok()?;
        if !(0.0..=1.0).contains(&score) {
            return None;
        }
        Some(Config {
            mode,
            inference: Inference {
                timeout_ms: positive(timeout)?,
                nn_fallback: fallback.get_untracked(),
            },
            collection: Collection {
                enabled: collect.get_untracked(),
                buffer_size: positive(buffer)?,
            },
            nn: Neighbors {
                top_k: positive(top)?,
                min_similarity: score,
                max_route_age_days: positive(age)?,
            },
        })
    };
    let error = RwSignal::new(None::<String>);
    let busy = RwSignal::new(false);
    let notices = use_notices();
    let save = move || {
        let Some(next) = draft() else {
            return error.set(Some(tr!("front.searchSettings.invalid")));
        };
        if next == before {
            return open.set(false);
        }
        let before = before.clone();
        error.set(None);
        busy.set(true);
        leptos::task::spawn_local(async move {
            let result = apply(before, next).await;
            if busy.is_disposed() {
                return;
            }
            busy.set(false);
            status.again();
            match result {
                Ok(()) => {
                    open.set(false);
                    notices.done(tr!("front.catalog.saved"));
                }
                Err(why) => error.set(Some(why)),
            }
        });
    };
    view! {
        <Form title=tr!("front.searchSettings.config") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <p>{tr!("front.searchSettings.duration")}</p>
            <Select label=tr!("front.routingForm.mode") choices=choices value=mode titled=true />
            <Field label=tr!("front.searchSettings.timeout") value=timeout />
            <label><input type="checkbox" prop:checked=fallback on:change=move |e|fallback.set(event_target_checked(&e)) />" "{tr!("front.searchSettings.fallback")}</label>
            <label><input type="checkbox" prop:checked=collect on:change=move |e|collect.set(event_target_checked(&e)) />" "{tr!("front.ops.collecting")}</label>
            <Field label=tr!("front.searchSettings.buffer") value=buffer />
            <Field label=tr!("front.searchSettings.top") value=top />
            <Field label=tr!("front.searchSettings.similarity") value=similarity />
            <Field label=tr!("front.searchSettings.age") value=age />
            {move ||error.get().map(|why|view!{<p role="alert">{why}</p>})}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_the_edited_router_fields_are_written() {
        let before: Config = serde_json::from_value(json!({
            "enabled":true, "mode":"full",
            "nn":{"top_k":4,"min_similarity":0.75,"max_route_age_days":12},
            "collection":{"enabled":true,"buffer_size":99},
            "inference":{"timeout_ms":15,"nn_fallback":true}
        }))
        .unwrap();
        let mut next = before.clone();
        assert_eq!(next.changes(&before), json!({}));
        next.mode = "nn".into();
        next.nn.top_k = 3;
        next.collection.enabled = false;
        assert_eq!(
            next.changes(&before),
            json!({"mode":"nn","nn_top_k":3,"collection_enabled":false})
        );
    }

    #[test]
    fn ids_do_not_shadow_the_builtin_engine() {
        for id in ["-bad", "Bad", "bad:id", "obscura-builtin", &"x".repeat(49)] {
            assert!(!valid_id(id));
        }
        assert!(valid_id("local-proof"));
    }
}
