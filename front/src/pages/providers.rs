//! The engines that conversations run on: Claude Code, and those that somebody plugged in. Whether each answers now, who
//! is asked first, and how to plug another one in.

mod add;
mod consents;
mod edit;
mod key;
mod machine;
mod one;
mod roles;
mod rules;

use std::collections::HashMap;

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::engines::{Engine, Engines, Fault, Health};

use self::add::Add;
pub use self::one::Provider;
use self::roles::{Roles, first_asked};
use self::rules::{key_name, kind_name};
use crate::api::{self, Failure, encoded};
use crate::reading::{Reading, Shape, reading};
use crate::session::{self, Session};
use crate::talk::fault::{self, Fix};
use crate::tr;
use crate::ui::{Explained, Fact, Page, Row, Rows, RowsToCome, Tone, TryAgain, icon};

const PROVIDERS: &str = "/api/chat/providers";
/// These screens.
pub const PAGE: &str = "/next/providers";
pub const CLAUDE_CODE: &str = "claude-code";

fn at(id: &str) -> String {
    format!("{PROVIDERS}/{}", encoded(id))
}

/// The page of one of them.
pub fn page_of(id: &str) -> String {
    format!("{PAGE}/{}", encoded(id))
}

/// Why it was not done, in the words of whoever is here when it is known, and in those of the server when it is not.
fn said(why: &Failure) -> String {
    let known = why.fault().and_then(fault::known);
    known
        .and_then(|it| fault::explains(&it, None, None))
        .unwrap_or_else(|| why.said())
}

/// Somebody signed in. Nobody plugs anything in a server where one does not: what it runs could not be told apart.
fn can_change() -> bool {
    matches!(session::using().get_untracked(), Session::In(Some(_)))
}

/// What an engine that does not answer says of itself, as a refusal says it.
fn trouble(it: &Health, id: &str) -> Option<Fault> {
    let by_state = match it.state.as_str() {
        "auth_required" => "auth_required",
        "unreachable" => "endpoint_unreachable",
        "cli_not_found" => "cli_not_found",
        _ => "",
    };
    let code = it
        .code
        .as_deref()
        .filter(|code| fault::title(code).is_some());
    let code = code.unwrap_or(by_state);
    (!code.is_empty() && it.state != "ok").then(|| Fault {
        code: code.to_string(),
        message: it.reason.clone().unwrap_or_default(),
        provider_id: Some(id.to_string()),
        action: it.action.clone(),
        ..Fault::default()
    })
}

/// How it is, in a word.
fn stands(it: &Health, engine: &Engine) -> (Tone, String) {
    if it.state == "ok" {
        return (Tone::Success, tr!("providerAdmin.common.status.connected"));
    }
    let Some(why) = trouble(it, &engine.id) else {
        return (Tone::Muted, tr!("providerAdmin.common.status.unchecked"));
    };
    match why.code.as_str() {
        "credentials_locked" => (
            Tone::Warning,
            tr!("providerAdmin.common.status.vaultLocked"),
        ),
        "unauthorized" => (Tone::Danger, tr!("providerAdmin.common.status.keyRefused")),
        "auth_required" => {
            let says = match fault::fix(&why, Some(engine)) {
                Fix::Safe => tr!("providerErrors.titles.vaultKeyAccess"),
                Fix::Variable(_) => tr!("providerAdmin.common.status.keyMissing"),
                _ => tr!("providerAdmin.common.status.loginRequired"),
            };
            (Tone::Warning, says)
        }
        "endpoint_unreachable" => (Tone::Danger, tr!("providerAdmin.common.status.unreachable")),
        _ => (Tone::Danger, fault::named(&why, Some(engine))),
    }
}

#[component]
fn Stands(health: Memo<Option<Health>>, engine: Memo<Option<Engine>>) -> impl IntoView {
    move || {
        let engine = engine.get()?;
        let (tone, says) = match health.get() {
            Some(it) => stands(&it, &engine),
            None => (Tone::Muted, tr!("front.engines.asking")),
        };
        let drawing = match health.read().is_some() {
            true => tone.icon(),
            false => lu::LuLoaderCircle,
        };
        Some(
            view! { <span class=format!("po-status {}", tone.class())>{icon(drawing)}{says}</span> },
        )
    }
}

/// How each is, asked of each once the list is there. The list itself knows it of Claude Code alone.
fn asks_each(engines: Reading<Engines>) -> RwSignal<HashMap<String, Health>> {
    let known = RwSignal::new(HashMap::new());
    Effect::new(move |_| {
        for it in engines.ready().map(|it| it.providers).unwrap_or_default() {
            if it.id == CLAUDE_CODE {
                known.update(|known| drop(known.insert(it.id, it.health)));
                continue;
            }
            leptos::task::spawn_local(async move {
                let asked = api::get::<Health>(&format!("{}/status", at(&it.id))).await;
                let now = asked.unwrap_or_default();
                known.try_update(|known| known.insert(it.id, now));
            });
        }
    });
    known
}

#[component]
fn EngineRow(
    it: Engine,
    known: RwSignal<HashMap<String, Health>>,
    /// Who is asked first.
    roles: Reading<po_contract::settings::Roles>,
    default: Memo<Option<String>>,
) -> impl IntoView {
    let id = StoredValue::new(it.id.clone());
    let health = Memo::new(move |_| id.with_value(|id| known.read().get(id).cloned()));
    let engine = Memo::new({
        let it = it.clone();
        move |_| Some(it.clone())
    });
    let tone = {
        let it = it.clone();
        Signal::derive(move || {
            let health = health.read();
            health
                .as_ref()
                .map_or(Tone::Muted, |health| stands(health, &it).0)
        })
    };
    let href = page_of(&it.id);
    let origin = it.endpoint_origin.clone();
    let key =
        (it.credential != "none" && !it.credential.is_empty()).then(|| key_name(&it.credential));
    let kind = kind_name(&it.kind);
    // What it is called says it already.
    let kind = (kind != it.label).then_some(kind);
    let first = move || {
        let id = id.get_value();
        first_asked(&roles.ready().unwrap_or_default(), &default.read(), &id)
            .into_iter()
            .map(|says| view! { <Fact drawing=lu::LuStar says=says /> })
            .collect_view()
    };
    let model = it.models.first().map(|it| it.id.clone());
    view! {
        <Row title=it.label href=href tone=tone
            facts=ViewFnOnce::from(move || view! {
                <Stands health=health engine=engine />
                {first}
                {kind.map(|it| view! { <Fact says=it /> })}
                {origin.map(|it| view! { <span class="po-fact po-fact--whole"><bdi>{it}</bdi></span> })}
                {model.map(|it| view! { <Fact drawing=lu::LuCpu title=tr!("providerAdmin.form.defaultModel") says=it /> })}
                {key.map(|it| view! { <Fact drawing=lu::LuKeyRound says=it /> })}
            }) />
    }
}

#[component]
pub fn Providers() -> impl IntoView {
    let engines: Reading<Engines> = reading(|| api::get(PROVIDERS));
    let roles = reading(|| api::get(roles::AT));
    let known = asks_each(engines);
    let adds = RwSignal::new(false);
    let again = Callback::new(move |()| engines.again());
    let all = Memo::new(move |_| engines.ready().map(|it| it.providers).unwrap_or_default());
    let default = Memo::new(move |_| engines.ready()?.default_provider);
    let shape = Memo::new(move |_| engines.state.with(|answer| Shape::of(answer, |_| false)));
    let add = move || {
        can_change().then(|| {
            view! {
                <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| adds.set(true)>
                    {icon(lu::LuPlus)}{tr!("providerAdmin.settings.addProvider")}
                </button>
            }
        })
    };
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Shape::Failed(why) => {
            view! { <TryAgain title=tr!("providerAdmin.settings.loadFailed") why=why again=again /> }
                .into_any()
        }
        _ => view! {
            <Rows label=tr!("providerAdmin.instances.listAria")>
                <For each=move || all.get() key=|it| (it.id.clone(), it.label.clone(), it.credential.clone(), it.endpoint_origin.clone()) let(it)>
                    <EngineRow it=it known=known roles=roles default=default />
                </For>
            </Rows>
            {move || (all.read().len() == 1).then(|| view! { <p class="po-low">{tr!("front.engines.onlyClaude")}</p> })}
        }
        .into_any(),
    }
    };
    let taken = move || {
        all.read()
            .iter()
            .map(|it| it.id.clone())
            .collect::<Vec<_>>()
    };
    view! {
        <main class="po-alone">
            <Page title=tr!("front.settings.providers") says=tr!("providerAdmin.settings.instancesDescription")
                action=ViewFnOnce::from(move || view! {
                    <div class="po-thing-does"><a class="vw-bouton" href="/next/">{tr!("nav.workspaces")}</a>{add()}</div>
                })
                under=ViewFnOnce::from(move || view! {
                    <Explained key="providers" what=tr!("front.engines.what") why=tr!("front.engines.why") different=tr!("front.engines.different") />
                })>
                {list}
                <Roles engines=engines roles=roles />
            </Page>
        </main>
        {move || adds.get().then(|| view! { <Add taken=untrack(taken) open=adds on_done=again /> })}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn engine() -> Engine {
        let it = json!({"id": "deepseek", "kind": "openai_compatible", "label": "DeepSeek", "credential": "vault:deepseek",
            "health": {"state": "unknown"}});
        serde_json::from_value(it).unwrap()
    }

    #[test]
    fn how_it_is_says_what_there_is_to_do() {
        let health = |state: &str, code: Option<&str>, action: Option<&str>| Health {
            state: state.into(),
            code: code.map(str::to_string),
            action: action.map(str::to_string),
            reason: None,
        };
        let of = |it: Health| stands(&it, &engine());
        assert_eq!(of(health("ok", None, None)).0, Tone::Success);
        assert_eq!(of(health("unknown", None, None)).0, Tone::Muted);
        let locked = of(health("auth_required", Some("credentials_locked"), None));
        assert_eq!(
            locked,
            (
                Tone::Warning,
                tr!("providerAdmin.common.status.vaultLocked")
            )
        );
        // The hint of the server says where its key is read.
        let missing = of(health(
            "auth_required",
            Some("auth_required"),
            Some("set the environment variable DEEPSEEK_API_KEY on the server"),
        ));
        assert_eq!(missing.1, tr!("providerAdmin.common.status.keyMissing"));
        assert_eq!(
            of(health("auth_required", None, None)).1,
            tr!("providerErrors.titles.vaultKeyAccess")
        );
        assert_eq!(of(health("unreachable", None, None)).0, Tone::Danger);
        // A code that these screens do not know leaves the word of the state.
        let odd = trouble(
            &health("unreachable", Some("dns_exploded"), None),
            "deepseek",
        )
        .unwrap();
        assert_eq!(odd.code, "endpoint_unreachable");
        assert_eq!(
            trouble(&health("ok", Some("unauthorized"), None), "deepseek"),
            None
        );
    }

    #[test]
    fn the_page_of_a_machine_has_its_whole_name() {
        assert_eq!(
            page_of("claude-code@gpu"),
            "/next/providers/claude-code%40gpu"
        );
    }
}
