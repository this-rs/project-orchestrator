//! What an engine ran into, and what whoever is here can do about it: where they are, when it can be done there.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::engines::{Consented, Engine, Fault, Health};

use super::engine;
use crate::api::{self, Asked, encoded};
use crate::safe::{self, Opening};
use crate::session;
use crate::talk::fault::{self, Fix};
use crate::tr;
use crate::ui::{copied, icon, use_notices};

/// The settings of the engines. These screens do not have all of them yet: they are those of the others.
const SETTINGS: &str = "/providers";

/// What can be done from where it is said. Nothing is offered that could not be.
#[derive(Clone, Copy, Default)]
pub struct Ways {
    /// The same thing is asked again.
    pub again: Option<Callback<()>>,
    /// It is asked of another engine, and of one of its models when it is said.
    pub to: Option<Callback<(String, Option<String>)>>,
    /// The tools ask from now on.
    pub asks: Option<Callback<()>>,
    /// Another conversation.
    pub begins: Option<Callback<()>>,
    /// One read it.
    pub leaves: Option<Callback<()>>,
}

/// Says that what is said in a project may go there. None: what is outside of any, for everybody.
pub async fn allows(project: Option<&str>, provider_id: &str, origin: &str) -> Asked<()> {
    let at = match project {
        Some(slug) => format!("/api/projects/{}/llm-consent", encoded(slug)),
        None => "/api/chat/llm-consents".to_string(),
    };
    let with = Consented {
        provider_id,
        origin,
    };
    api::change(Method::PUT, &at, Some(&with)).await
}

fn settings_of(id: Option<&str>) -> String {
    match id {
        Some(id) => format!("{SETTINGS}?instance={}", encoded(id)),
        None => SETTINGS.to_string(),
    }
}

fn consents_of(project: Option<&str>) -> String {
    match project {
        Some(slug) => format!("{SETTINGS}?project={}#consent", encoded(slug)),
        None => format!("{SETTINGS}#consent"),
    }
}

fn link(to: String, says: String) -> AnyView {
    view! { <a class="po-link" href=to rel="external">{says}</a> }.into_any()
}

fn press(says: String, what: impl Fn() + 'static) -> AnyView {
    view! { <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| what()>{says}</button> }.into_any()
}

/// Asks it of this one, by the name that it has once the engines are read.
fn press_one(
    engine: String,
    says: impl Fn(String) -> String + Send + 'static,
    what: impl Fn() + 'static,
) -> AnyView {
    let says = move || says(engine::name_of(&engine));
    view! { <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| what()>{says}</button> }.into_any()
}

#[component]
pub fn Trouble(fault: Fault, #[prop(optional)] ways: Ways) -> impl IntoView {
    let project = engine::project();
    let id = StoredValue::new(fault.provider_id.clone());
    // The engines may be read after this. What they do changes, and the card stays: only what it says of them is written again.
    let engine = Memo::new(move |_| {
        let mut it = id.with_value(|id| engine::one(id.as_deref()?))?;
        it.health = Health::default();
        it.models.clear();
        Some(it)
    });
    // It was checked again, and answers now.
    let is_back = RwSignal::new(false);
    let (code, detail) = (fault.code.clone(), fault.detail.clone());
    let has_a_way = code == "credentials_locked" && ways.to.is_some();
    let detail = detail.filter(|_| {
        matches!(
            code.as_str(),
            "endpoint_unreachable" | "protocol" | "invalid_request"
        )
    });
    let it = StoredValue::new((fault, project));
    let name = move || {
        let name = id.get_value()?;
        let name = engine.get().map_or(name, |it| it.label);
        let is_one = it.with_value(|it| it.0.code != "provider_not_chosen");
        is_one.then(|| view! { <p class="po-trouble-more">{tr!("providerErrors.card.provider", provider = name)}</p> })
    };
    let title = move || match is_back.get() {
        true => tr!("providerErrors.recovered.title"),
        false => it.with_value(|it| fault::named(&it.0, engine.read().as_ref())),
    };
    let fix = Memo::new(move |_| {
        it.with_value(|(it, _)| {
            (it.code == "auth_required").then(|| fault::fix(it, engine.read().as_ref()))
        })
    });
    let says = move || {
        if is_back.get() {
            return view! { <p>{tr!("providerErrors.recovered.body")}</p> }.into_any();
        }
        let engine = engine.read();
        let (explains, server) = it.with_value(|(it, project)| {
            let explains = fault::explains(it, project.as_deref(), engine.as_ref());
            (explains, it.message.clone())
        });
        // The words of the server are there when they add something to those of whoever is here.
        const SAID: [&str; 4] = [
            "auth_required",
            "credentials_locked",
            "no_provider",
            "instance_not_found",
        ];
        let is_of_no_use = server.trim().is_empty()
            || explains.as_ref() == Some(&server)
            || it.with_value(|(it, _)| {
                let is_said = explains.is_some() && SAID.contains(&it.code.as_str());
                is_said || fault::is_about_trust(it)
            });
        view! {
            {explains.map(|it| view! { <p>{it}</p> })}
            {(!is_of_no_use).then(|| view! { <p class="po-trouble-more" dir="auto">{server}</p> })}
            <Steps fix=fix.get() of=engine.clone() />
        }
        .into_any()
    };
    let origin = Memo::new(move |_| engine.read().as_ref()?.endpoint_origin.clone());
    let does = move || {
        let (fault, project) = it.get_value();
        let (origin, fix) = (origin.get(), fix.get());
        view! { <Does fault=fault ways=ways project=project origin=origin fix=fix is_back=is_back /> }
    };
    let leaves = ways.leaves.map(|leaves| {
        view! {
            <button type="button" class="po-icon-button" aria-label=tr!("siteChat.providerState.dismiss")
                title=tr!("siteChat.providerState.dismiss") on:click=move |_| leaves.run(())>{icon(lu::LuX)}</button>
        }
    });
    view! {
        <section class="po-trouble" class=("po-trouble--way", move || has_a_way || is_back.get()) role="alert" data-fault=code>
            <p class="po-trouble-head">{icon(lu::LuTriangleAlert)}<b>{title}</b>{leaves}</p>
            {name}
            {says}
            {detail.map(|it| view! { <pre dir="ltr">{it}</pre> })}
            {does}
        </section>
    }
}

/// What has to be done somewhere else, one thing after the other.
#[component]
fn Steps(fix: Option<Fix>, of: Option<Engine>) -> impl IntoView {
    let notices = use_notices();
    match fix {
        Some(Fix::Command(command)) => {
            let text = command.clone();
            let copies = move |_| {
                copied(notices, text.clone(), tr!("siteChat.providerState.copied"));
            };
            view! {
                <p class="po-trouble-types"><code dir="ltr">{command}</code>
                    <button type="button" class="po-icon-button" aria-label=tr!("siteChat.providerState.copyAria")
                        title=tr!("siteChat.providerState.copyAria") on:click=copies>{icon(lu::LuCopy)}</button></p>
            }
            .into_any()
        }
        Some(Fix::Safe) => {
            let secret = of
                .as_ref()
                .and_then(|it| it.credential.strip_prefix("vault:"));
            let first = match secret {
                Some(name) => tr!("providerErrors.authSteps.vaultCheckKnown", secret = name),
                None => tr!("providerErrors.authSteps.vaultCheck"),
            };
            let settings = settings_of(of.as_ref().map(|it| it.id.as_str()));
            view! {
                <ol>
                    <li>{first}" "{link(safe::PAGE.to_string(), tr!("providerErrors.authSteps.openVault"))}</li>
                    <li>{tr!("providerErrors.authSteps.grant")}" "{link(settings, tr!("providerErrors.authSteps.openInstance"))}</li>
                    <li>{tr!("providerErrors.authSteps.recheck")}</li>
                </ol>
            }
            .into_any()
        }
        _ => ().into_any(),
    }
}

/// What can be done here, and where to go for the rest.
#[component]
fn Does(
    fault: Fault,
    ways: Ways,
    #[prop(optional_no_strip)] project: Option<String>,
    /// Where what is said would go.
    #[prop(optional_no_strip)]
    origin: Option<String>,
    #[prop(optional_no_strip)] fix: Option<Fix>,
    is_back: RwSignal<bool>,
) -> impl IntoView {
    let id = fault.provider_id.as_deref();
    let settings = || settings_of(id);
    let open_one = || link(settings_of(id), tr!("providerErrors.consent.openInstance"));
    let mut all: Vec<AnyView> = Vec::new();
    match fault.code.as_str() {
        "no_provider" => all.push(link(
            SETTINGS.to_string(),
            tr!("siteChat.providerState.openProviderSettings"),
        )),
        "provider_error" => all.push(link(
            SETTINGS.to_string(),
            tr!("siteChat.providerState.chooseOtherProvider"),
        )),
        "endpoint_not_allowed" => {
            let scope = fault.consent_scope.as_deref();
            let is_outside = scope == Some("no_project");
            let where_from = project.clone().filter(|_| !is_outside);
            // Nobody consents for a project that is not known, nor for everybody when they do not decide for everybody.
            let can = match scope {
                Some("project") => where_from.is_some(),
                Some("no_project") => session::decides_for_all(),
                _ => false,
            };
            match (scope, id, origin, ways.again) {
                (None, ..) => all.push(open_one()),
                (_, Some(id), Some(origin), Some(again)) if can => all.push(
                    view! { <Yes project=where_from id=id.to_string() origin=origin then=again /> }
                        .into_any(),
                ),
                (Some("no_project"), .., Some(_)) => {
                    let why = match session::decides_for_all() {
                        true => tr!("providerErrors.consent.noOrigin"),
                        false => tr!("providerErrors.consent.askAdmin"),
                    };
                    all.push(view! { <span>{why}</span> }.into_any());
                }
                _ => {}
            }
            if scope == Some("project") {
                let to = consents_of(project.as_deref());
                all.push(link(to, tr!("providerErrors.consent.review")));
            }
        }
        "origin_mismatch" => {
            let to = consents_of(project.as_deref());
            all.push(link(to, tr!("providerErrors.consent.review")));
        }
        "provider_not_chosen" => {
            let candidates = fault.candidates.clone().unwrap_or_default();
            if let Some(to) = ways.to.filter(|_| !candidates.is_empty()) {
                let one = |id: String| {
                    let says = |name: String| tr!("providerErrors.candidates.use", provider = name);
                    press_one(id.clone(), says, move || to.run((id.clone(), None)))
                };
                let label = tr!("providerErrors.candidates.label");
                let each = candidates.into_iter().map(one).collect_view();
                all.push(view! { <span class="po-trouble-line">{label}</span>{each} }.into_any());
            }
            all.push(match session::decides_for_all() {
                true => link(
                    format!("{SETTINGS}#roles"),
                    tr!("providerErrors.candidates.setPilot"),
                ),
                false => view! { <span>{tr!("providerErrors.candidates.askAdminPilot")}</span> }
                    .into_any(),
            });
        }
        "auth_required" => {
            if fix == Some(Fix::Unknown) {
                all.push(link(
                    settings(),
                    tr!("providerErrors.authSteps.openInstance"),
                ));
            }
            let id = fault.provider_id.clone();
            all.push(view! { <Looks id=id again=ways.again is_back=is_back /> }.into_any());
        }
        "credentials_locked" => match ways.again {
            Some(again) => {
                let instead = fault.fallbacks.clone().unwrap_or_default();
                all.push(view! { <Locked instead=instead again=again to=ways.to /> }.into_any());
            }
            None => all.push(link(
                safe::PAGE.to_string(),
                tr!("siteChat.providerState.unlockVault"),
            )),
        },
        "engine_unavailable" | "instance_not_found" => {
            all.extend(ways.begins.map(|begins| {
                press(
                    tr!("siteChat.providerState.startNewConversation"),
                    move || begins.run(()),
                )
            }));
        }
        "unauthorized" => all.push(open_one()),
        code if code.starts_with("endpoint_") && code != "endpoint_unreachable" => {
            all.push(open_one());
        }
        _ if fault::is_about_trust(&fault) => {
            if let Some(asks) = ways.asks {
                all.push(press(
                    tr!("siteChat.providerState.switchToAsk"),
                    move || asks.run(()),
                ));
            }
        }
        _ => {}
    }
    if fault::can_be_asked_again(&fault) {
        all.push(match ways.again {
            Some(again) => press(tr!("siteChat.providerState.retry"), move || again.run(())),
            None => view! { <span>{tr!("providerErrors.retryBySending")}</span> }.into_any(),
        });
    }
    (!all.is_empty()).then(|| view! { <div class="po-trouble-does">{all}</div> })
}

/// Says yes, and asks the same thing again.
#[component]
fn Yes(
    #[prop(optional_no_strip)] project: Option<String>,
    id: String,
    origin: String,
    then: Callback<()>,
) -> impl IntoView {
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let says = match &project {
        Some(slug) => tr!(
            "providerErrors.consent.allowProject",
            origin = origin,
            project = slug
        ),
        None => tr!("providerErrors.consent.allowNoProject", origin = origin),
    };
    let given = StoredValue::new((project, id, origin));
    let known = engine::known();
    let yes = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let (project, id, origin) = given.get_value();
            let done = allows(project.as_deref(), &id, &origin).await;
            if done.is_ok() {
                known.again();
            }
            // One left it meanwhile: nothing is sent for them.
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => then.run(()),
                Err(why) => {
                    let why = tr!("providerErrors.consent.failed", reason = why.said());
                    wrong.set(Some(why));
                }
            }
        });
    };
    view! {
        <button type="button" class="vw-bouton vw-bouton--primaire vw-bouton--petit" disabled=busy on:click=yes>{says}</button>
        {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
    }
}

fn how(it: &Health) -> String {
    match it.state.as_str() {
        "auth_required" => tr!("providers.health.auth_required"),
        "unreachable" => tr!("providers.health.unhealthy"),
        "cli_not_found" => tr!("providerErrors.titles.cli_not_found"),
        _ => tr!("providers.health.unknown"),
    }
}

/// Asks the engine again whether it knows who one is.
#[component]
fn Looks(
    id: Option<String>,
    #[prop(optional_no_strip)] again: Option<Callback<()>>,
    is_back: RwSignal<bool>,
) -> impl IntoView {
    let (busy, says) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let id = StoredValue::new(id);
    let known = engine::known();
    let looks = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            let now = match id.get_value() {
                Some(id) => {
                    let at = format!("/api/chat/providers/{}/status", encoded(&id));
                    Some(api::get::<Health>(&at).await)
                }
                None => None,
            };
            known.again();
            if busy.try_set(false).is_some() {
                return;
            }
            says.set(Some(match now {
                None => tr!("siteChat.providerState.providerListReloaded"),
                Some(Err(_)) => tr!("siteChat.providerState.statusNotChecked"),
                Some(Ok(it)) if it.state == "ok" => {
                    is_back.set(true);
                    return says.set(None);
                }
                Some(Ok(it)) if it.state == "auth_required" => {
                    tr!("siteChat.providerState.stillNotSignedIn")
                }
                Some(Ok(it)) => tr!("siteChat.providerState.providerStatus", status = how(&it)),
            }));
        });
    };
    view! {
        <Show when=move || is_back.get() fallback=move || view! {
            <button type="button" class="vw-bouton vw-bouton--petit" disabled=busy on:click=looks>{icon(lu::LuRefreshCw)}{tr!("siteChat.providerState.recheck")}</button>
            {move || says.get().map(|it| view! { <span role="status">{it}</span> })}
        }>
            {again.map(|again| press(tr!("providerErrors.recovered.resend"), move || again.run(())))}
        </Show>
    }
}

/// Opens the safe, and what was asked goes again; or goes to a model that needs no key.
#[component]
fn Locked(
    instead: Vec<po_contract::engines::Instead>,
    again: Callback<()>,
    #[prop(optional_no_strip)] to: Option<Callback<(String, Option<String>)>>,
) -> impl IntoView {
    let known = engine::known();
    let opened = Callback::new(move |()| {
        known.again();
        again.run(());
    });
    let others = to.filter(|_| !instead.is_empty()).map(|to| {
        let one = |it: po_contract::engines::Instead| {
            let model = it.model.clone();
            let says = move |name: String| {
                tr!(
                    "session.lockedVault.useModel",
                    model = model,
                    provider = name
                )
            };
            press_one(it.provider_id.clone(), says, move || {
                to.run((it.provider_id.clone(), Some(it.model.clone())));
            })
        };
        let each = instead.into_iter().map(one).collect_view();
        view! { <p class="po-trouble-line">{tr!("session.lockedVault.fallbacksLabel")}</p>{each} }
    });
    view! {
        <div class="po-trouble-line"><Opening bare=true on_open=opened done=tr!("session.lockedVault.resent") /></div>
        {others}
    }
}
