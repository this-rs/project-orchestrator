//! The page of one engine: whether it answers, and what to do when it does not; what it is; its models; who lets their
//! content go there; and what it is asked first for.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::engines::{Engine, Engines, Health, Model};
use po_contract::providers::{Draft, Instance, Machine, Patch, Tried};
use po_contract::vault::{Reader, VaultSeen};

use super::consents::{Projects, given, is_open};
use super::edit::Edit;
use super::key::ChangeKey;
use super::roles::{self, OfOne};
use super::rules::{cost_name, kind_name};
use super::{
    CLAUDE_CODE, PAGE, PROVIDERS, Stands, at, can_change, key_name, page_of, said, trouble,
};
use crate::api::{self, Failure};
use crate::chat::Quota;
use crate::moment::{Moment, in_full, now_ms};
use crate::nav;
use crate::pages::one::named_here;
use crate::pages::parts::takes_away;
use crate::reading::{Answer, Reading, reading};
use crate::safe::{self, Opening, Safe};
use crate::talk::fault::{self, Fix};
use crate::ui::{
    Action, Empty, Fact, Facts, OnceSure, Page, Row, RowMenu, Rows, RowsToCome, Search, Section,
    Tone, TryAgain, copied, icon, use_notices,
};
use crate::{tr, trn};

/// How many of its models are listed at first. Some have hundreds.
const MODELS: usize = 12;

#[component]
pub fn Provider() -> impl IntoView {
    let id = named_here();
    let engines: Reading<Engines> = reading(|| api::get(PROVIDERS));
    let again = Callback::new(move |()| engines.again());
    let engine = Memo::new(move |before: Option<&Option<Engine>>| {
        let now = engines.ready();
        let known = now.is_some();
        let now = now.and_then(|all| all.providers.into_iter().find(|it| it.id == *id.read()));
        // While it is read again, it is what it was.
        let before = before.cloned().flatten().filter(|it| it.id == *id.read());
        if known { now } else { before }
    });
    let place = Memo::new(move |_| {
        if let Some(it) = engine.get() {
            return Place::There(it.label);
        }
        match engines.get() {
            Answer::Waiting => Place::Waiting,
            Answer::Failed(why) => Place::Failed(why),
            Answer::Ready(_) => Place::Nowhere,
        }
    });
    let back = || view! { <a class="vw-bouton" href=PAGE>{tr!("front.settings.providers")}</a> };
    let page = move || {
        match place.get() {
        Place::Waiting => view! { <div class="po-page"><RowsToCome rows=3 /></div> }.into_any(),
        Place::Failed(why) => {
            view! { <TryAgain title=tr!("providerAdmin.settings.loadFailed") why=why again=again /> }
                .into_any()
        }
        Place::Nowhere => view! {
            <Page title=tr!("providerErrors.titles.instance_not_found")>
                <Empty title=tr!("siteKnowledge.shared.notFoundHint") action=ViewFnOnce::from(back) />
            </Page>
        }
        .into_any(),
        Place::There(name) => view! { <Whole id=id title=name engine=engine engines=engines /> }.into_any(),
    }
    };
    view! { <main class="po-alone">{page}</main> }
}

#[derive(Debug, Clone, PartialEq)]
enum Place {
    Waiting,
    Failed(Failure),
    Nowhere,
    /// By the name that it has: its page is made again when somebody changes it.
    There(String),
}

/// What came of the last try, and the model that it was about.
#[derive(Debug, Clone, PartialEq)]
struct Verdict {
    model: String,
    said: Result<Tried, String>,
}

/// The instance as it is kept, to be tried as it is.
fn as_it_is(it: &Instance, model: Option<String>) -> Draft {
    let is_machine = it.kind == "claude_code_remote";
    Draft {
        id: it.id.clone(),
        kind: it.kind.clone(),
        preset: it.preset.clone(),
        label: it.label.clone(),
        base_url: Some(it.base_url.clone()).filter(|it| !it.is_empty()),
        default_model: model.or(it.default_model.clone()),
        cost_source: it.cost_source.clone(),
        credential_ref: it.credential_ref.clone(),
        machine: is_machine.then(|| Machine {
            host: it.host.clone().unwrap_or_default(),
            ssh_user: it.ssh_user.clone(),
            ssh_port: it.ssh_port,
            host_key: it.host_key.clone(),
            remote_cwd: it.remote_cwd.clone().unwrap_or_default(),
            allow_trust: it.allow_trust,
        }),
    }
}

/// Until when the server may read the key of this engine. None: it may not. The safe says it, open or not.
fn read_until(safe: &VaultSeen, engine: &str, key: &str) -> Option<i64> {
    let of_it = |it: &Reader| matches!(it, Reader::Provider(id) if id == engine);
    let grants = safe.grants.iter();
    let grants = grants.filter(|it| of_it(&it.scope) && it.secrets.has(key));
    grants.map(|it| it.expires_at.timestamp_millis()).max()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Opened {
    Edit,
    Key,
    /// The same key, for longer.
    Again,
}

#[component]
fn Whole(
    id: Memo<String>,
    title: String,
    engine: Memo<Option<Engine>>,
    engines: Reading<Engines>,
) -> impl IntoView {
    let (notices, safe, go) = (use_notices(), Safe::using(), use_navigate());
    let asked = use_query_map().get_untracked().get("try").is_some();
    let is_kept = Memo::new(move |_| *id.read() != CLAUDE_CODE);
    let can = can_change();
    let instance: Reading<Option<Instance>> = reading(move || {
        let (id, is_kept) = (id.get(), is_kept.get());
        async move {
            match is_kept && can {
                true => api::get(&at(&id)).await.map(Some),
                false => Ok(None),
            }
        }
    });
    let whole = Memo::new(move |before: Option<&Option<Instance>>| {
        let now = instance.ready();
        now.unwrap_or_else(|| before.cloned().flatten())
    });
    // Claude Code is the program of the server: the list says how it is.
    let health = reading(move || {
        let (id, is_kept) = (id.get(), is_kept.get());
        let listed = engine.get_untracked().map(|it| it.health);
        async move {
            match is_kept {
                true => api::get::<Health>(&format!("{}/status", at(&id))).await,
                false => Ok(listed.unwrap_or_default()),
            }
        }
    });
    let now = Memo::new(move |_| match health.get() {
        Answer::Waiting => None,
        Answer::Ready(it) => Some(it),
        Answer::Failed(_) => Some(Health::default()),
    });
    let models: Reading<Vec<Model>> = reading(move || {
        let (id, is_kept) = (id.get(), is_kept.get());
        let listed = engine.get_untracked().map(|it| it.models);
        async move {
            match is_kept {
                true => api::get(&format!("{}/models", at(&id))).await,
                false => Ok(listed.unwrap_or_default()),
            }
        }
    });
    let roles = reading(|| api::get(roles::AT));
    let given = given(id);
    let name = Memo::new(move |_| engine.get().map(|it| it.label).unwrap_or_default());
    let key = Memo::new(move |_| {
        let credential = engine.get()?.credential;
        credential.strip_prefix("vault:").map(str::to_string)
    });
    Effect::new(move |_| {
        if key.read().is_some() {
            safe.looks();
        }
    });

    let verdict = RwSignal::new(None::<Verdict>);
    let trying = RwSignal::new(false);
    let tries = Callback::new(move |model: Option<String>| {
        let Some(it) = whole.get_untracked().filter(|_| !trying.get_untracked()) else {
            return;
        };
        trying.set(true);
        leptos::task::spawn_local(async move {
            let draft = as_it_is(&it, model);
            let to = format!("{PROVIDERS}/test");
            let answer = api::write::<Tried>(Method::POST, &to, &draft).await;
            if trying.try_set(false).is_some() {
                return;
            }
            // What it found is how it is now.
            if let Ok(it) = &answer {
                let found = it.health.clone();
                health.amend(|health| *health = found);
            }
            let said = answer.map_err(|why| said(&why));
            let model = draft.default_model.unwrap_or_default();
            verdict.set(Some(Verdict { model, said }));
        });
    });
    // One comes from where it was plugged in: it is tried at once, and once. The address says so no longer, or the page
    // that is read again, or made again under another name, would ask its models for what may be paid.
    let go = StoredValue::new_local(go);
    let first = StoredValue::new(asked);
    Effect::new(move |_| {
        if whole.read().is_some() && first.get_value() {
            first.set_value(false);
            let options = NavigateOptions {
                replace: true,
                scroll: false,
                ..Default::default()
            };
            go.with_value(|go| go(&nav::within(&page_of(&id.get_untracked())), options));
            tries.run(None);
        }
    });

    let opened = RwSignal::new(None::<Opened>);
    let all_again = Callback::new(move |()| {
        verdict.set(None);
        instance.again();
        engines.again();
        health.again();
        models.again();
        given.again();
    });
    let form = move || {
        let which = opened.get()?;
        let it = whole.get_untracked()?;
        let open = RwSignal::new(true);
        Effect::new(move |_| {
            if !open.get() {
                opened.set(None);
            }
        });
        Some(match which {
            Opened::Edit => {
                let known = models.known().unwrap_or_default();
                let known = known.into_iter().map(|it| it.id).collect::<Vec<_>>();
                view! { <Edit it=it models=known open=open on_done=all_again /> }.into_any()
            }
            Opened::Key => {
                view! { <ChangeKey it=it again=false open=open on_done=all_again /> }.into_any()
            }
            Opened::Again => {
                view! { <ChangeKey it=it again=true open=open on_done=all_again /> }.into_any()
            }
        })
    };

    let sure = RwSignal::new(None::<Action>);
    let removes = move |_| {
        let label = name.get_untracked();
        let gone = Callback::new(move |()| {
            engines.again();
            go.with_value(|go| go(nav::within(PAGE), NavigateOptions::default()));
        });
        let says = tr!("providerAdmin.instances.deleteBody", name = label.clone());
        let title = tr!("providerAdmin.instances.deleteTitle", name = label.clone());
        let done = tr!("front.engines.removed", name = label);
        let to = at(&id.read_untracked());
        let run = move || takes_away(notices, to.clone(), done.clone(), gone);
        let remove = Action::new(tr!("providerAdmin.ui.delete"), lu::LuTrash2, run);
        sure.set(Some(remove.once_sure(title, says)));
    };
    let does = move || {
        let is_there = move || whole.read().is_some();
        view! {
            <div class="po-thing-does">
                <a class="vw-bouton" href=PAGE>{icon(lu::LuArrowLeft)}{tr!("front.settings.providers")}</a>
                <Show when=is_there>
                    <button type="button" class="vw-bouton" on:click=move |_| opened.set(Some(Opened::Edit))>
                        {icon(lu::LuPencil)}{tr!("providerAdmin.ui.edit")}</button>
                    <button type="button" class="vw-bouton vw-bouton--icone" aria-label=tr!("providerAdmin.ui.delete")
                        title=tr!("providerAdmin.ui.delete") on:click=removes>{icon(lu::LuTrash2)}</button>
                </Show>
            </div>
        }
    };
    let is_shut =
        Memo::new(move |_| is_kept.get() && given.ready().is_some_and(|it| !is_open(&it)));
    let kind = engine.get_untracked().map(|it| kind_name(&it.kind));
    let kind = kind.filter(|it| *it != title).unwrap_or_default();
    let again = Callback::new(move |()| {
        verdict.set(None);
        health.again();
        models.again();
        safe.looks();
    });
    view! {
        <Page title=title says=kind action=ViewFnOnce::from(does)>
            <Section title=tr!("front.engines.state")>
                <State id=id engine=engine now=now again=again opened=opened tries=tries trying=trying verdict=verdict />
            </Section>
            <Section title=tr!("front.engines.about")>
                <About engine=engine whole=whole opened=opened />
            </Section>
            <Show when=move || is_kept.get()><Projects id=id name=name given=given /></Show>
            <Section title=tr!("front.engines.firstTitle")>
                <OfOne id=id engines=engines roles=roles is_shut=is_shut />
            </Section>
            <Models id=id models=models whole=whole tries=tries on_done=all_again />
        </Page>
        {form}
        <OnceSure asked=sure />
    }
}

/// Whether it answers, why it does not, and what can be done about it from here.
#[component]
fn State(
    id: Memo<String>,
    engine: Memo<Option<Engine>>,
    now: Memo<Option<Health>>,
    again: Callback<()>,
    opened: RwSignal<Option<Opened>>,
    tries: Callback<Option<String>>,
    trying: RwSignal<bool>,
    verdict: RwSignal<Option<Verdict>>,
) -> impl IntoView {
    let notices = use_notices();
    let fault = Memo::new(move |_| trouble(now.read().as_ref()?, &id.read()));
    let is_kept = Memo::new(move |_| *id.read() != CLAUDE_CODE);
    let can = can_change();
    let press = move |says: String, which: Opened| {
        view! { <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| opened.set(Some(which))>{says}</button> }
    };
    let why = move || {
        let it = fault.get()?;
        let engine = engine.get()?;
        let fix = (it.code == "auth_required").then(|| fault::fix(&it, Some(&engine)));
        let explains = fault::explains(&it, None, Some(&engine));
        // The words of the server, when they add something.
        let server = Some(it.message.clone())
            .filter(|says| !says.is_empty() && explains.as_ref() != Some(says) && fix.is_none());
        let does = match (it.code.as_str(), &fix) {
            ("credentials_locked", _) => view! { <Opening bare=true on_open=again done=tr!("session.vaultUnlock.done") /> }.into_any(),
            ("auth_required", Some(Fix::Command(command))) => {
                let text = command.clone();
                let copies = move |_| copied(notices, text.clone(), tr!("siteChat.providerState.copied"));
                view! {
                    <p class="po-trouble-types"><code dir="ltr">{command.clone()}</code>
                        <button type="button" class="po-icon-button" aria-label=tr!("siteChat.providerState.copyAria")
                            title=tr!("siteChat.providerState.copyAria") on:click=copies>{icon(lu::LuCopy)}</button></p>
                }
                .into_any()
            }
            ("auth_required", Some(Fix::Safe)) if can => view! {
                <div class="po-trouble-does">
                    {press(tr!("front.engines.letRead"), Opened::Again)}
                    {press(tr!("front.engines.giveKey"), Opened::Key)}
                </div>
            }
            .into_any(),
            ("auth_required", _) | ("unauthorized", _) if can && is_kept.get_untracked() => {
                view! { <div class="po-trouble-does">{press(tr!("front.engines.giveKey"), Opened::Key)}</div> }.into_any()
            }
            (code, _) if code.starts_with("endpoint_") && can => {
                view! { <div class="po-trouble-does">{press(tr!("front.engines.changeAddress"), Opened::Edit)}</div> }.into_any()
            }
            _ => ().into_any(),
        };
        Some(view! {
            <div class="po-engine-why" role="alert">
                {explains.map(|says| view! { <p>{says}</p> })}
                {server.map(|says| view! { <p class="po-low" dir="auto">{says}</p> })}
                {does}
            </div>
        })
    };
    let quota = move || {
        let it = engine.get()?;
        // Once it said how it is, and each time that it is asked again.
        now.read().as_ref()?;
        Some(view! { <Quota engine=it.id name=it.label /> })
    };
    view! {
        <div class="po-engine-state">
            <Stands health=now engine=engine />
            <button type="button" class="vw-bouton vw-bouton--petit" disabled=move || now.read().is_none() on:click=move |_| again.run(())>
                {icon(lu::LuRefreshCw)}{tr!("front.engines.askAgain")}</button>
            {(can && is_kept.get_untracked()).then(|| view! {
                <button type="button" class="vw-bouton vw-bouton--petit" disabled=trying on:click=move |_| tries.run(None)>
                    {icon(lu::LuFlaskConical)}
                    {move || match trying.get() {
                        true => tr!("front.engines.trying"),
                        false => tr!("front.engines.try"),
                    }}</button>
            })}
        </div>
        {why}
        {move || verdict.get().map(|it| view! { <Said it=it /> })}
        {quota}
    }
}

/// What a try said. It asks one model to call a tool: an engine whose models do not is of no use to an agent.
#[component]
fn Said(it: Verdict) -> impl IntoView {
    let Verdict { model, said } = it;
    let tried = match said {
        Ok(tried) => tried,
        Err(why) => return view! { <p class="vw-champ-erreur" role="alert">{why}</p> }.into_any(),
    };
    let (tone, says) = match tried.ok {
        true => (Tone::Success, tr!("providerWizard.verdictView.works")),
        false => (Tone::Danger, tr!("providerWizard.verdictView.notYet")),
    };
    let Some(probe) = tried.probe else {
        // It did not come to a model. Why is said with how it is, when it is known.
        let is_said = trouble(&tried.health, "").is_some();
        return (tried.ok || !is_said)
            .then(|| {
                view! {
                    <div class="po-engine-said" role="status">
                        <p class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</p>
                        {tried.health.code.map(|code| view! { <code>{code}</code> })}
                    </div>
                }
            })
            .into_any();
    };
    // Whether it can call a tool is about this model, and another one may.
    let why = (!probe.tools).then(|| tr!("providerAdmin.common.errors.model_no_tools"));
    let calls = match probe.tools {
        true => tr!("providerWizard.verdict.yes"),
        false => tr!("providerWizard.verdict.no"),
    };
    let model = match model.is_empty() {
        true => tr!("providerWizard.verdictView.noneGiven"),
        false => model,
    };
    let window = probe
        .context_window
        .map(|n| tr!("providerWizard.verdict.contextTokens", n = n));
    let window = window.map(|it| (tr!("providerWizard.verdictView.window"), it.into_any()));
    let tested = view! { <bdi>{model}</bdi> }.into_any();
    let items = [
        (tr!("providerWizard.verdictView.modelTested"), tested),
        (tr!("providerWizard.verdictView.toolCall"), calls.into_any()),
    ];
    let items = items.into_iter().chain(window).collect();
    view! {
        <div class="po-engine-said" role="status">
            <p class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</p>
            {why.map(|why| view! { <p>{why}</p> })}
            <Facts items=items />
        </div>
    }
    .into_any()
}

/// Where it is, and with what key.
#[component]
fn About(
    engine: Memo<Option<Engine>>,
    whole: Memo<Option<Instance>>,
    opened: RwSignal<Option<Opened>>,
) -> impl IntoView {
    let safe = Safe::using();
    let change = move |which: Opened, says: String| {
        view! { <button type="button" class="po-link" on:click=move |_| opened.set(Some(which))>{says}</button> }
    };
    let key = move |engine: &Engine, can: bool| {
        let reference = engine.credential.clone();
        let of = engine.id.clone();
        let kept = reference.strip_prefix("vault:").map(str::to_string);
        let is_kept = kept.is_some();
        let until = move || {
            let name = kept.clone()?;
            let seen = safe.seen.ready()?;
            let until = read_until(&seen, &of, &name).filter(|until| *until > now_ms());
            Some(match until {
                Some(until) => {
                    let when = in_full(&Moment::at(until));
                    view! { <span class="po-low">{tr!("front.engines.readUntil", time = when)}</span> }.into_any()
                }
                None => view! {
                    <span class=format!("po-status {}", Tone::Warning.class())>{icon(lu::LuTriangleAlert)}{tr!("front.engines.notRead")}</span>
                }
                .into_any(),
            })
        };
        let says = match reference.as_str() {
            "" | "none" => tr!("providerAdmin.common.credential.none"),
            reference => key_name(reference),
        };
        view! {
            <span class="po-key">
                {match is_kept {
                    true => view! { <a class="po-link" href=safe::PAGE>{says}</a> }.into_any(),
                    false => view! { <span>{says}</span> }.into_any(),
                }}
                {until}
                {(can && is_kept).then(|| change(Opened::Again, tr!("front.engines.letRead")))}
                {can.then(|| change(Opened::Key, tr!("front.engines.changeKey")))}
            </span>
        }
    };
    move || {
        let engine = engine.get()?;
        let whole = whole.get();
        let mut items: Vec<(String, AnyView)> = Vec::new();
        let mut says = |name: String, value: Option<String>| {
            if let Some(value) = value.filter(|it| !it.is_empty()) {
                items.push((name, view! { <bdi>{value}</bdi> }.into_any()));
            }
        };
        if engine.id == CLAUDE_CODE {
            says(
                tr!("providerAdmin.instances.endpoint"),
                Some(tr!("front.engines.hereItself")),
            );
            says(
                tr!("providerAdmin.instances.key"),
                Some(tr!("providerAdmin.instances.keyManaged")),
            );
            return Some(view! { <Facts items=items /> });
        }
        let is_machine = engine.kind == "claude_code_remote";
        let place = whole.as_ref().map(|it| it.base_url.clone());
        let place = place.filter(|it| !it.is_empty());
        let program = match engine.kind.as_str() {
            "codex" | "acp" => Some(tr!("providerAdmin.instances.localProgram")),
            _ => None,
        };
        let machine = whole.as_ref().filter(|_| is_machine).map(|it| {
            let host = it.host.clone().unwrap_or_default();
            let user = it.ssh_user.as_ref().map(|it| format!("{it}@"));
            format!(
                "{}{host}:{}",
                user.unwrap_or_default(),
                it.ssh_port.unwrap_or(22)
            )
        });
        let place = place
            .or(machine)
            .or(program)
            .or(engine.endpoint_origin.clone());
        says(tr!("providerAdmin.instances.endpoint"), place);
        says(
            tr!("providerWizard.step1.identifier"),
            Some(engine.id.clone()),
        );
        if let Some(it) = &whole {
            says(tr!("providerAdmin.remote.cwd"), it.remote_cwd.clone());
            says(
                tr!("providerAdmin.instances.fingerprint"),
                it.host_key_fingerprint.clone(),
            );
            if is_machine {
                let trust = match it.allow_trust {
                    true => tr!("providerAdmin.instances.trustAllowed"),
                    false => tr!("providerAdmin.instances.trustDenied"),
                };
                says(tr!("providerAdmin.instances.trustLabel"), Some(trust));
            }
            says(
                tr!("providerAdmin.instances.cost"),
                Some(cost_name(&it.cost_source)),
            );
            let window = it.context_window;
            let window = window.map(|n| tr!("providerWizard.verdict.contextTokens", n = n));
            says(tr!("providerAdmin.form.declaredWindow"), window);
            let sees = it.vision.map(|yes| match yes {
                true => tr!("providerAdmin.form.visionYes"),
                false => tr!("providerAdmin.form.visionNo"),
            });
            says(tr!("providerAdmin.form.vision"), sees);
        }
        let says_key = key(&engine, whole.is_some()).into_any();
        items.push((tr!("providerAdmin.instances.key"), says_key));
        Some(view! { <Facts items=items /> })
    }
}

/// The models that it lists. One of them answers where nobody chose.
#[component]
fn Models(
    id: Memo<String>,
    models: Reading<Vec<Model>>,
    whole: Memo<Option<Instance>>,
    tries: Callback<Option<String>>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let (words, all) = (RwSignal::new(String::new()), RwSignal::new(false));
    let known = Memo::new(move |_| models.ready().unwrap_or_default());
    let default = Memo::new(move |_| whole.get()?.default_model);
    let found = Memo::new(move |_| {
        let words = words.read().trim().to_lowercase();
        let mut found = known.get();
        found.retain(|it| {
            let label = it.label.as_deref().unwrap_or_default().to_lowercase();
            it.id.to_lowercase().contains(&words) || label.contains(&words)
        });
        found
    });
    let shown = Memo::new(move |_| {
        let most = if all.get() { usize::MAX } else { MODELS };
        found.get().into_iter().take(most).collect::<Vec<_>>()
    });
    let hidden = Memo::new(move |_| found.read().len() - shown.read().len());
    let becomes = move |model: String| {
        let to = at(&id.read_untracked());
        let done = tr!("front.engines.nowDefault", model = model.clone());
        leptos::task::spawn_local(async move {
            let patch = Patch {
                default_model: Some(model),
                ..Patch::default()
            };
            match api::change(Method::PATCH, &to, Some(&patch)).await {
                Ok(()) => notices.done(done),
                Err(why) => notices.failed(said(&why)),
            }
            on_done.try_run(());
        });
    };
    let row = move |it: Model| {
        let label = it.label.clone().filter(|label| *label != it.id);
        let title = label.clone().unwrap_or_else(|| it.id.clone());
        let own = StoredValue::new(it.id.clone());
        let is_default =
            Memo::new(move |_| own.with_value(|own| default.read().as_ref() == Some(own)));
        let can = it.capabilities.clone().unwrap_or_default();
        let window = can.context_window.and_then(|it| it.value);
        let window = window.map(|n| tr!("providerWizard.verdict.contextTokens", n = n));
        let sees = can.images == Some(true);
        let menu_of = title.clone();
        let menu = move || {
            let actions = vec![
                Action::new(
                    tr!("providerWizard.picker.useAsDefault"),
                    lu::LuStar,
                    move || {
                        becomes(own.get_value());
                    },
                ),
                Action::new(
                    tr!("providerWizard.picker.testThis"),
                    lu::LuFlaskConical,
                    move || {
                        tries.run(Some(own.get_value()));
                    },
                ),
            ];
            view! { <RowMenu of=menu_of actions=actions /> }
        };
        let menu = whole.read_untracked().is_some().then_some(menu);
        view! {
            <Row title=title
                facts=ViewFnOnce::from(move || view! {
                    {move || is_default.get().then(|| view! { <Fact drawing=lu::LuStar says=tr!("front.engines.default") /> })}
                    {label.map(|_| view! { <code dir="ltr">{own.get_value()}</code> })}
                    {it.alias.map(|name| view! { <Fact says=tr!("providerAdmin.common.alias", name = name) /> })}
                    {window.map(|it| view! { <Fact says=it /> })}
                    {sees.then(|| view! { <Fact drawing=lu::LuImage says=tr!("front.engines.sees") /> })}
                })
                menu=ViewFnOnce::from(move || menu.map(|menu| menu())) />
        }
    };
    let body = move || {
        match models.get() {
        Answer::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| models.again());
            view! { <TryAgain title=tr!("front.engines.modelsFailed") why=why again=again /> }.into_any()
        }
        Answer::Ready(all) if all.is_empty() => {
            view! { <p class="po-low">{tr!("front.engines.noModel")}</p> }.into_any()
        }
        Answer::Ready(_) => view! {
            <Show when=move || { known.read().len() > MODELS }>
                <Search words=words hint=tr!("front.engines.lookModel") />
            </Show>
            <Rows label=tr!("providerWizard.verdictView.models")>
                <For each=move || shown.get() key=|it| it.id.clone() let(it)>{row(it)}</For>
            </Rows>
            <Show when=move || { hidden.get() > 0 }>
                <button type="button" class="vw-bouton po-more" on:click=move |_| all.set(true)>
                    {move || trn!("front.engines.moreOne", "front.engines.moreMany", hidden.get())}</button>
            </Show>
        }
        .into_any(),
    }
    };
    let count = Signal::derive(move || Some(known.read().len()).filter(|n| *n > 0));
    view! { <Section title=tr!("providerWizard.verdictView.models") count=count>{body}</Section> }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn it_is_tried_as_it_is_kept() {
        let it = Instance {
            id: "deepseek".into(),
            kind: "openai_compatible".into(),
            label: "DeepSeek".into(),
            base_url: "https://api.deepseek.com".into(),
            default_model: Some("deepseek-chat".into()),
            cost_source: "priced".into(),
            credential_ref: "vault:deepseek".into(),
            ..Instance::default()
        };
        let draft = as_it_is(&it, None);
        assert_eq!(
            (draft.default_model.as_deref(), &draft.machine),
            (Some("deepseek-chat"), &None)
        );
        assert_eq!(
            as_it_is(&it, Some("other".into())).default_model.as_deref(),
            Some("other")
        );
        // A program has no address: the server refuses an empty one that is said.
        let program = Instance {
            kind: "codex".into(),
            base_url: String::new(),
            ..it
        };
        assert_eq!(as_it_is(&program, None).base_url, None);
    }

    #[test]
    fn a_key_is_read_until_the_last_of_what_was_given() {
        let grant = |names: serde_json::Value, scope: serde_json::Value, day: u32| {
            json!({"id": uuid::Uuid::nil(), "secrets": names, "scope": scope, "created_at": "2026-12-01T00:00:00Z",
                "expires_at": format!("2026-12-{day:02}T00:00:00Z")})
        };
        let (named, it) = (
            json!({"kind": "names", "names": ["deepseek"]}),
            json!({"kind": "provider", "value": "deepseek"}),
        );
        let safe: VaultSeen = serde_json::from_value(json!({"initialized": true, "grants": [
            grant(named.clone(), it.clone(), 10),
            grant(named.clone(), it, 20),
            // What an agent may read, the server does not send anywhere.
            grant(json!({"kind": "all"}), json!({"kind": "anywhere"}), 30),
            grant(named, json!({"kind": "provider", "value": "other"}), 30),
        ]}))
        .unwrap();
        let until = read_until(&safe, "deepseek", "deepseek").unwrap();
        let last = safe.grants[1].expires_at.timestamp_millis();
        assert_eq!(until, last);
        assert_eq!(read_until(&safe, "deepseek", "another"), None);
        assert_eq!(read_until(&safe, "nobody", "deepseek"), None);
    }
}
