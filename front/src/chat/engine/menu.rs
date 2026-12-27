//! Where the conversation runs, next to where one writes: PO chooses, or one of the models, or several of them; and how hard
//! they think.

use std::collections::BTreeSet;

use gloo_net::http::Method;
use gloo_timers::future::TimeoutFuture;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::engines::{ClaudeModel, Consented, Engine, Model, Pick};

use super::efforts::{self, AUTO};
use super::quota::Quota;
use super::{Known, Listed, Target, distinct, is_claude, unusable};
use crate::api;
use crate::safe::{Opening, Safe};
use crate::tr;
use crate::ui::{Opens, icon, words};

/// Past so many models, one looks for them by their name.
const SEARCH_FROM: usize = 6;
/// The server asks Anthropic for its models in so long, in milliseconds.
const REFRESHED: u32 = 2_500;
/// The families of Claude, from the one that is asked the most.
const FAMILIES: [&str; 5] = ["opus", "fable", "sonnet", "haiku", "mythos"];

/// How an engine does, in a point.
fn health(engine: &Engine) -> &'static str {
    match engine.health.state.as_str() {
        "ok" => "po-mode po-mode--trust",
        "auth_required" => "po-mode po-mode--asks",
        "unreachable" | "cli_not_found" => "po-mode po-mode--off",
        _ => "po-mode",
    }
}

fn kind_name(kind: &str) -> String {
    match kind {
        "claude_code" => tr!("providers.kind.claude_code"),
        "claude_code_remote" => tr!("providers.kind.claude_code_remote"),
        "openai_compatible" => tr!("providers.kind.openai_compatible"),
        "codex" => tr!("providers.kind.codex"),
        "acp" => tr!("providers.kind.acp"),
        "anthropic" => "Anthropic".into(),
        other => words::spelled(other),
    }
}

impl Target {
    fn named(self, pick: &Pick) -> String {
        self.known.name(&pick.provider, &pick.model)
    }

    /// What the button says: who chooses, and what answers. The second is for where there is little room.
    fn face(self) -> (String, String) {
        let answers = move || self.model().map(|it| self.named(&it));
        let with = |says: String, model: Option<String>| match model {
            Some(model) => format!("{says} ({model})"),
            None => says,
        };
        let same = |says: String| (says.clone(), says);
        if self.is_auto() {
            let auto = tr!("routing.modes.full.label");
            return (with(auto.clone(), answers()), auto);
        }
        let engines = self.known.engines.ready();
        let picks = distinct(engines.as_ref(), &self.picks());
        match picks.as_slice() {
            [only] => (self.in_full(only), self.named(only)),
            [] if self.open.is_some() => same(tr!("routing.menu.defaultModel")),
            [] if self.engine_id().is_none() => same(tr!("routing.menu.chipChooseProvider")),
            [] => {
                let usual = tr!("routing.menu.chipDefault");
                let short = answers().unwrap_or_else(|| usual.clone());
                (with(usual, answers()), short)
            }
            several => {
                let says = tr!("routing.menu.modeMixed", count = several.len());
                let model = answers().filter(|_| self.open.is_some());
                (with(says.clone(), model), says)
            }
        }
    }

    /// Its engine, then its name.
    fn in_full(self, pick: &Pick) -> String {
        let engine = self.known.engine(&pick.provider);
        let engine = engine.map_or_else(|| pick.provider.clone(), |it| it.label);
        format!("{engine} › {}", self.named(pick))
    }

    /// Whether there is something to say of its effort.
    fn thinks_at_will(self) -> bool {
        let all: Vec<_> = self
            .thinkers()
            .iter()
            .map(|it| self.known.efforts(it).0)
            .collect();
        !efforts::is_without(&all)
    }
}

#[component]
pub fn EngineMenu(target: Target) -> impl IntoView {
    let face = Memo::new(move |_| target.face());
    let effort = Memo::new(move |_| target.thinks_at_will().then(|| target.effort().gist()));
    let short = Memo::new(move |_| target.effort().short().filter(|_| target.thinks_at_will()));
    let elsewhere = Memo::new(move |_| target.moves.get().map(|it| target.in_full(&it)));
    let label = Signal::derive(move || {
        let effort = effort
            .get()
            .map(|it| format!(" · {} : {it}", tr!("routing.effort.title")));
        format!(
            "{} : {}{}",
            tr!("routing.menu.aria"),
            face.get().0,
            effort.unwrap_or_default()
        )
    });
    view! {
        <Show when=move || target.known.engines.ready().is_some()>
            <Opens label=label class="po-runs po-runs--engine" width=380.0
                face=move || view! {
                    <span class="po-runs-long">{move || face.get().0}{move || elsewhere.get().map(|it| view! { <b>" → "{it}</b> })}</span>
                    {move || effort.get().map(|it| view! { <small class="po-runs-long">"· "{it}</small> })}
                    <span class="po-runs-short">{move || match elsewhere.get() {
                        Some(it) => view! { <b>"→ "{it}</b> }.into_any(),
                        None => face.get().1.into_any(),
                    }}</span>
                    {move || short.get().map(|it| view! { <small class="po-runs-short">"· "{it}</small> })}
                    {icon(lu::LuChevronDown)}
                }>
                <Panel target=target />
            </Opens>
        </Show>
    }
}

#[component]
fn Panel(target: Target) -> impl IntoView {
    let known = target.known;
    let is_open = target.open.is_some();
    // One looks at it: whether the safe is locked is asked now, when a key is there.
    let safe = Safe::using();
    let needs_the_safe = Memo::new(move |_| {
        let all = known.engines.ready().map(|it| it.providers);
        let mut all = all.unwrap_or_default().into_iter();
        all.any(|it| it.credential.starts_with("vault:"))
    });
    // It stays once it is opened, to say so.
    let unlocks = RwSignal::new(false);
    Effect::new(move |_| {
        if needs_the_safe.get() {
            safe.looks();
        }
    });
    Effect::new(move |_| {
        if needs_the_safe.get() && safe.is_locked() {
            unlocks.set(true);
        }
    });
    // One looks at it: what each engine has is asked now.
    Effect::new(move |_| {
        let all = known
            .engines
            .ready()
            .map(|it| it.providers)
            .unwrap_or_default();
        for it in all {
            if !is_claude(&it.id, Some(&it.kind)) && unusable(&it).is_none() {
                known.lists(it.id);
            }
        }
    });
    let auto = Memo::new(move |_| target.is_auto());
    let elsewhere = move || {
        let to = target.in_full(&target.moves.get()?);
        Some(view! {
            <p class="po-panel-says po-panel-says--moves" role="status">
                <span>{tr!("routing.switch.title", target = to)}</span>
                <button type="button" class="po-link" on:click=move |_| target.moves.set(None)>{tr!("routing.switch.cancel")}</button>
            </p>
        })
    };
    // What PO chose, and why; or what it would have.
    let chosen = move || {
        if !auto.get() {
            return None;
        }
        let stage = known
            .engines
            .ready()
            .and_then(|it| it.routing)
            .map(|it| it.stage);
        let seen = target.seen();
        let is_asked = match &seen {
            Some(seen) => seen.runs.routing_mode.as_deref() == Some("full"),
            None => target.wants.read().auto == Some(true),
        };
        let watches = stage.filter(|it| it != AUTO && !is_asked);
        let model = || {
            target
                .model()
                .map(|it| target.named(&it))
                .filter(|_| is_open)
        };
        let mut lines = Vec::new();
        if let Some(stage) = watches {
            let stage = match stage.as_str() {
                "advisory" => tr!("routing.stages.advisory.label"),
                _ => tr!("routing.stages.shadow.label"),
            };
            lines.push(tr!("routing.menu.observing", stage = stage));
            lines.extend(model().map(|it| tr!("routing.menu.running", model = it)));
        } else {
            lines.extend(model().map(|it| tr!("routing.menu.autoChose", model = it)));
            let why = seen.and_then(|it| it.runs.route_reason);
            lines.extend(why.map(|it| tr!("routing.reason", reason = it)));
        }
        if is_open {
            lines.push(tr!("routing.menu.autoHint"));
        }
        let lines = lines
            .into_iter()
            .map(|it| view! { <span>{it}</span> })
            .collect_view();
        Some(view! { <p class="po-panel-says">{lines}</p> })
    };
    let summary = move || {
        if auto.get() || is_open {
            return None;
        }
        let engines = known.engines.ready();
        let picks = distinct(engines.as_ref(), &target.picks());
        let from: BTreeSet<&str> = picks.iter().map(|it| it.provider.as_str()).collect();
        let says = match (picks.len(), from.len()) {
            (0, _) if target.engine_id().is_none() => tr!("routing.menu.summaryChoose"),
            (0, _) => tr!("routing.menu.summaryNone"),
            (1, _) => tr!("routing.modes.primary.description"),
            (count, 1) => tr!("routing.menu.summaryMixed", count = count),
            (count, _) => tr!("routing.menu.summaryMixedCrossProvider", count = count),
        };
        let clears = move |_| {
            target.wants.update(|it| {
                it.auto = None;
                it.picks.clear();
            });
        };
        let any = !picks.is_empty();
        Some(view! {
            <p class="po-panel-says"><span>{says}</span>
                {any.then(|| view! { <button type="button" class="po-link" on:click=clears>{tr!("routing.menu.clearAll")}</button> })}
            </p>
        })
    };
    let engines = Memo::new(move |_| {
        known
            .engines
            .ready()
            .map(|it| it.providers)
            .unwrap_or_default()
    });
    let is_auto = move || auto.get().to_string();
    view! {
        {elsewhere}
        <button type="button" class="po-auto" role="switch" aria-checked=is_auto disabled=target.saves
            on:click=move |_| target.sets_auto(!auto.get_untracked())>
            <span><b>{tr!("routing.modes.full.label")}</b><small>{tr!("routing.modes.full.description")}</small></span><i></i>
        </button>
        {chosen}
        {move || target.wrong.get().map(|why| view! { <p class="po-panel-says po-panel-says--wrong" role="alert">{why}</p> })}
        <Efforts target=target />
        {summary}
        <div class="po-engines" class=("po-engines--rest", move || auto.get() && !is_open)>
            <Show when=move || unlocks.get()>
                <div class="po-engine"><Opening on_open=Callback::new(move |()| known.engines.again()) done=tr!("session.vaultUnlock.done") /></div>
            </Show>
            <Show when=move || engines.read().is_empty()><p class="po-panel-says">{tr!("routing.menu.noProvider")}</p></Show>
            <For each=move || engines.get() key=|it| (it.id.clone(), it.health.clone(), it.allowed_for_project) let(it)><OneEngine target=target engine=it /></For>
        </div>
    }
}

/// How hard it thinks: `Auto`, then the levels that its model has. What is in use is said under them.
#[component]
fn Efforts(target: Target) -> impl IntoView {
    let thinkers = Memo::new(move |_| {
        let all = target.thinkers();
        all.iter()
            .map(|it| target.known.efforts(it).0)
            .collect::<Vec<_>>()
    });
    let effort = Memo::new(move |_| target.effort());
    let is_without = Memo::new(move |_| efforts::is_without(&thinkers.read()));
    // `auto` never asks for less than a little.
    let has_auto = move || {
        let least = |it: &Option<Vec<String>>| {
            it.as_ref()
                .is_some_and(|it| it.len() == 1 && it[0] == "low")
        };
        !thinkers.read().iter().any(least)
    };
    let choices = move || {
        let auto = has_auto().then_some(AUTO);
        auto.into_iter()
            .chain(efforts::offered(&thinkers.read()))
            .collect::<Vec<_>>()
    };
    let one = move |level: &'static str| {
        let is_it = Memo::new(move |_| effort.read().choice.as_deref() == Some(level));
        // The same one again: nothing is asked any more.
        let chooses = move |_| target.thinks((!is_it.get_untracked()).then(|| level.to_string()));
        view! {
            <button type="button" class="po-chip" aria-pressed=move || is_it.get().to_string() aria-disabled=move || target.saves.get().then_some("true")
                on:click=chooses>{words::capital(&efforts::name(Some(level)))}</button>
        }
    };
    let says = move || {
        let it = effort.get();
        let choice = it.choice.as_deref();
        let chosen = efforts::name(choice);
        if is_without.get() {
            let kept = choice.map(|_| tr!("routing.effort.status.kept", chosen = chosen));
            return [Some(tr!("routing.effort.status.none")), kept]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" ");
        }
        let offered = efforts::offered(&thinkers.read());
        let is_unknown = thinkers.read().is_empty() || thinkers.read().iter().any(Option::is_none);
        let is_offered = match choice {
            Some(AUTO) => has_auto(),
            Some(level) => is_unknown || offered.contains(&level),
            None => true,
        };
        let applied = efforts::name(it.applied.as_deref());
        let usual = match (choice, &it.usual) {
            (None, Some(level)) => {
                let level = efforts::name(Some(level));
                Some(tr!("routing.effort.status.defaultAt", level = level))
            }
            (None, None) => Some(tr!("routing.effort.status.default")),
            (Some(AUTO), _) if is_offered => Some(tr!("routing.effort.status.auto")),
            _ => None,
        };
        let runs = target.open.is_some_and(|it| it.heard.works.get());
        let lines = [
            if is_unknown {
                Some(tr!("routing.effort.status.unknown"))
            } else {
                offered
                    .is_empty()
                    .then(|| tr!("routing.effort.status.noCommon"))
            },
            it.is_unconfirmed().then(|| it.gist()),
            usual,
            if it.differs() {
                Some(tr!(
                    "routing.effort.status.differs",
                    chosen = chosen,
                    applied = applied
                ))
            } else {
                (!is_offered).then(|| tr!("routing.effort.status.notOffered", level = chosen))
            },
            it.awaits.then(|| match runs {
                true => tr!("routing.effort.status.nextRunning"),
                false => tr!("routing.effort.status.next"),
            }),
        ];
        lines.into_iter().flatten().collect::<Vec<_>>().join(" ")
    };
    view! {
        <section class="po-efforts" role="group" aria-label=tr!("routing.effort.title") aria-busy=move || target.saves.get().to_string()>
            <h3 title=tr!("routing.effort.help")>{tr!("routing.effort.title")}</h3>
            <Show when=move || !is_without.get()><div>{move || choices().into_iter().map(one).collect_view()}</div></Show>
            <p role="status">{says}</p>
        </section>
    }
}

#[component]
fn OneEngine(target: Target, engine: Engine) -> impl IntoView {
    let known = target.known;
    let id = StoredValue::new(engine.id.clone());
    let claude = is_claude(&engine.id, Some(&engine.kind));
    let why = unusable(&engine);
    let is_off = why.is_some();
    let is_open = target.open.is_some();
    let is_other = Memo::new(move |_| {
        is_open
            && target
                .engine_id()
                .is_some_and(|it| id.with_value(|id| *id != it))
    });
    // Its model cannot be changed while it is there: only another engine can be chosen.
    let is_locked = Memo::new(move |_| {
        let runs = target.seen().map(|it| it.runs).unwrap_or_default();
        let live = runs.capabilities.and_then(|it| it.set_model_live);
        is_open && !is_other.get() && live == Some(false)
    });
    let mine = StoredValue::new(engine.clone());
    let models = Memo::new(move |_| match claude {
        true => {
            let all = known.claude.ready().unwrap_or_default();
            all.into_iter().map(|it| it.id).collect::<Vec<_>>()
        }
        false => {
            let all = mine.with_value(|it| known.models(it));
            all.into_iter().map(|it| it.id).collect()
        }
    });
    let ticked = Memo::new(move |_| {
        let engines = known.engines.ready();
        // It goes somewhere else: that is what is chosen.
        let picks = match target.moves.get() {
            Some(to) => vec![to],
            None => distinct(engines.as_ref(), &target.picks()),
        };
        let picks = picks
            .into_iter()
            .filter(|it| id.with_value(|id| *id == it.provider));
        picks.map(|it| it.model).collect::<BTreeSet<_>>()
    });
    let shown = RwSignal::new(None::<bool>);
    let is_shown = move || {
        let by_itself = || match is_open {
            true => !is_other.get(),
            false => claude || !ticked.read().is_empty(),
        };
        !is_off && shown.get().unwrap_or_else(by_itself)
    };
    let tick = (!is_open && !is_off).then(|| {
        let state = move || {
            let (some, all) = (ticked.read().len(), models.read().len());
            match some {
                0 => "false",
                some if some >= all => "true",
                _ => "mixed",
            }
        };
        let toggles = move |_| {
            let (all, on) = (models.get_untracked(), untrack(state) != "true");
            id.with_value(|id| target.takes_all(id, all, on));
        };
        let label = tr!("routing.menu.providerToggle", provider = engine.label);
        view! { <button type="button" class="po-check" role="checkbox" aria-checked=state aria-label=label on:click=toggles><i></i></button> }
    });
    let count = move || {
        (!is_open && !is_off && !models.read().is_empty()).then(|| {
            tr!(
                "routing.menu.countOf",
                selected = ticked.read().len(),
                total = models.read().len()
            )
        })
    };
    let kind = Some(kind_name(&engine.kind)).filter(|it| *it != engine.label);
    let what = move || match claude {
        true => view! { <Families target=target engine=id.get_value() ticked=ticked /> }.into_any(),
        false => {
            view! { <Models target=target engine=mine.get_value() ticked=ticked /> }.into_any()
        }
    };
    view! {
        <section class="po-engine" class:po-engine--off=is_off inert=is_locked>
            <div>
                {tick}
                <button type="button" class="po-engine-name" disabled=is_off aria-expanded=move || is_shown().to_string()
                    on:click=move |_| shown.set(Some(!untrack(is_shown)))>
                    <i class=health(&engine)></i><b>{engine.label.clone()}</b>{kind.map(|it| view! { <small>{it}</small> })}
                    <small class="po-engine-count">{count}</small>
                    {(!is_off).then(|| icon(lu::LuChevronDown))}
                </button>
            </div>
            <Quota engine=engine.id.clone() name=engine.label.clone() />
            {why.map(|why| view! { <p>{why}{engine.health.action.clone().map(|it| view! { " "<code>{it}</code> })}</p> })}
            {(engine.allowed_for_project == Some(false)).then(|| view! { <Allows known=known engine=engine.clone() /> })}
            <Show when=move || is_locked.get()><p>{tr!("providers.setModelUnsupported")}</p></Show>
            <Show when=move || is_other.get() && is_shown()><p>{tr!("routing.switch.hint")}</p></Show>
            <Show when=is_shown>{what}</Show>
        </section>
    }
}

/// What is said may not go there yet: whoever is here can allow it, once they read where it goes.
#[component]
fn Allows(known: Known, engine: Engine) -> impl IntoView {
    let project = known.project.get_untracked().flatten();
    let Some(origin) = engine.endpoint_origin.clone() else {
        return view! { <p>{tr!("providerErrors.consent.noOrigin")}</p> }.into_any();
    };
    // What is outside of any project is decided for everybody, by one account.
    if project.is_none() && !crate::session::decides_for_all() {
        return view! { <p>{tr!("providerErrors.consent.askAdmin")}</p> }.into_any();
    }
    let (asks, busy) = (RwSignal::new(false), RwSignal::new(false));
    let wrong = RwSignal::new(None::<String>);
    let title = match &project {
        Some(slug) => tr!(
            "providerAdmin.consent.allowTitle",
            project = slug,
            origin = origin
        ),
        None => tr!("providerErrors.consent.allowNoProject", origin = origin),
    };
    let says = tr!("providerAdmin.consent.allowBody", provider = engine.label);
    let yes = tr!("providerAdmin.consent.allowConfirm", origin = origin);
    let at = match &project {
        Some(slug) => format!("/api/projects/{}/llm-consent", api::encoded(slug)),
        None => "/api/chat/llm-consents".to_string(),
    };
    let given = StoredValue::new((at, engine.id, origin));
    let allows = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let (at, id, origin) = given.get_value();
            let with = Consented {
                provider_id: &id,
                origin: &origin,
            };
            let answer = api::change(Method::PUT, &at, Some(&with)).await;
            // What the engine can do is read again, whoever looks at it now.
            if answer.is_ok() {
                known.engines.again();
            }
            if busy.try_set(false).is_some() {
                return;
            }
            if let Err(why) = answer {
                wrong.set(Some(tr!(
                    "providerErrors.consent.failed",
                    reason = why.said()
                )));
            }
        });
    };
    let texts = StoredValue::new((title, says, yes));
    view! {
        <Show when=move || asks.get() fallback=move || view! {
            <button type="button" class="po-link" on:click=move |_| asks.set(true)>{tr!("providerAdmin.consent.allow")}"…"</button>
        }>
            <div class="po-allows" role="group" aria-label=move || texts.read_value().0.clone()>
                <b>{texts.read_value().0.clone()}</b>
                <p>{texts.read_value().1.clone()}</p>
                <div>
                    <button type="button" class="vw-bouton vw-bouton--primaire vw-bouton--petit" disabled=busy on:click=allows>{texts.read_value().2.clone()}</button>
                    <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit" disabled=busy on:click=move |_| asks.set(false)>{tr!("ui.cancel")}</button>
                </div>
                {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            </div>
        </Show>
    }
    .into_any()
}

/// Those of Claude: a line for each family, and its versions, the newest first.
#[component]
fn Families(target: Target, engine: String, ticked: Memo<BTreeSet<String>>) -> impl IntoView {
    let known = target.known;
    let asks = RwSignal::new(false);
    let engine = StoredValue::new(engine);
    let families = Memo::new(move |_| {
        let all = known.claude.ready().unwrap_or_default();
        let rank = |it: &ClaudeModel| FAMILIES.iter().position(|name| *name == it.family);
        let mut names: Vec<(usize, String)> = Vec::new();
        for it in &all {
            let one = (rank(it).unwrap_or(FAMILIES.len()), it.family.clone());
            if !names.contains(&one) {
                names.push(one);
            }
        }
        names.sort();
        let of = |name: &str| {
            all.iter()
                .filter(|it| it.family == name)
                .cloned()
                .collect::<Vec<_>>()
        };
        names
            .into_iter()
            .map(|(_, name)| (name.clone(), of(&name)))
            .collect::<Vec<_>>()
    });
    let again = move |_| {
        if asks.get_untracked() {
            return;
        }
        asks.set(true);
        leptos::task::spawn_local(async move {
            let nothing = serde_json::json!({});
            // It says that it began, and not when it is done: the list is read again a moment later, whatever came of it.
            let _ = api::change(Method::POST, "/api/chat/models/refresh", Some(&nothing)).await;
            TimeoutFuture::new(REFRESHED).await;
            known.claude.again();
            asks.try_set(false);
        });
    };
    let version = move |it: ClaudeModel| {
        let id = StoredValue::new(it.id.clone());
        let is_ticked = move || id.with_value(|id| ticked.read().contains(id)).to_string();
        let toggles = move |_| {
            target.toggles(Pick {
                provider: engine.get_value(),
                model: id.get_value(),
            });
        };
        let old =
            (it.tier == "legacy").then(|| format!(" ({})", tr!("routing.modelTargets.legacy")));
        let title = format!("{}{}", it.full_label, old.clone().unwrap_or_default());
        let says = if it.version.is_empty() {
            it.short_label
        } else {
            it.version
        };
        view! {
            <button type="button" class="po-chip" class:po-chip--old=old.is_some() role="checkbox" aria-checked=is_ticked aria-label=title.clone() title=title
                disabled=target.saves on:click=toggles>{says}</button>
        }
    };
    let family = move |(name, models): (String, Vec<ClaudeModel>)| {
        let label = words::capital(&name);
        let group = tr!("routing.menu.versionsGroup", family = label);
        view! {
            <div class=format!("po-family po-family--{name}") role="group" aria-label=group>
                <span><i></i>{label}</span><div>{models.into_iter().map(version).collect_view()}</div>
            </div>
        }
    };
    view! {
        <div class="po-models">
            <Show when=move || families.read().is_empty()><p>{tr!("routing.menu.loading")}</p></Show>
            {move || families.get().into_iter().map(family).collect_view()}
            <button type="button" class="po-link" aria-label=tr!("routing.menu.refreshModelsAria") on:click=again>
                {move || if asks.get() { tr!("routing.menu.refreshing") } else { tr!("routing.menu.refreshModels") }}
            </button>
        </div>
    }
}

/// Those of any other engine, under the names that it gives them.
#[component]
fn Models(target: Target, engine: Engine, ticked: Memo<BTreeSet<String>>) -> impl IntoView {
    let known = target.known;
    let mine = StoredValue::new(engine);
    let id = StoredValue::new(mine.with_value(|it| it.id.clone()));
    let said = RwSignal::new(String::new());
    let all = Memo::new(move |_| mine.with_value(|it| known.models(it)));
    let state = Memo::new(move |_| id.with_value(|id| known.listed.read().get(id).cloned()));
    let shown = Memo::new(move |_| {
        let said = said.read().trim().to_lowercase();
        let is_it = |it: &Model| {
            let label = it.label.as_deref().unwrap_or_default();
            it.id.to_lowercase().contains(&said) || label.to_lowercase().contains(&said)
        };
        all.get().into_iter().filter(is_it).collect::<Vec<_>>()
    });
    let one = move |it: Model| {
        let model = StoredValue::new(it.id.clone());
        let is_ticked = move || {
            model
                .with_value(|id| ticked.read().contains(id))
                .to_string()
        };
        let toggles = move |_| {
            target.toggles(Pick {
                provider: id.get_value(),
                model: model.get_value(),
            });
        };
        view! {
            <button type="button" class="po-pick" role="checkbox" aria-checked=is_ticked disabled=target.saves on:click=toggles>
                <i></i><span>{it.label.unwrap_or(it.id)}</span>{it.alias.map(|it| view! { <small>{it}</small> })}
            </button>
        }
    };
    let says = move || match state.get() {
        Some(Listed::Failed(why)) => Some(tr!("routing.menu.modelsUnavailable", error = why)),
        Some(Listed::There(_)) if all.read().is_empty() => Some(tr!("routing.menu.noModels")),
        _ if all.read().is_empty() => Some(tr!("routing.menu.loading")),
        _ if shown.read().is_empty() => {
            Some(tr!("routing.menu.noMatch", query = said.read().trim()))
        }
        _ => None,
    };
    let is_failed = move || matches!(&*state.read(), Some(Listed::Failed(_)));
    view! {
        <div class="po-models">
            <Show when=move || { all.read().len() > SEARCH_FROM }>
                <input type="search" aria-label=tr!("routing.menu.search") placeholder=tr!("routing.menu.search") autocomplete="off" spellcheck="false"
                    prop:value=said on:input=move |event| said.set(event_target_value(&event)) />
            </Show>
            {move || says().map(|says| view! { <p role=is_failed().then_some("alert")>{says}</p> })}
            <div role="group" aria-label=tr!("routing.menu.modelsGroup")>
                <For each=move || shown.get() key=|it| it.id.clone() let(it)>{one(it)}</For>
            </div>
            <button type="button" class="po-link" aria-label=tr!("routing.menu.refreshModelsAria") on:click=move |_| known.lists_again(id.get_value())>
                {tr!("routing.menu.refreshModels")}
            </button>
        </div>
    }
}
