//! What a conversation runs on: which engine and which of its models, how hard it thinks, and what its tools may do. One
//! that has not begun keeps what one wants until its first message; one that is there asks the server, and shows what it
//! answers.

pub mod efforts;
mod lacks;
mod menu;
mod modes;
mod quota;
mod settings;

use std::collections::HashMap;

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::conversations::{Ask, ConversationSeen};
use po_contract::engines::{
    Capabilities, ClaudeModel, Engine, Engines, Fault, Model, PermissionRule, Pick, Route, Think,
};
use uuid::Uuid;

use self::efforts::{AUTO, Effort};
use super::heard::Heard;
use super::{Chat, at};
use crate::api::{self, with_query};
use crate::reading::{Reading, reading};
use crate::talk::line::Talk;
use crate::tr;
use crate::ui::words;

pub use lacks::Lacks;
pub use menu::EngineMenu;
pub use modes::ModeMenu;
pub use quota::Quota;

/// The engine of a conversation that names none.
const CLAUDE: &str = "claude-code";

/// What the tools of a conversation may do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Trust,
    AutoEdits,
    Ask,
    PlanOnly,
}

impl Mode {
    pub const ALL: [Self; 4] = [Self::Trust, Self::AutoEdits, Self::Ask, Self::PlanOnly];

    /// From the word of all the engines, or from that of Claude Code. One that nobody knows is the one that asks.
    fn read(word: &str) -> Self {
        match word {
            "trust" | "bypassPermissions" => Self::Trust,
            "auto_edits" | "acceptEdits" | "auto" => Self::AutoEdits,
            "plan_only" | "plan" => Self::PlanOnly,
            _ => Self::Ask,
        }
    }

    fn wire(self, is_claude: bool) -> &'static str {
        match (self, is_claude) {
            (Self::Trust, true) => "bypassPermissions",
            (Self::Trust, false) => "trust",
            (Self::AutoEdits, true) => "acceptEdits",
            (Self::AutoEdits, false) => "auto_edits",
            (Self::Ask, true) => "default",
            (Self::Ask, false) => "ask",
            (Self::PlanOnly, true) => "plan",
            (Self::PlanOnly, false) => "plan_only",
        }
    }

    fn name(self, is_claude: bool) -> String {
        match (self, is_claude) {
            (Self::Trust, true) => tr!("toolPolicy.composer.trust"),
            (Self::AutoEdits, true) => tr!("toolPolicy.composer.auto_edits"),
            (Self::Ask, true) => tr!("toolPolicy.composer.ask"),
            (Self::PlanOnly, true) => tr!("toolPolicy.composer.plan_only"),
            (Self::Trust, false) => tr!("toolPolicy.neutral.trust"),
            (Self::AutoEdits, false) => tr!("toolPolicy.neutral.auto_edits"),
            (Self::Ask, false) => tr!("toolPolicy.neutral.ask"),
            (Self::PlanOnly, false) => tr!("toolPolicy.neutral.plan_only"),
        }
    }
}

/// What one wants for the conversation that has not begun. It goes with its first message, and with no other.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Wants {
    mode: Option<Mode>,
    /// PO chooses. None: nobody said it, and the settings do.
    auto: Option<bool>,
    picks: Vec<Pick>,
    effort: Option<String>,
}

/// What an opening says of it.
#[derive(Debug, Default, PartialEq)]
pub struct Opening {
    pub permission_mode: Option<&'static str>,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub routing_mode: Option<&'static str>,
    pub routing_pool: Vec<Pick>,
    pub effort: Option<String>,
}

/// What the models of an engine are known to be.
#[derive(Debug, Clone, PartialEq)]
enum Listed {
    Comes,
    There(Vec<Model>),
    Failed(String),
}

/// The engines of this server, for the project where one writes. They are read once for all the conversations that one
/// goes through.
#[derive(Clone, Copy)]
pub struct Known {
    /// By its slug, or none. Until that is known, nothing is read.
    project: RwSignal<Option<Option<String>>>,
    engines: Reading<Engines>,
    claude: Reading<Vec<ClaudeModel>>,
    rule: Reading<PermissionRule>,
    /// What each of them says that it has: it is asked when one looks for it.
    listed: RwSignal<HashMap<String, Listed>>,
}

/// A conversation that is there.
#[derive(Clone, Copy)]
pub struct Open {
    pub id: Uuid,
    pub seen: Reading<ConversationSeen>,
    pub heard: Heard,
    pub talk: Talk,
}

#[derive(Clone, Copy)]
pub struct Target {
    known: Known,
    wants: RwSignal<Wants>,
    open: Option<Open>,
    /// It goes on with another engine from the next message on.
    pub moves: RwSignal<Option<Pick>>,
    saves: RwSignal<bool>,
    wrong: RwSignal<Option<String>>,
    /// An effort was chosen: no turn has begun since, or the first one is under way.
    awaits: RwSignal<Option<bool>>,
}

fn is_claude(id: &str, kind: Option<&str>) -> bool {
    id == CLAUDE || matches!(kind, Some("claude_code" | "claude_code_remote"))
}

/// The model that a pick is: it can be named by another name of it.
fn model_of(engines: Option<&Engines>, pick: &Pick) -> String {
    let engine = engines.and_then(|all| all.providers.iter().find(|it| it.id == pick.provider));
    let model = engine.and_then(|it| {
        let is_it = |it: &&Model| it.alias.as_ref() == Some(&pick.model);
        it.models.iter().find(is_it)
    });
    model.map_or_else(|| pick.model.clone(), |it| it.id.clone())
}

/// Each model once, by its own name.
fn distinct(engines: Option<&Engines>, picks: &[Pick]) -> Vec<Pick> {
    let mut all: Vec<Pick> = Vec::new();
    for pick in picks {
        let it = Pick {
            provider: pick.provider.clone(),
            model: model_of(engines, pick),
        };
        if !all.contains(&it) {
            all.push(it);
        }
    }
    all
}

/// `claude-opus-5-5` is called `Opus 5.5`, when nothing else says its name.
fn short(model: &str) -> String {
    let parts: Vec<&str> = model.trim_start_matches("claude-").split('-').collect();
    let is_number = |it: &&&str| it.bytes().all(|it| it.is_ascii_digit());
    let numbers = parts.iter().rev().take_while(is_number).count();
    let (named, version) = parts.split_at(parts.len() - numbers);
    let mut said: Vec<String> = named.iter().map(|it| words::capital(it)).collect();
    said.extend((!version.is_empty()).then(|| version.join(".")));
    said.join(" ")
}

/// Why nothing can run there now, when it is so.
pub fn unusable(it: &Engine) -> Option<String> {
    if it.allowed_for_project == Some(false) {
        return Some(tr!("providers.notAllowed"));
    }
    let why = it.health.reason.clone();
    match it.health.state.as_str() {
        "auth_required" => Some(why.unwrap_or_else(|| tr!("providers.health.auth_required"))),
        "unreachable" | "cli_not_found" => {
            Some(why.unwrap_or_else(|| tr!("providers.unavailable")))
        }
        _ => None,
    }
}

fn opening(wants: &Wants, engines: Option<&Engines>, is_claude: bool) -> Opening {
    let picks = distinct(engines, &wants.picks);
    let routing_mode = match (wants.auto, picks.len()) {
        (Some(true), _) => Some("full"),
        (_, 2..) => Some("mixed"),
        (_, 1) | (Some(false), 0) => Some("primary"),
        (None, 0) => None,
    };
    let first = picks.first().filter(|_| wants.auto != Some(true)).cloned();
    Opening {
        permission_mode: wants.mode.map(|it| it.wire(is_claude)),
        provider: first.as_ref().map(|it| it.provider.clone()),
        // Its engine alone was chosen: it takes the one that it has.
        model: first.map(|it| it.model).filter(|it| !it.is_empty()),
        routing_pool: match routing_mode {
            Some("mixed") => picks,
            _ => Vec::new(),
        },
        routing_mode,
        effort: wants.effort.clone(),
    }
}

/// For all that is under it.
pub fn provide() {
    provide_context(Known::new());
}

/// The project where one is, by its slug.
pub fn project() -> Option<String> {
    known().project.get_untracked().flatten()
}

pub fn known() -> Known {
    expect_context()
}

/// An engine of this server, as it was last read. None: it is not known, or nothing around reads them.
pub fn one(id: &str) -> Option<Engine> {
    use_context::<Known>()?.engine(id)
}

/// What it is called: by its id when it is not there any more.
pub fn name_of(id: &str) -> String {
    one(id).map_or_else(|| id.to_string(), |it| it.label)
}

impl Known {
    /// They are not what they were: one was allowed, or its key can be read.
    pub fn again(self) {
        self.engines.again();
    }

    fn new() -> Self {
        let project = RwSignal::new(None::<Option<String>>);
        Self {
            project,
            engines: reading(move || {
                let project = project.get();
                async move {
                    let Some(project) = project else {
                        return std::future::pending().await;
                    };
                    let of = [("project_slug", project.as_deref())];
                    api::get(&with_query("/api/chat/providers", &of)).await
                }
            }),
            claude: reading(|| api::get("/api/chat/models")),
            rule: reading(|| api::get("/api/chat/config/permissions")),
            listed: RwSignal::new(HashMap::new()),
        }
    }

    fn engine(self, id: &str) -> Option<Engine> {
        let all = self.engines.ready()?;
        all.providers.into_iter().find(|it| it.id == id)
    }

    /// The models of an engine, but those of Claude: what it says when it said it, else what is kept of it.
    fn models(self, engine: &Engine) -> Vec<Model> {
        match self.listed.read().get(&engine.id) {
            Some(Listed::There(all)) if !all.is_empty() => all.clone(),
            _ => engine.models.clone(),
        }
    }

    fn lists(self, id: String) {
        let is_known = |it: &Listed| !matches!(it, Listed::Failed(_));
        if self.listed.read_untracked().get(&id).is_some_and(is_known) {
            return;
        }
        self.lists_again(id);
    }

    fn lists_again(self, id: String) {
        // What was there stays there until the answer comes.
        self.listed.update(|all| {
            all.entry(id.clone()).or_insert(Listed::Comes);
        });
        leptos::task::spawn_local(async move {
            let path = format!("/api/chat/providers/{}/models", api::encoded(&id));
            let now = match api::get::<Vec<Model>>(&path).await {
                Ok(all) => Listed::There(all),
                Err(why) => Listed::Failed(why.said()),
            };
            self.listed.try_update(|all| all.insert(id, now));
        });
    }

    fn name(self, provider: &str, model: &str) -> String {
        let engine = self.engine(provider);
        if is_claude(provider, engine.as_ref().map(|it| it.kind.as_str())) {
            let known = self.claude.ready().unwrap_or_default();
            let known = known.into_iter().find(|it| it.id == model);
            return known.map_or_else(|| short(model), |it| it.short_label);
        }
        let models = engine.map(|it| self.models(&it)).unwrap_or_default();
        let label = models.into_iter().find(|it| it.id == model);
        label
            .and_then(|it| it.label)
            .unwrap_or_else(|| model.to_string())
    }

    /// What a model says of its efforts: those that it has, and what it does by itself.
    fn efforts(self, pick: &Pick) -> (Option<Vec<String>>, Option<String>) {
        let engine = self.engine(&pick.provider);
        let kind = engine.as_ref().map(|it| it.kind.as_str());
        let mut said = Vec::new();
        if is_claude(&pick.provider, kind) {
            let known = self.claude.ready().unwrap_or_default();
            let known = known.into_iter().filter(|it| it.id == pick.model);
            said.extend(known.map(|it| (it.supported_efforts, it.default_effort)));
        }
        if let Some(engine) = engine {
            let models = self
                .models(&engine)
                .into_iter()
                .chain(engine.models.clone());
            let models = models.filter(|it| it.id == pick.model);
            said.extend(models.map(|it| (it.supported_efforts, it.default_effort)));
        }
        let all = said.iter().find_map(|it| it.0.clone());
        (all, said.into_iter().find_map(|it| it.1))
    }

    fn capabilities(self, pick: &Pick) -> Capabilities {
        let engine = self.engine(&pick.provider);
        let of_model = |it: &Engine| {
            let model = it.models.iter().find(|it| it.id == pick.model)?;
            model.capabilities.clone()
        };
        let known = engine.and_then(|it| of_model(&it).or(it.capabilities));
        known.unwrap_or_default()
    }
}

impl Target {
    pub fn new(project: Signal<Option<Option<String>>>, open: Option<Open>) -> Self {
        let known: Known = expect_context();
        Effect::new(move |_| {
            let project = project.get();
            if project.is_some() && known.project.get_untracked() != project {
                known.project.set(project);
            }
        });
        let it = Self {
            known,
            wants: Chat::using().wants,
            open,
            moves: RwSignal::new(None),
            saves: RwSignal::new(false),
            wrong: RwSignal::new(None),
            awaits: RwSignal::new(None),
        };
        let Some(open) = open else { return it };
        // What it says while one reads is newer than what was read of it.
        let standing = open.heard.standing;
        Effect::new(move |before: Option<_>| {
            let now = standing.get();
            let Some(before) = before else { return now };
            if now != before {
                open.seen.amend(|seen| {
                    if let Some(model) = now.model.clone().filter(|_| now.model != before.model) {
                        seen.model = model;
                    }
                    if now.mode != before.mode {
                        seen.permission_mode = now.mode.clone();
                    }
                    if now.capabilities != before.capabilities {
                        seen.runs.capabilities = now.capabilities.clone();
                    }
                    if let Some(effort) = now.effort.clone().filter(|_| now.effort != before.effort)
                    {
                        seen.runs.effort_applied = effort;
                    }
                });
                if now.effort != before.effort {
                    it.awaits.set(None);
                }
            }
            now
        });
        // The first turn that begins after a choice is the one that has it.
        Effect::new(move |_| {
            let works = open.heard.works.get();
            match it.awaits.get_untracked() {
                Some(false) if works => it.awaits.set(Some(true)),
                Some(true) if !works => it.awaits.set(None),
                _ => {}
            }
        });
        it
    }

    fn seen(self) -> Option<ConversationSeen> {
        self.open?.seen.ready()
    }

    /// The engine: that of the conversation, that of what was picked, or that of the server. None: it has to be chosen.
    fn engine_id(self) -> Option<String> {
        if self.open.is_some() {
            return Some(self.seen()?.provider_id.unwrap_or_else(|| CLAUDE.into()));
        }
        let picked = self
            .wants
            .read()
            .picks
            .first()
            .map(|it| it.provider.clone());
        let usual = || self.known.engines.ready()?.default_provider;
        picked.or_else(usual)
    }

    fn is_claude(self) -> bool {
        let Some(id) = self.engine_id() else {
            return false;
        };
        let engine = self.known.engine(&id);
        is_claude(&id, engine.as_ref().map(|it| it.kind.as_str()))
    }

    /// The model that answers, when it is known which one does.
    fn model(self) -> Option<Pick> {
        if self.open.is_some() {
            let seen = self.seen()?;
            let model = Some(seen.model).filter(|it| !it.is_empty())?;
            let provider = seen.provider_id.unwrap_or_else(|| CLAUDE.into());
            return Some(Pick { provider, model });
        }
        let engines = self.known.engines.ready()?;
        if let Some(first) = self.wants.read().picks.first() {
            return distinct(Some(&engines), std::slice::from_ref(first)).pop();
        }
        let provider = engines.default_provider?;
        let engine = engines.providers.iter().find(|it| it.id == provider)?;
        let model = match is_claude(&provider, Some(&engine.kind)) {
            true => {
                let rule = self.known.rule.ready()?.default_model;
                Some(rule).filter(|it| !it.is_empty() && it != AUTO)?
            }
            false => {
                let is_usual = |it: &&Model| it.alias.as_deref() == Some("default");
                let usual = engine.models.iter().find(is_usual);
                let usual = usual.or(engine.models.first().filter(|_| engine.models.len() == 1));
                usual?.id.clone()
            }
        };
        Some(Pick { provider, model })
    }

    /// PO chooses.
    fn is_auto(self) -> bool {
        if self.open.is_some() {
            let runs = self.seen().map(|it| it.runs).unwrap_or_default();
            let by = runs.routed_by.as_deref();
            let mode = runs.routing_mode.as_deref();
            return by != Some("request") && mode.map_or(by == Some(AUTO), |it| it == "full");
        }
        let by_itself = || {
            let engines = self.known.engines.ready();
            let mode = engines.and_then(|it| it.routing).map(|it| it.mode);
            let model = self.known.rule.ready().map(|it| it.default_model);
            mode.as_deref() == Some("full") || model.as_deref() == Some(AUTO)
        };
        self.wants.read().auto.unwrap_or_else(by_itself)
    }

    /// Those that it can run on: what is ticked.
    fn picks(self) -> Vec<Pick> {
        if self.open.is_none() {
            return self.wants.read().picks.clone();
        }
        let Some(seen) = self.seen() else {
            return Vec::new();
        };
        let pool = seen.runs.routing_pool.unwrap_or_default();
        let is_mixed = seen.runs.routing_mode.as_deref() == Some("mixed") && pool.len() > 1;
        match is_mixed {
            true => pool,
            false => self.model().into_iter().collect(),
        }
    }

    /// Those that its effort is about. None: nobody knows yet which one answers.
    fn thinkers(self) -> Vec<Pick> {
        let answers = || self.model().into_iter().collect();
        if self.is_auto() {
            return if self.open.is_some() {
                answers()
            } else {
                Vec::new()
            };
        }
        let engines = self.known.engines.ready();
        match distinct(engines.as_ref(), &self.picks()) {
            none if none.is_empty() => answers(),
            all => all,
        }
    }

    fn effort(self) -> Effort {
        let runs = self.seen().map(|it| it.runs).unwrap_or_default();
        let usual = match self.thinkers().as_slice() {
            [only] => self.known.efforts(only).1,
            _ => None,
        };
        Effort {
            choice: match self.open {
                Some(_) => runs.effort,
                None => self.wants.read().effort.clone(),
            },
            applied: runs.effort_applied,
            awaits: self.awaits.get().is_some(),
            usual,
            is_open: self.open.is_some(),
        }
    }

    /// The word that the server has for what the tools may do.
    fn mode_word(self) -> String {
        let of_all = || self.known.rule.ready().map(|it| it.mode);
        let said = match self.open {
            Some(open) => {
                let seen = self.seen().and_then(|it| it.permission_mode);
                seen.or_else(|| open.heard.standing.read().mode.clone())
            }
            None => {
                let wanted = self.wants.read().mode;
                wanted.map(|it| it.wire(true).to_string())
            }
        };
        said.or_else(of_all).unwrap_or_default()
    }

    /// What is always allowed, or never, holds there too.
    fn reads_rules(self) -> bool {
        let runs = self.seen().map(|it| it.runs).unwrap_or_default();
        let said = runs.capabilities.and_then(|it| it.permission_scopes);
        let of_model = || self.known.capabilities(&self.model()?).permission_scopes;
        said.or_else(of_model).is_some_and(|it| !it.is_empty())
    }

    /// Its tools run on another machine, which does not want them to run without asking.
    fn is_never_trusted(self) -> bool {
        let engine = self.engine_id().and_then(|it| self.known.engine(&it));
        let remote = engine.and_then(|it| it.remote);
        remote.is_some_and(|it| !it.allow_trust)
    }

    /// Whether it is known that nobody would look at a picture.
    pub fn reads_no_picture(self) -> bool {
        if self.open.is_some() {
            let runs = self.seen().map(|it| it.runs).unwrap_or_default();
            let now = runs.effective_capabilities.and_then(|it| it.images);
            // PO can send a turn to another model than the one that it began with.
            if now.is_some_and(|it| it.value) {
                return false;
            }
            let said = runs.capabilities.and_then(|it| it.images);
            if let Some(said) = said {
                return !said;
            }
        }
        if self.is_auto() {
            return false;
        }
        let thinkers = self.thinkers();
        let reads = |it: &Pick| self.known.capabilities(it).images;
        !thinkers.is_empty() && thinkers.iter().all(|it| reads(it) == Some(false))
    }

    /// Why nothing can be sent, when it is so. With another engine, the conversation goes on.
    pub fn is_off(self) -> Option<String> {
        let engines = self.known.engines.ready()?.providers;
        if self.open.is_none() {
            let none = engines.iter().all(|it| unusable(it).is_some());
            return none.then(|| tr!("providerErrors.noProviderComposer"));
        }
        if self.moves.read().is_some() {
            return None;
        }
        let seen = self.seen()?;
        let is_known = |id: &String| id == CLAUDE || engines.iter().any(|it| it.id == *id);
        if !seen.provider_id.as_ref().is_none_or(is_known) {
            return Some(tr!("providerErrors.instanceMissingComposer"));
        }
        let is_there = seen.session.activity.is_some_and(|it| it.live);
        let resumes = seen.runs.capabilities.and_then(|it| it.resume);
        (resumes == Some(false) && !is_there)
            .then(|| tr!("providers.capabilities.resumeUnsupported"))
    }

    /// The same, when there is something to do about it that is not here.
    pub fn trouble(self) -> Option<Fault> {
        self.is_off()?;
        let seen = self.seen();
        let code = match self.open {
            None => "no_provider",
            Some(_) => {
                let id = seen.as_ref()?.provider_id.as_ref()?;
                if self.known.engine(id).is_some() || id == CLAUDE {
                    return None;
                }
                "instance_not_found"
            }
        };
        Some(Fault {
            code: code.into(),
            provider_id: seen.and_then(|it| it.provider_id),
            ..Fault::default()
        })
    }

    /// This one, for what comes: one that has not begun is asked of it, and one that is there goes on with it.
    pub fn takes(self, provider: String, model: Option<String>) {
        let model = model.unwrap_or_default();
        let pick = Pick { provider, model };
        match self.open {
            Some(_) => self.moves.set(Some(pick)),
            None => self.wants.update(|it| {
                it.auto = Some(false);
                it.picks = vec![pick];
            }),
        }
    }

    /// Its tools ask from now on.
    pub fn asks_first(self) -> bool {
        self.sets_mode(Mode::Ask)
    }

    pub fn opens(self) -> Opening {
        let engines = self.known.engines.ready();
        opening(&self.wants.read(), engines.as_ref(), self.is_claude())
    }

    /// It began: the next one starts from what the server does by itself.
    pub fn begun(self) {
        self.wants.set(Wants::default());
    }

    fn asks<F>(
        self,
        what: impl FnOnce(Uuid) -> F + 'static,
        then: impl FnOnce(ConversationSeen) + 'static,
    ) where
        F: Future<Output = api::Asked<ConversationSeen>> + 'static,
    {
        let Some(open) = self.open.filter(|_| !self.saves.get_untracked()) else {
            return;
        };
        self.saves.set(true);
        self.wrong.set(None);
        let what = what(open.id);
        leptos::task::spawn_local(async move {
            let answer = what.await;
            if self.saves.try_set(false).is_some() {
                return;
            }
            match answer {
                Ok(now) => then(now),
                Err(why) => self.wrong.set(Some(why.said())),
            }
        });
    }

    fn routes(self, auto: bool, pool: Vec<Pick>) {
        let Some(open) = self.open else { return };
        let ask = async move |id| {
            let with = Route {
                auto,
                routing_pool: &pool,
            };
            api::write(Method::PUT, &format!("{}/routing", at(id)), &with).await
        };
        self.asks(ask, move |now: ConversationSeen| {
            open.seen.amend(|it| {
                it.model = now.model;
                it.runs.routing_mode = now.runs.routing_mode;
                it.runs.routing_pool = now.runs.routing_pool;
                it.runs.routed_by = now.runs.routed_by;
                it.runs.route_reason = now.runs.route_reason;
                it.runs.effective_capabilities = now.runs.effective_capabilities;
            });
        });
    }

    fn sets_auto(self, on: bool) {
        self.moves.set(None);
        if self.open.is_none() {
            return self.wants.update(|it| it.auto = Some(on));
        }
        match (on, untrack(move || self.model())) {
            (true, _) => self.routes(true, Vec::new()),
            // The one that answers goes on, and no other.
            (false, Some(answers)) => self.routes(false, vec![answers]),
            (false, None) => {}
        }
    }

    /// Ticked, or not any more. With another engine, the conversation goes there with its next message.
    fn toggles(self, pick: Pick) {
        let picks = untrack(move || self.picks());
        let without = |picks: &[Pick]| {
            let others = picks.iter().filter(|it| **it != pick);
            others.cloned().collect::<Vec<_>>()
        };
        let toggled = |mut picks: Vec<Pick>| match picks.contains(&pick) {
            true => without(&picks),
            false => {
                picks.push(pick.clone());
                picks
            }
        };
        if self.open.is_none() {
            return self.wants.update(|it| {
                it.auto = Some(false);
                it.picks = toggled(std::mem::take(&mut it.picks));
            });
        }
        let engine = untrack(move || self.engine_id());
        if engine.as_ref() != Some(&pick.provider) {
            let is_it = self.moves.with_untracked(|it| it.as_ref() == Some(&pick));
            return self.moves.set((!is_it).then_some(pick));
        }
        let went_away = self.moves.with_untracked(Option::is_some);
        self.moves.set(None);
        // Back to what it runs on: there is nothing to change.
        if went_away && picks.contains(&pick) {
            return;
        }
        let pool = match untrack(move || self.is_auto()) {
            // One takes over from PO: that model, and no other.
            true => vec![pick],
            false => toggled(picks),
        };
        if !pool.is_empty() {
            self.routes(false, pool);
        }
    }

    /// All those of an engine, or none of them.
    fn takes_all(self, provider: &str, models: Vec<String>, on: bool) {
        self.wants.update(|it| {
            it.auto = Some(false);
            it.picks.retain(|it| it.provider != provider);
            let all = models.into_iter().filter(|_| on);
            it.picks.extend(all.map(|model| Pick {
                provider: provider.to_string(),
                model,
            }));
        });
    }

    fn thinks(self, choice: Option<String>) {
        let Some(open) = self.open else {
            return self.wants.update(|it| it.effort = choice);
        };
        let ask = async move |id| {
            let with = Think {
                effort: choice.as_deref(),
            };
            api::write(Method::PUT, &format!("{}/effort", at(id)), &with).await
        };
        self.asks(ask, move |now: ConversationSeen| {
            let (effort, applied) = (now.runs.effort, now.runs.effort_applied);
            let is_done = effort == applied;
            open.seen.amend(|it| {
                it.runs.effort = effort;
                it.runs.effort_applied = applied.or(it.runs.effort_applied.take());
            });
            self.awaits.set((!is_done).then_some(false));
        });
    }

    /// `false`: nobody heard it.
    fn sets_mode(self, mode: Mode) -> bool {
        let Some(open) = self.open else {
            self.wants.update(|it| it.mode = Some(mode));
            return true;
        };
        let word = mode.wire(untrack(move || self.is_claude()));
        let is_said = open.talk.says(&Ask::SetPermissionMode { mode: word });
        if is_said {
            open.seen.amend(|it| it.permission_mode = Some(word.into()));
        }
        is_said
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn engines() -> Engines {
        let engine = |id: &str, kind: &str, models: serde_json::Value| json!({"id": id, "kind": kind, "label": id, "health": {"state": "ok"}, "models": models});
        serde_json::from_value(json!({
            "default_provider": "claude-code",
            "providers": [
                engine("claude-code", "claude_code", json!([{"id": "claude-sonnet-5", "alias": "default"}])),
                engine("home", "openai_compatible", json!([{"id": "big", "alias": "deep"}, {"id": "small"}])),
            ]
        }))
        .unwrap()
    }

    fn pick(provider: &str, model: &str) -> Pick {
        Pick {
            provider: provider.into(),
            model: model.into(),
        }
    }

    #[test]
    fn an_opening_says_what_was_chosen_and_nothing_else() {
        let engines = engines();
        let of = |wants: &Wants, is_claude| opening(wants, Some(&engines), is_claude);
        assert_eq!(of(&Wants::default(), true), Opening::default());
        let mut wants = Wants {
            picks: vec![pick("home", "deep")],
            mode: Some(Mode::PlanOnly),
            effort: Some("high".into()),
            ..Wants::default()
        };
        let one = of(&wants, false);
        assert_eq!(
            (one.routing_mode, one.permission_mode),
            (Some("primary"), Some("plan_only"))
        );
        assert_eq!(
            (one.provider.as_deref(), one.model.as_deref()),
            (Some("home"), Some("big"))
        );
        assert!(one.routing_pool.is_empty());
        // The other name of a model is not another model.
        wants.picks.push(pick("home", "big"));
        assert_eq!(of(&wants, false).routing_mode, Some("primary"));
        wants.picks.push(pick("claude-code", "claude-sonnet-5"));
        let several = of(&wants, true);
        assert_eq!(
            (several.routing_mode, several.permission_mode),
            (Some("mixed"), Some("plan"))
        );
        assert_eq!(
            several.routing_pool,
            [pick("home", "big"), pick("claude-code", "claude-sonnet-5")]
        );
        // PO chooses: what was ticked before is not said.
        wants.auto = Some(true);
        let auto = of(&wants, true);
        assert_eq!(
            (auto.routing_mode, auto.provider, auto.routing_pool),
            (Some("full"), None, vec![])
        );
        let none = Wants {
            auto: Some(false),
            ..Wants::default()
        };
        assert_eq!(of(&none, true).routing_mode, Some("primary"));
    }

    #[test]
    fn a_mode_is_the_same_in_both_vocabularies() {
        for mode in Mode::ALL {
            assert_eq!(Mode::read(mode.wire(true)), mode);
            assert_eq!(Mode::read(mode.wire(false)), mode);
        }
        assert_eq!(Mode::read("something new"), Mode::Ask);
    }

    #[test]
    fn a_model_that_no_list_has_is_called_by_its_id() {
        assert_eq!(short("claude-opus-5-5"), "Opus 5.5");
        assert_eq!(short("claude-sonnet-5"), "Sonnet 5");
        assert_eq!(short("gpt"), "Gpt");
    }
}
