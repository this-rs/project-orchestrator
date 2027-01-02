//! The instances: one is a place that answers a chat session, and what it takes to reach it.
//!
//! A person sets them (`/api/chat/providers`). An agent has a door of its own to the same operations
//! (`/api/agent/providers`: adding a machine went through no tool at all otherwise): the same checks and the same store,
//! but what would widen the reach of the session behind it needs a person ([`Widens`]).

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use chrono::Utc;
use nexus_claude::agent::{AgentProvider, ModelInfo, ProviderError};
use nexus_claude::providers::claude_code::{ClaudeCodeConfig, ClaudeCodeProvider};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{graph, keep, stored};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::{agent_session_binding, Claims};
use crate::chat::provider::catalog::candidate_of;
use crate::chat::provider::endpoint_guard::{validate_endpoint, EndpointPolicy};
use crate::chat::provider::errors::open_failure;
use crate::chat::provider::limits::Gate;
use crate::chat::provider::listing::{
    self, HealthEntry, ModelEntry, ProviderEntry, ProviderListing, RemoteEntry, RoutingSummary,
};
use crate::chat::provider::native_factory;
use crate::chat::provider::quota::QUOTA_PREFIX;
use crate::chat::provider::resolver::CLAUDE_CODE;
use crate::chat::provider::settings::{
    self as st, InstanceDraft, InstancePatch, InstanceRecord, SettingsError, GLOBAL,
    INSTANCE_PREFIX, KIND_CLAUDE_CODE_REMOTE,
};
use crate::chat::provider::{cognitive, store};
use crate::chat::ChatConfig;
use crate::modules::code::{Answer, Server};
use crate::modules::who::who_sets;
use crate::modules::Result;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::vault::{GrantScope, VaultService};

// ============================================================================
// What there is to choose from
// ============================================================================

#[derive(Deserialize)]
pub(super) struct ForAProject {
    /// `allowed_for_project` is answered for this one, and the default is the one of its chats.
    project_slug: Option<String>,
}

/// The instances, their health, and what each model can do, before any session exists (A42). An instance carries the
/// reference of a credential and the origin of its endpoint, never a secret.
pub(super) async fn listing(
    State(state): Server,
    Query(asked): Query<ForAProject>,
) -> Answer<ProviderListing> {
    let project = asked.project_slug.as_deref();
    let store = state.orchestrator.neo4j();
    let instances = store::instances(store).await?;
    let consents = store::consents_for(store, project).await?;
    let aliases = store::aliases(store).await?;
    let allowed = |it: &InstanceRecord| st::is_allowed(it, &consents);
    let usable: Vec<String> = instances.iter().filter(|it| allowed(it)).map(id).collect();

    // Claude Code needs no consent, in a project or outside of one.
    let mut entries = vec![claude_code(&state).await];
    entries.extend(instances.into_iter().map(|it| {
        let allowed = allowed(&it);
        entry(it, allowed, &aliases)
    }));
    let manager = state.chat_manager.as_ref();
    // What each engine said of the efforts of its models, when it was last heard.
    if let Some(manager) = manager {
        for entry in &mut entries {
            for model in &mut entry.models {
                if let Some(efforts) = manager.model_efforts(&entry.id, &model.id) {
                    model.supported_efforts = Some(efforts.supported);
                    model.default_effort = efforts.default;
                }
            }
        }
    }
    // Who a chat that names nothing opens with: the pilot of the project, else that of all.
    let mut pilot = None;
    if let Some(slug) = project {
        pilot = store::roles(store, &st::project_scope(slug)).await?.pilot;
    }
    if pilot.is_none() {
        pilot = store::roles(store, GLOBAL).await?.pilot;
    }
    let pilot = pilot.and_then(|target| candidate_of(&target, &aliases));
    let pilot = pilot.map(|candidate| candidate.provider_id);
    // Without the Claude CLI, it is the only other one that can be used, if there is only one (B2).
    let claude_cli = match manager {
        Some(manager) => manager.claude_code_usable().await,
        None => entries[0].health.state != "cli_not_found",
    };
    let mut body = listing::assemble(entries, pilot.as_deref(), claude_cli, &usable);
    let (routing, scope) = cognitive::load_routing(store, project).await?;
    body.routing = Some(RoutingSummary::new(&routing, scope));
    Ok(Json(body))
}

fn id(it: &InstanceRecord) -> String {
    it.id.clone()
}

/// The model of a chat that names none.
fn default_model(state: &OrchestratorState) -> String {
    match &state.chat_manager {
        Some(manager) => manager.resolve_model(None),
        None => ChatConfig::from_env().default_model,
    }
}

async fn claude_code(state: &OrchestratorState) -> ProviderEntry {
    // The CLI that the server is set to use, as a session would.
    let mut config = ClaudeCodeConfig::default();
    if let Some(manager) = &state.chat_manager {
        let path = manager.get_env_config().await.claude_cli_path;
        config.cli_path = path.filter(|p| !p.trim().is_empty()).map(Into::into);
    }
    let provider = ClaudeCodeProvider::new(config);
    let health = HealthEntry::from_nexus(&provider.health().await);
    let named = |id: &str, default: bool| {
        let alias = default.then(|| "default".to_string());
        ModelEntry::new(id.to_string(), alias, &provider.capabilities(Some(id)))
    };
    let catalog = provider.catalog().await.unwrap_or_default();
    let mut models: Vec<_> = catalog.iter().map(|m| named(&m.id, m.is_default)).collect();
    if models.is_empty() {
        models.push(named(&default_model(state), true));
    }
    listing::builtin_claude_code(health, models, true)
}

/// What the listing says of one that is kept. Its capabilities are those that its provider declares before any session:
/// without them the interface claimed that it could not ask for approval, when it can.
fn entry(it: InstanceRecord, allowed: bool, aliases: &[st::ModelAlias]) -> ProviderEntry {
    let can = native_factory::declared_capabilities(&it);
    let model = |model: &String| {
        let mut names = aliases.iter();
        let alias = names.find(|name| name.provider == it.id && name.model == *model);
        ModelEntry::new(model.clone(), alias.map(|name| name.alias.clone()), &can)
    };
    let models = it.default_model.iter().map(model).collect();
    let remote = (it.kind == KIND_CLAUDE_CODE_REMOTE).then(|| RemoteEntry {
        host: it.host.clone().unwrap_or_default(),
        ssh_user: it.ssh_user.clone(),
        ssh_port: it.ssh_port.unwrap_or(22),
        host_key_fingerprint: it.host_key_fingerprint(),
        remote_cwd: it.remote_cwd.clone(),
        allow_trust: it.allow_trust,
    });
    let process = st::is_process_kind(&it.kind);
    ProviderEntry {
        kind: match it.kind.as_str() {
            "codex" => "codex",
            "acp" => "acp",
            st::KIND_ANTHROPIC => "anthropic",
            KIND_CLAUDE_CODE_REMOTE => "claude_code_remote",
            _ => "openai_compatible",
        },
        builtin: false,
        is_default: false,
        allowed_for_project: Some(allowed),
        endpoint_origin: (!process).then(|| it.origin.clone()),
        origin: process.then(|| it.origin.clone()),
        health: HealthEntry::unknown(),
        models,
        capabilities: serde_json::to_value(&can).ok(),
        remote,
        id: it.id,
        label: it.label,
        credential: it.credential_ref,
    }
}

/// One instance, for who changes it: its whole `base_url`, and the reference of its credential.
pub(super) fn shown(it: &InstanceRecord) -> Value {
    let mut view = json!({
        "id": it.id, "kind": it.kind, "preset": it.preset, "label": it.label,
        "base_url": it.base_url, "origin": it.origin, "default_model": it.default_model,
        "context_window": it.context_window,
        "cost_source": it.cost_source, "credential_ref": it.credential_ref, "builtin": false,
        // A limit that is scoped to a credential names its reference.
        "rate_limit": it.rate_limit,
        "auto_consent": it.auto_consent,
        // What was declared of the images (`null` when nothing was), never a measurement.
        "vision": it.vision,
        "vision_probe": it.vision_probe,
    });
    // The pinned key is public, and its fingerprint is what a person compares.
    if it.kind == KIND_CLAUDE_CODE_REMOTE {
        view["host"] = json!(it.host);
        view["ssh_user"] = json!(it.ssh_user);
        view["ssh_port"] = json!(it.ssh_port.unwrap_or(22));
        view["host_key"] = json!(it.host_key);
        view["host_key_fingerprint"] = json!(it.host_key_fingerprint());
        view["remote_cwd"] = json!(it.remote_cwd);
        view["allow_trust"] = json!(it.allow_trust);
    }
    view
}

/// `id`, that a request changes or reads whole: Claude Code is not one of those that are kept.
async fn kept(graph: &dyn GraphStore, id: &str) -> Result<InstanceRecord> {
    match id == CLAUDE_CODE {
        true => Err(SettingsError::Builtin.into()),
        false => stored(graph, id).await,
    }
}

// ============================================================================
// What an agent does not decide
// ============================================================================

/// What a call would add to the reach of who makes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Widens {
    /// `allow_trust`: a machine that runs without asking.
    Trust,
    /// A pinned `host_key`. Trust on first use is only worth something because a person compared the fingerprint with
    /// that of the machine: an agent that scans and pins in one gesture compared nothing.
    HostKey,
    /// `auto_consent`: the content of every project goes there, and nobody is asked. One that has it goes elsewhere the
    /// same way.
    Consent,
    /// A key that would be sent where nobody said, or another key than the one that was: whoever answers there has it.
    Credential,
}

impl Widens {
    /// The refusal that an agent can tell from another.
    pub(super) fn code(self) -> &'static str {
        match self {
            Self::Trust => "provider_trust_needs_a_human",
            Self::HostKey => "provider_host_key_needs_a_human",
            Self::Consent => "provider_consent_needs_a_human",
            Self::Credential => "provider_credential_needs_a_human",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Trust => "trust",
            Self::HostKey => "host_key",
            Self::Consent => "auto_consent",
            Self::Credential => "credential_ref",
        }
    }

    /// All that `next` adds to `old`, or to nothing when it is new. The same values again add nothing.
    pub(super) fn of(old: Option<&InstanceRecord>, next: &InstanceRecord) -> Vec<Self> {
        let elsewhere = old.is_some_and(|old| old.origin != next.origin);
        let trusted = old.is_some_and(|old| old.allow_trust);
        let pinned = old.and_then(|old| old.host_key.as_ref());
        let asked_nobody = old.is_some_and(|old| old.auto_consent) && !elsewhere;
        // Who grants a secret of the vault to an instance names it, and a new one has no grant yet: only a variable of
        // the server can be read at once. The key of a machine reached by ssh stays here, and that machine is pinned.
        let sent = !st::is_process_kind(&next.kind) && next.credential_ref != "none";
        let another_key = match old {
            Some(old) => elsewhere || old.credential_ref != next.credential_ref,
            None => next.credential_ref.starts_with("env:"),
        };
        [
            (next.allow_trust && !trusted, Self::Trust),
            (
                next.host_key.is_some() && next.host_key.as_ref() != pinned,
                Self::HostKey,
            ),
            (next.auto_consent && !asked_nobody, Self::Consent),
            (sent && another_key, Self::Credential),
        ]
        .into_iter()
        .filter_map(|(adds, what)| adds.then_some(what))
        .collect()
    }
}

/// Refuses an agent what would widen its session, unless a person let it run without confirmation: who did accepted that
/// it reaches machines without asking. In every other mode nothing is written.
///
/// What goes through is written down first, and is not done when it cannot be (B30): an agreement that nobody can read
/// again is none. It says who, in which session, which instance and what; never a secret.
async fn widened(
    state: &OrchestratorState,
    claims: &Claims,
    old: Option<&InstanceRecord>,
    next: &InstanceRecord,
) -> Result<()> {
    if state.auth_config.is_none() || claims.is_human() {
        return Ok(());
    }
    let adds = Widens::of(old, next);
    let Some(first) = adds.first() else {
        return Ok(());
    };
    let session = agent_session_binding(claims);
    let ceiling = session.as_ref().and_then(|it| it.ceiling.clone());
    let ceiling = ceiling.filter(|it| !it.is_empty());
    let ceiling = ceiling.as_deref().unwrap_or("default");
    // Trust, as Claude Code says it and as the others do (A43).
    if !matches!(ceiling, "bypassPermissions" | "trust") {
        return Err(AppError::Forbidden(format!(
            "{}: {} needs a person's agreement, and this session runs in '{ceiling}' — \
             ask the user to set it in Settings → Providers, or to run the session in trust",
            first.code(),
            first.name()
        )));
    }
    let now = Utc::now().timestamp_millis();
    let entry = json!({
        "caller": claims.email,
        "subject": claims.sub,
        "session": session.map(|it| it.session_id),
        "instance": next.id,
        "grants": adds.iter().map(|it| it.code()).collect::<Vec<_>>(),
        "ceiling": ceiling,
        "at": now,
    });
    let key = format!("provider:{now}:{}", next.id);
    keep(graph(state).as_ref(), "journal", &key, &entry).await?;
    tracing::info!(%entry, "provider grant given by an agent session");
    Ok(())
}

// ============================================================================
// Making one, changing one, taking one away
// ============================================================================

/// Something that is neither a person nor the session of an agent has no business with the engines.
fn an_agent(state: &OrchestratorState, claims: &Claims) -> Result<()> {
    let known = claims.is_human() || claims.is_agent_session() || claims.is_mcp_token();
    if state.auth_config.is_none() || known {
        return Ok(());
    }
    let why = "provider: a person's or a chat session's token is required";
    Err(AppError::Forbidden(why.to_string()))
}

/// The security gate (A32): no engine of a third party while authentication is off, since the token of a session is then
/// bound to nothing.
fn gate(state: &OrchestratorState) -> Result<()> {
    if state.auth_config.is_some() {
        return Ok(());
    }
    let why = "security_gate_closed: third-party providers need authentication enabled \
               (bound session tokens)";
    Err(AppError::Conflict(why.to_string()))
}

/// Refuses an endpoint that the server may not reach, by what its name resolves to.
async fn reachable(it: &InstanceRecord) -> Result<()> {
    let refused = |why| AppError::BadRequest(format!("endpoint refused: {why}"));
    let there = validate_endpoint(&it.base_url, &EndpointPolicy::default()).await;
    there.map(drop).map_err(refused)
}

async fn made(state: &OrchestratorState, claims: &Claims, draft: InstanceDraft) -> Result<Value> {
    gate(state)?;
    let environment = st::env_credential_allowlist();
    let it = st::record_from_draft(&draft, &EndpointPolicy::default(), &environment)?;
    widened(state, claims, None, &it).await?;
    if !st::is_process_kind(&it.kind) {
        reachable(&it).await?;
    }
    let graph = graph(state);
    let key = format!("{INSTANCE_PREFIX}{}", it.id);
    if graph.get_llm_setting(GLOBAL, &key).await?.is_some() {
        let why = format!("provider '{}' already exists", it.id);
        return Err(AppError::Conflict(why));
    }
    // What one of this name was granted, if it left without giving it back.
    give_back(state, &it.id).await?;
    keep(graph.as_ref(), GLOBAL, &key, &it).await?;
    Ok(shown(&it))
}

async fn changed(
    state: &OrchestratorState,
    claims: &Claims,
    id: &str,
    patch: InstancePatch,
) -> Result<Value> {
    let graph = graph(state);
    let old = kept(graph.as_ref(), id).await?;
    let environment = st::env_credential_allowlist();
    let (next, invalidated) =
        st::apply_patch(&old, &patch, &EndpointPolicy::default(), &environment)?;
    widened(state, claims, Some(&old), &next).await?;
    if patch.base_url.is_some() {
        reachable(&next).await?;
    }
    let key = format!("{INSTANCE_PREFIX}{id}");
    keep(graph.as_ref(), GLOBAL, &key, &next).await?;
    let mut view = shown(&next);
    // Those that were given for the old origin stay, and hold no more (A28).
    view["consents_invalidated"] = json!(invalidated);
    Ok(view)
}

/// With its quota, and with the secrets that were granted to it: an instance can be made again under this name, and would
/// have been kept out until a reset that nobody can explain, or have read a key that was given to another.
async fn deleted(state: &OrchestratorState, id: &str) -> Result<StatusCode> {
    if id == CLAUDE_CODE {
        return Err(SettingsError::Builtin.into());
    }
    let graph = graph(state);
    let key = format!("{INSTANCE_PREFIX}{id}");
    if graph.get_llm_setting(GLOBAL, &key).await?.is_none() {
        return Err(SettingsError::UnknownInstance(id.to_string()).into());
    }
    give_back(state, id).await?;
    graph.delete_llm_setting(GLOBAL, &key).await?;
    let manager = state.chat_manager.as_ref();
    if let Some(routing) = manager.and_then(|manager| manager.cognitive_routing()) {
        routing.quota.clear(id);
    }
    // The registry of the quotas reads it again when the server starts.
    let quota = format!("{QUOTA_PREFIX}{id}");
    graph.delete_llm_setting(GLOBAL, &quota).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// The secrets that were granted to an instance are not any more. A vault that cannot be read gives none.
async fn give_back(state: &OrchestratorState, id: &str) -> Result<()> {
    let (vault, it) = (state.vault.clone(), GrantScope::Provider(id.to_string()));
    let given = move |vault: &VaultService| {
        let now = Utc::now();
        match vault.grants(now).iter().any(|grant| grant.scope == it) {
            true => vault.revoke_all(&it, now),
            false => Ok(()),
        }
    };
    let given = tokio::task::spawn_blocking(move || given(&vault)).await;
    Ok(given.map_err(anyhow::Error::from)??)
}

pub(super) async fn create(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(draft): Json<InstanceDraft>,
) -> Result<(StatusCode, Json<Value>)> {
    who_sets(&state, &claims)?;
    let it = made(&state, &claims, draft).await?;
    Ok((StatusCode::CREATED, Json(it)))
}

/// A person only: the listing never shows a path, and this one does.
pub(super) async fn one(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
) -> Answer<Value> {
    who_sets(&state, &claims)?;
    Ok(Json(shown(&kept(graph(&state).as_ref(), &id).await?)))
}

/// Never its id.
pub(super) async fn change(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
    Json(patch): Json<InstancePatch>,
) -> Answer<Value> {
    who_sets(&state, &claims)?;
    Ok(Json(changed(&state, &claims, &id, patch).await?))
}

pub(super) async fn delete(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    who_sets(&state, &claims)?;
    deleted(&state, &id).await
}

// ============================================================================
// Trying one
// ============================================================================

/// A draft is tried before it is kept: 200, and the verdict in the body.
pub(super) async fn test(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(draft): Json<InstanceDraft>,
) -> Answer<Value> {
    who_sets(&state, &claims)?;
    Ok(Json(tried(&state, draft).await?))
}

fn verdict(state: &str, code: &str) -> Value {
    json!({"ok": false, "health": {"state": state, "code": code}})
}

async fn tried(state: &OrchestratorState, mut draft: InstanceDraft) -> Result<Value> {
    draft.id.get_or_insert_with(|| "draft".to_string());
    let policy = EndpointPolicy::default();
    let it = match st::record_from_draft(&draft, &policy, &st::env_credential_allowlist()) {
        Ok(it) => it,
        Err(SettingsError::Endpoint(why)) => return Ok(verdict("unreachable", why.code())),
        Err(why) => return Err(why.into()),
    };
    // A process of this server: its version, and whether somebody is signed in. Nothing is sent anywhere.
    if st::is_process_kind(&it.kind) {
        return Ok(match alive(state, &it).await {
            Ok(health) => {
                let mut says = json!({
                    "ok": health.state == "ok",
                    "health": {"state": health.state, "code": health.code, "action": health.action},
                    "models": [],
                });
                // Only a machine that is elsewhere explains itself.
                if let Some(why) = health.reason {
                    says["health"]["reason"] = json!(why);
                }
                says
            }
            Err(why) => verdict("unknown", open_failure(&why, Some(&it.id)).code),
        });
    }
    if let Err(why) = validate_endpoint(&it.base_url, &policy).await {
        return Ok(verdict("unreachable", why.code()));
    }
    // A test that carries a credential sends it to the endpoint: only for an instance that is kept, where it is kept and
    // with the credential that it is kept with. A draft with a key is saved first; it serves nobody before a project
    // consents to it.
    if it.credential_ref != "none" {
        let saved = store::instance(graph(state).as_ref(), &it.id).await?;
        let same = |saved: &InstanceRecord| {
            saved.origin == it.origin && saved.credential_ref == it.credential_ref
        };
        if !saved.as_ref().is_some_and(same) {
            let why = "credential_test_requires_saved_instance";
            return Ok(verdict("unknown", why));
        }
    }
    let vault = Some(state.vault.clone());
    let model = it.default_model.as_deref();
    let found = match native_factory::probe_instance(&it, vault, model).await {
        Ok(found) => found,
        // A vault that is locked, a key that is not granted: a verdict, not a failure of this server.
        Err(why) => {
            let code = open_failure(&why, Some(&it.id)).code;
            let asks = ["credentials_locked", "auth_required"].contains(&code);
            let state = if asks { "auth_required" } else { "unknown" };
            return Ok(verdict(state, code));
        }
    };
    let health = HealthEntry::from_nexus(&found.health);
    let failed = found.probe_error.as_ref();
    let failed = failed.map(|why| open_failure(why, Some(&it.id)).code);
    let no_tools = (found.tools == Some(false)).then_some("model_no_tools");
    let tools = found.tools == Some(true);
    let models = found.models.iter().map(|id| json!({ "id": id }));
    let mut says = json!({
        "ok": health.state == "ok" && tools,
        "health": {"state": health.state, "code": health.code.or(failed).or(no_tools)},
        "models": models.collect::<Vec<_>>(),
    });
    if found.tools.is_some() || found.context_window.is_some() {
        says["probe"] = json!({"tools": tools, "context_window": found.context_window});
    }
    Ok(says)
}

/// How an instance is, by its own provider: reachable, signed in, its vault open. Nothing is sent but what asks so.
async fn alive(
    state: &OrchestratorState,
    it: &InstanceRecord,
) -> std::result::Result<HealthEntry, ProviderError> {
    let provider = native_factory::build_native_provider(it, Some(state.vault.clone()))?;
    let health = provider.health().await;
    let entry = HealthEntry::from_nexus(&health);
    Ok(match it.kind == KIND_CLAUDE_CODE_REMOTE {
        true => entry.with_remote_reason(&health),
        false => entry,
    })
}

pub(super) async fn status(State(state): Server, Path(id): Path<String>) -> Answer<HealthEntry> {
    Ok(Json(how_it_is(&state, &id).await?))
}

async fn how_it_is(state: &OrchestratorState, id: &str) -> Result<HealthEntry> {
    if id == CLAUDE_CODE {
        return Ok(claude_code(state).await.health);
    }
    let it = stored(graph(state).as_ref(), id).await?;
    let health = alive(state, &it).await;
    Ok(health.unwrap_or_else(|_| HealthEntry::unknown()))
}

/// How much of each limit of an instance is used, what is left, and when it starts again (RL7): what the gate of the chat
/// sessions measured, and `unknown` when nothing counts. A limit of a credential names its reference.
pub(super) async fn limits(
    State(state): Server,
    Path(id): Path<String>,
) -> Answer<st::RateLimitReport> {
    if id == CLAUDE_CODE {
        return Ok(Json(st::RateLimitReport {
            provider_id: id,
            status: st::RateLimitStatus::Ok,
            limits: Vec::new(),
        }));
    }
    let it = stored(graph(&state).as_ref(), &id).await?;
    let manager = state.chat_manager.as_ref();
    let gate = manager.map(|manager| manager.provider_limits().as_ref());
    Ok(Json(measured(gate, &it)))
}

pub(super) fn measured(gate: Option<&Gate>, it: &InstanceRecord) -> st::RateLimitReport {
    match gate {
        Some(gate) => gate.report(it),
        None => st::rate_limit_report(it),
    }
}

pub(super) async fn models(State(state): Server, Path(id): Path<String>) -> Answer<Value> {
    Ok(Json(its_models(&state, &id).await?))
}

/// The models that an instance lists, and its default first. One that refuses or does not answer gives its default alone:
/// the chat says what is wrong when a session is opened.
async fn its_models(state: &OrchestratorState, id: &str) -> Result<Value> {
    if id == CLAUDE_CODE {
        return Ok(json!([{ "id": default_model(state) }]));
    }
    let it = stored(graph(state).as_ref(), id).await?;
    // A process chooses its own models, but Codex, which lists them.
    let codex = it.kind == "codex";
    let mut listed = Vec::new();
    if codex || !st::is_process_kind(&it.kind) {
        let vault = Some(state.vault.clone());
        match native_factory::list_model_info(&it, vault).await {
            Ok(models) => listed = models,
            Err(error) => tracing::warn!(provider = %it.id, %error, "model listing failed"),
        }
    }
    if listed.is_empty() {
        let default = it.default_model.iter().map(|id| json!({ "id": id }));
        return Ok(default.collect());
    }
    if let Some(manager) = &state.chat_manager {
        manager.effort_catalog.keep(&it.id, &listed);
    }
    // Codex may have taken away a default that it does not serve any more.
    let gone = |id: &&str| codex && !listed.iter().any(|model| model.id == **id);
    let default = it.default_model.as_deref().filter(|id| !gone(id));
    Ok(json!(default_first(listed, default)))
}

/// Each model once, `default` first, even when the endpoint does not list it (some gateways list a part of theirs). An
/// entry moves whole: one that is made from its id loses what the endpoint said of it.
pub(super) fn default_first(mut listed: Vec<ModelInfo>, default: Option<&str>) -> Vec<ModelInfo> {
    let mut seen = std::collections::HashSet::new();
    listed.retain(|model| seen.insert(model.id.clone()));
    if let Some(default) = default {
        let place = listed.iter().position(|model| model.id == default);
        let model = place.map(|place| listed.remove(place));
        listed.insert(0, model.unwrap_or_else(|| ModelInfo::new(default)));
    }
    listed
}

// ============================================================================
// The key of a machine
// ============================================================================

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Machine {
    host: String,
    /// 22 when it is not said.
    ssh_port: Option<u16>,
}

/// The public key that a machine shows, and its fingerprint, for a person to confirm before it is pinned. It is whatever
/// the network answered: who asks compares it with that of the machine (`ssh-keygen -lf` there). Nothing is kept, and the
/// server opens a connection to the host that is named.
pub(super) async fn scan_host_key(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(machine): Json<Machine>,
) -> Answer<Value> {
    who_sets(&state, &claims)?;
    Ok(Json(key_of(&state, machine).await?))
}

async fn key_of(state: &OrchestratorState, machine: Machine) -> Result<Value> {
    gate(state)?;
    let refused = |why: &str| Err(AppError::BadRequest(why.to_string()));
    if !st::valid_ssh_word(&machine.host) {
        return refused(
            "host: a plain name or address (letters, digits and . _ - : [ ] % @, not starting with '-')",
        );
    }
    if machine.ssh_port == Some(0) {
        return refused("ssh_port: between 1 and 65535");
    }
    let asks = scan::asks(&machine.host, machine.ssh_port.unwrap_or(22));
    match scan::run("ssh-keyscan", &asks, scan::AT_MOST).await {
        Ok((key, fingerprint)) => Ok(json!({"host_key": key, "host_key_fingerprint": fingerprint})),
        Err(scan::Failed::NotHere) => Err(AppError::NotImplemented(
            "ssh-keyscan is not available on this server".to_string(),
        )),
        Err(scan::Failed::NoKey) => refused(
            "no host key could be read from that machine (unreachable, refused or too slow)",
        ),
    }
}

/// `ssh-keyscan`: explicit words, never a shell, and an end to how long it lasts and to how much it says.
pub(super) mod scan {
    use std::process::Stdio;
    use std::time::Duration;

    use tokio::io::AsyncReadExt;

    use super::st;

    /// Its own `-T 5` is per connection.
    pub(in super::super) const AT_MOST: Duration = Duration::from_secs(10);
    /// A line of key has a few hundred bytes.
    const SAID_AT_MOST: u64 = 64 * 1024;

    /// None says what the tool said.
    #[derive(Debug, PartialEq, Eq)]
    pub(in super::super) enum Failed {
        /// It could not be started on this server.
        NotHere,
        /// Nothing answered, or nothing that is a key.
        NoKey,
    }

    /// `--` before the host: it can never be read as an option.
    pub(in super::super) fn asks(host: &str, port: u16) -> Vec<String> {
        let port = port.to_string();
        let kinds = "ed25519,ecdsa,rsa";
        ["-T", "5", "-p", &port, "-t", kinds, "--", host]
            .map(String::from)
            .into()
    }

    /// The first key of `<host> <type> <base64>` lines, some of which are comments, and its fingerprint.
    pub(in super::super) fn read(said: &str) -> Option<(String, String)> {
        said.lines().find_map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            let [host, kind, key] = words[..] else {
                return None;
            };
            if host.starts_with('#') {
                return None;
            }
            let key = format!("{kind} {key}");
            st::parse_host_key(&key).ok()?;
            let fingerprint = st::host_key_fingerprint(&key)?;
            Some((key, fingerprint))
        })
    }

    /// The program ends with this call, whatever becomes of it.
    pub(in super::super) async fn run(
        program: &str,
        asks: &[String],
        at_most: Duration,
    ) -> Result<(String, String), Failed> {
        let child = tokio::process::Command::new(program)
            .args(asks)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn();
        let mut child = child.map_err(|_| Failed::NotHere)?;
        let said = child.stdout.take().ok_or(Failed::NotHere)?;
        let mut key = Vec::new();
        let mut said = said.take(SAID_AT_MOST);
        let read_whole = tokio::time::timeout(at_most, said.read_to_end(&mut key)).await;
        // It is not waited for: past what it may say, it is stopped.
        let _ = child.start_kill();
        read_whole.map(drop).map_err(|_| Failed::NoKey)?;
        read(&String::from_utf8_lossy(&key)).ok_or(Failed::NoKey)
    }
}

// ============================================================================
// The door of the agents
// ============================================================================

/// `/api/agent/providers`: who asks is a person or the session of an agent. The restricted and the read-only profiles do
/// not reach it, nor see the tool `provider` (`auth/tool_profile.rs`).
pub(super) mod agent {
    use super::*;

    /// Each as `GET /api/chat/providers/{id}` says it.
    pub(in super::super) async fn all(
        State(state): Server,
        Extension(claims): Extension<Claims>,
    ) -> Answer<Value> {
        an_agent(&state, &claims)?;
        let all = store::instances(graph(&state).as_ref()).await?;
        let all: Vec<Value> = all.iter().map(shown).collect();
        Ok(Json(json!({ "providers": all })))
    }

    pub(in super::super) async fn one(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Path(id): Path<String>,
    ) -> Answer<Value> {
        an_agent(&state, &claims)?;
        Ok(Json(shown(&kept(graph(&state).as_ref(), &id).await?)))
    }

    pub(in super::super) async fn create(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Json(draft): Json<InstanceDraft>,
    ) -> Result<(StatusCode, Json<Value>)> {
        an_agent(&state, &claims)?;
        let it = made(&state, &claims, draft).await?;
        Ok((StatusCode::CREATED, Json(it)))
    }

    pub(in super::super) async fn change(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Path(id): Path<String>,
        Json(patch): Json<InstancePatch>,
    ) -> Answer<Value> {
        an_agent(&state, &claims)?;
        Ok(Json(changed(&state, &claims, &id, patch).await?))
    }

    pub(in super::super) async fn delete(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Path(id): Path<String>,
    ) -> Result<StatusCode> {
        an_agent(&state, &claims)?;
        deleted(&state, &id).await
    }

    pub(in super::super) async fn test(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Json(draft): Json<InstanceDraft>,
    ) -> Answer<Value> {
        an_agent(&state, &claims)?;
        Ok(Json(tried(&state, draft).await?))
    }

    pub(in super::super) async fn status(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Path(id): Path<String>,
    ) -> Answer<HealthEntry> {
        an_agent(&state, &claims)?;
        Ok(Json(how_it_is(&state, &id).await?))
    }

    pub(in super::super) async fn models(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Path(id): Path<String>,
    ) -> Answer<Value> {
        an_agent(&state, &claims)?;
        Ok(Json(its_models(&state, &id).await?))
    }

    pub(in super::super) async fn scan_host_key(
        State(state): Server,
        Extension(claims): Extension<Claims>,
        Json(machine): Json<Machine>,
    ) -> Answer<Value> {
        an_agent(&state, &claims)?;
        Ok(Json(key_of(&state, machine).await?))
    }
}
