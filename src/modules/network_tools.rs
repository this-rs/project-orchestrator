//! Network tools of a native session (task P6): what a PROJECT consents to and which search
//! engines the server knows. The decisions are those of B40 (#596,
//! [`crate::chat::provider::nexus_tools`]); this module only lets a person write the documents
//! that module already reads, under the same keys, through [`GraphConsents`]' own reading. There
//! is no second consent mechanism.
//!
//! * `GET    /api/projects/{slug}/network-tools` — the project's consented origins, its browser
//!   authorisation, and every search engine with whether its origin is consented here.
//! * `PUT    /api/projects/{slug}/network-tools/origins` `{origin}` — consent to an origin
//!   (`tool_origin:<origin>`, scope `project:<slug>`). A URL is reduced to its origin.
//! * `DELETE /api/projects/{slug}/network-tools/origins?origin=<origin>` — revoke it.
//! * `PUT    /api/projects/{slug}/network-tools/browser` `{allowed}` — allow or deny the browser
//!   (`browser`, scope `project:<slug>`). Attaching the browser itself is N23: the authorisation
//!   is stored and read, the browser is attached only once THIS installation provides one. Which
//!   it does is the view's `available` (N23c): the two are different floors — the operator's
//!   configuration (`NEXUS_TOOLS_PATH`, `OBSCURA_BROWSER`, `chat.obscura_browser`) says whether a
//!   browser exists here, this authorisation says whether the project consents to it.
//! * `GET    /api/chat/search-engines[?project=<slug>]` — the search engines (tool providers).
//! * `POST   /api/chat/search-engines` `{id, engine, base_url?, credential_ref}` — declare one
//!   (`brave` with a vault key, `searxng` with its `base_url`, or `obscura`: keyless, no
//!   `base_url`, its executable configured on the server, origin `https://html.duckduckgo.com`)
//!   (`search_provider:<id>`, scope `global`). The key is a vault REFERENCE; a body that carries
//!   a value is refused. The key is then granted with `POST /api/vault/grants` and the scope
//!   `{"kind":"provider","value":"tool:<id>"}` (the grant `Provider("tool:<id>")` of A26).
//! * `DELETE /api/chat/search-engines/{id}` — remove it, and revoke its provider grants.
//! * `PUT    /api/chat/search-engines` `{order: [id, …]}` — the order the engines are listed and
//!   queried in (`search_engine_order`, scope `global`): a native session's `nexus-tools` gets its
//!   `--search-engine` flags in this order and tries them first to last. An engine the list does
//!   not name comes after, by id; without the document (every installation before it), by id.
//!
//! Every mutation is reserved to a human session: `auth::middleware` refuses an `agent_session`
//! token on these paths and each handler checks again. A refused body answers 400 with a typed
//! `code` and never echoes the value that was sent.
//!
//! [`GraphConsents`]: crate::chat::provider::nexus_tools::GraphConsents
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    routing::{delete, get, put},
    Extension, Json, Router,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::code::{Answer, Server};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::provider_handlers::require_human;
use crate::auth::jwt::Claims;
use crate::chat::provider::endpoint_guard::origin_of;
use crate::chat::provider::errors::OpenFailure;
use crate::chat::provider::nexus_tools::{
    builtin_obscura_engine, order_search_providers, read_search_engine_order,
    record_origin_consent, BrowserAuthorization, SearchEngineOrder, SearchProviderRecord,
    ToolOriginConsent, BROWSER_KEY, BUILTIN_OBSCURA_ID, SEARCH_ENGINE_ORDER_KEY,
    SEARCH_PROVIDER_PREFIX, TOOL_ORIGIN_PREFIX, TOOL_PROVIDER_PREFIX,
};
use crate::chat::provider::settings::{project_scope, valid_id, GLOBAL};
use crate::vault::{GrantScope, SecretSelector};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "network_tools",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let of_a_project = Router::new()
        .route("/api/projects/{slug}/network-tools", get(get_network_tools))
        .route(
            "/api/projects/{slug}/network-tools/origins",
            put(put_origin).delete(delete_origin),
        )
        .route(
            "/api/projects/{slug}/network-tools/browser",
            put(put_browser),
        )
        .with_state(state.clone());
    let engines = Router::new()
        .route(
            "/api/chat/search-engines",
            get(list_search_engines)
                .post(create_search_engine)
                .put(put_search_engine_order),
        )
        .route(
            "/api/chat/search-engines/{id}",
            delete(delete_search_engine),
        )
        .with_state(state.clone());
    vec![
        Entity::new("network_tool", "network_tools", of_a_project),
        Entity::new("search_engine", "search_engines", engines),
    ]
}

/// Field names that would carry a secret VALUE. A body naming one is refused before anything
/// else is read: the key of an engine lives in the vault, the body names it.
const SECRET_FIELDS: &[&str] = &[
    "key", "api_key", "apikey", "token", "secret", "value", "password",
];
/// The engines `nexus-tools` knows (`--search-engine brave:<VAR>` / `searxng:<url>` /
/// `obscura:<path>`). `obscura` is keyless and has no URL: its executable comes from the
/// server's configuration (`chat.obscura_path` / `OBSCURA_BIN`), never from a request.
const ENGINES: &[&str] = &["brave", "searxng", "obscura"];
/// An origin or URL longer than this is not a consent anyone reads.
const MAX_URL_LEN: usize = 2048;

/// A refusal with a stable `code`: `{error, code, retryable: false}`.
fn refused(status: StatusCode, code: &'static str, message: impl Into<String>) -> AppError {
    AppError::Provider(Box::new(OpenFailure {
        status: status.as_u16(),
        code,
        message: message.into(),
        provider_id: None,
        action: None,
        retryable: false,
        retry_after_ms: None,
        resets_at_ms: None,
        fallbacks: None,
        consent_scope: None,
        candidates: None,
        program: None,
    }))
}

fn bad(code: &'static str, message: impl Into<String>) -> AppError {
    refused(StatusCode::BAD_REQUEST, code, message)
}

/// The project must exist: a consent to a project nobody can open is a typo kept forever.
async fn require_project(state: &OrchestratorState, slug: &str) -> Result<()> {
    match state
        .orchestrator
        .neo4j()
        .get_project_by_slug(slug)
        .await
        .map_err(AppError::Internal)?
    {
        Some(_) => Ok(()),
        None => Err(refused(
            StatusCode::NOT_FOUND,
            "project_not_found",
            "no project has this slug",
        )),
    }
}

/// The origin a network tool is judged on: `http` or `https`, a host, no credentials. A URL is
/// reduced to its origin (the consent is per origin, A28), exactly as the gate reduces the URL
/// of a call ([`origin_of`]).
pub(crate) fn tool_origin(raw: &str) -> Result<String> {
    let invalid = || {
        bad(
            "invalid_tool_origin",
            "an origin is http(s)://host[:port], without credentials",
        )
    };
    let raw = raw.trim();
    if raw.is_empty() || raw.len() > MAX_URL_LEN {
        return Err(invalid());
    }
    let parsed = url::Url::parse(raw).map_err(|_| invalid())?;
    if !matches!(parsed.scheme(), "http" | "https")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err(invalid());
    }
    origin_of(raw).ok_or_else(invalid)
}

// ---------------------------------------------------------------------------
// Reads
// ---------------------------------------------------------------------------

async fn consented_origins(
    state: &OrchestratorState,
    slug: &str,
) -> Result<Vec<ToolOriginConsent>> {
    let documents = state
        .orchestrator
        .neo4j()
        .list_llm_settings(&project_scope(slug), TOOL_ORIGIN_PREFIX)
        .await
        .map_err(AppError::Internal)?;
    // The reading of `GraphConsents::any_origin_consented`: a document counts only if it
    // decodes and names the origin of its key.
    let mut origins: Vec<ToolOriginConsent> = documents
        .iter()
        .filter_map(|(key, raw)| {
            let consent = serde_json::from_str::<ToolOriginConsent>(raw).ok()?;
            (key.strip_prefix(TOOL_ORIGIN_PREFIX).unwrap_or(key) == consent.origin)
                .then_some(consent)
        })
        .collect();
    origins.sort_by(|a, b| a.origin.cmp(&b.origin));
    Ok(origins)
}

async fn browser_of(state: &OrchestratorState, slug: &str) -> Result<Option<BrowserAuthorization>> {
    Ok(state
        .orchestrator
        .neo4j()
        .get_llm_setting(&project_scope(slug), BROWSER_KEY)
        .await
        .map_err(AppError::Internal)?
        .and_then(|raw| serde_json::from_str(&raw).ok()))
}

async fn engines(state: &OrchestratorState) -> Result<Vec<SearchProviderRecord>> {
    let mut engines: Vec<SearchProviderRecord> = state
        .orchestrator
        .neo4j()
        .list_llm_settings(GLOBAL, SEARCH_PROVIDER_PREFIX)
        .await
        .map_err(AppError::Internal)?
        .iter()
        .filter_map(|(_, raw)| serde_json::from_str(raw).ok())
        .collect();
    engines.sort_by(|a, b| a.id.cmp(&b.id));
    // The built-in engine (decision 1e9d7501): shown when the server's nexus-tools embeds
    // Obscura and no `obscura` engine is declared. Not stored, so not deletable; a project still
    // consents to its origin like to any other.
    if !engines.iter().any(|e| e.engine == "obscura") {
        if let Some(manager) = state.chat_manager.as_ref() {
            if manager.nexus_tools_embeds_obscura().await {
                engines.push(builtin_obscura_engine());
            }
        }
    }
    // The order a person chose (`PUT /api/chat/search-engines`), the one `nexus-tools` is given:
    // without one, the order above (by id, the built-in engine last).
    order_search_providers(
        &mut engines,
        &read_search_engine_order(state.orchestrator.neo4j()).await,
    );
    Ok(engines)
}

/// A search engine as shown: the stored record (a reference, never a key), the origin a project
/// consents to, the grant id, whether a live grant covers its key, and (for a project) whether
/// its origin is consented there.
#[derive(Debug, Serialize)]
pub struct SearchEngineView {
    #[serde(flatten)]
    record: SearchProviderRecord,
    origin: Option<String>,
    grant_id: String,
    key_granted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    origin_consented: Option<bool>,
    /// The built-in `obscura` engine: not declared by anyone, used when no other engine is.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    builtin: bool,
}

fn engine_view(
    state: &OrchestratorState,
    record: SearchProviderRecord,
    consented: Option<&[ToolOriginConsent]>,
) -> SearchEngineView {
    let grant_id = record.grant_id();
    let origin = record.origin();
    let key_granted = match record.credential_ref.strip_prefix("vault:") {
        None => true,
        Some(name) => state.vault.grants(Utc::now()).iter().any(|g| {
            matches!(&g.scope, GrantScope::Provider(id) if *id == grant_id)
                && matches!(&g.secrets, SecretSelector::Names(names) if names.contains(name))
        }),
    };
    let origin_consented = consented.map(|consented| {
        origin
            .as_deref()
            .is_some_and(|o| consented.iter().any(|c| c.origin == o))
    });
    let builtin = record.id == BUILTIN_OBSCURA_ID;
    SearchEngineView {
        record,
        origin,
        grant_id,
        key_granted,
        origin_consented,
        builtin,
    }
}

/// The project's network-tool settings.
#[derive(Debug, Serialize)]
pub struct NetworkToolsView {
    project: String,
    origins: Vec<ToolOriginConsent>,
    browser: BrowserView,
    search_engines: Vec<SearchEngineView>,
}

/// The project's browser authorisation, and whether THIS installation provides a browser at all.
///
/// `allowed` and `available` are the two floors the page used to confuse (N23c): `allowed` is
/// this project's consent, written here; `available` is the server's own build and configuration,
/// which no request can change. A project may consent either way — with `available: false` the
/// consent is recorded and takes effect the day the installation provides a browser.
#[derive(Debug, Serialize)]
pub struct BrowserView {
    allowed: bool,
    /// Whether a native session opened here would get a browser, by the resolution of the
    /// attachment itself ([`ChatManager::provides_browser`]): a separate `obscura` executable, or
    /// a `nexus-tools` that embeds it. `false` without a chat manager (nothing attaches anything).
    ///
    /// [`ChatManager::provides_browser`]: crate::chat::manager::ChatManager::provides_browser
    available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    authorized_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    authorized_at: Option<String>,
}

impl BrowserView {
    fn of(authorization: Option<BrowserAuthorization>, available: bool) -> Self {
        match authorization {
            Some(a) => Self {
                allowed: true,
                available,
                authorized_by: Some(a.authorized_by),
                authorized_at: Some(a.authorized_at),
            },
            None => Self {
                allowed: false,
                available,
                authorized_by: None,
                authorized_at: None,
            },
        }
    }
}

/// Whether this installation provides a browser: asked of the chat manager, which resolves it
/// exactly as it does when it opens a session. No chat manager, no session, no browser.
async fn browser_available(state: &OrchestratorState) -> bool {
    match state.chat_manager.as_ref() {
        Some(manager) => manager.provides_browser().await,
        None => false,
    }
}

/// GET /api/projects/{slug}/network-tools
async fn get_network_tools(
    State(state): Server,
    Path(slug): Path<String>,
) -> Answer<NetworkToolsView> {
    require_project(&state, &slug).await?;
    let origins = consented_origins(&state, &slug).await?;
    let browser = BrowserView::of(
        browser_of(&state, &slug).await?,
        browser_available(&state).await,
    );
    let search_engines = engines(&state)
        .await?
        .into_iter()
        .map(|record| engine_view(&state, record, Some(&origins)))
        .collect();
    Ok(Json(NetworkToolsView {
        project: slug,
        origins,
        browser,
        search_engines,
    }))
}

// ---------------------------------------------------------------------------
// Origins
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OriginBody {
    origin: String,
}

#[derive(Debug, Deserialize)]
pub struct OriginQuery {
    origin: Option<String>,
}

fn origin_body(body: &Value) -> Result<OriginBody> {
    serde_json::from_value(body.clone()).map_err(|_| {
        bad(
            "invalid_tool_origin",
            "the body is {\"origin\": \"https://host\"}",
        )
    })
}

/// PUT /api/projects/{slug}/network-tools/origins — consent (human only). Idempotent: consenting
/// again records who and when.
///
/// The write itself is [`nexus_tools::record_origin_consent`] (N23b), the ONE writer of that
/// document: the answer `always` given in the chat reaches this very store through it, so a
/// consent has a single place, a single key and a single reader, whoever recorded it. This route
/// stays human-only on purpose: an agent session cannot reach it, and its only other caller is a
/// person answering a question the HARNESS raised about a destination the harness asserted.
async fn put_origin(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(slug): Path<String>,
    Json(body): Json<Value>,
) -> Answer<ToolOriginConsent> {
    require_human(&state, &claims)?;
    let origin = tool_origin(&origin_body(&body)?.origin)?;
    require_project(&state, &slug).await?;
    let consent = record_origin_consent(state.orchestrator.neo4j(), &slug, &origin, &claims.email)
        .await
        .map_err(|e| AppError::Internal(anyhow::Error::new(e)))?;
    Ok(Json(consent))
}

/// DELETE /api/projects/{slug}/network-tools/origins?origin=… — revoke (human only). A running
/// session reads the consent at each call: its next request to that origin is refused.
async fn delete_origin(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(slug): Path<String>,
    Query(query): Query<OriginQuery>,
) -> Result<StatusCode> {
    require_human(&state, &claims)?;
    let origin = tool_origin(query.origin.as_deref().unwrap_or_default())?;
    let removed = state
        .orchestrator
        .neo4j()
        .delete_llm_setting(
            &project_scope(&slug),
            &format!("{TOOL_ORIGIN_PREFIX}{origin}"),
        )
        .await
        .map_err(AppError::Internal)?;
    if removed {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(refused(
            StatusCode::NOT_FOUND,
            "tool_origin_not_found",
            "the project has no consent to this origin",
        ))
    }
}

// ---------------------------------------------------------------------------
// Browser
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BrowserBody {
    allowed: bool,
}

/// PUT /api/projects/{slug}/network-tools/browser — `{allowed}` (human only).
async fn put_browser(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(slug): Path<String>,
    Json(body): Json<Value>,
) -> Answer<BrowserView> {
    require_human(&state, &claims)?;
    let body: BrowserBody = serde_json::from_value(body).map_err(|_| {
        bad(
            "invalid_browser_setting",
            "the body is {\"allowed\": true|false}",
        )
    })?;
    require_project(&state, &slug).await?;
    let graph = state.orchestrator.neo4j();
    let scope = project_scope(&slug);
    if body.allowed {
        let authorization = BrowserAuthorization {
            authorized_by: claims.email.clone(),
            authorized_at: Utc::now().to_rfc3339(),
        };
        let document =
            serde_json::to_string(&authorization).map_err(|e| AppError::Internal(e.into()))?;
        graph
            .put_llm_setting(&scope, BROWSER_KEY, &document)
            .await
            .map_err(AppError::Internal)?;
        Ok(Json(BrowserView::of(
            Some(authorization),
            browser_available(&state).await,
        )))
    } else {
        graph
            .delete_llm_setting(&scope, BROWSER_KEY)
            .await
            .map_err(AppError::Internal)?;
        Ok(Json(BrowserView::of(None, browser_available(&state).await)))
    }
}

// ---------------------------------------------------------------------------
// Search engines
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EngineDraft {
    id: String,
    engine: String,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    credential_ref: Option<String>,
}

/// Checks a draft and makes the record. Never echoes a value of the body.
pub(crate) fn engine_record(body: &Value) -> Result<SearchProviderRecord> {
    let Some(fields) = body.as_object() else {
        return Err(bad("invalid_search_engine", "the body is a JSON object"));
    };
    if fields
        .keys()
        .any(|k| SECRET_FIELDS.contains(&k.to_ascii_lowercase().as_str()))
    {
        return Err(bad(
            "secret_value_refused",
            "a search engine names its key by a vault reference (`credential_ref: \"vault:<name>\"`), never by value",
        ));
    }
    let draft: EngineDraft = serde_json::from_value(body.clone()).map_err(|_| {
        bad(
            "invalid_search_engine",
            "the body is {id, engine, base_url?, credential_ref}",
        )
    })?;
    if !valid_id(&draft.id) {
        return Err(bad(
            "invalid_search_engine_id",
            "an id is 1 to 48 lowercase letters, digits or '-', starting with a letter or digit",
        ));
    }
    if !ENGINES.contains(&draft.engine.as_str()) {
        return Err(bad(
            "unknown_search_engine",
            "the engine is `brave`, `searxng` or `obscura`",
        ));
    }
    let credential_ref = draft.credential_ref.unwrap_or_else(|| "none".to_owned());
    let vault_name = credential_ref.strip_prefix("vault:");
    if credential_ref != "none"
        && vault_name.is_none_or(|n| crate::vault::store::validate_name(n).is_err())
    {
        return Err(bad(
            "invalid_credential_ref",
            "credential_ref is `vault:<name>` or `none`",
        ));
    }
    match draft.engine.as_str() {
        "brave" => {
            if draft.base_url.is_some() {
                return Err(bad(
                    "invalid_search_engine",
                    "brave has a fixed endpoint: no base_url",
                ));
            }
            if vault_name.is_none() {
                return Err(bad(
                    "credential_ref_required",
                    "brave needs its key: credential_ref `vault:<name>`",
                ));
            }
        }
        "obscura" => {
            // The executable is the server's configuration: a request never names a program
            // the server will start.
            if draft.base_url.is_some() {
                return Err(bad(
                    "invalid_search_engine",
                    "obscura has no base_url: its executable is configured on the server (chat.obscura_path or OBSCURA_BIN)",
                ));
            }
            if vault_name.is_some() {
                return Err(bad(
                    "invalid_credential_ref",
                    "obscura takes no key: credential_ref `none`",
                ));
            }
        }
        _ => {
            let url = draft.base_url.as_deref().unwrap_or_default();
            tool_origin(url).map_err(|_| {
                bad(
                    "invalid_search_engine_url",
                    "searxng needs base_url, an http(s) URL without credentials",
                )
            })?;
            if vault_name.is_some() {
                return Err(bad(
                    "invalid_credential_ref",
                    "searxng takes no key: credential_ref `none`",
                ));
            }
        }
    }
    Ok(SearchProviderRecord {
        id: draft.id,
        engine: draft.engine,
        base_url: draft.base_url.map(|u| u.trim().to_owned()),
        credential_ref,
    })
}

#[derive(Debug, Deserialize)]
pub struct EnginesQuery {
    project: Option<String>,
}

/// GET /api/chat/search-engines[?project=<slug>]
async fn list_search_engines(
    State(state): Server,
    Query(query): Query<EnginesQuery>,
) -> Result<Json<Vec<SearchEngineView>>> {
    let consented = match query.project.as_deref() {
        Some(slug) => Some(consented_origins(&state, slug).await?),
        None => None,
    };
    Ok(Json(
        engines(&state)
            .await?
            .into_iter()
            .map(|record| engine_view(&state, record, consented.as_deref()))
            .collect(),
    ))
}

/// A tool grant belongs to one lifetime of a search engine. Serialize its
/// validation + commit with deletion and recreation, including other servers
/// sharing this vault. Never hold the register's own writer lock across an
/// await: this separate lock is only taken by these three management routes.
pub(super) async fn with_search_engine_lock<T: Send + 'static>(
    state: &OrchestratorState,
    change: impl std::future::Future<Output = Result<T>> + Send + 'static,
) -> Result<T> {
    let path = state.vault.grant_path().with_extension("json.tools.lock");
    let guard = tokio::task::spawn_blocking(move || crate::vault::grants::lock_file(&path))
        .await
        .map_err(|e| AppError::Internal(e.into()))?
        .map_err(|e| AppError::Internal(e.into()))?;
    // A disconnected HTTP client must not drop the guard while an already
    // started graph operation or blocking register write is still running.
    tokio::spawn(async move {
        let _guard = guard;
        change.await
    })
    .await
    .map_err(|e| AppError::Internal(e.into()))?
}

async fn revoke_engine_grants(state: &OrchestratorState, id: &str) -> Result<()> {
    let engine = GrantScope::Provider(format!("{TOOL_PROVIDER_PREFIX}{id}"));
    let vault = state.vault.clone();
    tokio::task::spawn_blocking(move || vault.revoke_all(&engine, Utc::now()))
        .await
        .map_err(|e| AppError::Internal(e.into()))??;
    Ok(())
}

/// POST /api/chat/search-engines — declare an engine (human only). 409 when the id exists.
async fn create_search_engine(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<SearchEngineView>)> {
    require_human(&state, &claims)?;
    let record = engine_record(&body)?;
    with_search_engine_lock(&state, insert_search_engine(state.clone(), record)).await
}

async fn insert_search_engine(
    state: OrchestratorState,
    record: SearchProviderRecord,
) -> Result<(StatusCode, Json<SearchEngineView>)> {
    let graph = state.orchestrator.neo4j();
    let key = format!("{SEARCH_PROVIDER_PREFIX}{}", record.id);
    if graph
        .get_llm_setting(GLOBAL, &key)
        .await
        .map_err(AppError::Internal)?
        .is_some()
    {
        return Err(refused(
            StatusCode::CONFLICT,
            "search_engine_exists",
            "a search engine already has this id",
        ));
    }
    let document = serde_json::to_string(&record).map_err(|e| AppError::Internal(e.into()))?;
    // A former process may have crashed after deleting the graph row. Never
    // publish a replacement which could inherit an orphan grant. A duplicate
    // POST above must not revoke the current engine's grants.
    revoke_engine_grants(&state, &record.id).await?;
    graph
        .put_llm_setting(GLOBAL, &key, &document)
        .await
        .map_err(AppError::Internal)?;
    Ok((StatusCode::CREATED, Json(engine_view(&state, record, None))))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OrderBody {
    order: Vec<String>,
}

/// PUT /api/chat/search-engines — `{order: [id, …]}`: the order the engines are queried in
/// (human only). Each id names an engine listed now, at most once; an engine left out comes after
/// the named ones, by id. Answers the engines in their new order.
async fn put_search_engine_order(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(body): Json<Value>,
) -> Result<Json<Vec<SearchEngineView>>> {
    require_human(&state, &claims)?;
    let body: OrderBody = serde_json::from_value(body).map_err(|_| {
        bad(
            "invalid_search_engine_order",
            "the body is {\"order\": [\"<engine id>\", …]}",
        )
    })?;
    let known = engines(&state).await?;
    let mut seen = std::collections::BTreeSet::new();
    for id in &body.order {
        if !seen.insert(id.as_str()) {
            return Err(bad(
                "invalid_search_engine_order",
                "an engine appears at most once in the order",
            ));
        }
        if !known.iter().any(|e| e.id == *id) {
            return Err(bad(
                "search_engine_not_found",
                "the order names an engine that is not declared",
            ));
        }
    }
    let order = SearchEngineOrder {
        order: body.order,
        ordered_by: claims.email.clone(),
        ordered_at: Utc::now().to_rfc3339(),
    };
    let document = serde_json::to_string(&order).map_err(|e| AppError::Internal(e.into()))?;
    state
        .orchestrator
        .neo4j()
        .put_llm_setting(GLOBAL, SEARCH_ENGINE_ORDER_KEY, &document)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(
        engines(&state)
            .await?
            .into_iter()
            .map(|record| engine_view(&state, record, None))
            .collect(),
    ))
}

/// DELETE /api/chat/search-engines/{id} — remove an engine and revoke the grants made to it
/// (human only): an engine declared later under the same id starts without a key.
async fn delete_search_engine(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    require_human(&state, &claims)?;
    with_search_engine_lock(&state, remove_search_engine(state.clone(), id)).await
}

async fn remove_search_engine(state: OrchestratorState, id: String) -> Result<StatusCode> {
    let graph = state.orchestrator.neo4j();
    let key = format!("{SEARCH_PROVIDER_PREFIX}{id}");
    let missing = || {
        refused(
            StatusCode::NOT_FOUND,
            "search_engine_not_found",
            "no search engine has this id",
        )
    };
    if graph
        .get_llm_setting(GLOBAL, &key)
        .await
        .map_err(AppError::Internal)?
        .is_none()
    {
        return Err(missing());
    }
    // A failed revoke (including a busy register) must leave the engine
    // addressable for retry. A failed graph delete can only narrow access.
    revoke_engine_grants(&state, &id).await?;
    if !graph
        .delete_llm_setting(GLOBAL, &key)
        .await
        .map_err(AppError::Internal)?
    {
        return Err(missing());
    }
    // Catch direct service writers not going through the management routes.
    revoke_engine_grants(&state, &id).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// The stored search engine a `Provider("tool:<id>")` grant is for, if `grant_id` names one.
pub(crate) async fn search_engine_for_grant(
    graph: &dyn crate::neo4j::GraphStore,
    grant_id: &str,
) -> anyhow::Result<Option<SearchProviderRecord>> {
    let Some(id) = grant_id.strip_prefix(TOOL_PROVIDER_PREFIX) else {
        return Ok(None);
    };
    Ok(graph
        .get_llm_setting(GLOBAL, &format!("{SEARCH_PROVIDER_PREFIX}{id}"))
        .await?
        .and_then(|raw| serde_json::from_str(&raw).ok()))
}

#[cfg(test)]
mod tests;
