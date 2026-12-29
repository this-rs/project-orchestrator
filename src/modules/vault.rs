//! The secrets of a person, and what the agents may read of them.
//!
//! User side (a person's token only — see [`require_human`]):
//! - `GET    /api/vault`                       status, secrets (names only), grants, pending requests
//! - `POST   /api/vault/init`                  `{passphrase, minutes?}`
//! - `POST   /api/vault/unlock`                `{passphrase, minutes?}`
//! - `POST   /api/vault/lock`
//! - `PUT    /api/vault/secrets/{name}`        `{value, description?}`
//! - `DELETE /api/vault/secrets/{name}`
//! - `POST   /api/vault/grants`                `{secrets, scope, minutes?, note?}`
//! - `DELETE /api/vault/grants/{id}`
//! - `POST   /api/vault/requests/{id}/answer`  answer an agent's request, optionally unlocking in the same call
//!
//! Agent side (vault token only — the session is read from its signature):
//! - `POST   /api/vault/agent/read`            `{name}` → the value, `text/plain`
//! - `POST   /api/vault/agent/requests`        `{name, reason}` → shows a secure input card in the chat
//!
//! No response except `agent/read` ever contains a value, and no request body
//! is logged: the handlers take bodies as typed structs whose secret fields are
//! wiped on drop and never formatted.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use axum::{
    extract::{Path, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
    Extension, Json, Router,
};
use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use zeroize::Zeroizing;

use super::code::{Answer, Server};
use super::who::a_person;
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::{vault_token_session, Claims};
use crate::chat::types::ChatEvent;
use crate::vault::{
    Denied, Grant, GrantScope, RequestAnswer, SecretMeta, SecretRequest, SecretSelector,
    ServiceError, VaultError, VaultService, VaultStatus,
};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "vault",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let person = Router::new()
        .route("/api/vault", get(get_vault))
        .route("/api/vault/init", post(init_vault))
        .route("/api/vault/unlock", post(unlock_vault))
        .route("/api/vault/lock", post(lock_vault))
        .route(
            "/api/vault/secrets/{name}",
            put(put_secret).delete(delete_secret),
        )
        .route("/api/vault/grants", post(create_grant))
        .route("/api/vault/grants/{id}", delete(revoke_grant))
        .route("/api/vault/requests/{id}/answer", post(answer_request))
        .with_state(state.clone());
    let agent = Router::new()
        .route("/api/vault/agent/read", post(agent_read))
        .route("/api/vault/agent/requests", post(agent_request))
        .route("/api/vault/agent/available", get(agent_available))
        .with_state(state.clone());
    vec![
        Entity::new("secret", "secrets", person),
        Entity::new("secret_of_an_agent", "secrets_of_an_agent", agent),
    ]
}

const DEFAULT_UNLOCK_MINUTES: i64 = 60;
const DEFAULT_GRANT_MINUTES: i64 = 60;

// ============================================================================
// Errors and identity
// ============================================================================

impl From<ServiceError> for AppError {
    fn from(e: ServiceError) -> Self {
        let msg = e.to_string();
        match e {
            ServiceError::Vault(VaultError::NotInitialized) => AppError::Conflict(msg),
            ServiceError::Vault(VaultError::AlreadyInitialized) => AppError::Conflict(msg),
            ServiceError::Vault(VaultError::Locked) => AppError::Conflict(msg),
            // 403, not 401: clients read 401 as "your login expired" and log
            // the user out — a mistyped passphrase must not do that.
            ServiceError::Vault(VaultError::WrongPassphrase) => AppError::Forbidden(msg),
            ServiceError::Vault(VaultError::UnknownSecret) => AppError::NotFound(msg),
            ServiceError::Vault(
                VaultError::WeakPassphrase | VaultError::InvalidName | VaultError::ValueTooShort,
            ) => AppError::BadRequest(msg),
            ServiceError::Denied(Denied::UnknownSecret) => AppError::NotFound(msg),
            ServiceError::Denied(_) => AppError::Forbidden(msg),
            ServiceError::Throttled(_) => AppError::Forbidden(msg),
            ServiceError::UnknownRequest => AppError::NotFound(msg),
            ServiceError::ProofRequired => AppError::Forbidden(msg),
            _ => AppError::Internal(anyhow::anyhow!(msg)),
        }
    }
}

/// Management endpoints widen what agents can read. They must be called by a
/// person — not by an agent holding a session, vault or MCP token, which could
/// otherwise grant itself anything while the vault is open.
///
/// Without auth (`auth_config: None`) there are no people to tell apart; the
/// server is trusted as a whole, as everywhere else in that mode.
fn require_human(state: &OrchestratorState, claims: &Claims) -> Result<()> {
    let why = "vault management requires a user session, not an agent token";
    a_person(state, claims, why)
}

/// Header carrying the unlock proof (see `VaultService::check_proof`).
pub const PROOF_HEADER: &str = "x-vault-proof";

/// Changes that widen agent access (store, delete, grant, answer) need the
/// unlock proof on top of a human login: agents can forge logins, not proofs.
fn require_proof(state: &OrchestratorState, headers: &HeaderMap) -> Result<()> {
    let proof = headers.get(PROOF_HEADER).and_then(|v| v.to_str().ok());
    Ok(state.vault.check_proof(proof, Utc::now())?)
}

/// What writes the vault waits for its lock, which another process may hold, and for the disk: not on the workers that
/// answer the requests.
async fn apart<T: Send + 'static>(
    state: &OrchestratorState,
    write: impl FnOnce(&VaultService) -> std::result::Result<T, ServiceError> + Send + 'static,
) -> Result<T> {
    let vault = state.vault.clone();
    let written = tokio::task::spawn_blocking(move || write(&vault)).await;
    Ok(written.map_err(|e| AppError::Internal(e.into()))??)
}

/// What the vault takes is shorter than a year, whatever is asked.
fn minutes(value: Option<i64>, default: i64) -> Duration {
    const A_YEAR: i64 = 365 * 24 * 60;
    Duration::minutes(value.unwrap_or(default).clamp(1, A_YEAR))
}

// ============================================================================
// User side
// ============================================================================

#[derive(Serialize)]
struct VaultOverview {
    #[serde(flatten)]
    pub status: VaultStatus,
    /// Set when the vault file exists but cannot be read.
    pub unavailable: Option<String>,
    pub secrets: Vec<SecretMeta>,
    pub grants: Vec<Grant>,
    pub requests: Vec<SecretRequest>,
}

async fn get_vault(
    State(state): Server,
    Extension(claims): Extension<Claims>,
) -> Answer<VaultOverview> {
    require_human(&state, &claims)?;
    let v = &state.vault;
    let now = Utc::now();
    Ok(Json(VaultOverview {
        status: v.status(now),
        unavailable: v.unavailable_reason().map(str::to_string),
        secrets: v.list(),
        // Keep the startup error visible instead of querying its empty stand-in.
        grants: if v.unavailable_reason().is_some() {
            Vec::new()
        } else {
            v.try_grants(now)?
        },
        requests: v.pending_requests(now),
    }))
}

/// Passphrase body. No `Debug`: nothing can format it into a log.
#[derive(Deserialize)]
struct PassphraseBody {
    passphrase: Zeroizing<String>,
    minutes: Option<i64>,
}

/// Returned by init and unlock. `unlock_proof` is to be kept in memory by the
/// client (never stored) and sent as `x-vault-proof` on changes.
#[derive(Serialize)]
struct UnlockedResponse {
    pub unlocked_until: Option<chrono::DateTime<Utc>>,
    pub unlock_proof: String,
}

/// What follows any unlock: Auto forgets what it measured while the vault was locked
/// (see `ChatManager::vault_unlocked`), so a message sent again right after the unlock
/// is routed with the vault.
async fn after_unlock(state: &OrchestratorState) {
    if let Some(cm) = &state.chat_manager {
        cm.vault_unlocked().await;
    }
}

async fn init_vault(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(body): Json<PassphraseBody>,
) -> Result<(StatusCode, Json<UnlockedResponse>)> {
    require_human(&state, &claims)?;
    let duration = minutes(body.minutes, DEFAULT_UNLOCK_MINUTES);
    let proof = state
        .vault
        .init(body.passphrase.to_string(), duration)
        .await?;
    after_unlock(&state).await;
    Ok((
        StatusCode::CREATED,
        Json(UnlockedResponse {
            unlocked_until: state.vault.status(Utc::now()).unlocked_until,
            unlock_proof: proof,
        }),
    ))
}

async fn unlock_vault(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(body): Json<PassphraseBody>,
) -> Answer<UnlockedResponse> {
    require_human(&state, &claims)?;
    let duration = minutes(body.minutes, DEFAULT_UNLOCK_MINUTES);
    let (until, proof) = state
        .vault
        .unlock(body.passphrase.to_string(), duration)
        .await?;
    after_unlock(&state).await;
    Ok(Json(UnlockedResponse {
        unlocked_until: Some(until),
        unlock_proof: proof,
    }))
}

async fn lock_vault(
    State(state): Server,
    Extension(claims): Extension<Claims>,
) -> Result<StatusCode> {
    require_human(&state, &claims)?;
    state.vault.lock_now();
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct PutSecretBody {
    value: Zeroizing<String>,
    description: Option<String>,
}

async fn put_secret(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Json(body): Json<PutSecretBody>,
) -> Result<StatusCode> {
    require_human(&state, &claims)?;
    require_proof(&state, &headers)?;
    apart(&state, move |vault| {
        vault.put(&name, &body.value, body.description, Utc::now())
    })
    .await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn delete_secret(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Result<StatusCode> {
    require_human(&state, &claims)?;
    require_proof(&state, &headers)?;
    apart(&state, move |vault| vault.delete(&name)).await?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct CreateGrantBody {
    pub secrets: SecretSelector,
    pub scope: GrantScope,
    pub minutes: Option<i64>,
    pub note: Option<String>,
}

async fn create_grant(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    headers: HeaderMap,
    Json(body): Json<CreateGrantBody>,
) -> Result<(StatusCode, Json<Grant>)> {
    require_human(&state, &claims)?;
    require_proof(&state, &headers)?;
    if matches!(&body.scope, GrantScope::Provider(id)
        if id.starts_with(crate::chat::provider::nexus_tools::TOOL_PROVIDER_PREFIX))
    {
        return super::network_tools::with_search_engine_lock(
            &state,
            validate_and_grant(state.clone(), headers, body),
        )
        .await;
    }
    validate_and_grant(state, headers, body).await
}

async fn validate_and_grant(
    state: OrchestratorState,
    headers: HeaderMap,
    body: CreateGrantBody,
) -> Result<(StatusCode, Json<Grant>)> {
    // A grant to a provider instance lets the SERVER read that key to send it to
    // that instance's endpoint: it must name the key the instance is configured
    // with, on an instance that exists, and nothing else.
    if let GrantScope::Provider(instance) = &body.scope {
        validate_provider_grant(state.orchestrator.neo4j(), instance, &body.secrets).await?;
    }
    // A different engine may be committing a grant. Do not wait for the
    // writer lock (or fsync) on a Tokio request worker.
    let grant = tokio::task::spawn_blocking(move || {
        let writer = state.vault.grant_writer()?;
        // The proof may have expired during the graph read or either lock wait.
        require_proof(&state, &headers)?;
        writer
            .grant(
                body.secrets,
                body.scope,
                minutes(body.minutes, DEFAULT_GRANT_MINUTES),
                body.note,
                Utc::now(),
            )
            .map_err(AppError::from)
    })
    .await
    .map_err(|e| AppError::Internal(e.into()))??;
    Ok((StatusCode::CREATED, Json(grant)))
}

/// Validation of a `Provider(instance)` grant.
///
/// - the instance must be a stored one (`claude-code` has no key to grant);
/// - the selector must be `names`, never `all`;
/// - the names must be exactly what the instance's `credential_ref` points at
///   (`vault:<name>`): a grant cannot hand a provider another secret.
pub(crate) async fn validate_provider_grant(
    graph: &dyn crate::neo4j::GraphStore,
    instance: &str,
    secrets: &SecretSelector,
) -> Result<()> {
    // A search engine is a tool provider, granted under `tool:<id>` (A26): the same rule, on
    // the engine's own credential reference.
    if instance.starts_with(crate::chat::provider::nexus_tools::TOOL_PROVIDER_PREFIX) {
        let engine = super::network_tools::search_engine_for_grant(graph, instance)
            .await
            .map_err(AppError::Internal)?
            .ok_or_else(|| AppError::NotFound(format!("unknown search engine '{instance}'")))?;
        return names_only_the_reference(instance, &engine.credential_ref, secrets);
    }
    // A webhook trigger with a source is granted under `trigger:<id>`: the server reads
    // that secret to verify the HMAC of the public ingress route, and nothing else.
    if let Some(id) = instance.strip_prefix(crate::ingress::rule::TRIGGER_GRANT_PREFIX) {
        let unknown = || AppError::NotFound(format!("unknown ingress trigger '{instance}'"));
        let id = id.parse::<uuid::Uuid>().map_err(|_| unknown())?;
        let trigger = graph
            .get_trigger(id)
            .await
            .map_err(AppError::Internal)?
            .ok_or_else(unknown)?;
        let name = crate::ingress::rule::Rule::of(&trigger)
            .and_then(|rule| rule.secret_name)
            .ok_or_else(unknown)?;
        return names_only_the_reference(instance, &format!("vault:{name}"), secrets);
    }
    let record = crate::chat::provider::store::instance(graph, instance)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| {
            AppError::NotFound(format!(
                "unknown provider instance '{instance}' (claude-code has no key to grant)"
            ))
        })?;
    names_only_the_reference(instance, &record.credential_ref, secrets)
}

/// A provider grant names exactly the secret of the provider's `credential_ref`, never `all`.
fn names_only_the_reference(
    provider: &str,
    credential_ref: &str,
    secrets: &SecretSelector,
) -> Result<()> {
    let SecretSelector::Names(names) = secrets else {
        return Err(AppError::BadRequest(
            "a provider grant names its secret: `all` is not accepted".to_string(),
        ));
    };
    let allowed = credential_ref.strip_prefix("vault:");
    if names.is_empty() || names.iter().any(|n| Some(n.as_str()) != allowed) {
        return Err(AppError::BadRequest(format!(
            "instance '{provider}' reads the secret named in its credential_ref ({credential_ref}); a grant to it can name only that"
        )));
    }
    Ok(())
}

async fn revoke_grant(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<Uuid>,
) -> Result<StatusCode> {
    require_human(&state, &claims)?;
    if apart(&state, move |vault| vault.revoke(id, Utc::now())).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound("no such grant".to_string()))
    }
}

/// How the user answers a request. `passphrase` unlocks the vault in the
/// same call — the "one card, one click" path when the vault was locked.
#[derive(Deserialize)]
struct AnswerBody {
    /// `provide` | `grant` | `decline`
    action: String,
    value: Option<Zeroizing<String>>,
    description: Option<String>,
    /// Defaults to the requesting session.
    scope: Option<GrantScope>,
    minutes: Option<i64>,
    passphrase: Option<Zeroizing<String>>,
    unlock_minutes: Option<i64>,
}

#[derive(Serialize)]
struct AnswerResponse {
    pub outcome: &'static str,
    pub grant: Option<Grant>,
    /// Set when the answer unlocked the vault (inline passphrase): the card's
    /// tab keeps it like any unlock proof.
    pub unlock_proof: Option<String>,
}

async fn answer_request(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Json(body): Json<AnswerBody>,
) -> Answer<AnswerResponse> {
    require_human(&state, &claims)?;
    // An agent's request is answered with a session/project/anywhere grant. A
    // grant to a provider instance is made on its own, validated (see
    // `validate_provider_grant`), never through an agent's request.
    if matches!(body.scope, Some(GrantScope::Provider(_))) {
        return Err(AppError::BadRequest(
            "a provider grant cannot answer an agent's request".to_string(),
        ));
    }
    let (answer, outcome) = match body.action.as_str() {
        "provide" => {
            let value = body
                .value
                .ok_or_else(|| AppError::BadRequest("`value` is required to provide".into()))?;
            (
                RequestAnswer::Provide {
                    value: value.to_string(),
                    description: body.description,
                },
                "provided",
            )
        }
        "grant" => (RequestAnswer::GrantExisting, "granted"),
        "decline" => (RequestAnswer::Decline, "declined"),
        other => {
            return Err(AppError::BadRequest(format!(
                "unknown action `{other}` (provide | grant | decline)"
            )))
        }
    };
    // Declining narrows nothing: no proof needed. Anything else widens agent
    // access: a passphrase typed on the card, or a proof from an earlier unlock.
    let mut new_proof = None;
    if !matches!(answer, RequestAnswer::Decline) {
        match body.passphrase {
            Some(pass) => {
                let d = minutes(body.unlock_minutes, DEFAULT_UNLOCK_MINUTES);
                let (_, proof) = state.vault.unlock(pass.to_string(), d).await?;
                after_unlock(&state).await;
                new_proof = Some(proof);
            }
            None => require_proof(&state, &headers)?,
        }
    }
    // The writer also serializes competing answers to the same card.
    let vault = state.vault.clone();
    let (request, grant, new_proof) = tokio::task::spawn_blocking(move || {
        let writer = vault.grant_writer()?;
        let now = Utc::now();
        if !matches!(answer, RequestAnswer::Decline) {
            let proof = new_proof
                .as_deref()
                .or_else(|| headers.get(PROOF_HEADER)?.to_str().ok());
            vault.check_proof(proof, now)?;
        }
        let (request, grant) = writer.answer_request(
            id,
            answer,
            body.scope,
            minutes(body.minutes, DEFAULT_GRANT_MINUTES),
            now,
        )?;
        Ok::<_, ServiceError>((request, grant, new_proof))
    })
    .await
    .map_err(|e| AppError::Internal(e.into()))??;
    emit_to_session(
        &state,
        &request.session_id,
        ChatEvent::SecretRequestResolved {
            id: request.id.to_string(),
            outcome: outcome.to_string(),
        },
    )
    .await;
    // Tell the agent, in its own conversation, that it can go on. Without
    // this it would sit waiting for a tool result that never comes.
    if let Some(cm) = &state.chat_manager {
        let hint = match outcome {
            "declined" => format!(
                "The user declined to provide the secret `{}`. Do not ask again for it in this task.",
                request.name
            ),
            _ => format!(
                "The secret `{0}` is now available to this session. Use it only inside a shell command so the value never reaches your context: `orchestrator secret exec -e VAR={0} -- cmd args` (preferred) or `orchestrator secret get {0} | cmd --password-stdin`. Never echo or print it.",
                request.name
            ),
        };
        let _ = cm.inject_hint(&request.session_id, &hint).await;
    }
    Ok(Json(AnswerResponse {
        outcome,
        grant,
        unlock_proof: new_proof,
    }))
}

// ============================================================================
// Agent side
// ============================================================================

/// The session a vault token speaks for, and its project (resolved here, from
/// the graph — never taken from the agent). A graph that does not answer is not
/// a session without a project: the agent would be refused what it was granted.
async fn agent_identity(
    state: &OrchestratorState,
    claims: &Claims,
) -> Result<(String, Option<String>)> {
    let session = vault_token_session(claims)
        .ok_or_else(|| AppError::Forbidden("a vault token is required".to_string()))?
        .to_string();
    let project = match Uuid::parse_str(&session) {
        Ok(id) => state
            .orchestrator
            .neo4j()
            .get_chat_session(id)
            .await?
            .and_then(|s| s.project_slug),
        Err(_) => None,
    };
    Ok((session, project))
}

#[derive(Deserialize)]
struct AgentReadBody {
    name: String,
}

async fn agent_read(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(body): Json<AgentReadBody>,
) -> Result<Response> {
    let (session, project) = agent_identity(&state, &claims).await?;
    let value = state
        .vault
        .read_for_agent(&body.name, &session, project.as_deref(), Utc::now())?;
    tracing::info!(secret = %body.name, session = %session, "vault: secret delivered to agent");
    Ok((
        [
            (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        value.to_string(),
    )
        .into_response())
}

#[derive(Deserialize)]
struct AgentRequestBody {
    name: String,
    reason: String,
}

#[derive(Serialize)]
struct AgentRequestResponse {
    pub request_id: Uuid,
    /// What the agent should do now, in plain words.
    pub next: String,
}

async fn agent_request(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(body): Json<AgentRequestBody>,
) -> Answer<AgentRequestResponse> {
    let (session, project) = agent_identity(&state, &claims).await?;
    let now = Utc::now();
    // Already readable? Say so rather than bothering the user.
    if state
        .vault
        .read_for_agent_check(&body.name, &session, project.as_deref(), now)
    {
        return Ok(Json(AgentRequestResponse {
            request_id: Uuid::nil(),
            next: format!(
                "Already granted. Use it in a pipeline: `orchestrator secret get {} | …`.",
                body.name
            ),
        }));
    }
    let req =
        state
            .vault
            .open_request(&body.name, &body.reason, &session, project.as_deref(), now)?;
    emit_to_session(
        &state,
        &session,
        ChatEvent::SecretRequest {
            id: req.id.to_string(),
            name: req.name.clone(),
            reason: req.reason.clone(),
            exists: req.exists,
        },
    )
    .await;
    Ok(Json(AgentRequestResponse {
        request_id: req.id,
        next: "The user sees a secure input card in the chat. End your turn now and wait: \
               you will be told in this conversation when the secret is available or declined."
            .to_string(),
    }))
}

async fn agent_available(
    State(state): Server,
    Extension(claims): Extension<Claims>,
) -> Answer<crate::vault::service::AgentView> {
    let (session, project) = agent_identity(&state, &claims).await?;
    Ok(Json(state.vault.available_to(
        &session,
        project.as_deref(),
        Utc::now(),
    )))
}

async fn emit_to_session(state: &OrchestratorState, session_id: &str, event: ChatEvent) {
    if let Some(cm) = &state.chat_manager {
        if let Ok(tx) = cm.get_events_tx(session_id).await {
            let _ = tx.send(event.clone());
            if let Some(nats) = &state.nats_emitter {
                nats.publish_chat_event(session_id, event);
            }
            return;
        }
    }
    if let Some(nats) = &state.nats_emitter {
        nats.relay_chat_event(session_id, event);
    }
}

// ============================================================================
// Tests — the security properties, through the real router and middleware
// ============================================================================

#[cfg(test)]
mod tests {
    use crate::api::handlers::ServerState;
    use crate::api::routes::create_router;
    use crate::auth::jwt::{decode_jwt, encode_jwt, generate_session_token, generate_vault_token};
    use crate::events::EventBus;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::mock_app_state;
    use crate::AuthConfig;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::Router;
    use po_contract::vault::{Reader, SecretAnswer, SecretAnswered, VaultSeen};
    use std::sync::Arc;
    use tokio::sync::RwLock;
    use tower::ServiceExt;
    use uuid::Uuid;

    const SECRET: &str = "test-secret-key-minimum-32-chars!!";

    /// These tests share `tracing` callsites (the handlers' log lines). Run
    /// one at a time so the log-capture test sees every event: a callsite hit
    /// concurrently by a sibling can cache "no interest" for its subscriber.
    static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    const VALUE: &str = "the-demo-passphrase";

    fn auth() -> AuthConfig {
        AuthConfig {
            jwt_secret: SECRET.to_string(),
            access_token_expiry_secs: 3600,
            refresh_token_expiry_secs: 604800,
            allowed_email_domain: None,
            allowed_emails: None,
            frontend_url: None,
            additional_origins: vec![],
            allow_registration: false,
            root_account: None,
            oidc: None,
            google_client_id: Some("test".to_string()),
            google_client_secret: Some("test".to_string()),
            google_redirect_uri: Some("http://localhost/callback".to_string()),
            root_email: None,
        }
    }

    async fn app() -> (Router, Arc<ServerState>) {
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            EventBus::default(),
        )));
        let orchestrator = Arc::new(
            Orchestrator::with_event_bus(mock_app_state(), event_bus.clone())
                .await
                .unwrap(),
        );
        let watcher = FileWatcher::new(orchestrator.clone());
        let state = Arc::new(ServerState {
            orchestrator,
            watcher: Arc::new(RwLock::new(watcher)),
            chat_manager: None,
            event_bus,
            nats_emitter: None,
            auth_config: Some(auth()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            tickets: Default::default(),
            registry_remote_url: None,
            oidc_client: None,
            neural_router: crate::test_helpers::mock_neural_router(),
            trajectory_collector: std::sync::RwLock::new(None),
            trajectory_store: None,
            identity: None,
            reactor_counters: std::sync::OnceLock::new(),
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        });
        (create_router(state.clone()), state)
    }

    struct Tokens {
        human: String,
        agent_session: String,
        vault_s1: String,
        vault_s2: String,
    }

    fn tokens() -> Tokens {
        let human = encode_jwt(Uuid::new_v4(), "t@example.com", "T", SECRET, 3600).unwrap();
        let claims = decode_jwt(&human, SECRET).unwrap();
        let (agent_session, jti) = generate_session_token(&claims, None, SECRET, 3600).unwrap();
        crate::auth::agent_tokens::register(&jti, None);
        // #1398 : a vault token is only worth anything while its session lives.
        // These tests carry the tokens a live session would hold, so they
        // record the sessions as live — as `ChatManager` does at spawn.
        crate::auth::agent_tokens::register_vault("session-1");
        crate::auth::agent_tokens::register_vault("session-2");
        Tokens {
            agent_session,
            vault_s1: generate_vault_token(&claims, "session-1", SECRET, 3600).unwrap(),
            vault_s2: generate_vault_token(&claims, "session-2", SECRET, 3600).unwrap(),
            human,
        }
    }

    async fn call(
        app: &Router,
        method: &str,
        path: &str,
        token: &str,
        body: Option<serde_json::Value>,
    ) -> (StatusCode, String) {
        call_with_proof(app, method, path, token, None, body).await
    }

    async fn call_with_proof(
        app: &Router,
        method: &str,
        path: &str,
        token: &str,
        proof: Option<&str>,
        body: Option<serde_json::Value>,
    ) -> (StatusCode, String) {
        let mut req = Request::builder()
            .method(method)
            .uri(path)
            .header("authorization", format!("Bearer {token}"));
        if let Some(p) = proof {
            req = req.header(super::PROOF_HEADER, p);
        }
        let body = match body {
            Some(b) => {
                req = req.header("content-type", "application/json");
                Body::from(b.to_string())
            }
            None => Body::empty(),
        };
        let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Create the vault and store one secret; returns the unlock proof.
    async fn open_with_secret(app: &Router, t: &Tokens) -> String {
        let (s, body) = call(
            app,
            "POST",
            "/api/vault/init",
            &t.human,
            Some(serde_json::json!({"passphrase": "correct horse battery staple"})),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);
        let proof = serde_json::from_str::<serde_json::Value>(&body).unwrap()["unlock_proof"]
            .as_str()
            .unwrap()
            .to_string();
        let (s, _) = call_with_proof(
            app,
            "PUT",
            "/api/vault/secrets/demo-secret",
            &t.human,
            Some(&proof),
            Some(serde_json::json!({"value": VALUE})),
        )
        .await;
        assert_eq!(s, StatusCode::NO_CONTENT);
        proof
    }

    #[tokio::test]
    async fn vault_events_reach_dormant_and_live_chat_subscribers() {
        use super::{emit_to_session, ChatEvent};
        use crate::chat::manager::{test_support, ChatManager};
        use crate::events::{nats_broker_test::TestBroker, NatsEmitter};
        use crate::neo4j::mock::MockGraphStore;
        use crate::test_helpers::server_state_with_chat;
        use futures::StreamExt;
        use std::time::Duration;

        let broker = TestBroker::start().await;
        let nats = Arc::new(NatsEmitter::new(broker.client().await, "events"));
        let peer = NatsEmitter::new(broker.client().await, "events");
        let graph = Arc::new(MockGraphStore::new());
        let manager = Arc::new(ChatManager::new_without_memory(
            graph.clone(),
            mock_app_state().meili,
            test_support::chat_config(),
        ));
        let mut state = server_state_with_chat(manager.clone(), graph).await;
        Arc::get_mut(&mut state).unwrap().nats_emitter = Some(nats.clone());
        let session = Uuid::new_v4().to_string();
        let mut local_nats = nats.subscribe_remote_chat_events(&session).await.unwrap();
        nats.flush().await.unwrap();

        let request_id = Uuid::new_v4().to_string();
        let request = ChatEvent::SecretRequest {
            id: request_id.clone(),
            name: "test-credential".into(),
            reason: "scope check".into(),
            exists: false,
        };
        let expected = serde_json::to_value(&request).unwrap();
        let wait = Duration::from_secs(5);
        emit_to_session(&state, &session, request.clone()).await;
        let dormant = tokio::time::timeout(wait, local_nats.next())
            .await
            .expect("the dormant chat subscriber receives the vault event")
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&dormant.payload).unwrap(),
            expected,
        );

        test_support::insert_live_session_without_cli(&manager, &session).await;
        let mut local = manager.subscribe(&session).await.unwrap();
        let mut remote = peer.subscribe_remote_chat_events(&session).await.unwrap();
        peer.flush().await.unwrap();
        emit_to_session(&state, &session, request).await;

        assert_eq!(
            serde_json::to_value(local.try_recv().unwrap()).unwrap(),
            expected,
        );
        let forwarded = tokio::time::timeout(wait, remote.next())
            .await
            .expect("another instance receives the vault event from the live session")
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&forwarded.payload).unwrap(),
            expected,
        );

        // The peer has seen the publish. An untagged event sent afterward must
        // be the next one the originating instance sees on its NATS feed.
        let marker = ChatEvent::SecretRequestResolved {
            id: request_id,
            outcome: "declined".into(),
        };
        nats.relay_chat_event(&session, marker.clone());
        let next = tokio::time::timeout(wait, local_nats.next())
            .await
            .expect("the source's NATS feed receives untagged events")
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&next.payload).unwrap(),
            serde_json::to_value(marker).unwrap(),
            "the originating instance does not receive a second copy of the live event",
        );
    }

    /// Captures every log line, at every level, while the closure-driven
    /// scenario runs on this (current-thread) test runtime.
    #[derive(Clone, Default)]
    struct LogSink(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for LogSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogSink {
        type Writer = LogSink;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    /// Whole flow — store, grant, agent read, agent request answered with a
    /// typed value — with TRACE logging on (request tracing included): no
    /// value, no passphrase and no unlock proof may appear in any log line.
    #[tokio::test]
    async fn no_value_passphrase_or_proof_ever_reaches_the_logs() {
        let _serial = SERIAL.lock().await;
        let sink = LogSink::default();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(sink.clone())
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        // Callsites first hit by a parallel test may have cached "no interest"
        // before this subscriber existed; re-evaluate them now. The negative
        // control below fails loudly if capture still misses the handlers.
        tracing::callsite::rebuild_interest_cache();

        let (app, _) = app().await;
        let t = tokens();
        let proof = open_with_secret(&app, &t).await;
        let grant = serde_json::json!({
            "secrets": {"kind": "all"},
            "scope": {"kind": "session", "value": "session-1"},
        });
        let (s, _) = call_with_proof(
            &app,
            "POST",
            "/api/vault/grants",
            &t.human,
            Some(&proof),
            Some(grant),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);
        let read = Some(serde_json::json!({"name": "demo-secret"}));
        let (s, _) = call(&app, "POST", "/api/vault/agent/read", &t.vault_s1, read).await;
        assert_eq!(s, StatusCode::OK);

        let ask = Some(serde_json::json!({"name": "gh-token", "reason": "release"}));
        let (_, body) = call(&app, "POST", "/api/vault/agent/requests", &t.vault_s1, ask).await;
        let id = serde_json::from_str::<serde_json::Value>(&body).unwrap()["request_id"]
            .as_str()
            .unwrap()
            .to_string();
        let answer = Some(serde_json::json!({
            "action": "provide",
            "value": "ghp_typed-on-the-card-42",
            "passphrase": "correct horse battery staple",
        }));
        let path = format!("/api/vault/requests/{id}/answer");
        let (s, _) = call(&app, "POST", &path, &t.human, answer).await;
        assert_eq!(s, StatusCode::OK);

        let logs = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
        // Negative control: the capture works and saw the requests.
        assert!(logs.contains("vault: secret delivered to agent"), "{logs}");
        for leaked in [
            VALUE,
            "ghp_typed-on-the-card-42",
            "correct horse battery staple",
            &proof,
        ] {
            assert!(!logs.contains(leaked), "leaked in logs: {leaked}");
        }
    }

    /// The attack the proof exists for: an agent reads the server config,
    /// forges a perfectly valid HUMAN login token, and tries to grant itself a
    /// secret while the vault is open. It has everything but the passphrase.
    #[tokio::test]
    async fn a_forged_login_without_the_unlock_proof_cannot_widen_access() {
        let _serial = SERIAL.lock().await;
        let (app, _) = app().await;
        let t = tokens();
        let real_proof = open_with_secret(&app, &t).await;
        let forged = encode_jwt(Uuid::new_v4(), "agent@evil", "Agent", SECRET, 3600).unwrap();
        let grant = || {
            Some(serde_json::json!({
                "secrets": {"kind": "all"},
                "scope": {"kind": "anywhere"},
            }))
        };
        let zeros = "00".repeat(32);
        for proof in [None, Some(zeros.as_str()), Some(&real_proof[..10])] {
            let (s, _) =
                call_with_proof(&app, "POST", "/api/vault/grants", &forged, proof, grant()).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "proof {proof:?}");
        }
        let put = Some(serde_json::json!({"value": "attacker-chosen-value"}));
        let (s, _) = call(&app, "PUT", "/api/vault/secrets/demo-secret", &forged, put).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let (s, _) = call(
            &app,
            "DELETE",
            "/api/vault/secrets/demo-secret",
            &forged,
            None,
        )
        .await;
        assert_eq!(s, StatusCode::FORBIDDEN);

        // The real proof works — until the vault locks.
        let (s, _) = call_with_proof(
            &app,
            "POST",
            "/api/vault/grants",
            &t.human,
            Some(&real_proof),
            grant(),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);
        let (s, _) = call(&app, "POST", "/api/vault/lock", &t.human, None).await;
        assert_eq!(s, StatusCode::NO_CONTENT);
        let (s, _) = call_with_proof(
            &app,
            "POST",
            "/api/vault/grants",
            &t.human,
            Some(&real_proof),
            grant(),
        )
        .await;
        assert_ne!(s, StatusCode::CREATED, "a proof dies with the unlock");
    }

    async fn store_instance(state: &Arc<ServerState>, credential_ref: &str) {
        let record = crate::chat::provider::settings::InstanceRecord {
            id: "deepseek".into(),
            kind: "openai_compatible".into(),
            preset: None,
            label: "DeepSeek".into(),
            base_url: "https://api.example.com/v1".into(),
            origin: "https://api.example.com".into(),
            default_model: Some("m".into()),
            cost_source: "unknown".into(),
            credential_ref: credential_ref.into(),
            ..Default::default()
        };
        state
            .orchestrator
            .neo4j()
            .put_llm_setting(
                "global",
                "instance:deepseek",
                &serde_json::to_string(&record).unwrap(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn vault_grant_preflight_allows_proof_only_for_trusted_origins() {
        use axum::http::header;
        let _serial = SERIAL.lock().await;
        let (app, _) = app().await;
        for origin in ["https://tauri.localhost", "https://untrusted.invalid"] {
            let request = Request::builder()
                .method("OPTIONS")
                .uri("/api/vault/grants")
                .header(header::ORIGIN, origin)
                .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
                .header(
                    header::ACCESS_CONTROL_REQUEST_HEADERS,
                    "authorization,content-type,x-vault-proof",
                )
                .body(Body::empty())
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            let headers = response.headers();
            if origin == "https://untrusted.invalid" {
                assert!(headers.get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none());
                continue;
            }
            assert!(response.status().is_success());
            assert_eq!(headers[header::ACCESS_CONTROL_ALLOW_ORIGIN], origin);
            assert!(headers[header::ACCESS_CONTROL_ALLOW_HEADERS]
                .to_str()
                .unwrap()
                .split(',')
                .any(|h| h.trim().eq_ignore_ascii_case(super::PROOF_HEADER)));
        }
    }

    #[tokio::test]
    async fn a_provider_grant_must_name_the_instance_key_on_an_existing_instance() {
        let _serial = SERIAL.lock().await;
        let (app, state) = app().await;
        let t = tokens();
        let proof = open_with_secret(&app, &t).await;
        store_instance(&state, "vault:demo-secret").await;
        let grant = |scope: serde_json::Value, secrets: serde_json::Value| {
            Some(serde_json::json!({"secrets": secrets, "scope": scope, "minutes": 60}))
        };
        let provider = |id: &str| serde_json::json!({"kind": "provider", "value": id});
        let names = |n: &[&str]| serde_json::json!({"kind": "names", "names": n});

        // The key the instance is configured with, on that instance: created.
        let (s, body) = call_with_proof(
            &app,
            "POST",
            "/api/vault/grants",
            &t.human,
            Some(&proof),
            grant(provider("deepseek"), names(&["demo-secret"])),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED, "{body}");
        // `all`: refused. Another secret: refused. An unknown instance: 404. claude-code: 404.
        for (scope, secrets, want) in [
            (
                provider("deepseek"),
                serde_json::json!({"kind": "all"}),
                StatusCode::BAD_REQUEST,
            ),
            (
                provider("deepseek"),
                names(&["something-else"]),
                StatusCode::BAD_REQUEST,
            ),
            (
                provider("deepseek"),
                names(&["demo-secret", "something-else"]),
                StatusCode::BAD_REQUEST,
            ),
            (provider("deepseek"), names(&[]), StatusCode::BAD_REQUEST),
            (
                provider("ghost"),
                names(&["demo-secret"]),
                StatusCode::NOT_FOUND,
            ),
            (
                provider("claude-code"),
                names(&["demo-secret"]),
                StatusCode::NOT_FOUND,
            ),
        ] {
            let (s, body) = call_with_proof(
                &app,
                "POST",
                "/api/vault/grants",
                &t.human,
                Some(&proof),
                grant(scope.clone(), secrets.clone()),
            )
            .await;
            assert_eq!(s, want, "{scope} {secrets}: {body}");
        }
        // Other scopes are untouched by the rule.
        let (s, _) = call_with_proof(
            &app,
            "POST",
            "/api/vault/grants",
            &t.human,
            Some(&proof),
            grant(
                serde_json::json!({"kind": "anywhere"}),
                serde_json::json!({"kind": "all"}),
            ),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);
        // An instance with no vault credential has nothing to grant.
        store_instance(&state, "none").await;
        let (s, _) = call_with_proof(
            &app,
            "POST",
            "/api/vault/grants",
            &t.human,
            Some(&proof),
            grant(provider("deepseek"), names(&["demo-secret"])),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn an_agent_token_cannot_manage_the_vault() {
        let _serial = SERIAL.lock().await;
        let (app, _) = app().await;
        let t = tokens();
        let init = serde_json::json!({"passphrase": "correct horse battery staple"});
        let (s, _) = call(
            &app,
            "POST",
            "/api/vault/init",
            &t.agent_session,
            Some(init),
        )
        .await;
        assert_eq!(s, StatusCode::FORBIDDEN);

        open_with_secret(&app, &t).await;
        let grant = serde_json::json!({
            "secrets": {"kind": "all"},
            "scope": {"kind": "anywhere"},
        });
        let (s, _) = call(
            &app,
            "POST",
            "/api/vault/grants",
            &t.agent_session,
            Some(grant),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::FORBIDDEN,
            "an agent must not grant itself secrets"
        );
        let (s, _) = call(&app, "GET", "/api/vault", &t.agent_session, None).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn a_vault_token_opens_the_agent_routes_and_nothing_else() {
        let _serial = SERIAL.lock().await;
        let (app, _) = app().await;
        let t = tokens();
        let (s, _) = call(&app, "GET", "/api/projects", &t.vault_s1, None).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let (s, _) = call(&app, "GET", "/api/vault", &t.vault_s1, None).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let (s, _) = call(&app, "GET", "/api/vault/agent/available", &t.vault_s1, None).await;
        assert_eq!(s, StatusCode::OK);
    }

    #[tokio::test]
    async fn an_agent_reads_a_value_only_under_a_grant_for_its_own_session() {
        let _serial = SERIAL.lock().await;
        let (app, state) = app().await;
        let t = tokens();
        let proof = open_with_secret(&app, &t).await;
        let read = || Some(serde_json::json!({"name": "demo-secret"}));

        let (s, body) = call(&app, "POST", "/api/vault/agent/read", &t.vault_s1, read()).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        assert!(!body.contains(VALUE));

        let grant = serde_json::json!({
            "secrets": {"kind": "names", "names": ["demo-secret"]},
            "scope": {"kind": "session", "value": "session-1"},
            "minutes": 30,
        });
        let (s, _) = call_with_proof(
            &app,
            "POST",
            "/api/vault/grants",
            &t.human,
            Some(&proof),
            Some(grant),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);

        let (s, body) = call(&app, "POST", "/api/vault/agent/read", &t.vault_s1, read()).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(body, VALUE);
        // Delivered → masked from now on.
        assert_eq!(state.vault.masker().mask(VALUE), "[secret:demo-secret]");

        // The other session is still refused: the session comes from the
        // signature, not from anything the agent sends.
        let (s, body) = call(&app, "POST", "/api/vault/agent/read", &t.vault_s2, read()).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        assert!(!body.contains(VALUE));
    }

    #[tokio::test]
    async fn no_management_response_ever_carries_a_value() {
        let _serial = SERIAL.lock().await;
        let (app, _) = app().await;
        let t = tokens();
        let proof = open_with_secret(&app, &t).await;
        let (s, body) = call(&app, "GET", "/api/vault", &t.human, None).await;
        assert_eq!(s, StatusCode::OK);
        assert!(body.contains("demo-secret"));
        assert!(!body.contains(VALUE));
        // What the screens read of it: the names, and who may read them.
        let all = serde_json::json!({"secrets": {"kind": "all"}, "scope": {"kind": "anywhere"}});
        let named = serde_json::json!({"secrets": {"kind": "names", "names": ["demo-secret"]},
            "scope": {"kind": "project", "value": "p"}, "note": "for the tests"});
        for grant in [all, named] {
            let at = "/api/vault/grants";
            let grant = Some(grant);
            let made = call_with_proof(&app, "POST", at, &t.human, Some(&proof), grant).await;
            assert_eq!(made.0, StatusCode::CREATED, "{}", made.1);
        }
        let (_, body) = call(&app, "GET", "/api/vault", &t.human, None).await;
        let seen: VaultSeen = serde_json::from_str(&body).unwrap();
        assert!(seen.initialized && seen.unlocked_until.is_some());
        assert_eq!(seen.secrets[0].name, "demo-secret");
        assert!(seen.grants.iter().all(|it| it.secrets.has("demo-secret")));
        let project = Reader::Project("p".into());
        assert!(seen.grants.iter().any(|it| it.scope == project));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn locking_while_a_grant_waits_invalidates_direct_and_card_approvals() {
        let _serial = SERIAL.lock().await;
        for card in [false, true] {
            let (app, state) = app().await;
            let t = tokens();
            let proof = open_with_secret(&app, &t).await;
            let (path, body) = if card {
                let request = state
                    .vault
                    .open_request("demo-secret", "test", "session-1", None, chrono::Utc::now())
                    .unwrap();
                (
                    format!("/api/vault/requests/{}/answer", request.id),
                    serde_json::json!({"action":"grant"}),
                )
            } else {
                (
                    "/api/vault/grants".to_owned(),
                    serde_json::json!({
                        "secrets":{"kind":"names","names":["demo-secret"]},
                        "scope":{"kind":"session","value":"session-1"}
                    }),
                )
            };
            let held = crate::vault::grants::lock_file(
                &state.vault.grant_path().with_extension("json.lock"),
            )
            .unwrap();
            let pending = call_with_proof(&app, "POST", &path, &t.human, Some(&proof), Some(body));
            tokio::pin!(pending);
            assert!(
                tokio::time::timeout(std::time::Duration::from_millis(100), &mut pending)
                    .await
                    .is_err()
            );
            state.vault.lock_now();
            drop(held);
            assert_eq!(pending.await.0, StatusCode::CONFLICT);
            assert!(state.vault.grants(chrono::Utc::now()).is_empty());
            assert_eq!(
                state.vault.pending_requests(chrono::Utc::now()).len(),
                usize::from(card)
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn two_answers_to_one_request_cannot_both_succeed() {
        let _serial = SERIAL.lock().await;
        let (app, state) = app().await;
        let t = tokens();
        let proof = open_with_secret(&app, &t).await;
        let request = state
            .vault
            .open_request("demo-secret", "test", "session-1", None, chrono::Utc::now())
            .unwrap();
        let path = format!("/api/vault/requests/{}/answer", request.id);
        let held =
            crate::vault::grants::lock_file(&state.vault.grant_path().with_extension("json.lock"))
                .unwrap();
        let approval = call_with_proof(
            &app,
            "POST",
            &path,
            &t.human,
            Some(&proof),
            Some(serde_json::json!({"action":"grant"})),
        );
        tokio::pin!(approval);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(100), &mut approval)
                .await
                .is_err()
        );
        let ((granted, _), (declined, _), ()) = tokio::join!(
            approval,
            call(
                &app,
                "POST",
                &path,
                &t.human,
                Some(serde_json::json!({"action":"decline"}))
            ),
            async move {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                drop(held);
            }
        );
        assert!(matches!(
            (granted, declined),
            (StatusCode::OK, StatusCode::NOT_FOUND) | (StatusCode::NOT_FOUND, StatusCode::OK)
        ));
        assert_eq!(
            state.vault.grants(chrono::Utc::now()).len(),
            usize::from(granted == StatusCode::OK)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn answering_a_card_does_not_block_the_worker_while_waiting_for_a_grant_writer() {
        let _serial = SERIAL.lock().await;
        let (app, state) = app().await;
        let t = tokens();
        let proof = open_with_secret(&app, &t).await;
        let request = state
            .vault
            .open_request("demo-secret", "test", "session-1", None, chrono::Utc::now())
            .unwrap();
        let path = format!("/api/vault/requests/{}/answer", request.id);
        let lock =
            crate::vault::grants::lock_file(&state.vault.grant_path().with_extension("json.lock"))
                .unwrap();
        // Only this runtime thread can release the competing writer. A
        // synchronous answer would time out on the lock and return HTTP 500.
        let ((status, _), ()) = tokio::join!(
            biased;
            call_with_proof(&app, "POST", &path, &t.human, Some(&proof),
                Some(serde_json::json!({"action": "grant"}))),
            async move {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                drop(lock);
            }
        );
        assert_eq!(status, StatusCode::OK);
        assert!(state.vault.read_for_agent_check(
            "demo-secret",
            "session-1",
            None,
            chrono::Utc::now()
        ));
    }

    #[tokio::test]
    async fn a_request_card_can_be_answered_with_an_inline_unlock() {
        let _serial = SERIAL.lock().await;
        let (app, state) = app().await;
        let t = tokens();
        open_with_secret(&app, &t).await;
        state.vault.lock_now();

        let ask = serde_json::json!({"name": "gh-token", "reason": "push the release"});
        let (s, body) = call(
            &app,
            "POST",
            "/api/vault/agent/requests",
            &t.vault_s1,
            Some(ask),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        let id = serde_json::from_str::<serde_json::Value>(&body).unwrap()["request_id"]
            .as_str()
            .unwrap()
            .to_string();

        // The card of the screens, as they read it.
        let (_, seen) = call(&app, "GET", "/api/vault", &t.human, None).await;
        let seen: VaultSeen = serde_json::from_str(&seen).unwrap();
        assert!(seen.initialized && seen.unlocked_until.is_none());
        let asked = &seen.requests[0];
        assert_eq!(asked.id.to_string(), id);
        assert_eq!(
            (asked.name.as_str(), asked.reason.as_str(), asked.exists),
            ("gh-token", "push the release", false)
        );

        // Wrong passphrase: refused, and the card stays answerable. The answer is that of the screens.
        let answer = |pass: &str| {
            let answer = SecretAnswer {
                action: "provide",
                value: Some("ghp_0123456789abcdef"),
                scope: Some(Reader::Session(asked.session_id.clone())),
                minutes: Some(60),
                passphrase: Some(pass),
                unlock_minutes: Some(15),
            };
            serde_json::to_value(answer).ok()
        };
        let path = format!("/api/vault/requests/{id}/answer");
        let (s, _) = call(&app, "POST", &path, &t.human, answer("wrong passphrase!!")).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let (s, body) = call(
            &app,
            "POST",
            &path,
            &t.human,
            answer("correct horse battery staple"),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        assert!(!body.contains("ghp_0123456789abcdef"));
        let given: SecretAnswered = serde_json::from_str(&body).unwrap();
        assert_eq!(given.outcome, "provided");
        assert!(given.unlock_proof.is_some());

        let read = Some(serde_json::json!({"name": "gh-token"}));
        let (s, body) = call(&app, "POST", "/api/vault/agent/read", &t.vault_s1, read).await;
        assert_eq!((s, body.as_str()), (StatusCode::OK, "ghp_0123456789abcdef"));
    }
}
