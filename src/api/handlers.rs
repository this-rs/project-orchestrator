//! API request handlers
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::chat::ChatManager;
use crate::events::{ChatTransport, HybridEmitter};
use crate::identity::InstanceIdentity;

#[allow(unused_imports)]
use crate::orchestrator::{FileWatcher, Orchestrator};
use crate::AuthConfig;
use axum::{http::StatusCode, response::IntoResponse, Json};
use std::sync::Arc;
use tokio::sync::RwLock;

/// Shared server state
pub struct ServerState {
    pub orchestrator: Arc<Orchestrator>,
    pub watcher: Arc<RwLock<FileWatcher>>,
    pub chat_manager: Option<Arc<ChatManager>>,
    pub event_bus: Arc<HybridEmitter>,
    /// NATS emitter for inter-process chat events and interrupts.
    /// None when NATS is not configured (local-only mode).
    pub nats_emitter: Option<Arc<dyn ChatTransport>>,
    /// Auth config. `None` means **anonymous/open access**: `require_auth`
    /// injects anonymous claims and lets every request through (no JWT needed).
    /// Only intended for local single-user use; a WARN is logged at startup.
    pub auth_config: Option<AuthConfig>,
    /// Whether the app has been fully configured (setup wizard completed).
    /// When false, the frontend should show the setup wizard.
    pub setup_completed: bool,
    /// Whether to serve the frontend static files (SPA fallback)
    pub serve_frontend: bool,
    /// Path to the frontend dist/ directory
    pub frontend_path: String,
    /// Server port (used for building the localhost origin in OAuth whitelist)
    pub server_port: u16,
    /// Public URL for reverse-proxy setups (e.g. https://ffs.dev).
    /// Used for CORS and OAuth origin whitelist when both desktop + web access is needed.
    pub public_url: Option<String>,
    /// Remote MCP transport config (disabled by default). Its `enabled` flag
    /// gates the `/mcp` + OAuth AS routes; its `origin_allowlist` is union'd into
    /// `allowed_origins()` (e.g. the Claude connector origins).
    pub remote_mcp: crate::RemoteMcpConfig,
    /// External events ingestion: its switch (off by default: the public route is
    /// not mounted) and the in-memory guards of the route (concurrency, rate, refusals).
    pub ingress: Arc<crate::ingress::IngressRuntime>,
    /// In-memory store for ephemeral WebSocket auth tickets.
    /// Used as a fallback when cookies are not sent on WS upgrades (WKWebView).
    pub tickets: crate::auth::tickets::Tickets,
    /// Remote skill registry URL (optional — enables cross-instance skill search).
    /// When set, registry search merges local + remote results.
    pub registry_remote_url: Option<String>,
    /// Instance identity for Ed25519 signing (skill packages, P2P messages).
    /// Loaded or generated at startup.
    pub identity: Option<Arc<InstanceIdentity>>,
    /// Pre-built OIDC client — constructed once at server startup.
    /// None when OIDC is not configured (legacy Google-only or no auth).
    pub oidc_client: Option<Arc<crate::auth::oidc::OidcClient>>,
    /// Neural routing — DualTrack router (NN + policy net fallback).
    /// Always present (build full), but only active when config.neural_routing.enabled = true.
    pub neural_router: Arc<tokio::sync::RwLock<neural_routing_runtime::DualTrackRouter>>,
    /// Trajectory collector — wrapped in RwLock for lazy runtime initialization.
    pub trajectory_collector:
        std::sync::RwLock<Option<Arc<neural_routing_runtime::TrajectoryCollector>>>,
    /// Concrete Neo4j trajectory store — needed to create the collector at runtime.
    /// Trajectory store — Neo4j CRUD + vector search for stored trajectories.
    pub trajectory_store: Option<Arc<dyn neural_routing_runtime::TrajectoryStore>>,
    /// EventReactor counters for the /api/reactor/status endpoint.
    /// Initialized once after reactor is built via `OnceLock`.
    pub reactor_counters: std::sync::OnceLock<Arc<crate::events::ReactorCounters>>,
    /// System-level prediction confidence tracker (rolling window).
    ///
    /// # References
    /// - ELL (2025) — "Experience-driven Lifelong Learning" — 4th pillar: self-evaluation
    pub confidence_tracker: Arc<crate::graph::confidence::ConfidenceTracker>,
    /// MCP Federation registry — external MCP server connections.
    /// Always initialized (empty registry). Servers are added/removed dynamically via API.
    pub mcp_registry: crate::mcp_federation::registry::SharedRegistry,
    /// Live Claude model catalog (Anthropic Models API + local curation,
    /// stale-while-revalidate cache). Always initialized; falls back to a
    /// static list when no Anthropic API key is configured.
    pub model_catalog: Arc<crate::chat::model_catalog::ModelCatalogCache>,
    /// The secrets vault (locked at start; see `crate::vault`).
    pub vault: Arc<crate::vault::VaultService>,
}

/// Shared orchestrator state
pub type OrchestratorState = Arc<ServerState>;

impl ServerState {
    /// Who runs the conversations of this server, for what cannot do without them; a server that runs none says so
    /// (501), and what it keeps of them is still read.
    pub fn chat(&self) -> Result<&Arc<ChatManager>, AppError> {
        let why = || AppError::NotImplemented("the chat is not enabled on this server".to_string());
        self.chat_manager.as_ref().ok_or_else(why)
    }

    /// Build the list of allowed origins for OAuth redirect_uri validation and CORS.
    ///
    /// Always includes:
    /// - `http://localhost:{server_port}` (desktop / Tauri app)
    /// - `tauri://localhost` (Tauri webview custom scheme — Linux/Windows)
    /// - `https://tauri.localhost` (Tauri 2 WKWebView on macOS — WebKit transforms
    ///   `tauri://localhost` → `https://tauri.localhost` for the Origin header)
    ///
    /// Optionally includes:
    /// - `public_url` from server config (e.g. `https://ffs.dev`)
    /// - `frontend_url` from auth config (backward compat — many configs use this instead of public_url)
    pub fn allowed_origins(&self) -> Vec<String> {
        let mut origins = vec![
            format!("http://localhost:{}", self.server_port),
            format!("http://127.0.0.1:{}", self.server_port),
            "tauri://localhost".to_string(),
            "https://tauri.localhost".to_string(),
        ];

        // Helper to add an origin if not already present
        let mut add = |url: &str| {
            let trimmed = url.trim_end_matches('/').to_string();
            if !trimmed.is_empty() && !origins.contains(&trimmed) {
                origins.push(trimmed);
            }
        };

        // public_url from server config
        if let Some(ref url) = self.public_url {
            add(url);
        }

        // frontend_url from auth config (backward compat: existing configs have
        // `auth.frontend_url: https://ffs.dev` but no `server.public_url`)
        if let Some(ref auth_config) = self.auth_config {
            if let Some(ref frontend_url) = auth_config.frontend_url {
                add(frontend_url);
            }
            // additional_origins from auth config (e.g. dev frontend on a different port)
            for origin in &auth_config.additional_origins {
                add(origin);
            }
        }

        // Remote MCP origin allowlist (e.g. https://claude.ai, https://claude.com
        // for the browser connector flow). Only relevant when remote MCP is
        // enabled; harmless to include when the routes are unmounted.
        if self.remote_mcp.enabled {
            for origin in &self.remote_mcp.origin_allowlist {
                add(origin);
            }
        }

        origins
    }

    /// Validate an `origin` parameter and return the **redirect-safe** origin
    /// to use for constructing OAuth `redirect_uri`.
    ///
    /// - If `origin` is `Some`, check it against [`allowed_origins`].
    /// - Special case: `tauri://localhost` is a valid *browser* origin but OAuth
    ///   providers only accept `http://` or `https://` redirect URIs, so we map
    ///   it to `http://localhost:{server_port}` for the redirect_uri.
    /// - If `origin` is `None`, return `None` — the caller should fall back to the
    ///   static `redirect_uri` from config for backward compatibility.
    pub fn validate_origin(&self, origin: Option<&str>) -> Result<Option<String>, AppError> {
        match origin {
            None => Ok(None),
            Some(raw) => {
                let trimmed = raw.trim_end_matches('/');
                let allowed = self.allowed_origins();
                if allowed.iter().any(|a| a == trimmed) {
                    // tauri://localhost and https://tauri.localhost are valid for
                    // CORS but OAuth providers only accept standard http/https
                    // redirect URIs → map both to http://localhost:{port}
                    if trimmed == "tauri://localhost" || trimmed == "https://tauri.localhost" {
                        Ok(Some(format!("http://localhost:{}", self.server_port)))
                    } else {
                        Ok(Some(trimmed.to_string()))
                    }
                } else {
                    Err(AppError::BadRequest(format!(
                        "Unknown origin: {}. Allowed: {}",
                        trimmed,
                        allowed.join(", ")
                    )))
                }
            }
        }
    }
}

/// An empty or blank `workspace_slug` means "no filter" (the frontend sends
/// an empty value for the "all workspaces" lane).
pub(crate) fn normalize_slug(slug: Option<&str>) -> Option<&str> {
    slug.map(str::trim).filter(|s| !s.is_empty())
}

// ============================================================================
// Error handling
// ============================================================================

/// Application error type
#[derive(Debug)]
pub enum AppError {
    Internal(anyhow::Error),
    NotFound(String),
    BadRequest(String),
    Unauthorized(String),
    Forbidden(String),
    Conflict(String),
    /// 410: the thing existed but is permanently gone (e.g. the CLI that asked).
    Gone(String),
    NotImplemented(String),
    /// 502: another server, which this one was asked to reach, did not answer as it should.
    BadGateway(String),
    /// A session could not be opened, for a reason the client can act on:
    /// carries its own status, a stable `code`, the provider concerned and a
    /// suggested action (decision A29).
    Provider(Box<crate::chat::provider::errors::OpenFailure>),
    /// The reasoning effort asked for a conversation was refused (400, or 404 without a
    /// session): `{error, code, retryable}`, with `supported` when the model takes others.
    Effort(crate::chat::effort::SessionEffortError),
    /// The `refs` of a chat message are malformed: HTTP 400 with the body
    /// `{error, code: "refs_invalid", reason, index?}` pinned by
    /// `tests/fixtures/refs/errors.json`. A variant of its own because every
    /// other error here is `{error}` with no `code`.
    RefsInvalid(Box<crate::refs::wire::RefsErrorBody>),
    /// An agent session's own token is past its expiry: HTTP 401 with the body
    /// `{error, code: "agent_session_expired"}`. A variant of its own because
    /// the recipient can act on it — resume the session — whereas every other
    /// rejected token means something else entirely (#1398). "Invalid or
    /// expired token" told an agent nothing, so it went on writing notes into
    /// the void for hours.
    AgentSessionExpired(String),
}

impl From<crate::refs::compose::ComposeError> for AppError {
    fn from(e: crate::refs::compose::ComposeError) -> Self {
        match e {
            crate::refs::compose::ComposeError::Refs(body) => AppError::RefsInvalid(Box::new(body)),
            crate::refs::compose::ComposeError::Attachments(e) => {
                AppError::BadRequest(e.to_string())
            }
        }
    }
}

impl AppError {
    /// A refusal that a program can tell from another by its `code`: `{error, code, retryable: false}`.
    pub(crate) fn refused(status: StatusCode, code: &'static str, why: impl Into<String>) -> Self {
        let status = status.as_u16();
        let refusal = crate::chat::provider::errors::OpenFailure::refusal(status, code, why.into());
        Self::Provider(Box::new(refusal))
    }

    /// The error of a failed session opening: typed when the cause is a known
    /// provider failure (missing CLI, locked credentials, …), internal otherwise.
    pub fn from_open_error(err: anyhow::Error, provider_id: Option<&str>) -> Self {
        match crate::chat::provider::errors::classify_open_error(&err, provider_id) {
            Some(failure) => {
                tracing::warn!(code = failure.code, error = %err, "session opening failed");
                AppError::Provider(Box::new(failure))
            }
            None => AppError::Internal(err),
        }
    }
}

/// Generic message returned to clients for `AppError::Internal`.
pub(crate) const INTERNAL_ERROR_MESSAGE: &str = "Internal server error";

/// Stable `code` of [`AppError::AgentSessionExpired`]. The agent reads it off
/// the tool result and can tell the person what to do about it; a client that
/// does not know the code is unaffected (the body keeps its `error`).
pub const AGENT_SESSION_EXPIRED_CODE: &str = "agent_session_expired";

impl IntoResponse for AppError {
    fn into_response(self) -> axum::response::Response {
        let (status, message) = match self {
            AppError::Provider(failure) => {
                let status = StatusCode::from_u16(failure.status)
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                return (status, Json(failure.to_json())).into_response();
            }
            AppError::Effort(refusal) => {
                let status = match refusal {
                    crate::chat::effort::SessionEffortError::NotFound => StatusCode::NOT_FOUND,
                    _ => StatusCode::BAD_REQUEST,
                };
                return (status, Json(refusal.to_json())).into_response();
            }
            AppError::RefsInvalid(body) => {
                return (StatusCode::BAD_REQUEST, Json(*body)).into_response();
            }
            AppError::AgentSessionExpired(message) => {
                // Additive only: `error` keeps its shape, `code` is new.
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({
                        "error": message,
                        "code": AGENT_SESSION_EXPIRED_CODE,
                    })),
                )
                    .into_response();
            }
            AppError::Internal(e) => {
                // Never leak internal details (DB errors, paths, queries) to the client.
                tracing::error!(error = ?e, "internal server error");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    INTERNAL_ERROR_MESSAGE.to_string(),
                )
            }
            AppError::NotFound(msg) => (StatusCode::NOT_FOUND, msg),
            AppError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
            AppError::Unauthorized(msg) => (StatusCode::UNAUTHORIZED, msg),
            AppError::Forbidden(msg) => (StatusCode::FORBIDDEN, msg),
            AppError::Conflict(msg) => (StatusCode::CONFLICT, msg),
            AppError::Gone(msg) => (StatusCode::GONE, msg),
            AppError::NotImplemented(msg) => (StatusCode::NOT_IMPLEMENTED, msg),
            AppError::BadGateway(msg) => (StatusCode::BAD_GATEWAY, msg),
        };

        let body = Json(serde_json::json!({
            "error": message
        }));

        (status, body).into_response()
    }
}

impl From<Unavailable> for AppError {
    fn from(why: Unavailable) -> Self {
        let (status, code) = match why {
            Unavailable::NoRoom { .. } => (StatusCode::INSUFFICIENT_STORAGE, "storage_full"),
            Unavailable::Stopped => (StatusCode::SERVICE_UNAVAILABLE, "storage_stopped"),
        };
        Self::refused(status, code, why.to_string())
    }
}

impl From<anyhow::Error> for AppError {
    fn from(err: anyhow::Error) -> Self {
        // Their author alone can act on these, and has to be told why: they are no failure of the server.
        let err = match err.downcast::<crate::neo4j::Missing>() {
            Ok(missing) => return AppError::NotFound(missing.to_string()),
            Err(err) => err,
        };
        let err = match err.downcast::<Unavailable>() {
            Ok(why) => return why.into(),
            Err(err) => err,
        };
        match err.downcast::<crate::notes::HoldsSecrets>() {
            Ok(refused) => AppError::BadRequest(refused.to_string()),
            Err(err) => AppError::Internal(err),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[tokio::test]
    async fn a_missing_cli_answers_424_with_a_code_instead_of_a_mute_500() {
        let sdk = nexus_claude::SdkError::CliNotFound {
            searched_paths: "/secret/path".to_string(),
        };
        let err = crate::chat::provider::errors::sdk_open_error("Failed to create", sdk);
        let resp = AppError::from_open_error(err, Some("claude-code")).into_response();
        assert_eq!(resp.status(), StatusCode::FAILED_DEPENDENCY);
        let bytes = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["code"], "cli_not_found");
        assert_eq!(body["provider_id"], "claude-code");
        assert!(body["error"]
            .as_str()
            .is_some_and(|m| !m.contains("/secret/path")));
    }

    #[tokio::test]
    async fn an_unclassified_opening_error_stays_an_internal_error() {
        let resp = AppError::from_open_error(anyhow::anyhow!("neo4j down"), None).into_response();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn what_the_base_cannot_do_is_told_and_not_where_it_is() {
        let answer = async |error: anyhow::Error| {
            let answer = AppError::from(error.context("la base /home/me/base")).into_response();
            let status = answer.status().as_u16();
            let body = axum::body::to_bytes(answer.into_body(), 4096)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let why = body["error"].as_str().unwrap().to_string();
            assert!(!why.contains("/home"), "{why}");
            (status, body["code"].clone(), why)
        };
        let (status, code, why) = answer(Unavailable::NoRoom { left: 3, kept: 256 }.into()).await;
        assert_eq!((status, code), (507, "storage_full".into()));
        assert!(why.contains("3 MB are left"), "{why}");
        let (status, code, why) = answer(Unavailable::Stopped.into()).await;
        assert_eq!((status, code), (503, "storage_stopped".into()));
        assert!(why.contains("started again"), "{why}");
    }

    #[tokio::test]
    async fn test_internal_error_does_not_leak_detail() {
        let resp =
            AppError::Internal(anyhow::anyhow!("bolt://secret-host:7687 refused")).into_response();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(!body.contains("secret-host"));
        assert!(body.contains(INTERNAL_ERROR_MESSAGE));
    }

    // ================================================================
    // Origin validation tests
    // ================================================================

    /// Build a ServerState for origin validation tests.
    fn make_origin_test_state(
        server_port: u16,
        public_url: Option<&str>,
        auth_config: Option<crate::AuthConfig>,
    ) -> ServerState {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let state = crate::test_helpers::mock_app_state();
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));
        let orchestrator = rt.block_on(async {
            Arc::new(
                crate::orchestrator::Orchestrator::with_event_bus(state, event_bus.clone())
                    .await
                    .unwrap(),
            )
        });
        let watcher = crate::orchestrator::FileWatcher::new(orchestrator.clone());
        ServerState {
            orchestrator,
            watcher: Arc::new(tokio::sync::RwLock::new(watcher)),
            chat_manager: None,
            event_bus,
            nats_emitter: None,
            auth_config,
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port,
            public_url: public_url.map(|s| s.to_string()),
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
        }
    }

    #[test]
    fn test_allowed_origins_without_public_url() {
        let state = make_origin_test_state(6600, None, None);
        let origins = state.allowed_origins();
        assert_eq!(
            origins,
            vec![
                "http://localhost:6600",
                "http://127.0.0.1:6600",
                "tauri://localhost",
                "https://tauri.localhost",
            ]
        );
    }

    #[test]
    fn test_allowed_origins_with_public_url() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let origins = state.allowed_origins();
        assert_eq!(
            origins,
            vec![
                "http://localhost:6600",
                "http://127.0.0.1:6600",
                "tauri://localhost",
                "https://tauri.localhost",
                "https://ffs.dev"
            ]
        );
    }

    #[test]
    fn test_allowed_origins_with_frontend_url_from_auth_config() {
        // Simulates the real config: auth.frontend_url is set but server.public_url is not
        let auth_config = crate::AuthConfig {
            jwt_secret: "test".to_string(),
            access_token_expiry_secs: 3600,
            refresh_token_expiry_secs: 604800,
            allowed_email_domain: None,
            allowed_emails: None,
            frontend_url: Some("https://ffs.dev".to_string()),
            additional_origins: vec![],
            allow_registration: false,
            root_account: None,
            oidc: None,
            google_client_id: None,
            google_client_secret: None,
            google_redirect_uri: None,
            root_email: None,
        };
        let state = make_origin_test_state(6600, None, Some(auth_config));
        let origins = state.allowed_origins();
        assert!(
            origins.contains(&"https://ffs.dev".to_string()),
            "frontend_url from auth config should be in allowed origins: {:?}",
            origins
        );
    }

    #[test]
    fn test_allowed_origins_public_url_trailing_slash() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev/"), None);
        let origins = state.allowed_origins();
        assert!(origins.contains(&"https://ffs.dev".to_string()));
    }

    #[test]
    fn test_validate_origin_valid_localhost() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("http://localhost:6600"));
        assert_eq!(result.unwrap(), Some("http://localhost:6600".to_string()));
    }

    #[test]
    fn test_validate_origin_valid_public_url() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("https://ffs.dev"));
        assert_eq!(result.unwrap(), Some("https://ffs.dev".to_string()));
    }

    #[test]
    fn test_validate_origin_tauri_maps_to_localhost() {
        // tauri://localhost is allowed but gets mapped to http://localhost:{port}
        // because OAuth providers only accept http/https redirect URIs
        let state = make_origin_test_state(6600, None, None);
        let result = state.validate_origin(Some("tauri://localhost"));
        assert_eq!(
            result.unwrap(),
            Some("http://localhost:6600".to_string()),
            "tauri://localhost should be mapped to http://localhost:6600 for OAuth redirect_uri"
        );
    }

    #[test]
    fn test_validate_origin_invalid_returns_error() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("https://evil.com"));
        assert!(result.is_err());
        let err = result.unwrap_err();
        match err {
            AppError::BadRequest(msg) => {
                assert!(msg.contains("Unknown origin"));
                assert!(msg.contains("evil.com"));
            }
            _ => panic!("Expected BadRequest, got {:?}", err),
        }
    }

    #[test]
    fn test_validate_origin_none_returns_none() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(None);
        assert_eq!(result.unwrap(), None);
    }

    #[test]
    fn test_validate_origin_strips_trailing_slash() {
        let state = make_origin_test_state(6600, Some("https://ffs.dev"), None);
        let result = state.validate_origin(Some("https://ffs.dev/"));
        assert_eq!(result.unwrap(), Some("https://ffs.dev".to_string()));
    }
}
