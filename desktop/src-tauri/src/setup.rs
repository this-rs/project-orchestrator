//! Setup wizard Tauri commands.
//!
//! These commands are called by the frontend setup wizard to:
//! - Check if a config.yaml already exists
//! - Generate a config.yaml from wizard input
//! - Detect if Claude Code CLI is installed (optional: only the Claude Code provider needs it)

use rand::RngExt;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Configuration received from the frontend setup wizard.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupConfig {
    // Infrastructure
    pub infra_mode: String,
    pub neo4j_uri: String,
    pub neo4j_user: String,
    pub neo4j_password: String,
    pub meilisearch_url: String,
    pub meilisearch_key: String,
    pub server_port: u16,
    #[serde(default)]
    pub serve_frontend: bool,
    /// Public URL for reverse-proxy setups (e.g. https://po.ffs.dev).
    /// Used for frontend_url, redirect_uri, and CORS when non-empty.
    #[serde(default)]
    pub public_url: String,

    // Remote MCP (Streamable HTTP + OAuth 2.1 AS for Claude.ai connectors)
    /// Opt-in toggle for the remote MCP transport. Default false — the wizard
    /// never exposes /mcp without an explicit choice. When true, `public_url`
    /// MUST be an https:// domain (validated in generate_config).
    #[serde(default)]
    pub remote_mcp_enabled: bool,

    // Desktop HTTP exposure (optional: absent keeps the persisted choice).
    /// Turn the desktop HTTP listener on or off. Off unless chosen.
    #[serde(default)]
    pub http_enabled: Option<bool>,
    /// Interface of the desktop HTTP listener (IPv4 or IPv6 literal).
    #[serde(default)]
    pub http_bind_addr: Option<String>,

    // Auth
    pub auth_mode: String,
    pub root_email: String,
    pub root_password: String,
    /// Selected OIDC provider key (google, microsoft, okta, auth0, keycloak, custom).
    #[serde(default)]
    pub oidc_provider: String,
    pub oidc_discovery_url: String,
    pub oidc_client_id: String,
    pub oidc_client_secret: String,
    #[serde(default)]
    pub oidc_provider_name: String,
    #[serde(default)]
    pub oidc_scopes: String,
    /// Resolved OIDC endpoints (from frontend Verify button or previous config).
    /// When non-empty, these are used directly — skipping the network fetch in resolve_oidc_endpoints.
    #[serde(default)]
    pub oidc_auth_endpoint: String,
    #[serde(default)]
    pub oidc_token_endpoint: String,
    #[serde(default)]
    pub oidc_userinfo_endpoint: String,

    // Access restrictions
    #[serde(default)]
    pub allowed_email_domain: String,
    #[serde(default)]
    pub allowed_emails: String, // newline-separated list of emails

    // NATS
    #[serde(default)]
    pub nats_url: String,
    /// Whether NATS is enabled (controls Docker container and YAML section).
    #[serde(default = "default_true")]
    pub nats_enabled: bool,

    // Chat
    pub chat_model: String,
    pub chat_max_sessions: u32,
    #[serde(default = "default_max_turns")]
    pub chat_max_turns: u32,
    /// Permission mode: "default", "acceptEdits", "plan", "bypassPermissions"
    #[serde(default = "default_permission_mode")]
    pub chat_permission_mode: String,

    // Desktop-only settings (PATH, CLI, auto-update)
    /// PATH to inject into the Claude Code subprocess.
    #[serde(default)]
    pub chat_process_path: String,
    /// Explicit path to the Claude CLI binary (optional, auto-detected by default).
    #[serde(default)]
    pub chat_claude_cli_path: String,
    /// Chat provider chosen in the wizard. `None` or absent keeps the historical
    /// behaviour (Claude Code); `"none"` writes no model and no CLI path.
    #[serde(default)]
    pub chat_provider: Option<String>,
    /// Enable automatic CLI version updates on startup (default: false).
    #[serde(default)]
    pub chat_auto_update_cli: bool,
    /// Enable automatic Tauri application updates on startup (default: true).
    #[serde(default = "default_true")]
    pub chat_auto_update_app: bool,

    // Embeddings
    /// Embedding provider: "local", "http", or "disabled" (default: "local")
    #[serde(default = "default_embedding_provider")]
    pub embedding_provider: String,
    /// Model name for local fastembed provider (default: "multilingual-e5-base")
    #[serde(default = "default_fastembed_model")]
    pub embedding_fastembed_model: String,
    /// URL for HTTP embedding provider
    #[serde(default)]
    pub embedding_url: String,
    /// Model name for HTTP embedding provider
    #[serde(default)]
    pub embedding_model: String,
    /// API key for HTTP embedding provider
    #[serde(default)]
    pub embedding_api_key: String,
    /// Expected embedding dimensions for HTTP provider (default: 768)
    #[serde(default = "default_embedding_dimensions")]
    pub embedding_dimensions: u32,
}

fn default_embedding_provider() -> String {
    "local".into()
}

fn default_fastembed_model() -> String {
    "multilingual-e5-base".into()
}

fn default_embedding_dimensions() -> u32 {
    768
}

fn default_max_turns() -> u32 {
    50
}

fn default_permission_mode() -> String {
    "default".into()
}

fn default_true() -> bool {
    true
}

/// Normalize a model ID to the official Anthropic API format (`claude-{family}-{version}`).
///
/// Handles legacy IDs from old config.yaml files (e.g. `sonnet-4-5` → `claude-sonnet-4-6`)
/// and ensures the `claude-` prefix is always present.
fn normalize_model_id(raw: &str) -> String {
    // Legacy model upgrades: old non-prefixed IDs → current prefixed IDs
    match raw {
        "sonnet-4-5" => return "claude-sonnet-4-6".into(),
        "opus-4-5" | "opus-4-6" => return "claude-opus-4-6".into(),
        "opus-4-7" => return "claude-opus-4-7".into(),
        "haiku-4-5" => return "claude-haiku-4-5".into(),
        _ => {}
    }
    // If already prefixed, return as-is
    if raw.starts_with("claude-") {
        return raw.to_string();
    }
    // Unknown non-prefixed ID — add prefix
    format!("claude-{raw}")
}

/// YAML-serializable config structure (matches backend config.yaml format).
#[derive(Debug, Serialize)]
struct YamlOutput {
    /// When false, the frontend shows the setup wizard instead of the main app.
    setup_completed: bool,
    /// Persisted so that reconfigure mode can restore the exact wizard state.
    infra_mode: String,
    server: ServerSection,
    neo4j: Neo4jSection,
    meilisearch: MeilisearchSection,
    #[serde(skip_serializing_if = "Option::is_none")]
    nats: Option<NatsSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat: Option<ChatSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    embeddings: Option<EmbeddingsSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auth: Option<AuthSection>,
    /// Remote MCP section — always emitted (additive). Its `enabled` flag gates
    /// the /mcp + OAuth 2.1 AS routes; keys mirror the backend RemoteMcpConfig.
    remote_mcp: RemoteMcpSection,
    /// Desktop HTTP exposure. Absent ⇒ no listener (the backend default).
    #[serde(skip_serializing_if = "Option::is_none")]
    desktop: Option<project_orchestrator::DesktopYamlConfig>,
}

/// Remote MCP config block — mirrors `project_orchestrator::RemoteMcpConfig`.
///
/// The public issuer/domain is NOT here — it reuses `server.public_url`. No
/// secret is stored: DCR client_ids and MCP tokens are stateless JWTs signed
/// with `auth.jwt_secret`.
#[derive(Debug, Serialize)]
struct RemoteMcpSection {
    /// Opt-in master switch. False ⇒ /mcp + OAuth routes are not mounted.
    enabled: bool,
    /// Loopback/tailnet bind interface. Never 0.0.0.0 from the wizard.
    bind_addr: String,
    session_ttl_secs: u64,
    rate_limit: RemoteMcpRateLimitSection,
    /// Browser connector origins (auto-seeded with claude.ai/claude.com).
    origin_allowlist: Vec<String>,
}

#[derive(Debug, Serialize)]
struct RemoteMcpRateLimitSection {
    window_secs: u64,
    max_requests: u32,
}

/// Validate the remote MCP opt-in invariant: when enabled, `public_url` must be
/// a non-empty https:// domain. The OAuth issuer, `.well-known` metadata and the
/// `/mcp` resource URL all derive from `server.public_url`, so claude.ai
/// connectors cannot work without it.
fn validate_remote_mcp_exposure(enabled: bool, public_url: &str) -> Result<(), String> {
    if enabled {
        let pu = public_url.trim();
        if pu.is_empty() || !pu.starts_with("https://") {
            return Err(
                "Remote MCP requires a public HTTPS domain (server.public_url must start \
                 with https://). Set a public URL or disable remote MCP."
                    .to_string(),
            );
        }
    }
    Ok(())
}

/// The desktop HTTP exposure the wizard writes.
///
/// Starts from the persisted section (reconfigure keeps it as it was), then
/// applies what the wizard sent. `None` when there is nothing to write, which
/// the backend reads as "no listener". An enabled exposure with an address that
/// is not an IP literal is refused.
fn build_desktop_section(
    enabled: Option<bool>,
    bind_addr: Option<&str>,
    existing: Option<&project_orchestrator::DesktopYamlConfig>,
) -> Result<Option<project_orchestrator::DesktopYamlConfig>, String> {
    if enabled.is_none() && bind_addr.is_none() {
        return Ok(existing
            .filter(|e| **e != project_orchestrator::DesktopYamlConfig::default())
            .cloned());
    }
    let mut section = existing.cloned().unwrap_or_default();
    if let Some(enabled) = enabled {
        section.http_enabled = enabled;
    }
    if let Some(bind) = bind_addr.map(str::trim).filter(|b| !b.is_empty()) {
        section.http_bind_addr = bind.to_string();
    }
    section.http_listen().map_err(|e| e.to_string())?;
    Ok(Some(section))
}

fn configured_frontend_url(
    public_url: &str,
    desktop: Option<&project_orchestrator::DesktopYamlConfig>,
    port: u16,
) -> Result<String, String> {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

    if !public_url.trim().is_empty() {
        return Ok(public_url.trim().trim_end_matches('/').to_string());
    }
    let address = match desktop {
        Some(section) => section.http_listen().map_err(|error| error.to_string())?,
        None => None,
    };
    let authority = match address {
        Some(ip)
            if !ip.is_unspecified()
                && !matches!(
                    ip,
                    IpAddr::V4(Ipv4Addr::LOCALHOST) | IpAddr::V6(Ipv6Addr::LOCALHOST)
                ) =>
        {
            SocketAddr::new(ip, port).to_string()
        }
        _ => format!("localhost:{port}"),
    };
    url::Url::parse(&format!("http://{authority}"))
        .map(|url| url.origin().ascii_serialization())
        .map_err(|error| error.to_string())
}

/// Anthropic Claude connector browser origins, seeded into the remote MCP
/// origin allowlist so the "Add connector" browser flow passes the
/// DNS-rebinding Origin check. Server-side fetchers send no Origin and are
/// gated by the bearer token instead.
const CLAUDE_CONNECTOR_ORIGINS: [&str; 2] = ["https://claude.ai", "https://claude.com"];

/// Build the remote MCP section from the wizard flag, preserving any
/// operator-customized values found in an existing config (additive reconfigure)
/// and always ensuring the Claude connector origins are present.
fn build_remote_mcp_section(
    enabled: bool,
    existing: Option<&project_orchestrator::RemoteMcpConfig>,
) -> RemoteMcpSection {
    // Start from existing values (reconfigure) or the safe defaults.
    let bind_addr = existing
        .map(|e| e.bind_addr.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let session_ttl_secs = existing.map(|e| e.session_ttl_secs).unwrap_or(3600);
    let (window_secs, max_requests) = existing
        .map(|e| (e.rate_limit.window_secs, e.rate_limit.max_requests))
        .unwrap_or((60, 120));

    // Union existing origins with the seeded Claude connector origins.
    let mut origin_allowlist: Vec<String> = existing
        .map(|e| e.origin_allowlist.clone())
        .unwrap_or_default();
    for o in CLAUDE_CONNECTOR_ORIGINS {
        if !origin_allowlist.iter().any(|x| x == o) {
            origin_allowlist.push(o.to_string());
        }
    }

    RemoteMcpSection {
        enabled,
        bind_addr,
        session_ttl_secs,
        rate_limit: RemoteMcpRateLimitSection {
            window_secs,
            max_requests,
        },
        origin_allowlist,
    }
}

#[derive(Debug, Serialize)]
struct NatsSection {
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<String>,
}

#[derive(Debug, Serialize)]
struct ServerSection {
    port: u16,
    /// `server.bind_addr` of `orchestrator serve`, kept as it was on reconfigure
    /// (the wizard does not choose it; absent ⇒ the backend default).
    #[serde(skip_serializing_if = "Option::is_none")]
    bind_addr: Option<String>,
    workspace_path: String,
    serve_frontend: bool,
    frontend_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    public_url: Option<String>,
}

#[derive(Debug, Serialize)]
struct Neo4jSection {
    uri: String,
    user: String,
    password: String,
}

#[derive(Debug, Serialize)]
struct MeilisearchSection {
    url: String,
    key: String,
}

#[derive(Debug, Serialize)]
struct ChatSection {
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_model: Option<String>,
    max_sessions: u32,
    max_turns: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    permissions: Option<ChatPermissionsSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    process_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    claude_cli_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auto_update_cli: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auto_update_app: Option<bool>,
}

#[derive(Debug, Serialize)]
struct ChatPermissionsSection {
    mode: String,
}

#[derive(Debug, Serialize)]
struct EmbeddingsSection {
    provider: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    fastembed_model: Option<String>,
    /// Explicit cache directory so the backend always finds the model
    /// downloaded by the setup wizard (default: ~/.fastembed_cache).
    #[serde(skip_serializing_if = "Option::is_none")]
    fastembed_cache_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
}

#[derive(Debug, Serialize)]
struct AuthSection {
    jwt_secret: String,
    jwt_expiry_secs: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    frontend_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    allowed_email_domain: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    allowed_emails: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    root_account: Option<RootAccountSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    oidc: Option<OidcSection>,
}

#[derive(Debug, Serialize)]
struct RootAccountSection {
    email: String,
    name: String,
    password_hash: String,
}

#[derive(Debug, Serialize)]
struct OidcSection {
    provider_name: String,
    client_id: String,
    client_secret: String,
    redirect_uri: String,
    /// Provider key for the frontend wizard (google, microsoft, okta, auth0, keycloak, custom).
    /// Persisted so reconfigure mode can restore the exact provider selection.
    #[serde(skip_serializing_if = "Option::is_none")]
    provider_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    discovery_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auth_endpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_endpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    userinfo_endpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scopes: Option<String>,
}

// ============================================================================
// Helpers
// ============================================================================

/// Default port for the desktop app (avoids conflicts with dev 8080/3002).
pub const DEFAULT_DESKTOP_PORT: u16 = 6600;

/// Get the path to config.yaml (next to the executable or in CWD).
/// Public so main.rs can use it to load config from the right location.
pub fn config_path() -> PathBuf {
    // Prefer a well-known location in the user's app data
    if let Some(dir) = dirs_next_config_dir() {
        return dir.join("config.yaml");
    }
    // Fallback: current working directory
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("config.yaml")
}

/// Platform-specific config directory.
fn dirs_next_config_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        dirs::config_dir().map(|d| d.join("project-orchestrator"))
    }
    #[cfg(target_os = "linux")]
    {
        dirs::config_dir().map(|d| d.join("project-orchestrator"))
    }
    #[cfg(target_os = "windows")]
    {
        dirs::config_dir().map(|d| d.join("ProjectOrchestrator"))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Generate a random alphanumeric string of the given length.
fn random_secret(len: usize) -> String {
    let mut rng = rand::rng();
    (0..len)
        .map(|_| {
            let idx = rng.random_range(0..62);
            match idx {
                0..=9 => (b'0' + idx) as char,
                10..=35 => (b'a' + idx - 10) as char,
                _ => (b'A' + idx - 36) as char,
            }
        })
        .collect()
}

// ============================================================================
// Dependency checks (splash screen)
// ============================================================================

/// Result of checking all desktop dependencies at once.
/// Used by the splash screen to show a checklist.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DependencyStatus {
    /// Backward compat: true when Docker daemon is reachable.
    pub docker_available: bool,
    /// Fine-grained Docker status: "running", "unresponsive", "installed", or "not_installed".
    pub docker_status: String,
    /// Docker's API does not answer, but every configured service does: the containers run on.
    /// Only ever true with `docker_status == "unresponsive"`.
    pub docker_services_reachable: bool,
    pub claude_code_available: bool,
    /// The Claude Code CLI is not needed by this install: no config yet (the wizard lets the
    /// user pick another provider) or a config whose chat provider is not Claude Code.
    /// The splash then shows a missing CLI as skipped, not as a warning.
    pub claude_code_optional: bool,
    pub config_exists: bool,
    /// Whether setup has been completed (from config.yaml).
    pub setup_completed: bool,
    /// Infrastructure mode: "docker" or "external" (from config.yaml, defaults to "docker").
    pub infra_mode: String,
    /// Whether NATS is enabled (from config.yaml, defaults to true).
    pub nats_enabled: bool,
    /// Neo4j password from config.yaml (needed by start_docker_services).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neo4j_password: Option<String>,
    /// Meilisearch key from config.yaml (needed by start_docker_services).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meilisearch_key: Option<String>,
    pub os: String,
    pub arch: String,
}

/// Check all dependencies in one call (for the splash screen).
///
/// This avoids multiple round-trips between JS and Rust.
/// Returns fine-grained Docker status, infra_mode, credentials (for start_docker_services),
/// and other dependency info.
#[tauri::command]
pub async fn check_dependencies(
    docker: tauri::State<'_, crate::docker::SharedDockerManager>,
) -> Result<DependencyStatus, String> {
    // Config first: it is a file read, and it says whether Docker matters at all.
    let config_path = config_path();
    let config_exists = config_path.exists();

    let (setup_completed, infra_mode, nats_enabled, neo4j_password, meilisearch_key, chat_provider) =
        if config_exists {
            match std::fs::read_to_string(&config_path) {
                Ok(contents) => {
                    match project_orchestrator::yaml::from_str::<project_orchestrator::YamlConfig>(
                        &contents,
                    ) {
                        Ok(yaml) => {
                            let setup = yaml.setup_completed;
                            let mode = yaml
                                .infra_mode
                                .clone()
                                .unwrap_or_else(|| "docker".to_string());
                            let nats = yaml.nats.url.is_some();
                            let neo4j_pw = if yaml.neo4j.password.is_empty() {
                                None
                            } else {
                                Some(yaml.neo4j.password.clone())
                            };
                            let meili_key = if yaml.meilisearch.key.is_empty() {
                                None
                            } else {
                                Some(yaml.meilisearch.key.clone())
                            };
                            (
                                setup,
                                mode,
                                nats,
                                neo4j_pw,
                                meili_key,
                                yaml.chat.provider.clone(),
                            )
                        }
                        Err(e) => {
                            tracing::warn!("Failed to parse config.yaml: {}", e);
                            (false, "docker".to_string(), true, None, None, None)
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!("Failed to read config.yaml: {}", e);
                    (false, "docker".to_string(), true, None, None, None)
                }
            }
        } else {
            (false, "docker".to_string(), true, None, None, None)
        };

    // Docker status — only when the services are meant to run in Docker, and never for long.
    // A Docker Desktop that is frozen (its socket accepts and never answers) used to block this
    // command forever: the splash stayed on its first screen, with every service unchecked, even
    // though the user's own Neo4j/Meilisearch/NATS were up and `infra_mode: external` needs no
    // Docker at all.
    let docker_status = if infra_mode == "external" {
        crate::docker::DockerStatus::NotInstalled
    } else {
        let probe = async {
            let mgr = docker.read().await;
            mgr.status().await
        };
        match tokio::time::timeout(std::time::Duration::from_secs(5), probe).await {
            Ok(status) => status,
            Err(_) => {
                tracing::warn!("Docker did not answer within 5 s — treating it as not responding");
                crate::docker::DockerStatus::Unresponsive
            }
        }
    };
    let docker_available = docker_status == crate::docker::DockerStatus::Running;
    // Docker's API is stuck, but are the SERVICES up? Asked with their own protocols, and only
    // then: the containers are what the app needs, and Docker Desktop can keep running them
    // with its control socket frozen.
    let docker_services_reachable = docker_status == crate::docker::DockerStatus::Unresponsive
        && tokio::time::timeout(
            std::time::Duration::from_secs(4),
            crate::net::configured_services_up(),
        )
        .await
        .unwrap_or(false);

    // Claude Code CLI check
    let claude_code_available = project_orchestrator::setup_claude::detect_claude_cli().is_some();
    let claude_code_optional = claude_cli_optional(config_exists, chat_provider.as_deref());

    // Platform info
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();

    Ok(DependencyStatus {
        docker_available,
        docker_status: docker_status.to_string(),
        docker_services_reachable,
        claude_code_available,
        claude_code_optional,
        config_exists,
        setup_completed,
        infra_mode,
        nats_enabled,
        neo4j_password,
        meilisearch_key,
        os,
        arch,
    })
}

// ============================================================================
// Tauri commands
// ============================================================================

/// Check if a config.yaml already exists.
#[tauri::command]
pub fn check_config_exists() -> bool {
    let path = config_path();
    tracing::info!("Checking config at: {}", path.display());
    path.exists()
}

/// Get the config file path (for display in the UI).
#[tauri::command]
pub fn get_config_path() -> String {
    config_path().display().to_string()
}

/// The wizard step "chat" was skipped: no provider, so nothing about Claude
/// Code (model, CLI path) is written, checked or installed.
fn chat_provider_is_none(config: &SetupConfig) -> bool {
    config
        .chat_provider
        .as_deref()
        .is_some_and(|p| p.trim().eq_ignore_ascii_case("none"))
}

/// Whether this install can do without the Claude Code CLI.
///
/// No config yet: the wizard has not run, and it offers another provider. A config
/// whose chat provider is `none` (another provider, set up in Settings → Providers).
/// A config with no provider predates the choice: it is Claude Code, the CLI matters.
fn claude_cli_optional(config_exists: bool, chat_provider: Option<&str>) -> bool {
    !config_exists || chat_provider.is_some_and(|p| p.trim().eq_ignore_ascii_case("none"))
}

/// The `chat:` section of the generated config.
///
/// Claude Code (the provider chosen, or no choice on a config written before the
/// wizard offered one) keeps its model, CLI path and CLI auto-update. Any other
/// choice writes none of them: no Claude CLI is needed for the file to be valid,
/// and the provider instance is created later (Settings → Providers).
fn build_chat_section(config: &SetupConfig) -> ChatSection {
    let no_claude = chat_provider_is_none(config);
    let non_empty = |s: &str| {
        let s = s.trim();
        (!s.is_empty()).then(|| s.to_string())
    };
    ChatSection {
        provider: config
            .chat_provider
            .clone()
            .filter(|p| !p.trim().is_empty()),
        // Without a chat provider there is no model to default to.
        default_model: if no_claude || config.chat_model.trim().is_empty() {
            None
        } else {
            Some(config.chat_model.clone())
        },
        max_sessions: config.chat_max_sessions,
        max_turns: config.chat_max_turns,
        permissions: if config.chat_permission_mode != "default" {
            // Only write permissions section if non-default (keeps config.yaml clean)
            Some(ChatPermissionsSection {
                mode: config.chat_permission_mode.clone(),
            })
        } else {
            None
        },
        process_path: non_empty(&config.chat_process_path),
        claude_cli_path: if no_claude {
            None
        } else {
            non_empty(&config.chat_claude_cli_path)
        },
        // No Claude CLI to keep up to date when Claude Code is not the provider.
        auto_update_cli: Some(config.chat_auto_update_cli && !no_claude),
        auto_update_app: Some(config.chat_auto_update_app),
    }
}

/// Generate a config.yaml from the wizard configuration.
///
/// - Generates random secrets (JWT, MeiliSearch key) if not provided
/// - Creates parent directories if needed
/// - Writes the YAML file
#[tauri::command]
pub fn generate_config(config: SetupConfig) -> Result<String, String> {
    let path = config_path();
    tracing::info!("Generating config at: {}", path.display());

    // Remote MCP is opt-in and requires a public HTTPS domain (defense-in-depth;
    // the wizard UI blocks it too).
    validate_remote_mcp_exposure(config.remote_mcp_enabled, &config.public_url)?;

    // ── Read existing config for secret preservation (reconfigure mode) ──
    let existing: Option<project_orchestrator::YamlConfig> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|contents| project_orchestrator::yaml::from_str(&contents).ok());

    // Desktop HTTP exposure: the persisted choice, changed only by what the
    // wizard sends. Validated before anything is written.
    let desktop = build_desktop_section(
        config.http_enabled,
        config.http_bind_addr.as_deref(),
        existing.as_ref().map(|e| &e.desktop),
    )?;

    // Build YAML structure — preserve secrets from existing config when fields are empty
    let neo4j_password = if !config.neo4j_password.is_empty() {
        config.neo4j_password.clone()
    } else if let Some(ref old) = existing {
        if old.neo4j.password.is_empty() {
            random_secret(24)
        } else {
            old.neo4j.password.clone()
        }
    } else {
        random_secret(24)
    };

    let meilisearch_key = if !config.meilisearch_key.is_empty() {
        config.meilisearch_key.clone()
    } else if let Some(ref old) = existing {
        if old.meilisearch.key.is_empty() {
            random_secret(32)
        } else {
            old.meilisearch.key.clone()
        }
    } else {
        random_secret(32)
    };

    // Preserve JWT secret across reconfigures — never regenerate if one exists
    let existing_jwt_secret = existing
        .as_ref()
        .and_then(|old| old.auth.as_ref())
        .map(|auth| auth.jwt_secret.clone())
        .filter(|s| !s.is_empty());

    // Preserve OIDC client secret when the frontend sends it empty (redacted)
    let existing_oidc_secret = existing
        .as_ref()
        .and_then(|old| old.auth.as_ref())
        .and_then(|auth| auth.effective_oidc())
        .map(|oidc| oidc.client_secret.clone())
        .filter(|s| !s.is_empty());

    let frontend_url =
        configured_frontend_url(&config.public_url, desktop.as_ref(), config.server_port)?;

    // Parse access restrictions from frontend
    let allowed_email_domain = if config.allowed_email_domain.trim().is_empty() {
        None
    } else {
        Some(config.allowed_email_domain.trim().to_string())
    };

    let allowed_emails: Option<Vec<String>> = {
        let emails: Vec<String> = config
            .allowed_emails
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        if emails.is_empty() {
            None
        } else {
            Some(emails)
        }
    };

    // JWT secret: reuse existing or generate new
    let jwt_secret = existing_jwt_secret.unwrap_or_else(|| random_secret(48));

    let auth = match config.auth_mode.as_str() {
        "password" => Some(AuthSection {
            jwt_secret: jwt_secret.clone(),
            jwt_expiry_secs: 28800, // 8h
            frontend_url: Some(frontend_url),
            allowed_email_domain: allowed_email_domain.clone(),
            allowed_emails: allowed_emails.clone(),
            root_account: Some(RootAccountSection {
                email: config.root_email.clone(),
                name: "Admin".to_string(),
                password_hash: config.root_password.clone(),
            }),
            oidc: None,
        }),
        "oidc" => {
            // Use frontend-provided endpoints when available (resolved via Verify button).
            // Only fall back to resolve_oidc_endpoints() network fetch when endpoints are missing.
            let (auth_ep, token_ep, userinfo_ep, resolved_provider_name) = if !config
                .oidc_auth_endpoint
                .trim()
                .is_empty()
                && !config.oidc_token_endpoint.trim().is_empty()
            {
                tracing::info!("Using frontend-provided OIDC endpoints (skipping network fetch)");
                (
                    config.oidc_auth_endpoint.trim().to_string(),
                    config.oidc_token_endpoint.trim().to_string(),
                    config.oidc_userinfo_endpoint.trim().to_string(),
                    // Detect provider name from discovery URL for fallback
                    detect_provider_name(&config.oidc_discovery_url),
                )
            } else {
                tracing::info!("No frontend endpoints — resolving via discovery URL fetch");
                resolve_oidc_endpoints(&config.oidc_discovery_url)
            };

            // Use frontend-provided provider_name/scopes, fallback to resolved values
            let provider_name = if config.oidc_provider_name.trim().is_empty() {
                resolved_provider_name
            } else {
                config.oidc_provider_name.trim().to_string()
            };
            let scopes = if config.oidc_scopes.trim().is_empty() {
                "openid email profile".to_string()
            } else {
                config.oidc_scopes.trim().to_string()
            };

            // OIDC client secret: preserve existing when frontend sends empty (redacted)
            let oidc_secret = if !config.oidc_client_secret.is_empty() {
                config.oidc_client_secret.clone()
            } else {
                existing_oidc_secret.unwrap_or_default()
            };

            Some(AuthSection {
                jwt_secret,
                jwt_expiry_secs: 28800,
                frontend_url: Some(frontend_url.clone()),
                allowed_email_domain,
                allowed_emails,
                root_account: None,
                oidc: Some(OidcSection {
                    provider_name,
                    client_id: config.oidc_client_id.clone(),
                    client_secret: oidc_secret,
                    redirect_uri: format!("{}/auth/callback", frontend_url),
                    provider_key: if config.oidc_provider.trim().is_empty() {
                        None
                    } else {
                        Some(config.oidc_provider.trim().to_string())
                    },
                    discovery_url: if config.oidc_discovery_url.trim().is_empty() {
                        None
                    } else {
                        Some(config.oidc_discovery_url.trim().to_string())
                    },
                    auth_endpoint: Some(auth_ep),
                    token_endpoint: Some(token_ep),
                    userinfo_endpoint: Some(userinfo_ep),
                    scopes: Some(scopes),
                }),
            })
        }
        _ => None, // "none" — no auth section
    };

    // Build NATS section — only when enabled
    let nats = if !config.nats_enabled {
        None
    } else if config.infra_mode == "docker" {
        // Docker mode: auto URL, no need for user input
        Some(NatsSection {
            url: Some("nats://localhost:4222".to_string()),
        })
    } else if config.nats_url.trim().is_empty() {
        // External mode but no URL provided — still create section with default
        Some(NatsSection {
            url: Some("nats://localhost:4222".to_string()),
        })
    } else {
        Some(NatsSection {
            url: Some(config.nats_url.trim().to_string()),
        })
    };

    // Build public_url for YAML (None if empty)
    let public_url = if config.public_url.trim().is_empty() {
        None
    } else {
        Some(config.public_url.trim().trim_end_matches('/').to_string())
    };

    let yaml = YamlOutput {
        setup_completed: true,
        infra_mode: config.infra_mode.clone(),
        server: ServerSection {
            port: config.server_port,
            bind_addr: existing.as_ref().map(|old| old.server.bind_addr.clone()),
            workspace_path: ".".into(),
            serve_frontend: config.serve_frontend,
            frontend_path: "./dist".into(),
            public_url,
        },
        neo4j: Neo4jSection {
            uri: config.neo4j_uri.clone(),
            user: config.neo4j_user.clone(),
            password: neo4j_password,
        },
        meilisearch: MeilisearchSection {
            url: config.meilisearch_url.clone(),
            key: meilisearch_key,
        },
        nats,
        chat: Some(build_chat_section(&config)),
        embeddings: {
            // Preserve existing API key when the frontend sends it empty (redacted)
            let existing_embedding_api_key = existing
                .as_ref()
                .and_then(|old| old.embeddings.api_key.clone())
                .filter(|s| !s.is_empty());

            let api_key = if !config.embedding_api_key.is_empty() {
                Some(config.embedding_api_key.clone())
            } else {
                existing_embedding_api_key
            };

            let provider = config.embedding_provider.trim().to_lowercase();
            Some(EmbeddingsSection {
                provider: provider.clone(),
                fastembed_model: if provider == "local"
                    && !config.embedding_fastembed_model.trim().is_empty()
                {
                    Some(config.embedding_fastembed_model.trim().to_string())
                } else {
                    None
                },
                fastembed_cache_dir: if provider == "local" {
                    // Always persist the cache dir so the backend finds the model
                    // downloaded by the setup wizard — prevents re-download on every launch.
                    Some(fastembed_cache_dir().display().to_string())
                } else {
                    None
                },
                url: if provider == "http" && !config.embedding_url.trim().is_empty() {
                    Some(config.embedding_url.trim().to_string())
                } else {
                    None
                },
                model: if provider == "http" && !config.embedding_model.trim().is_empty() {
                    Some(config.embedding_model.trim().to_string())
                } else {
                    None
                },
                api_key: if provider == "http" { api_key } else { None },
                dimensions: if provider == "http" && config.embedding_dimensions != 768 {
                    Some(config.embedding_dimensions)
                } else {
                    None
                },
            })
        },
        auth,
        remote_mcp: build_remote_mcp_section(
            config.remote_mcp_enabled,
            existing.as_ref().map(|e| &e.remote_mcp),
        ),
        desktop,
    };

    // Serialize
    let yaml_str =
        project_orchestrator::yaml::to_string(&yaml).map_err(|e| format!("YAML error: {}", e))?;

    // Add header comment
    let output = format!(
        "# =============================================================================\n\
         # Project Orchestrator — Configuration\n\
         # Generated by Setup Wizard on {}\n\
         # =============================================================================\n\n\
         {}",
        chrono_now(),
        yaml_str
    );

    // Create parent directory
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
    }

    // Write file
    std::fs::write(&path, &output)
        .map_err(|e| format!("Failed to write {}: {}", path.display(), e))?;

    tracing::info!("Config written to: {}", path.display());
    Ok(path.display().to_string())
}

/// Detect if Claude Code CLI is available on this machine.
#[tauri::command]
pub fn detect_claude_code() -> Result<bool, String> {
    Ok(project_orchestrator::setup_claude::detect_claude_cli().is_some())
}

/// Detect the user's full PATH by sourcing their login shell.
///
/// More reliable than the REST endpoint when called from Tauri (desktop app)
/// because it runs directly in the desktop process — no backend required.
/// This is critical for the setup wizard, which runs BEFORE the backend starts.
#[tauri::command]
pub async fn detect_shell_path() -> Result<Option<String>, String> {
    Ok(project_orchestrator::chat::path_detect::detect_user_path().await)
}

/// Check CLI version status directly via Tauri (no backend/auth required).
///
/// This is used by the setup wizard which runs BEFORE the backend is available.
/// Calls `check_cli_status()` from the shared `cli_version` module.
#[tauri::command]
pub async fn check_cli_status(
) -> Result<project_orchestrator::chat::cli_version::CliVersionStatus, String> {
    Ok(project_orchestrator::chat::cli_version::check_cli_status().await)
}

/// Probe the `codex` program on the PATH via Tauri (read-only, no backend needed).
/// Same rationale as `check_cli_status`: the setup wizard runs before the API.
#[tauri::command]
pub async fn check_codex_status(
) -> Result<project_orchestrator::chat::cli_version::CodexStatus, String> {
    Ok(project_orchestrator::chat::cli_version::check_codex_status().await)
}

/// Install or upgrade the Claude CLI directly via Tauri (no backend/auth required).
///
/// Same rationale as `check_cli_status` — the setup wizard needs this before
/// the API server is running.
#[tauri::command]
pub async fn install_cli(
    version: Option<String>,
) -> Result<project_orchestrator::chat::cli_version::CliInstallResult, String> {
    Ok(project_orchestrator::chat::cli_version::install_or_upgrade_cli(version.as_deref()).await)
}

/// Result of the Claude Code MCP setup, sent to the frontend.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClaudeSetupResult {
    pub success: bool,
    pub method: String, // "cli", "file", "already_configured", "error"
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    /// Whether MCP tool permissions were pre-approved in settings.json.
    pub allowed_tools_configured: bool,
}

/// Configure Claude Code to use the Project Orchestrator MCP server (stdio mode).
///
/// Reuses the shared logic from `project_orchestrator::setup_claude`:
/// 1. If already configured with correct settings → returns immediately
/// 2. If stale/wrong config → updates it in-place
/// 3. Tries `claude mcp add` if CLI is available (new install)
/// 4. Falls back to editing `~/.claude/mcp.json` directly
///
/// The MCP server is configured in stdio mode with `PO_SERVER_URL` and
/// `PO_JWT_SECRET` env vars, supporting multi-instance setups.
///
/// Also configures `~/.claude/settings.json` to pre-approve all MCP tools.
#[tauri::command]
pub fn setup_claude_code(server_url: Option<String>, port: Option<u16>) -> ClaudeSetupResult {
    use project_orchestrator::chat::ChatConfig;
    use project_orchestrator::setup_claude::{SetupConfig, SetupResult};

    // Auto-detect the mcp_server binary path
    let mcp_server_path = ChatConfig::detect_mcp_server_path_public();
    let effective_port = port.unwrap_or(8080);

    // Read jwt_secret from config.yaml if available
    let jwt_secret = {
        let config_path = config_path();
        if config_path.exists() {
            std::fs::read_to_string(&config_path)
                .ok()
                .and_then(|contents| {
                    project_orchestrator::yaml::from_str::<project_orchestrator::YamlConfig>(
                        &contents,
                    )
                    .ok()
                })
                .and_then(|yaml| yaml.auth.map(|a| a.jwt_secret))
        } else {
            None
        }
    };

    // If server_url is provided, try to extract port from it (backward compat)
    let effective_port = if let Some(ref url) = server_url {
        // Simple port extraction: look for `:PORT` before any path
        url.split("://")
            .last()
            .and_then(|host_port| host_port.split('/').next())
            .and_then(|host_port| host_port.rsplit(':').next())
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(effective_port)
    } else {
        effective_port
    };

    let setup_config = SetupConfig {
        mcp_server_path,
        server_port: effective_port,
        jwt_secret,
    };

    match project_orchestrator::setup_claude::setup_claude_code(&setup_config) {
        Ok(result) => match result {
            SetupResult::ConfiguredViaCli {
                allowed_tools_configured,
            } => ClaudeSetupResult {
                success: true,
                method: "cli".into(),
                message: "Claude Code configured via CLI (stdio mode)".into(),
                file_path: None,
                allowed_tools_configured,
            },
            SetupResult::ConfiguredViaFile {
                path,
                allowed_tools_configured,
            } => ClaudeSetupResult {
                success: true,
                method: "file".into(),
                message: format!("Claude Code configured by editing {}", path.display()),
                file_path: Some(path.display().to_string()),
                allowed_tools_configured,
            },
            SetupResult::Updated {
                path,
                allowed_tools_configured,
            } => ClaudeSetupResult {
                success: true,
                method: "file".into(),
                message: format!(
                    "Claude Code config updated (stale → stdio) in {}",
                    path.display()
                ),
                file_path: Some(path.display().to_string()),
                allowed_tools_configured,
            },
            SetupResult::AlreadyConfigured {
                allowed_tools_configured,
            } => ClaudeSetupResult {
                success: true,
                method: "already_configured".into(),
                message: "Project Orchestrator is already configured in Claude Code".into(),
                file_path: None,
                allowed_tools_configured,
            },
            // Only the boot variant skips (M1, #722); kept total for the type.
            SetupResult::SkippedCliAbsent => ClaudeSetupResult {
                success: false,
                method: "skipped".into(),
                message: "Claude Code is not installed on this machine: nothing was configured"
                    .into(),
                file_path: None,
                allowed_tools_configured: false,
            },
        },
        Err(e) => ClaudeSetupResult {
            success: false,
            method: "error".into(),
            message: format!("Failed to configure: {}", e),
            file_path: None,
            allowed_tools_configured: false,
        },
    }
}

/// Read the existing config.yaml and return its values for the frontend wizard
/// to pre-fill fields in reconfigure mode.
///
/// Sensitive fields (passwords, JWT secret, MeiliSearch key) are redacted —
/// the frontend will show empty password fields that the user can optionally
/// re-fill.
#[tauri::command]
pub fn read_config() -> Result<ReadConfigResponse, String> {
    let path = config_path();
    tracing::info!("Reading config for reconfigure from: {}", path.display());

    let contents = std::fs::read_to_string(&path)
        .map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;

    let yaml: project_orchestrator::YamlConfig = project_orchestrator::yaml::from_str(&contents)
        .map_err(|e| format!("Cannot parse {}: {}", path.display(), e))?;

    // Determine infra mode: read from YAML (new configs), fallback to heuristic (old configs)
    let infra_mode = yaml.infra_mode.clone().unwrap_or_else(|| {
        // Heuristic fallback for config.yaml files generated before infra_mode was persisted
        if yaml.neo4j.uri.contains("localhost") || yaml.neo4j.uri.contains("127.0.0.1") {
            "docker".into()
        } else {
            "external".into()
        }
    });

    // Read public_url from server section (new field, empty for old configs)
    let public_url = yaml.server.public_url.clone().unwrap_or_default();

    // Determine NATS enabled status: section present with a URL → enabled
    let nats_enabled = yaml.nats.url.is_some();

    // Determine auth mode and extract OIDC + restriction fields
    let mut auth_mode = "none".to_string();
    let mut root_email = String::new();
    let mut oidc_provider = String::new();
    let mut oidc_discovery_url = String::new();
    let mut oidc_client_id = String::new();
    let mut oidc_provider_name = String::new();
    let mut oidc_scopes = String::new();
    let mut oidc_auth_endpoint = String::new();
    let mut oidc_token_endpoint = String::new();
    let mut oidc_userinfo_endpoint = String::new();
    let mut allowed_email_domain = String::new();
    let mut allowed_emails = String::new();
    let mut has_oidc_secret = false;
    let has_neo4j_password = !yaml.neo4j.password.is_empty();
    let has_meilisearch_key = !yaml.meilisearch.key.is_empty();

    if let Some(ref auth) = yaml.auth {
        // Access restrictions (common to all auth modes)
        if let Some(ref domain) = auth.allowed_email_domain {
            allowed_email_domain = domain.clone();
        }
        if let Some(ref emails) = auth.allowed_emails {
            allowed_emails = emails.join("\n");
        }

        if auth.root_account.is_some() {
            auth_mode = "password".to_string();
            root_email = auth
                .root_account
                .as_ref()
                .map(|r| r.email.clone())
                .unwrap_or_default();
        }

        if auth.oidc.is_some() || auth.google_client_id.is_some() {
            if auth_mode == "none" {
                auth_mode = "oidc".to_string();
            }
            let oidc = auth.effective_oidc();
            if let Some(ref o) = oidc {
                oidc_discovery_url = o.discovery_url.clone().unwrap_or_default();
                oidc_client_id = o.client_id.clone();
                has_oidc_secret = !o.client_secret.is_empty();
                oidc_provider_name = o.provider_name.clone();
                oidc_scopes = o.scopes.clone();
                oidc_auth_endpoint = o.auth_endpoint.clone().unwrap_or_default();
                oidc_token_endpoint = o.token_endpoint.clone().unwrap_or_default();
                oidc_userinfo_endpoint = o.userinfo_endpoint.clone().unwrap_or_default();

                // Use persisted provider_key when available (new configs),
                // fallback to heuristic from discovery URL (old configs).
                oidc_provider = o
                    .provider_key
                    .clone()
                    .filter(|k| !k.is_empty())
                    .unwrap_or_else(|| {
                        let disc = oidc_discovery_url.to_lowercase();
                        if disc.contains("accounts.google.com") || disc.contains("googleapis") {
                            "google".into()
                        } else if disc.contains("login.microsoftonline.com") {
                            "microsoft".into()
                        } else if disc.contains(".okta.com") {
                            "okta".into()
                        } else if disc.contains(".auth0.com") {
                            "auth0".into()
                        } else if disc.contains("/realms/") {
                            "keycloak".into()
                        } else {
                            "custom".into()
                        }
                    });
            }
        }
    }

    // NATS URL
    let nats_url = yaml.nats.url.unwrap_or_default();

    Ok(ReadConfigResponse {
        infra_mode,
        neo4j_uri: yaml.neo4j.uri,
        neo4j_user: yaml.neo4j.user,
        neo4j_password: String::new(), // redacted
        meilisearch_url: yaml.meilisearch.url,
        meilisearch_key: String::new(), // redacted
        server_port: yaml.server.port,
        serve_frontend: yaml.server.serve_frontend,
        public_url,
        auth_mode,
        root_email,
        root_password: String::new(), // redacted
        oidc_provider,
        oidc_discovery_url,
        oidc_client_id,
        oidc_client_secret: String::new(), // redacted
        oidc_provider_name,
        oidc_scopes,
        oidc_auth_endpoint,
        oidc_token_endpoint,
        oidc_userinfo_endpoint,
        allowed_email_domain,
        allowed_emails,
        nats_url,
        nats_enabled,
        chat_provider: yaml.chat.provider.clone(),
        // A config written with `provider: none` has no model: it stays empty.
        chat_model: if yaml.chat.provider.as_deref() == Some("none") {
            yaml.chat.default_model.clone().unwrap_or_default()
        } else {
            normalize_model_id(
                &yaml
                    .chat
                    .default_model
                    .unwrap_or_else(|| "claude-sonnet-4-6".into()),
            )
        },
        chat_max_sessions: yaml.chat.max_sessions.unwrap_or(3) as u32,
        chat_max_turns: yaml.chat.max_turns.unwrap_or(50) as u32,
        chat_permission_mode: yaml
            .chat
            .permissions
            .map(|p| p.mode)
            .unwrap_or_else(|| "default".into()),
        chat_process_path: yaml.chat.process_path.unwrap_or_default(),
        chat_claude_cli_path: yaml.chat.claude_cli_path.unwrap_or_default(),
        chat_auto_update_cli: yaml.chat.auto_update_cli.unwrap_or(false),
        chat_auto_update_app: yaml.chat.auto_update_app.unwrap_or(true),
        // Embedding settings
        embedding_provider: yaml
            .embeddings
            .provider
            .clone()
            .unwrap_or_else(|| "local".into()),
        embedding_fastembed_model: yaml
            .embeddings
            .fastembed_model
            .clone()
            .unwrap_or_else(|| "multilingual-e5-base".into()),
        embedding_url: yaml.embeddings.url.clone().unwrap_or_default(),
        embedding_model: yaml.embeddings.model.clone().unwrap_or_default(),
        embedding_api_key: String::new(), // redacted
        embedding_dimensions: yaml.embeddings.dimensions.unwrap_or(768) as u32,
        has_embedding_api_key: yaml
            .embeddings
            .api_key
            .as_ref()
            .is_some_and(|k| !k.is_empty()),
        has_oidc_secret,
        has_neo4j_password,
        has_meilisearch_key,
        // Remote MCP: false when the section is absent (serde default), so a
        // pre-remote-MCP config.yaml pre-fills the wizard as "disabled".
        remote_mcp_enabled: yaml.remote_mcp.enabled,
        // Desktop HTTP exposure: off and loopback when the section is absent.
        http_enabled: yaml.desktop.http_enabled,
        http_bind_addr: yaml.desktop.http_bind_addr,
    })
}

/// Response from `read_config` — mirrors the frontend `SetupConfig` type.
///
/// Sensitive fields are empty strings (passwords, secrets, keys).
/// `has_*` booleans indicate whether a secret exists in the config
/// so the frontend can show "Secret exists — leave blank to keep".
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadConfigResponse {
    pub infra_mode: String,
    pub neo4j_uri: String,
    pub neo4j_user: String,
    pub neo4j_password: String,
    pub meilisearch_url: String,
    pub meilisearch_key: String,
    pub server_port: u16,
    pub serve_frontend: bool,
    /// Public URL for reverse-proxy setups (empty if not configured).
    pub public_url: String,
    /// Whether remote MCP is enabled (false when the section is absent).
    pub remote_mcp_enabled: bool,
    /// Whether the desktop HTTP listener is on (false when absent).
    pub http_enabled: bool,
    /// Interface of the desktop HTTP listener (`127.0.0.1` when absent).
    pub http_bind_addr: String,
    pub auth_mode: String,
    pub root_email: String,
    pub root_password: String,
    /// Selected OIDC provider key (google, microsoft, etc.) or empty.
    pub oidc_provider: String,
    pub oidc_discovery_url: String,
    pub oidc_client_id: String,
    pub oidc_client_secret: String,
    pub oidc_provider_name: String,
    pub oidc_scopes: String,
    pub oidc_auth_endpoint: String,
    pub oidc_token_endpoint: String,
    pub oidc_userinfo_endpoint: String,
    pub allowed_email_domain: String,
    pub allowed_emails: String,
    pub nats_url: String,
    /// Whether NATS was enabled (deduced from presence of nats section in YAML).
    pub nats_enabled: bool,
    pub chat_model: String,
    pub chat_max_sessions: u32,
    pub chat_max_turns: u32,
    pub chat_permission_mode: String,
    // Desktop-only settings
    pub chat_process_path: String,
    pub chat_claude_cli_path: String,
    /// Provider chosen in the wizard (absent on configs written before it existed).
    pub chat_provider: Option<String>,
    pub chat_auto_update_cli: bool,
    pub chat_auto_update_app: bool,
    // Embedding settings
    pub embedding_provider: String,
    pub embedding_fastembed_model: String,
    pub embedding_url: String,
    pub embedding_model: String,
    pub embedding_api_key: String, // redacted
    pub embedding_dimensions: u32,
    // Indicators for existing secrets (reconfigure mode)
    pub has_oidc_secret: bool,
    pub has_neo4j_password: bool,
    pub has_meilisearch_key: bool,
    pub has_embedding_api_key: bool,
}

/// Generate a minimal config.yaml for first-launch (setup_completed = false).
///
/// The backend starts in no-auth mode so the frontend can show the setup wizard.
/// Returns the path where the config was written.
pub fn generate_default_config() -> Result<PathBuf, String> {
    let path = config_path();
    tracing::info!(
        "Generating default (unconfigured) config at: {}",
        path.display()
    );

    let yaml = YamlOutput {
        setup_completed: false,
        infra_mode: "docker".into(),
        server: ServerSection {
            port: DEFAULT_DESKTOP_PORT,
            bind_addr: None,
            workspace_path: ".".into(),
            serve_frontend: false,
            frontend_path: "./dist".into(),
            public_url: None,
        },
        neo4j: Neo4jSection {
            uri: "bolt://localhost:7687".into(),
            user: "neo4j".into(),
            password: random_secret(24),
        },
        meilisearch: MeilisearchSection {
            url: "http://localhost:7700".into(),
            key: random_secret(32),
        },
        nats: None,
        chat: None,
        embeddings: None,
        auth: None, // no-auth mode — wizard can load freely
        // Remote MCP disabled on first boot (opt-in via the wizard).
        remote_mcp: build_remote_mcp_section(false, None),
        // First launch: no HTTP listener, the window talks over IPC.
        desktop: None,
    };

    let yaml_str =
        project_orchestrator::yaml::to_string(&yaml).map_err(|e| format!("YAML error: {}", e))?;
    let output = format!(
        "# =============================================================================\n\
         # Project Orchestrator — Default Configuration (not yet configured)\n\
         # Run the setup wizard to complete configuration.\n\
         # =============================================================================\n\n\
         {}",
        yaml_str
    );

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
    }

    std::fs::write(&path, &output)
        .map_err(|e| format!("Failed to write {}: {}", path.display(), e))?;

    tracing::info!("Default config written to: {}", path.display());
    Ok(path)
}

// ============================================================================
// OIDC Discovery verification (Tauri command — bypasses browser CSP)
// ============================================================================

/// Response from `verify_oidc_discovery` — sent back to the frontend.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OidcDiscoveryResponse {
    pub issuer: String,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    pub userinfo_endpoint: String,
}

/// Fetch and parse an OIDC discovery document from the given URL.
///
/// This Tauri command exists because the browser CSP in the desktop app blocks
/// fetch() to external HTTPS domains. By doing the fetch in Rust, we bypass
/// the CSP entirely and also avoid CORS issues with self-hosted providers.
#[tauri::command]
pub async fn verify_oidc_discovery(url: String) -> Result<OidcDiscoveryResponse, String> {
    let url = url.trim().to_string();
    if url.is_empty() {
        return Err("Discovery URL is empty".into());
    }

    // Ensure URL ends with .well-known/openid-configuration
    let well_known = if url.contains(".well-known/openid-configuration") {
        url.clone()
    } else {
        let base = url.trim_end_matches('/');
        format!("{}/.well-known/openid-configuration", base)
    };

    tracing::info!("Fetching OIDC discovery document: {}", well_known);

    let resp = reqwest::get(&well_known)
        .await
        .map_err(|e| format!("Failed to fetch discovery document: {}", e))?;

    if !resp.status().is_success() {
        return Err(format!(
            "HTTP {}: {}",
            resp.status().as_u16(),
            resp.status().canonical_reason().unwrap_or("error")
        ));
    }

    let json: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid JSON in discovery document: {}", e))?;

    let auth = json["authorization_endpoint"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let token = json["token_endpoint"].as_str().unwrap_or("").to_string();

    if auth.is_empty() || token.is_empty() {
        return Err(
            "Invalid discovery document: missing authorization_endpoint or token_endpoint".into(),
        );
    }

    Ok(OidcDiscoveryResponse {
        issuer: json["issuer"].as_str().unwrap_or("").to_string(),
        authorization_endpoint: auth,
        token_endpoint: token,
        userinfo_endpoint: json["userinfo_endpoint"].as_str().unwrap_or("").to_string(),
    })
}

// ============================================================================
// OIDC endpoint resolution helpers
// ============================================================================

/// Resolve an OIDC discovery URL to explicit endpoints.
///
/// 1. First tries to fetch the `.well-known/openid-configuration` document
/// 2. Falls back to well-known endpoints for common providers (Google, Microsoft)
/// 3. As a last resort, uses the discovery URL itself as both auth + token endpoint
///
/// Returns `(auth_endpoint, token_endpoint, userinfo_endpoint, provider_name)`.
///
/// Detect a human-friendly provider name from a discovery/issuer URL.
fn detect_provider_name(url: &str) -> String {
    let lower = url.to_lowercase();
    if lower.contains("google") || lower.contains("googleapis") {
        "Google".into()
    } else if lower.contains("microsoft") || lower.contains("login.microsoftonline") {
        "Microsoft".into()
    } else if lower.contains("github") {
        "GitHub".into()
    } else if lower.contains("okta") {
        "Okta".into()
    } else if lower.contains("auth0") {
        "Auth0".into()
    } else {
        "OIDC".into()
    }
}

fn resolve_oidc_endpoints(discovery_url: &str) -> (String, String, String, String) {
    let url = discovery_url.trim();

    let provider_name = detect_provider_name(url);

    // Try to fetch the discovery document
    let well_known = if url.contains(".well-known/openid-configuration") {
        url.to_string()
    } else {
        // Append .well-known path
        let base = url.trim_end_matches('/');
        format!("{}/.well-known/openid-configuration", base)
    };

    if let Ok(resp) = reqwest::blocking::get(&well_known) {
        if resp.status().is_success() {
            if let Ok(json) = resp.json::<serde_json::Value>() {
                let auth = json["authorization_endpoint"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let token = json["token_endpoint"].as_str().unwrap_or("").to_string();
                let userinfo = json["userinfo_endpoint"].as_str().unwrap_or("").to_string();

                if !auth.is_empty() && !token.is_empty() {
                    tracing::info!(
                        "Resolved OIDC endpoints from discovery: auth={}, token={}, userinfo={}",
                        auth,
                        token,
                        userinfo
                    );
                    return (auth, token, userinfo, provider_name);
                }
            }
        }
    }

    tracing::warn!(
        "Could not fetch OIDC discovery document at {}, using known provider defaults",
        well_known
    );

    // Fallback: well-known endpoints for common providers
    match provider_name.as_str() {
        "Google" => (
            "https://accounts.google.com/o/oauth2/v2/auth".into(),
            "https://oauth2.googleapis.com/token".into(),
            "https://www.googleapis.com/oauth2/v3/userinfo".into(),
            "Google".into(),
        ),
        _ => {
            // Last resort — use the URL as-is (will likely fail but at least config is written)
            tracing::error!(
                "Unknown OIDC provider and discovery fetch failed — config may need manual editing"
            );
            (
                url.to_string(),
                url.to_string(),
                url.to_string(),
                provider_name,
            )
        }
    }
}

// ============================================================================
// Embedding model commands (setup wizard — blocking validation)
// ============================================================================

/// Status of a local ONNX embedding model in the fastembed cache.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingModelStatus {
    pub available: bool,
    pub cache_path: Option<String>,
    pub estimated_size_mb: u32,
}

/// Map model name to estimated download size in MB.
///
/// Sizes queried from HuggingFace API on 2026-02-24:
/// model.onnx (+ model.onnx_data for large models) + tokenizer + config files.
fn estimated_model_size(model_name: &str) -> u32 {
    match model_name.to_lowercase().as_str() {
        "multilingual-e5-small" | "intfloat/multilingual-e5-small" => 500,
        "multilingual-e5-base" | "intfloat/multilingual-e5-base" => 1150,
        "multilingual-e5-large" | "intfloat/multilingual-e5-large" => 2300,
        "bge-small-en-v1.5" => 150,
        "bge-base-en-v1.5" => 450,
        "bge-large-en-v1.5" => 1350,
        "bge-m3" => 2300,
        "all-minilm-l6-v2" => 100,
        "all-minilm-l12-v2" => 150,
        "nomic-embed-text-v1" | "nomic-embed-text-v1.5" => 550,
        "gte-base-en-v1.5" => 550,
        "gte-large-en-v1.5" => 1750,
        "snowflake-arctic-embed-m" => 450,
        "snowflake-arctic-embed-l" => 1350,
        _ => 500, // default estimate
    }
}

/// Get the fastembed cache directory.
fn fastembed_cache_dir() -> PathBuf {
    std::env::var("FASTEMBED_CACHE_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".fastembed_cache")
        })
}

/// Check if a local ONNX embedding model is already downloaded in the cache.
///
/// Looks for the model directory in the fastembed cache and checks if the
/// ONNX model file exists. Returns availability status and estimated size.
#[cfg(feature = "local-embeddings")]
#[tauri::command]
pub fn check_embedding_model(model_name: String) -> Result<EmbeddingModelStatus, String> {
    use fastembed::TextEmbedding;

    let model_variant =
        project_orchestrator::embeddings::fastembed::parse_model_name_pub(&model_name);
    let estimated_size_mb = estimated_model_size(&model_name);

    // Get model info to find the cache path
    let model_info = TextEmbedding::get_model_info(&model_variant);
    let cache_dir = fastembed_cache_dir();

    if let Ok(info) = model_info {
        // fastembed uses HuggingFace Hub cache layout:
        //   {cache_dir}/models--{org}--{name}/snapshots/{sha}/onnx/model.onnx
        // The model_code is like "intfloat/multilingual-e5-base"
        let model_dir = cache_dir.join(format!("models--{}", &info.model_code.replace('/', "--")));

        // Search for ONNX files inside snapshots subdirectories.
        // Two cache layouts exist depending on the HF repo structure:
        //   - intfloat models: snapshots/{sha}/onnx/model.onnx  (subfolder)
        //   - Qdrant models:   snapshots/{sha}/model.onnx       (root)
        let available = if model_dir.exists() {
            let snapshots_dir = model_dir.join("snapshots");
            if snapshots_dir.exists() {
                std::fs::read_dir(&snapshots_dir)
                    .map(|entries| {
                        entries.filter_map(|e| e.ok()).any(|entry| {
                            let snap = entry.path();
                            // Layout 1: onnx/ subfolder (intfloat repos)
                            let onnx_dir = snap.join("onnx");
                            // Layout 2: model at snapshot root (Qdrant ONNX repos)
                            onnx_dir.join("model.onnx").exists()
                                || onnx_dir.join("model_optimized.onnx").exists()
                                || snap.join("model.onnx").exists()
                                || snap.join("model_optimized.onnx").exists()
                        })
                    })
                    .unwrap_or(false)
            } else {
                // Fallback: check root of model_dir (older cache formats)
                model_dir.join("model.onnx").exists()
                    || model_dir.join("model_optimized.onnx").exists()
            }
        } else {
            false
        };

        tracing::info!(
            model = %model_name,
            model_code = %info.model_code,
            model_dir = %model_dir.display(),
            available,
            "Checking embedding model cache"
        );

        Ok(EmbeddingModelStatus {
            available,
            cache_path: if available {
                Some(model_dir.display().to_string())
            } else {
                None
            },
            estimated_size_mb,
        })
    } else {
        // Unknown model — report as unavailable
        Ok(EmbeddingModelStatus {
            available: false,
            cache_path: None,
            estimated_size_mb,
        })
    }
}

/// Result of downloading an embedding model.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingDownloadResult {
    pub success: bool,
    pub model_path: String,
    pub error: Option<String>,
}

/// Progress event payload emitted during embedding model download.
#[cfg_attr(not(feature = "local-embeddings"), allow(dead_code))]
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingDownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percentage: f32,
    /// "downloading", "complete", or "error"
    pub status: String,
}

/// Recursively compute the total size of a directory in bytes.
#[cfg_attr(not(feature = "local-embeddings"), allow(dead_code))]
fn get_dir_size(path: &std::path::Path) -> u64 {
    if !path.exists() {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total += get_dir_size(&p);
            } else if let Ok(meta) = p.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

/// Fetch real total size of model files from the HuggingFace Hub API.
///
/// Counts only the files that fastembed actually downloads:
/// - Root-level: config.json, tokenizer.json, tokenizer_config.json,
///   special_tokens_map.json, sentencepiece.bpe.model, vocab.txt
/// - onnx/: model.onnx + model.onnx_data only (NOT _O4, _qint8 variants)
///
/// Falls back to `estimated_model_size()` if the API is unreachable.
#[cfg_attr(not(feature = "local-embeddings"), allow(dead_code))]
async fn fetch_model_total_size(model_code: &str, fallback_name: &str) -> u64 {
    /// Fetch file entries from one HF tree path (non-recursive).
    /// Returns (type, size, lfs_size, path) tuples. Uses lfs.size when available
    /// since the top-level `size` for LFS pointers reflects the pointer, not the blob.
    async fn fetch_tree(
        client: &reqwest::Client,
        repo: &str,
        path: &str,
    ) -> Vec<(String, u64, String)> {
        let url = if path.is_empty() {
            format!("https://huggingface.co/api/models/{}/tree/main", repo)
        } else {
            format!(
                "https://huggingface.co/api/models/{}/tree/main/{}",
                repo, path
            )
        };

        let resp = match client.get(&url).send().await {
            Ok(r) if r.status().is_success() => r,
            _ => return vec![],
        };

        let json: Vec<serde_json::Value> = match resp.json().await {
            Ok(j) => j,
            Err(_) => return vec![],
        };

        json.iter()
            .filter_map(|entry| {
                let entry_type = entry.get("type")?.as_str()?.to_string();
                let entry_path = entry.get("path")?.as_str()?.to_string();
                // Prefer lfs.size (real blob size) over top-level size (may be pointer size)
                let size = entry
                    .get("lfs")
                    .and_then(|lfs| lfs.get("size"))
                    .and_then(|s| s.as_u64())
                    .or_else(|| entry.get("size").and_then(|s| s.as_u64()))
                    .unwrap_or(0);
                Some((entry_type, size, entry_path))
            })
            .collect()
    }

    /// Files that fastembed downloads from root and onnx/ directories.
    const TOKENIZER_CONFIG_FILES: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "vocab.txt",
    ];

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
    {
        Ok(c) => c,
        Err(_) => return estimated_model_size(fallback_name) as u64 * 1_000_000,
    };

    let mut total: u64 = 0;

    // 1. Root-level tokenizer/config files
    for (entry_type, size, path) in fetch_tree(&client, model_code, "").await {
        if entry_type == "file" {
            let basename = path.rsplit('/').next().unwrap_or(&path);
            if TOKENIZER_CONFIG_FILES.contains(&basename) {
                total += size;
            }
        }
    }

    // 2. onnx/ directory — ONLY model.onnx + model.onnx_data + tokenizer/config
    //    (skip optimized variants: model_O4.onnx, model_qint8_*.onnx, etc.)
    for (entry_type, size, path) in fetch_tree(&client, model_code, "onnx").await {
        if entry_type == "file" {
            let basename = path.rsplit('/').next().unwrap_or(&path);
            if basename == "model.onnx"
                || basename == "model.onnx_data"
                || TOKENIZER_CONFIG_FILES.contains(&basename)
            {
                total += size;
            }
        }
    }

    if total == 0 {
        // API returned nothing useful — fallback
        tracing::warn!(model_code, "HF API returned 0 bytes — using estimated size");
        estimated_model_size(fallback_name) as u64 * 1_000_000
    } else {
        tracing::info!(
            model_code,
            total_bytes = total,
            "Fetched real model size from HF API"
        );
        total
    }
}

/// Download a local ONNX embedding model via fastembed.
///
/// This triggers the fastembed model download (HuggingFace Hub → ONNX files).
/// Emits `embedding-download-progress` events to the frontend with real-time
/// progress based on filesystem monitoring.
#[cfg(feature = "local-embeddings")]
#[tauri::command]
pub async fn download_embedding_model(
    app_handle: tauri::AppHandle,
    model_name: String,
) -> Result<EmbeddingDownloadResult, String> {
    use fastembed::{TextEmbedding, TextInitOptions};
    use tauri::Emitter;

    let model_variant =
        project_orchestrator::embeddings::fastembed::parse_model_name_pub(&model_name);
    let cache_dir = fastembed_cache_dir();

    // Get model_code for HF API + cache directory monitoring
    let model_info = TextEmbedding::get_model_info(&model_variant);
    let model_code = model_info
        .as_ref()
        .map(|info| info.model_code.clone())
        .ok()
        .unwrap_or_default();

    // Build the model-specific cache directory path (HF Hub layout)
    let model_cache_dir = if !model_code.is_empty() {
        cache_dir.join(format!("models--{}", model_code.replace('/', "--")))
    } else {
        cache_dir.clone()
    };

    // Measure existing cache size (in case of partial previous download)
    let initial_size = get_dir_size(&model_cache_dir);

    tracing::info!(
        model = %model_name,
        model_code = %model_code,
        cache_dir = %cache_dir.display(),
        model_cache_dir = %model_cache_dir.display(),
        initial_size,
        "Downloading embedding model..."
    );

    // Fetch real total size from HuggingFace API
    let total_bytes = fetch_model_total_size(&model_code, &model_name).await;
    tracing::info!(total_bytes, "Expected model download size");

    // Shared stop signal for the monitoring task
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_clone = stop.clone();

    // Spawn a monitoring task that polls directory size every 500ms
    let monitor_app = app_handle.clone();
    let monitor_dir = model_cache_dir.clone();
    let monitor = tokio::spawn(async move {
        loop {
            if stop_clone.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }

            let current_size = get_dir_size(&monitor_dir);
            let downloaded = current_size.saturating_sub(initial_size);
            let percentage = if total_bytes > 0 {
                (downloaded as f64 / total_bytes as f64 * 100.0).min(99.0) as f32
            } else {
                0.0
            };

            let _ = monitor_app.emit(
                "embedding-download-progress",
                EmbeddingDownloadProgress {
                    downloaded_bytes: downloaded,
                    total_bytes,
                    percentage,
                    status: "downloading".to_string(),
                },
            );

            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    });

    // Run the actual download in a blocking thread
    let download_cache_dir = cache_dir.clone();
    let download_model_name = model_name.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut options = TextInitOptions::new(model_variant).with_show_download_progress(true);
        options = options.with_cache_dir(download_cache_dir.clone());

        match TextEmbedding::try_new(options) {
            Ok(_embedding) => {
                tracing::info!(model = %download_model_name, "Embedding model downloaded successfully");
                EmbeddingDownloadResult {
                    success: true,
                    model_path: download_cache_dir.display().to_string(),
                    error: None,
                }
            }
            Err(e) => {
                tracing::error!(model = %download_model_name, error = %e, "Failed to download embedding model");
                EmbeddingDownloadResult {
                    success: false,
                    model_path: String::new(),
                    error: Some(format!("{}", e)),
                }
            }
        }
    })
    .await
    .map_err(|e| format!("Task join error: {}", e))?;

    // Stop the monitoring task
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = monitor.await;

    // Emit final progress event
    let final_status = if result.success { "complete" } else { "error" };
    let final_downloaded = get_dir_size(&model_cache_dir).saturating_sub(initial_size);
    let _ = app_handle.emit(
        "embedding-download-progress",
        EmbeddingDownloadProgress {
            downloaded_bytes: if result.success {
                total_bytes
            } else {
                final_downloaded
            },
            total_bytes,
            percentage: if result.success {
                100.0
            } else if total_bytes > 0 {
                (final_downloaded as f64 / total_bytes as f64 * 100.0) as f32
            } else {
                0.0
            },
            status: final_status.to_string(),
        },
    );

    Ok(result)
}

/// Result of testing an HTTP embedding endpoint.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingTestResult {
    pub success: bool,
    pub dimensions: Option<u32>,
    pub latency_ms: u64,
    pub error: Option<String>,
}

/// Test an HTTP embedding endpoint by sending a test request.
///
/// Sends an OpenAI-compatible embeddings request with input "hello test"
/// and returns the response dimensions and latency.
#[tauri::command]
pub async fn test_embedding_endpoint(
    url: String,
    model: String,
    api_key: Option<String>,
) -> Result<EmbeddingTestResult, String> {
    let start = std::time::Instant::now();

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| format!("Failed to create HTTP client: {}", e))?;

    // Build OpenAI-compatible request
    let body = serde_json::json!({
        "input": "hello test",
        "model": model,
    });

    let mut request = client.post(&url).json(&body);
    if let Some(ref key) = api_key {
        if !key.is_empty() {
            request = request.header("Authorization", format!("Bearer {}", key));
        }
    }

    let resp = request.send().await;
    let latency_ms = start.elapsed().as_millis() as u64;

    match resp {
        Ok(response) => {
            if !response.status().is_success() {
                let status = response.status().as_u16();
                let body = response.text().await.unwrap_or_default();
                return Ok(EmbeddingTestResult {
                    success: false,
                    dimensions: None,
                    latency_ms,
                    error: Some(format!(
                        "HTTP {}: {}",
                        status,
                        body.chars().take(200).collect::<String>()
                    )),
                });
            }

            // Parse response to extract dimensions
            match response.json::<serde_json::Value>().await {
                Ok(json) => {
                    // OpenAI format: { data: [{ embedding: [0.1, 0.2, ...] }] }
                    let dimensions = json["data"]
                        .as_array()
                        .and_then(|arr| arr.first())
                        .and_then(|item| item["embedding"].as_array())
                        .map(|emb| emb.len() as u32);

                    Ok(EmbeddingTestResult {
                        success: true,
                        dimensions,
                        latency_ms,
                        error: None,
                    })
                }
                Err(e) => Ok(EmbeddingTestResult {
                    success: false,
                    dimensions: None,
                    latency_ms,
                    error: Some(format!("Invalid JSON response: {}", e)),
                }),
            }
        }
        Err(e) => Ok(EmbeddingTestResult {
            success: false,
            dimensions: None,
            latency_ms,
            error: Some(format!("Connection failed: {}", e)),
        }),
    }
}

/// Simple timestamp without pulling in chrono.
fn chrono_now() -> String {
    // Use std::time for a basic ISO-ish timestamp
    let now = std::time::SystemTime::now();
    let duration = now
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = duration.as_secs();

    // Basic formatting: days since epoch → approximate date
    // For a proper date we'd need chrono, but this is good enough for a comment
    format!("unix:{}", secs)
}

#[cfg(test)]
mod remote_mcp_tests {
    use super::*;

    #[test]
    fn the_wizard_uses_the_selected_http_interface_for_its_default_callback() {
        for (address, expected) in [
            ("127.0.0.1", "http://localhost:7600"),
            ("0.0.0.0", "http://localhost:7600"),
            ("::1", "http://localhost:7600"),
            ("0:0:0:0:0:0:0:1", "http://localhost:7600"),
            ("::", "http://localhost:7600"),
            ("192.0.2.17", "http://192.0.2.17:7600"),
            ("2001:db8::17", "http://[2001:db8::17]:7600"),
            ("::ffff:192.0.2.17", "http://[::ffff:c000:211]:7600"),
        ] {
            let desktop = build_desktop_section(Some(true), Some(address), None).unwrap();
            assert_eq!(
                configured_frontend_url("", desktop.as_ref(), 7600).unwrap(),
                expected
            );
            assert_eq!(
                configured_frontend_url(" https://po.example/ ", desktop.as_ref(), 7600).unwrap(),
                "https://po.example"
            );
        }
        assert_eq!(
            configured_frontend_url("", None, 7600).unwrap(),
            "http://localhost:7600"
        );
        assert_eq!(
            configured_frontend_url("", None, 80).unwrap(),
            "http://localhost"
        );
    }

    #[test]
    fn reconfigure_keeps_the_desktop_exposure_unless_the_wizard_changes_it() {
        use project_orchestrator::DesktopYamlConfig;
        // First launch / pre-existing config without the section: nothing written ⇒ OFF.
        assert_eq!(build_desktop_section(None, None, None).unwrap(), None);
        assert_eq!(
            build_desktop_section(None, None, Some(&DesktopYamlConfig::default())).unwrap(),
            None
        );
        // A persisted choice survives a reconfigure that does not mention it.
        let on = DesktopYamlConfig {
            http_enabled: true,
            http_bind_addr: "192.168.1.20".into(),
        };
        assert_eq!(
            build_desktop_section(None, None, Some(&on)).unwrap(),
            Some(on.clone())
        );
        // Turning it off keeps the chosen interface for next time.
        let off = build_desktop_section(Some(false), None, Some(&on))
            .unwrap()
            .unwrap();
        assert!(!off.http_enabled);
        assert_eq!(off.http_bind_addr, "192.168.1.20");
        // On with no address: loopback is proposed, never a wildcard.
        let fresh = build_desktop_section(Some(true), Some("  "), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            fresh.http_listen().unwrap(),
            Some("127.0.0.1".parse().unwrap())
        );
        // IPv6 is accepted, a host name is refused.
        let v6 = build_desktop_section(Some(true), Some(" ::1 "), None)
            .unwrap()
            .unwrap();
        assert_eq!(v6.http_bind_addr, "::1");
        let err = build_desktop_section(Some(true), Some("my-mac.local"), None).unwrap_err();
        assert!(err.contains("desktop.http_bind_addr"), "{err}");
    }

    /// The config file the wizard writes reads back into the backend config, and
    /// secrets that look like numbers or booleans stay strings.
    #[test]
    fn the_written_config_reads_back_with_its_secrets_intact() {
        let yaml = YamlOutput {
            setup_completed: false,
            infra_mode: "docker".into(),
            server: ServerSection {
                port: DEFAULT_DESKTOP_PORT,
                bind_addr: Some("127.0.0.1".into()),
                workspace_path: ".".into(),
                serve_frontend: false,
                frontend_path: "./dist".into(),
                public_url: None,
            },
            neo4j: Neo4jSection {
                uri: "bolt://localhost:7687".into(),
                user: "neo4j".into(),
                password: "0123456789".into(),
            },
            meilisearch: MeilisearchSection {
                url: "http://localhost:7700".into(),
                key: "true".into(),
            },
            nats: None,
            chat: None,
            embeddings: None,
            auth: None,
            remote_mcp: build_remote_mcp_section(false, None),
            desktop: Some(project_orchestrator::DesktopYamlConfig {
                http_enabled: true,
                http_bind_addr: "::1".into(),
            }),
        };
        let written = project_orchestrator::yaml::to_string(&yaml).unwrap();
        let read: project_orchestrator::YamlConfig =
            project_orchestrator::yaml::from_str(&written).unwrap();
        assert!(!read.setup_completed);
        // The serve bind and the desktop exposure read back as written.
        assert_eq!(read.server.bind_addr, "127.0.0.1");
        assert_eq!(
            read.desktop.http_listen().unwrap(),
            Some("::1".parse().unwrap())
        );
        assert_eq!(read.infra_mode.as_deref(), Some("docker"));
        assert_eq!(read.server.port, DEFAULT_DESKTOP_PORT);
        assert_eq!(read.neo4j.password, "0123456789");
        assert_eq!(read.meilisearch.key, "true");
        // And the desktop's own untyped reads see the same file.
        let tree = project_orchestrator::yaml::value_from_str(&written).unwrap();
        assert_eq!(tree["infra_mode"].as_str(), Some("docker"));
        assert_eq!(tree["neo4j"]["password"].as_str(), Some("0123456789"));
    }

    /// Serializing the wizard's RemoteMcpSection must deserialize cleanly into
    /// the backend RemoteMcpConfig — proves the emitted keys align with the
    /// struct that gates the routes.
    fn roundtrip(section: &RemoteMcpSection) -> project_orchestrator::RemoteMcpConfig {
        let yaml = project_orchestrator::yaml::to_string(section).unwrap();
        project_orchestrator::yaml::from_str(&yaml).unwrap()
    }

    #[test]
    fn enabled_section_seeds_claude_origins_and_loopback() {
        let section = build_remote_mcp_section(true, None);
        assert!(section.enabled);
        assert_eq!(section.bind_addr, "127.0.0.1");
        assert!(section
            .origin_allowlist
            .contains(&"https://claude.ai".to_string()));
        assert!(section
            .origin_allowlist
            .contains(&"https://claude.com".to_string()));

        let cfg = roundtrip(&section);
        assert!(cfg.enabled);
        assert_eq!(cfg.bind_addr, "127.0.0.1");
        assert!(cfg
            .origin_allowlist
            .contains(&"https://claude.ai".to_string()));
        assert!(cfg
            .origin_allowlist
            .contains(&"https://claude.com".to_string()));
    }

    #[test]
    fn disabled_by_default() {
        let section = build_remote_mcp_section(false, None);
        assert!(!section.enabled);
        // Origins are still seeded (harmless while disabled) and bind stays loopback.
        assert_eq!(section.bind_addr, "127.0.0.1");
        assert!(!roundtrip(&section).enabled);
    }

    #[test]
    fn reconfigure_preserves_existing_and_unions_origins() {
        let existing = project_orchestrator::RemoteMcpConfig {
            enabled: true,
            bind_addr: "100.64.0.1".to_string(), // tailnet interface set by operator
            session_ttl_secs: 1800,
            rate_limit: project_orchestrator::RemoteMcpRateLimit {
                window_secs: 30,
                max_requests: 42,
            },
            origin_allowlist: vec!["https://custom.example".to_string()],
        };
        let section = build_remote_mcp_section(true, Some(&existing));
        // Operator values preserved.
        assert_eq!(section.bind_addr, "100.64.0.1");
        assert_eq!(section.session_ttl_secs, 1800);
        assert_eq!(section.rate_limit.max_requests, 42);
        // Custom origin kept AND Claude origins added (union, no dup).
        assert!(section
            .origin_allowlist
            .contains(&"https://custom.example".to_string()));
        assert!(section
            .origin_allowlist
            .contains(&"https://claude.ai".to_string()));
        let claude_count = section
            .origin_allowlist
            .iter()
            .filter(|o| *o == "https://claude.ai")
            .count();
        assert_eq!(claude_count, 1, "no duplicate claude.ai origin");
    }

    /// A legacy config.yaml with no remote_mcp section deserializes into the
    /// backend YamlConfig with remote MCP disabled — this is exactly the value
    /// read_config surfaces (yaml.remote_mcp.enabled), so upgrades pre-fill the
    /// wizard as "disabled" with no parse error and no config loss.
    #[test]
    fn legacy_config_without_section_reads_as_disabled() {
        let legacy = r#"
setup_completed: true
server:
  port: 6600
neo4j:
  uri: "bolt://localhost:7687"
  user: "neo4j"
  password: "secret-kept"
meilisearch:
  url: "http://localhost:7700"
  key: "meili-kept"
"#;
        let yaml: project_orchestrator::YamlConfig =
            project_orchestrator::yaml::from_str(legacy).unwrap();
        assert!(!yaml.remote_mcp.enabled);
        // Pre-existing secrets are untouched by the (absent) remote MCP section.
        assert_eq!(yaml.neo4j.password, "secret-kept");
        assert_eq!(yaml.meilisearch.key, "meili-kept");
    }

    #[test]
    fn exposure_requires_https_public_url_when_enabled() {
        // Disabled: any public_url is fine.
        assert!(validate_remote_mcp_exposure(false, "").is_ok());
        // Enabled + valid https: ok.
        assert!(validate_remote_mcp_exposure(true, "https://po.example.com").is_ok());
        // Enabled + empty or non-https: rejected.
        assert!(validate_remote_mcp_exposure(true, "").is_err());
        assert!(validate_remote_mcp_exposure(true, "http://po.example.com").is_err());
        assert!(validate_remote_mcp_exposure(true, "po.example.com").is_err());
    }
}

// ---------------------------------------------------------------------------
// Build without ONNX Runtime (macOS legacy): the model is never local, so the wizard must see
// "not available" and an explicit reason, not a missing command.
// ---------------------------------------------------------------------------

/// Without `local-embeddings` there is no local model: report it as absent.
#[cfg(not(feature = "local-embeddings"))]
#[tauri::command]
pub fn check_embedding_model(model_name: String) -> Result<EmbeddingModelStatus, String> {
    Ok(EmbeddingModelStatus {
        available: false,
        cache_path: None,
        estimated_size_mb: estimated_model_size(&model_name),
    })
}

/// Without `local-embeddings` nothing can be downloaded: answer with a failure the wizard can display.
#[cfg(not(feature = "local-embeddings"))]
#[tauri::command]
pub async fn download_embedding_model(
    _app_handle: tauri::AppHandle,
    _model_name: String,
) -> Result<EmbeddingDownloadResult, String> {
    Ok(EmbeddingDownloadResult {
        success: false,
        model_path: String::new(),
        error: Some(
            "Local embeddings are not available in this build (macOS 10.15-13.3). \
             Use an HTTP embedding provider (Ollama, OpenAI, ...) instead."
                .to_string(),
        ),
    })
}

#[cfg(test)]
mod chat_provider_tests {
    use super::*;

    /// What the wizard sends, with the chat fields under test.
    fn wizard(provider: Option<&str>, model: &str, cli_path: &str) -> SetupConfig {
        serde_json::from_value(serde_json::json!({
            "infraMode": "docker",
            "neo4jUri": "bolt://localhost:7687",
            "neo4jUser": "neo4j",
            "neo4jPassword": "",
            "meilisearchUrl": "http://localhost:7700",
            "meilisearchKey": "",
            "serverPort": DEFAULT_DESKTOP_PORT,
            "authMode": "none",
            "rootEmail": "",
            "rootPassword": "",
            "oidcDiscoveryUrl": "",
            "oidcClientId": "",
            "oidcClientSecret": "",
            "chatModel": model,
            "chatMaxSessions": 3,
            "chatProcessPath": "/usr/bin:/bin",
            "chatClaudeCliPath": cli_path,
            "chatProvider": provider,
            "chatAutoUpdateCli": true,
        }))
        .unwrap()
    }

    /// The section as the backend reads it back from the written file.
    fn written_and_read(section: &ChatSection) -> project_orchestrator::ChatYamlConfig {
        let yaml = project_orchestrator::yaml::to_string(section).unwrap();
        project_orchestrator::yaml::from_str(&yaml).unwrap()
    }

    /// Another provider than Claude Code: the file carries nothing that needs
    /// the Claude CLI (no model, no CLI path, no CLI auto-update), even when the
    /// wizard still holds leftovers of a Claude Code choice, and the backend
    /// reads it back.
    #[test]
    fn another_provider_writes_nothing_that_needs_the_claude_cli() {
        let section = build_chat_section(&wizard(
            Some("none"),
            "claude-sonnet-5",
            "/opt/homebrew/bin/claude",
        ));
        let read = written_and_read(&section);
        assert_eq!(read.provider.as_deref(), Some("none"));
        assert_eq!(read.default_model, None);
        assert_eq!(read.claude_cli_path, None);
        assert_eq!(read.auto_update_cli, Some(false));
        // What is not about Claude Code is kept.
        assert_eq!(read.max_sessions, Some(3));
        assert_eq!(read.process_path.as_deref(), Some("/usr/bin:/bin"));
    }

    /// Claude Code, chosen or implied by a wizard that predates the choice,
    /// keeps its model, CLI path and CLI auto-update as before.
    #[test]
    fn claude_code_keeps_its_model_and_cli() {
        for provider in [Some("claude-code"), None] {
            let section = build_chat_section(&wizard(
                provider,
                "claude-sonnet-5",
                " /opt/homebrew/bin/claude ",
            ));
            let read = written_and_read(&section);
            assert_eq!(read.provider.as_deref(), provider);
            assert_eq!(read.default_model.as_deref(), Some("claude-sonnet-5"));
            assert_eq!(
                read.claude_cli_path.as_deref(),
                Some("/opt/homebrew/bin/claude")
            );
            assert_eq!(read.auto_update_cli, Some(true));
        }
    }

    /// An empty CLI path means "auto-detect": nothing is written for it.
    #[test]
    fn an_empty_cli_path_is_not_written() {
        let section = build_chat_section(&wizard(Some("claude-code"), "claude-sonnet-5", "  "));
        assert_eq!(written_and_read(&section).claude_cli_path, None);
    }
}

#[cfg(test)]
mod claude_cli_optional_tests {
    use super::claude_cli_optional;

    /// The splash shows a missing CLI as a warning only when Claude Code is the
    /// configured provider (explicitly, or by a config that predates the choice).
    #[test]
    fn the_cli_matters_only_for_claude_code() {
        assert!(
            claude_cli_optional(false, None),
            "no config yet: the wizard decides"
        );
        assert!(claude_cli_optional(true, Some("none")));
        assert!(claude_cli_optional(true, Some(" None ")));
        assert!(!claude_cli_optional(true, Some("claude-code")));
        assert!(
            !claude_cli_optional(true, None),
            "a config without a provider is Claude Code"
        );
    }
}
