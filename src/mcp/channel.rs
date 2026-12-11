//! Private-channel transport between the packaged `mcp_server` stdio process and
//! the engine, for the desktop native mode (no HTTP listener).
//!
//! ## Security model (why this is NOT a raw HTTP proxy)
//! A Unix socket in a `0700` directory only excludes OTHER users: any process
//! running as the same user (another agent's tool, a shell) could connect. So the
//! peer is never handed a route+method+headers proxy. The channel carries the
//! **MCP JSON-RPC protocol** (newline-delimited), and the ENGINE runs the real
//! [`crate::mcp::server::McpServer`] / [`crate::mcp::handlers::ToolHandler`] over
//! it. The peer can therefore only do what an MCP client can: `initialize`,
//! `tools/list`, `tools/call` — never arbitrary REST.
//!
//! The first line of every connection is a handshake credential. The engine
//! validates it (short-lived, session- and profile-bound) through the injected
//! `validator` before serving; the derived [`ToolProfile`] is the session's gate.
//! This holds in auth OFF too, where the bootstrap mints its own credential.
//!
//! ## Bounds
//! - frame: `MAX_LINE` bytes per JSON-RPC line (a longer line is refused);
//! - connections: `MAX_CONNECTIONS` concurrent (`Semaphore`, overflow refused);
//! - time: `HANDSHAKE_TIMEOUT` to present the credential, `IDLE_TIMEOUT` between
//!   messages. A closed, idle or over-limit peer drops its connection (cleanup).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::auth::tool_profile::{ToolProfile, TOOL_PROFILE_ENV};
use crate::mcp::router_client::RouterClient;
use crate::mcp::server::McpServer;
use anyhow::{anyhow, Context, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
#[allow(unused_imports)]
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::sync::Semaphore;

/// Validates a channel handshake credential and returns the session's tool
/// profile (`None` refuses the connection). The bootstrap supplies it.
/// The engine's validated view of a channel session, returned by the bootstrap
/// validator. It carries the canonical session link and the auth/vault means the
/// engine wants [`RouterClient`] to present — none of which the peer can forge.
/// This is the coordination type with the bootstrap (`8acd2cf3` `ChannelCaps`).
#[derive(Clone)]
pub struct ChannelCaps {
    /// The session's tool profile (the gate; ReadOnly in auth OFF included).
    pub tool_profile: ToolProfile,
    /// Canonical session id → `X-Session-Id`, so tool calls link to the session
    /// even in auth OFF (no token to derive it from).
    pub session_id: Option<String>,
    /// Bearer the engine presents to its router (`None` = anonymous / no auth).
    pub auth_token: Option<String>,
    /// Dedicated vault token, used only by `vault_call` (a channel never sets the
    /// env token the HTTP client used to read).
    pub vault_token: Option<String>,
}

impl ChannelCaps {
    /// Caps carrying only a profile (convenience for tests / no-session embeds).
    pub fn for_profile(tool_profile: ToolProfile) -> Self {
        Self {
            tool_profile,
            session_id: None,
            auth_token: None,
            vault_token: None,
        }
    }
}

pub type ChannelValidator = Arc<dyn Fn(&str) -> Option<ChannelCaps> + Send + Sync>;

/// Env var naming the private channel the engine serves.
pub const CHANNEL_ENV: &str = "PO_MCP_CHANNEL";
/// Handshake credential (the session token; the engine names it `PO_AUTH_TOKEN`).
pub const HANDSHAKE_TOKEN_ENV: &str = "PO_AUTH_TOKEN";

/// JSON-RPC method a peer uses to replace the credential of an OPEN connection
/// (#1398, lot 3). The native channel has no `401` to answer: renewal is
/// announced here, before any tool call is served, and the connection keeps
/// going instead of being dropped when the previous token leaves its window.
pub const RENEW_METHOD: &str = "auth/renew";

/// The credential a `renew` line carries, and the JSON-RPC id to answer with.
fn renew_request(line: &str) -> Option<(serde_json::Value, String)> {
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    if value.get("method")?.as_str()? != RENEW_METHOD {
        return None;
    }
    let token = value
        .get("params")?
        .get("token")?
        .as_str()?
        .trim()
        .to_string();
    if token.is_empty() {
        return None;
    }
    Some((
        value.get("id").cloned().unwrap_or(serde_json::Value::Null),
        token,
    ))
}

/// Largest accepted JSON-RPC line, in bytes (a longer line refuses the peer).
pub const MAX_LINE: usize = 1024 * 1024;
/// Concurrent private-channel connections the engine will serve.
pub const MAX_CONNECTIONS: usize = 16;
/// Time the peer has to present its handshake credential.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Max silence between two JSON-RPC messages before the connection is dropped.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

// ── Bounded line reader (frame bound) ────────────────────────────────────────

/// Read one newline-terminated line, refusing a line longer than `max`.
/// Returns `Ok(None)` on EOF at a line boundary.
async fn read_line_bounded<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max: usize,
) -> std::io::Result<Option<String>> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            // The bound must hold on the TOTAL, not only on newline-less chunks:
            // a line whose newline arrives after the cap is over-limit too.
            if buf.len() > max {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "json-rpc line exceeds the channel frame bound",
                ));
            }
            return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
        }
        buf.extend_from_slice(available);
        let n = available.len();
        reader.consume(n);
        if buf.len() > max {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "json-rpc line exceeds the channel frame bound",
            ));
        }
    }
}

// ── Engine side: serve the real McpServer over the channel ────────────────────

/// The engine's private-channel server. It owns the in-process router and the
/// handshake validator; it never proxies arbitrary HTTP.
pub struct ChannelServer {
    router: axum::Router,
    validator: ChannelValidator,
}

impl ChannelServer {
    /// `validator(token) -> Some(profile)` accepts the handshake and yields the
    /// session's tool profile; `None` refuses the connection. The bootstrap
    /// supplies it (JWT verify in auth ON, a per-run credential in auth OFF).
    pub fn new(
        router: axum::Router,
        validator: impl Fn(&str) -> Option<ChannelCaps> + Send + Sync + 'static,
    ) -> Self {
        Self {
            router,
            validator: Arc::new(validator),
        }
    }

    /// Accept-loop with a hard concurrency cap; overflow peers are refused.
    #[cfg(unix)]
    pub async fn serve(self, listener: tokio::net::UnixListener) -> Result<()> {
        let permits = Arc::new(Semaphore::new(MAX_CONNECTIONS));
        loop {
            let (stream, _) = listener.accept().await.context("accept channel")?;
            let permit = match permits.clone().try_acquire_owned() {
                Ok(p) => p,
                Err(_) => {
                    tracing::warn!("private channel at capacity; refusing a connection");
                    drop(stream);
                    continue;
                }
            };
            let router = self.router.clone();
            let validator = self.validator.clone();
            tokio::spawn(async move {
                let _permit = permit; // released when the connection ends
                if let Err(e) = serve_connection(stream, router, validator).await {
                    tracing::warn!("private channel connection ended: {e}");
                }
            });
        }
    }
}

/// Handshake, then run the real `McpServer` over the connection's JSON-RPC.
#[cfg(unix)]
async fn serve_connection(
    stream: tokio::net::UnixStream,
    router: axum::Router,
    validator: ChannelValidator,
) -> Result<()> {
    let (read_half, mut writer) = stream.into_split();
    let mut reader = tokio::io::BufReader::new(read_half);

    // Handshake: a single bounded line carrying the credential.
    let token =
        match tokio::time::timeout(HANDSHAKE_TIMEOUT, read_line_bounded(&mut reader, MAX_LINE))
            .await
        {
            Ok(Ok(Some(line))) => line.trim().to_string(),
            Ok(Ok(None)) | Ok(Err(_)) | Err(_) => {
                return Err(anyhow!("channel handshake missing or malformed"));
            }
        };
    let mut token = token;
    let mut caps = validator(&token).ok_or_else(|| anyhow!("channel handshake rejected"))?;

    // The engine runs the SAME McpServer/ToolHandler as the stdio binary, but
    // its transport is the in-process router (no listener), scoped to the
    // ENGINE-derived caps: profile, canonical session link, auth/vault means.
    let transport = RouterClient::new(router.clone(), caps.auth_token.clone())
        .with_profile(caps.tool_profile)
        .with_session_id(caps.session_id.clone())
        .with_vault_token(caps.vault_token.clone());
    // The connection's downstream credential, replaceable in place: rebuilding
    // the MCP server to change it would drop the protocol's init state.
    let token_handle = transport.token_handle();
    let mut server = McpServer::new(transport);

    loop {
        // Revocation on an ALREADY-OPEN connection: a session closed under a
        // live pipe must stop being served before the next message.
        if validator(&token).is_none() {
            tracing::info!("private channel capability no longer valid; closing");
            break;
        }
        let line = match tokio::time::timeout(
            IDLE_TIMEOUT,
            read_line_bounded(&mut reader, MAX_LINE),
        )
        .await
        {
            Ok(Ok(Some(line))) => line,
            _ => break, // EOF, idle timeout or frame error → drop the connection
        };
        if line.is_empty() {
            continue;
        }
        // A RENEWAL names a new credential for THIS connection (#1398, lot 3).
        // Handled before anything is served, and refused — closing — when it
        // names another session or another profile: a credential replaces, it
        // never grants nor reshapes.
        if let Some((id, fresh)) = renew_request(&line) {
            // Same session, SAME profile: a credential replaces another, it never
            // changes what the connection is allowed to do. Anything else closes.
            let accepted = validator(&fresh).filter(|next| {
                next.session_id == caps.session_id && next.tool_profile == caps.tool_profile
            });
            match accepted {
                Some(next) => {
                    *token_handle.write().unwrap_or_else(|e| e.into_inner()) =
                        next.auth_token.clone();
                    token = fresh;
                    caps = next;
                    let resp = serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "renewed": true },
                    });
                    let json =
                        serde_json::to_string(&resp).context("serialize renewal response")?;
                    writer
                        .write_all(json.as_bytes())
                        .await
                        .context("write renewal response")?;
                    writer.write_all(b"\n").await.context("write frame end")?;
                    writer.flush().await.context("flush renewal response")?;
                }
                None => {
                    tracing::warn!(
                        "private channel renewal refused (another session or a wider profile); closing"
                    );
                    break;
                }
            }
            continue;
        }
        // Re-validate BEFORE serving: a revoked capability, OR an effective profile
        // that changed on the open connection (bootstrap aligns Trust), must not
        // serve this call under the old scope. Close so the client reconnects.
        match validator(&token) {
            None => {
                tracing::info!("private channel capability no longer valid; closing");
                break;
            }
            Some(caps_now) if caps_now.tool_profile != caps.tool_profile => {
                tracing::info!(
                    "private channel profile changed {:?} -> {:?}; closing to re-scope",
                    caps.tool_profile,
                    caps_now.tool_profile
                );
                break;
            }
            Some(_) => {}
        }
        if let Some(resp) = server.handle_message(&line).await {
            let json = serde_json::to_string(&resp).context("serialize json-rpc response")?;
            writer
                .write_all(json.as_bytes())
                .await
                .context("write channel response")?;
            writer.write_all(b"\n").await.context("write frame end")?;
            writer.flush().await.context("flush channel response")?;
        }
    }
    Ok(())
}

// ── Client side: the packaged stdio binary relays MCP JSON-RPC ────────────────

/// What the native channel presents when the token file holds a credential it has not
/// presented yet: `(the JSON-RPC line, the fresh token)`. `None` when the file is missing,
/// blank, or still carries what was already presented — a channel never re-presents the
/// same credential (#1398, lot 3).
///
/// Extracted from the relay loop so the decision is TESTED: the loop itself owns stdin and
/// stdout of the process, which no test can hand it.
#[cfg(unix)]
fn renewal_line(path: &std::path::Path, presented: &str) -> Option<(String, String)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let fresh = raw.trim();
    if fresh.is_empty() || fresh == presented {
        return None;
    }
    let line = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 0,
        "method": RENEW_METHOD,
        "params": { "token": fresh },
    })
    .to_string();
    Some((line, fresh.to_string()))
}

/// Relay process stdin/stdout ↔ the engine's JSON-RPC channel. The binary does
/// NOT interpret tools: the engine runs the `McpServer`. The first line sent is
/// the handshake credential.
#[cfg(unix)]
pub async fn relay(endpoint: String, token: String) -> Result<()> {
    let stream = tokio::net::UnixStream::connect(&endpoint)
        .await
        .with_context(|| format!("connect to private channel {endpoint}"))?;
    let (read_half, mut chan_w) = stream.into_split();
    chan_w
        .write_all(format!("{token}\n").as_bytes())
        .await
        .context("write channel handshake")?;
    chan_w.flush().await.context("flush channel handshake")?;

    let mut chan_r = tokio::io::BufReader::new(read_half);
    let mut stdin = tokio::io::BufReader::new(tokio::io::stdin());
    let mut stdout = tokio::io::stdout();

    // Renewal pickup (#1398, lot 3): the same file the HTTP client re-reads on a
    // 401. The native channel has no 401 to answer, so the fresh credential is
    // PRESENTED on the open connection — before the previous one leaves its
    // grace window — and the server swaps it in place.
    let token_file = std::env::var("PO_TOKEN_FILE")
        .ok()
        .filter(|p| !p.is_empty());
    let mut presented = token.clone();

    // Two directions, run together; the first to close ends the relay.
    let to_channel = async {
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(30));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                line = read_line_bounded(&mut stdin, MAX_LINE) => {
                    let Some(line) = line? else { break };
                    chan_w.write_all(line.as_bytes()).await?;
                    chan_w.write_all(b"\n").await?;
                    chan_w.flush().await?;
                }
                _ = ticker.tick() => {
                    let Some(path) = token_file.as_deref() else { continue };
                    let Some((line, fresh)) =
                        renewal_line(std::path::Path::new(path), &presented)
                    else {
                        continue;
                    };
                    chan_w.write_all(line.as_bytes()).await?;
                    chan_w.write_all(b"\n").await?;
                    chan_w.flush().await?;
                    presented = fresh;
                }
            }
        }
        Ok::<(), std::io::Error>(())
    };
    let to_stdout = async {
        while let Some(line) = read_line_bounded(&mut chan_r, MAX_LINE).await? {
            stdout.write_all(line.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    };
    tokio::select! {
        r = to_channel => r,
        r = to_stdout => r,
    }
    .context("channel relay failed")?;
    Ok(())
}

// ── Engine-side endpoint helpers (bootstrap wiring) ──────────────────────────

/// Prepare a `0700` directory and return the socket path inside it.
#[cfg(unix)]
pub fn prepare_endpoint(dir: &std::path::Path) -> Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).context("create channel dir")?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
        .context("chmod 0700 channel dir")?;
    let sock = dir.join("po-mcp.sock");
    let _ = std::fs::remove_file(&sock); // stale from a previous run
    Ok(sock)
}

/// Bind the private-channel listener.
#[cfg(unix)]
pub fn bind(sock: &std::path::Path) -> Result<tokio::net::UnixListener> {
    tokio::net::UnixListener::bind(sock).context("bind private channel socket")
}

/// The common MCP env a child `mcp_server` needs to reach the engine over the
/// private channel — shared by Claude and Nexus wiring. Sets `PO_MCP_CHANNEL`
/// and the handshake token (never `PO_SERVER_URL`: no HTTP fallback in OFF),
/// plus session, vault token and the per-session tool profile.
pub fn po_mcp_env(
    channel_path: &std::path::Path,
    handshake_token: &str,
    session_id: Option<&str>,
    vault_token: Option<&str>,
    tool_profile: Option<&str>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert(
        CHANNEL_ENV.to_string(),
        channel_path.to_string_lossy().into_owned(),
    );
    env.insert(HANDSHAKE_TOKEN_ENV.to_string(), handshake_token.to_string());
    if let Some(s) = session_id.filter(|s| !s.is_empty()) {
        env.insert("PO_SESSION_ID".to_string(), s.to_string());
    }
    if let Some(v) = vault_token.filter(|s| !s.is_empty()) {
        env.insert("PO_VAULT_TOKEN".to_string(), v.to_string());
    }
    if let Some(p) = tool_profile {
        env.insert(TOOL_PROFILE_ENV.to_string(), p.to_string());
    }
    env
}

/// Read the channel endpoint and handshake token from the child's env.
#[cfg(unix)]
pub fn endpoint_from_env() -> Option<(String, String)> {
    let endpoint = std::env::var(CHANNEL_ENV).ok()?;
    let token = std::env::var(HANDSHAKE_TOKEN_ENV).unwrap_or_default();
    Some((endpoint, token))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

// ── Windows: local named pipe (same JSON-RPC protocol) ───────────────────────
//
// A named pipe is LOCAL by construction: we only ever open `\\.\pipe\...`, never
// `\\<host>\pipe\...`, so a remote peer has no path in (remote refusal).
//
// SECURITY (review): the server reserves the FIRST instance
// (`first_pipe_instance(true)`) so another process cannot squat the name before
// us. Access control must name the recette (acceptance-test) user EXPLICITLY, not
// rely on the default DACL: tokio's `ServerOptions` exposes no security
// descriptor, so an explicit SDDL (e.g. grant the recette SID, deny Everyone)
// requires `CreateNamedPipeW` + `SECURITY_ATTRIBUTES` through `windows-sys`, which
// is not a dependency of this crate. LIMIT: this path is parse-checked only — not
// compiled nor run on this host (no Windows target), and the desktop bootstrap
// still DISABLES the pipe on Windows.
#[cfg(windows)]
pub type ChannelListener = String;

#[cfg(windows)]
pub fn prepare_endpoint(_dir: &std::path::Path) -> Result<ChannelListener> {
    Ok(format!("\\\\.\\pipe\\po-mcp-{}", std::process::id()))
}

#[cfg(windows)]
pub fn bind(name: &str) -> Result<ChannelListener> {
    if !name.starts_with("\\\\.\\pipe\\") {
        anyhow::bail!("private channel must be a local named pipe (\\\\.\\pipe\\...), got {name}");
    }
    Ok(name.to_string())
}

#[cfg(windows)]
impl ChannelServer {
    pub async fn serve(self, pipe_name: ChannelListener) -> Result<()> {
        use tokio::net::windows::named_pipe::ServerOptions;
        let permits = Arc::new(Semaphore::new(MAX_CONNECTIONS));
        let mut first = true;
        loop {
            let mut opts = ServerOptions::new();
            // Explicit remote refusal at the handle level (belt-and-suspenders with
            // the local-only \\.\pipe\ name).
            opts.reject_remote_clients(true);
            if first {
                opts.first_pipe_instance(true);
                first = false;
            }
            let server = opts.create(&pipe_name).context("create named pipe")?;
            server
                .connect()
                .await
                .context("named pipe client connect")?;
            let permit = match permits.clone().try_acquire_owned() {
                Ok(p) => p,
                Err(_) => {
                    drop(server);
                    continue;
                }
            };
            let router = self.router.clone();
            let validator = self.validator.clone();
            tokio::spawn(async move {
                let _permit = permit;
                if let Err(e) = serve_connection_pipe(server, router, validator).await {
                    tracing::warn!("private channel connection ended: {e}");
                }
            });
        }
    }
}

#[cfg(windows)]
async fn serve_connection_pipe(
    server: tokio::net::windows::named_pipe::NamedPipeServer,
    router: axum::Router,
    validator: ChannelValidator,
) -> Result<()> {
    let (read_half, mut writer) = tokio::io::split(server);
    let mut reader = tokio::io::BufReader::new(read_half);
    let token =
        match tokio::time::timeout(HANDSHAKE_TIMEOUT, read_line_bounded(&mut reader, MAX_LINE))
            .await
        {
            Ok(Ok(Some(line))) => line.trim().to_string(),
            _ => return Err(anyhow!("channel handshake missing or malformed")),
        };
    let caps = validator(&token).ok_or_else(|| anyhow!("channel handshake rejected"))?;
    let transport = RouterClient::new(router, caps.auth_token.clone())
        .with_profile(caps.tool_profile)
        .with_session_id(caps.session_id.clone())
        .with_vault_token(caps.vault_token.clone());
    let mut handler = McpServer::new(transport);
    loop {
        if validator(&token).is_none() {
            tracing::info!("private channel capability no longer valid; closing");
            break;
        }
        let line = match tokio::time::timeout(
            IDLE_TIMEOUT,
            read_line_bounded(&mut reader, MAX_LINE),
        )
        .await
        {
            Ok(Ok(Some(line))) => line,
            _ => break,
        };
        if line.is_empty() {
            continue;
        }
        match validator(&token) {
            None => {
                tracing::info!("private channel capability no longer valid; closing");
                break;
            }
            Some(caps_now) if caps_now.tool_profile != caps.tool_profile => {
                tracing::info!(
                    "private channel profile changed {:?} -> {:?}; closing to re-scope",
                    caps.tool_profile,
                    caps_now.tool_profile
                );
                break;
            }
            Some(_) => {}
        }
        if let Some(resp) = handler.handle_message(&line).await {
            let json = serde_json::to_string(&resp).context("serialize json-rpc response")?;
            writer
                .write_all(json.as_bytes())
                .await
                .context("write channel response")?;
            writer.write_all(b"\n").await.context("write frame end")?;
            writer.flush().await.context("flush channel response")?;
        }
    }
    Ok(())
}

#[cfg(windows)]
pub async fn relay(endpoint: ChannelListener, token: String) -> Result<()> {
    use tokio::net::windows::named_pipe::ClientOptions;
    let client = ClientOptions::new()
        .open(&endpoint)
        .with_context(|| format!("open private channel pipe {endpoint}"))?;
    let (read_half, mut chan_w) = tokio::io::split(client);
    chan_w
        .write_all(format!("{token}\n").as_bytes())
        .await
        .context("write channel handshake")?;
    chan_w.flush().await.context("flush channel handshake")?;
    let mut chan_r = tokio::io::BufReader::new(read_half);
    let mut stdin = tokio::io::BufReader::new(tokio::io::stdin());
    let mut stdout = tokio::io::stdout();
    let to_channel = async {
        while let Some(line) = read_line_bounded(&mut stdin, MAX_LINE).await? {
            chan_w.write_all(line.as_bytes()).await?;
            chan_w.write_all(b"\n").await?;
            chan_w.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    };
    let to_stdout = async {
        while let Some(line) = read_line_bounded(&mut chan_r, MAX_LINE).await? {
            stdout.write_all(line.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    };
    tokio::select! {
        r = to_channel => r,
        r = to_stdout => r,
    }
    .context("channel relay failed")?;
    Ok(())
}

#[cfg(windows)]
pub fn endpoint_from_env() -> Option<(ChannelListener, String)> {
    let endpoint = std::env::var(CHANNEL_ENV).ok()?;
    let token = std::env::var(HANDSHAKE_TOKEN_ENV).unwrap_or_default();
    Some((endpoint, token))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::test_helpers::{router_with_auth, test_bearer_token};
    use serde_json::Value;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    async fn roundtrip<R, W>(r: &mut R, w: &mut W, msg: &str) -> Value
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        w.write_all(msg.as_bytes()).await.unwrap();
        w.write_all(b"\n").await.unwrap();
        w.flush().await.unwrap();
        let mut line = String::new();
        r.read_line(&mut line).await.unwrap();
        serde_json::from_str(&line).unwrap()
    }

    async fn spawn_engine(profile: ToolProfile) -> (PathBuf, String, Arc<AtomicBool>) {
        let dir = tempfile::tempdir().unwrap();
        let keep = dir.path().to_path_buf();
        std::mem::forget(dir); // keep the 0700 dir alive for the test
        let sock = prepare_endpoint(&keep).unwrap();
        let listener = bind(&sock).unwrap();
        let router = router_with_auth(Arc::new(MockGraphStore::new())).await;
        let token = test_bearer_token()
            .strip_prefix("Bearer ")
            .unwrap()
            .to_string();
        let expect = token.clone();
        let caps_token = token.clone();
        let revoked = Arc::new(AtomicBool::new(false));
        let rev = revoked.clone();
        let server = ChannelServer::new(router, move |t: &str| {
            if rev.load(Ordering::SeqCst) {
                return None;
            }
            (t == expect).then(|| ChannelCaps {
                tool_profile: profile,
                session_id: None,
                auth_token: Some(caps_token.clone()),
                vault_token: None,
            })
        });
        tokio::spawn(async move {
            let _ = server.serve(listener).await;
        });
        (sock, token, revoked)
    }

    /// An engine whose validator knows an explicit set of handshake credentials,
    /// each with its session and profile — what a renewal test needs (several
    /// valid tokens for the same session, or for another one).
    async fn spawn_engine_tokens(
        tokens: Vec<(&'static str, Option<&'static str>, ToolProfile)>,
    ) -> PathBuf {
        let dir = tempfile::tempdir().unwrap();
        let keep = dir.path().to_path_buf();
        std::mem::forget(dir);
        let sock = prepare_endpoint(&keep).unwrap();
        let listener = bind(&sock).unwrap();
        let router = router_with_auth(Arc::new(MockGraphStore::new())).await;
        let bearer = test_bearer_token()
            .strip_prefix("Bearer ")
            .unwrap()
            .to_string();
        let known: Vec<(String, Option<String>, ToolProfile)> = tokens
            .into_iter()
            .map(|(name, session, profile)| {
                (name.to_string(), session.map(str::to_string), profile)
            })
            .collect();
        let server = ChannelServer::new(router, move |candidate: &str| {
            known
                .iter()
                .find(|(name, _, _)| name == candidate)
                .map(|(_, session, profile)| ChannelCaps {
                    tool_profile: *profile,
                    session_id: session.clone(),
                    auth_token: Some(bearer.clone()),
                    vault_token: None,
                })
        });
        tokio::spawn(async move {
            let _ = server.serve(listener).await;
        });
        sock
    }

    async fn handshake(
        sock: &std::path::Path,
        token: &str,
    ) -> (
        BufReader<tokio::net::unix::OwnedReadHalf>,
        tokio::net::unix::OwnedWriteHalf,
    ) {
        let stream = tokio::net::UnixStream::connect(sock).await.unwrap();
        let (r, mut w) = stream.into_split();
        w.write_all(format!("{token}\n").as_bytes()).await.unwrap();
        w.flush().await.unwrap();
        (BufReader::new(r), w)
    }

    #[tokio::test]
    async fn engine_serves_the_mcp_server_over_the_channel() {
        let (sock, token, _rev) = spawn_engine(ToolProfile::Full).await;
        let (mut reader, mut w) = handshake(&sock, &token).await;
        let init = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#).await;
        assert_eq!(init["result"]["serverInfo"]["name"], "project-orchestrator");
        let list = roundtrip(
            &mut reader,
            &mut w,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        )
        .await;
        assert!(list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "project"));
        let got = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"project","arguments":{"action":"list"}}}"#).await;
        let text = got["result"]["content"][0]["text"]
            .as_str()
            .expect("project list response text");
        let page: Value = crate::yaml::from_str(text).expect("structured project list");
        assert_eq!(page["total"], 0);
        assert_eq!(page["items"], serde_json::json!([]));
    }

    #[tokio::test]
    async fn readonly_profile_refuses_a_write_over_the_channel() {
        let (sock, token, _rev) = spawn_engine(ToolProfile::ReadOnly).await;
        let (mut reader, mut w) = handshake(&sock, &token).await;
        let _ = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#).await;
        let refused = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project","arguments":{"action":"create","name":"x"}}}"#).await;
        let text = refused["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        assert!(
            text.contains("tool_not_in_profile"),
            "read-only must refuse a write: {text}"
        );
    }

    #[tokio::test]
    async fn revocation_closes_an_open_connection() {
        let (sock, token, revoked) = spawn_engine(ToolProfile::Full).await;
        let (mut reader, mut w) = handshake(&sock, &token).await;
        let init = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#).await;
        assert_eq!(init["result"]["serverInfo"]["name"], "project-orchestrator");
        // Revoke the capability while the connection is OPEN.
        revoked.store(true, Ordering::SeqCst);
        // The next message must NOT be served: the engine closes the connection.
        w.write_all(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project","arguments":{"action":"list"}}}"#.as_bytes()).await.unwrap();
        w.write_all(b"\n").await.unwrap();
        w.flush().await.unwrap();
        let mut line = String::new();
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            reader.read_line(&mut line),
        )
        .await
        .expect("engine must respond or close within 5s")
        .unwrap();
        assert_eq!(
            n, 0,
            "a revoked capability must close an open connection, got {line:?}"
        );
    }

    /// #1398, lot 3 : ce que le canal PRÉSENTE quand le fichier de jeton a changé — la
    /// décision du relais, testée sur un fichier réel. Un fichier absent, vide ou inchangé
    /// ne présente rien : le canal ne rejoue jamais le même credential.
    #[test]
    fn a_renewal_is_presented_only_when_the_token_file_holds_something_new() {
        let dir = std::env::temp_dir().join(format!("po-channel-renew-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("token");

        // Fichier absent : rien à présenter.
        assert!(renewal_line(&path, "t1").is_none());

        // Fichier blanc : rien non plus.
        std::fs::write(&path, "  \n").unwrap();
        assert!(renewal_line(&path, "t1").is_none());

        // Même credential que celui déjà présenté : on ne le rejoue pas.
        std::fs::write(&path, "t1\n").unwrap();
        assert!(renewal_line(&path, "t1").is_none());

        // Credential neuf : la ligne porte la méthode de renouvellement et le jeton.
        std::fs::write(&path, "t2\n").unwrap();
        let (line, fresh) = renewal_line(&path, "t1").expect("a fresh credential is presented");
        assert_eq!(fresh, "t2");
        let parsed: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["method"], RENEW_METHOD);
        assert_eq!(parsed["params"]["token"], "t2");
        assert_eq!(parsed["id"], 0);

        // Le même jeton une fois présenté ne l'est plus.
        assert!(renewal_line(&path, &fresh).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Un renouvellement sans jeton n'est pas un renouvellement : la demande est ignorée
    /// plutôt que d'écraser la capacité par du vide.
    #[test]
    fn a_renewal_without_a_token_is_ignored() {
        assert!(
            renew_request(r#"{"jsonrpc":"2.0","id":1,"method":"auth/renew","params":{}}"#)
                .is_none()
        );
        assert!(
            renew_request(
                r#"{"jsonrpc":"2.0","id":1,"method":"auth/renew","params":{"token":"   "}}"#
            )
            .is_none(),
            "a blank token is not a credential"
        );
        let (id, token) = renew_request(
            r#"{"jsonrpc":"2.0","id":7,"method":"auth/renew","params":{"token":" s1-new "}}"#,
        )
        .expect("a named token is a renewal");
        assert_eq!(id, 7);
        assert_eq!(token, "s1-new", "the token is trimmed");
    }

    /// #1398, lot 3 : the native channel has no 401 to answer, so a renewed
    /// credential is PRESENTED on the open connection and swapped in place — the
    /// connection keeps serving instead of being dropped when the previous
    /// token leaves its grace window.
    #[tokio::test]
    async fn a_renewal_replaces_the_credential_of_an_open_connection() {
        let sock = spawn_engine_tokens(vec![
            ("s1-old", Some("s1"), ToolProfile::Full),
            ("s1-new", Some("s1"), ToolProfile::Full),
        ])
        .await;
        let (mut reader, mut w) = handshake(&sock, "s1-old").await;
        let _ = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#).await;

        let renewed = roundtrip(
            &mut reader,
            &mut w,
            r#"{"jsonrpc":"2.0","id":9,"method":"auth/renew","params":{"token":"s1-new"}}"#,
        )
        .await;
        assert_eq!(renewed["result"]["renewed"], true, "got {renewed}");

        // The SAME connection still serves, now under the new credential.
        let got = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"project","arguments":{"action":"list"}}}"#).await;
        let text = got["result"]["content"][0]["text"]
            .as_str()
            .expect("project list response text");
        let page: Value = crate::yaml::from_str(text).expect("structured project list");
        assert_eq!(page["total"], 0);
    }

    /// A credential REPLACES, it never grants: a renewal naming another session
    /// is refused and the connection closes.
    #[tokio::test]
    async fn a_renewal_naming_another_session_is_refused() {
        let sock = spawn_engine_tokens(vec![
            ("s1-old", Some("s1"), ToolProfile::Full),
            ("s2-new", Some("s2"), ToolProfile::Full),
        ])
        .await;
        let (mut reader, mut w) = handshake(&sock, "s1-old").await;
        let _ = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#).await;

        w.write_all(
            r#"{"jsonrpc":"2.0","id":9,"method":"auth/renew","params":{"token":"s2-new"}}"#
                .as_bytes(),
        )
        .await
        .unwrap();
        w.write_all(b"\n").await.unwrap();
        w.flush().await.unwrap();

        let mut line = String::new();
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            reader.read_line(&mut line),
        )
        .await
        .expect("engine must close within 5s")
        .unwrap();
        assert_eq!(
            n, 0,
            "another session's credential must close, got {line:?}"
        );
    }

    /// ...and neither does it widen: a renewal asking for a broader profile than
    /// the connection holds is refused.
    #[tokio::test]
    async fn a_renewal_that_widens_the_profile_is_refused() {
        let sock = spawn_engine_tokens(vec![
            ("s1-old", Some("s1"), ToolProfile::ReadOnly),
            ("s1-wider", Some("s1"), ToolProfile::Full),
        ])
        .await;
        let (mut reader, mut w) = handshake(&sock, "s1-old").await;
        let _ = roundtrip(&mut reader, &mut w, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#).await;

        w.write_all(
            r#"{"jsonrpc":"2.0","id":9,"method":"auth/renew","params":{"token":"s1-wider"}}"#
                .as_bytes(),
        )
        .await
        .unwrap();
        w.write_all(b"\n").await.unwrap();
        w.flush().await.unwrap();

        let mut line = String::new();
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            reader.read_line(&mut line),
        )
        .await
        .expect("engine must close within 5s")
        .unwrap();
        assert_eq!(n, 0, "a widening renewal must close, got {line:?}");
    }

    #[tokio::test]
    async fn bad_handshake_is_refused() {
        let (sock, _t, _rev) = spawn_engine(ToolProfile::Full).await;
        let stream = tokio::net::UnixStream::connect(&sock).await.unwrap();
        let (r, mut w) = stream.into_split();
        let mut reader = BufReader::new(r);
        w.write_all(b"wrong-token\n").await.unwrap();
        w.flush().await.unwrap();
        let mut line = String::new();
        let n = reader.read_line(&mut line).await.unwrap();
        assert_eq!(n, 0, "engine must close on a bad handshake, got {line:?}");
    }

    #[tokio::test]
    async fn an_open_channel_closes_when_its_profile_changes() {
        let (server, peer) = tokio::net::UnixStream::pair().unwrap();
        let restricted = Arc::new(AtomicBool::new(false));
        let current = restricted.clone();
        let validate: ChannelValidator = Arc::new(move |token| {
            (token == "session-token").then(|| {
                let profile = if current.load(Ordering::SeqCst) {
                    ToolProfile::ReadOnly
                } else {
                    ToolProfile::Full
                };
                ChannelCaps::for_profile(profile)
            })
        });
        let connection = tokio::spawn(serve_connection(server, axum::Router::new(), validate));
        let (r, mut writer) = peer.into_split();
        let mut reader = BufReader::new(r);
        // A blank frame after authentication should leave the connection usable.
        writer.write_all(b"session-token\n\n").await.unwrap();
        let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let reply = tokio::time::timeout(
            Duration::from_secs(5),
            roundtrip(&mut reader, &mut writer, ping),
        )
        .await
        .unwrap();
        assert_eq!(reply["id"], 1);

        restricted.store(true, Ordering::SeqCst);
        writer.write_all(ping.as_bytes()).await.unwrap();
        writer.write_all(b"\n").await.unwrap();
        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut line))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(n, 0, "a stale channel must close before responding");
        connection.await.unwrap().unwrap();
    }

    #[test]
    fn a_child_environment_keeps_its_channel_and_vault_credentials_separate() {
        let endpoint = std::path::Path::new("test/po-mcp.sock");
        let env = po_mcp_env(
            endpoint,
            "handshake-token",
            Some("session-id"),
            Some("vault-token"),
            Some(ToolProfile::ReadOnly.name()),
        );
        assert_eq!(env[CHANNEL_ENV], "test/po-mcp.sock");
        assert_eq!(env[HANDSHAKE_TOKEN_ENV], "handshake-token");
        assert_eq!(env["PO_SESSION_ID"], "session-id");
        assert_eq!(env["PO_VAULT_TOKEN"], "vault-token");
        assert_eq!(env[TOOL_PROFILE_ENV], ToolProfile::ReadOnly.name());
        assert!(!env.contains_key("PO_SERVER_URL"));

        let env = po_mcp_env(endpoint, "handshake-token", Some(""), Some(""), None);
        assert_eq!(env.len(), 2);
    }

    #[tokio::test]
    async fn framing_refuses_oversize_line_even_ending_in_newline() {
        // The newline branch must honour the TOTAL bound, not only newline-less
        // chunks: a line whose newline arrives after the cap is over-limit.
        let (mut a, b) = tokio::io::duplex(64);
        let mut b = BufReader::new(b);
        let writer = async {
            let _ = a.write_all(&vec![b'x'; MAX_LINE]).await;
            let _ = a.write_all(b"yy\n").await;
        };
        let reader = async { read_line_bounded(&mut b, MAX_LINE).await };
        let (_, r) = tokio::join!(writer, reader);
        assert!(
            r.is_err(),
            "a line ending in newline must still respect the bound"
        );
    }

    #[tokio::test]
    async fn framing_refuses_oversize_lines() {
        let (mut a, b) = tokio::io::duplex(64);
        let mut b = BufReader::new(b);
        let writer = async {
            let _ = a.write_all(&vec![b'x'; MAX_LINE + 16]).await;
        };
        let reader = async { read_line_bounded(&mut b, MAX_LINE).await };
        let (_, r) = tokio::join!(writer, reader);
        assert!(r.is_err());
    }
}
