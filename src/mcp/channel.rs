//! Private-channel transport between the packaged `mcp_server` stdio process and
//! the engine, for the desktop native mode (no HTTP listener).
//!
//! The MCP transport (agent ↔ `mcp_server`) stays stdio. What changes is the
//! BACKEND hop: instead of an HTTP loopback to the engine, the `mcp_server`
//! process connects to a local IPC socket the engine serves, and forwards each
//! tool request there. The engine dispatches it to its in-process axum router
//! via `tower::ServiceExt::oneshot` — same handlers, same middleware (auth,
//! tool profile, audit, quotas), and **no TCP listener**.
//!
//! Wire format: length-prefixed (u32 big-endian) JSON frames.
//! - request  = `{ method, path, headers, body? }`
//! - response = `{ status, body? }`
//!
//! ### Endpoint
//! - **Unix** (macOS/Linux): a Unix-domain socket in a `0700` directory
//!   (created by the engine, path passed to the child via `PO_MCP_CHANNEL`).
//! - **Windows**: a local named pipe with explicit access — see the `[windows]`
//!   notes in [`ChannelEndpoint`]; not compiled here (the proof runs on Unix).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::transport::ToolTransport;
use crate::auth::tool_profile::{ToolProfile, READ_ONLY, TOOL_PROFILE_ENV};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use axum::body::Body;
use axum::http::{header, Method, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Env var naming the private channel the engine serves.
pub const CHANNEL_ENV: &str = "PO_MCP_CHANNEL";

/// One tool request, as framed on the private channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelRequest {
    pub method: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

/// One tool response, as framed on the private channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelResponse {
    pub status: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

// ── Framing (generic over any AsyncRead/AsyncWrite: socket, pipe, in-memory) ──

async fn write_frame<W: AsyncWrite + Unpin>(w: &mut W, bytes: &[u8]) -> std::io::Result<()> {
    w.write_all(&(bytes.len() as u32).to_be_bytes()).await?;
    w.write_all(bytes).await?;
    w.flush().await
}

async fn read_frame<R: AsyncRead + Unpin>(r: &mut R) -> std::io::Result<Option<Vec<u8>>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_be_bytes(len) as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).await?;
    Ok(Some(buf))
}

// ── Request building shared by the client and the server ──────────────────────

fn build_headers(
    auth_token: Option<&str>,
    session_id: Option<&str>,
    if_match: Option<u64>,
    has_body: bool,
) -> BTreeMap<String, String> {
    let mut headers = BTreeMap::new();
    if let Some(t) = auth_token {
        headers.insert(
            header::AUTHORIZATION.as_str().to_string(),
            format!("Bearer {t}"),
        );
    }
    if let Some(sid) = session_id {
        headers.insert("x-session-id".to_string(), sid.to_string());
    }
    if let Some(v) = if_match {
        headers.insert(header::IF_MATCH.as_str().to_string(), format!("\"{v}\""));
    }
    if has_body {
        headers.insert(
            header::CONTENT_TYPE.as_str().to_string(),
            "application/json".to_string(),
        );
    }
    headers
}

/// Turn a [`ChannelResponse`] into the `Result<Value>` a transport returns,
/// mirroring the HTTP client's success/error contract (204/empty → Null/success,
/// non-2xx → error carrying the status and a body excerpt).
fn response_to_value(method: &str, path: &str, resp: ChannelResponse) -> Result<Value> {
    let status = StatusCode::from_u16(resp.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    if status.is_success() {
        if status == StatusCode::NO_CONTENT {
            return Ok(Value::Null);
        }
        return Ok(resp
            .body
            .unwrap_or_else(|| serde_json::json!({ "success": true })));
    }
    let text = resp
        .body
        .map(|v| v.to_string())
        .unwrap_or_else(|| "<no body>".to_string());
    let excerpt: String = text.chars().take(500).collect();
    Err(anyhow!(
        "{} {} returned {} — {}",
        method,
        path,
        status.as_u16(),
        excerpt
    ))
}

// ── Client (used by the mcp_server binary) ────────────────────────────────────

/// Transport that forwards tool calls to the engine over the private channel.
#[cfg(unix)]
pub struct ChannelClient {
    endpoint: std::path::PathBuf,
    auth_token: Option<String>,
    session_id: Option<String>,
    vault_token: Option<String>,
    tool_profile: ToolProfile,
    conn: tokio::sync::Mutex<Option<tokio::net::UnixStream>>,
}

#[cfg(unix)]
impl ChannelClient {
    /// Build from the session environment the engine injected (via `po_mcp_env`).
    /// Returns `None` when `PO_MCP_CHANNEL` is unset (the HTTP path applies).
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var_os(CHANNEL_ENV).map(std::path::PathBuf::from)?;
        let auth_token = std::env::var("PO_AUTH_TOKEN")
            .ok()
            .filter(|s| !s.is_empty());
        let session_id = std::env::var("PO_SESSION_ID")
            .ok()
            .filter(|s| !s.is_empty());
        let vault_token = std::env::var("PO_VAULT_TOKEN")
            .ok()
            .filter(|s| !s.is_empty());
        // Per-session profile: the engine injects it into THIS session's env
        // (po_mcp_env), it is not the engine's global env. ReadOnly must win.
        let tool_profile = match std::env::var(TOOL_PROFILE_ENV) {
            Ok(v) if v == READ_ONLY => ToolProfile::ReadOnly,
            _ => match auth_token.as_deref() {
                Some(t) => ToolProfile::from_unverified_token(t),
                None => ToolProfile::Full,
            },
        };
        Some(Self {
            endpoint,
            auth_token,
            session_id,
            vault_token,
            tool_profile,
            conn: tokio::sync::Mutex::new(None),
        })
    }

    /// Build a client for `endpoint` with the given session token and profile.
    /// Used by embeds/tests that already know the profile; `from_env` is the
    /// packaged-binary constructor.
    pub fn new(
        endpoint: std::path::PathBuf,
        auth_token: Option<String>,
        tool_profile: ToolProfile,
    ) -> Self {
        Self {
            endpoint,
            auth_token,
            session_id: None,
            vault_token: None,
            tool_profile,
            conn: tokio::sync::Mutex::new(None),
        }
    }

    /// Bind the `X-Session-Id` header.
    pub fn with_session_id(mut self, session_id: Option<String>) -> Self {
        self.session_id = session_id;
        self
    }

    /// Bind the vault token used by [`ToolTransport::vault_call`].
    pub fn with_vault_token(mut self, vault_token: Option<String>) -> Self {
        self.vault_token = vault_token;
        self
    }

    async fn exchange(&self, req: ChannelRequest) -> Result<ChannelResponse> {
        let mut guard = self.conn.lock().await;
        if guard.is_none() {
            let stream = tokio::net::UnixStream::connect(&self.endpoint)
                .await
                .with_context(|| {
                    format!("connect to private channel {}", self.endpoint.display())
                })?;
            *guard = Some(stream);
        }
        let stream = guard.as_mut().expect("connected above");
        let bytes = serde_json::to_vec(&req).context("serialize channel request")?;
        write_frame(stream, &bytes)
            .await
            .context("write channel frame")?;
        let frame = read_frame(stream)
            .await
            .context("read channel frame")?
            .ok_or_else(|| anyhow!("private channel closed before the response"))?;
        let resp: ChannelResponse =
            serde_json::from_slice(&frame).context("parse channel response")?;
        Ok(resp)
    }

    async fn dispatch(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
        if_match: Option<u64>,
        vault: bool,
    ) -> Result<Value> {
        let token: Option<&str> = if vault {
            Some(self.vault_token.as_deref().ok_or_else(|| {
                anyhow!(
                    "No vault access here: PO_VAULT_TOKEN is set only for Project \
                     Orchestrator chat sessions (with auth enabled)."
                )
            })?)
        } else {
            self.auth_token.as_deref()
        };
        let req = ChannelRequest {
            method: method.as_str().to_string(),
            path: path.to_string(),
            headers: build_headers(token, self.session_id.as_deref(), if_match, body.is_some()),
            body,
        };
        let resp = self.exchange(req).await?;
        response_to_value(method.as_str(), path, resp)
    }
}

#[cfg(unix)]
#[async_trait]
impl ToolTransport for ChannelClient {
    async fn get(&self, path: &str) -> Result<Value> {
        self.dispatch(Method::GET, path, None, None, false).await
    }
    async fn get_with_query(&self, path: &str, query: &[(String, String)]) -> Result<Value> {
        let qs = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(query.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .finish();
        let uri = if qs.is_empty() {
            path.to_string()
        } else {
            format!("{path}?{qs}")
        };
        self.dispatch(Method::GET, &uri, None, None, false).await
    }
    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::POST, path, Some(body.clone()), None, false)
            .await
    }
    async fn put(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::PUT, path, Some(body.clone()), None, false)
            .await
    }
    async fn patch(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::PATCH, path, Some(body.clone()), None, false)
            .await
    }
    async fn delete(&self, path: &str) -> Result<Value> {
        self.dispatch(Method::DELETE, path, None, None, false).await
    }
    async fn delete_with_body(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::DELETE, path, Some(body.clone()), None, false)
            .await
    }
    async fn send_if_match(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        if_match: Option<u64>,
    ) -> Result<Value> {
        let m = Method::from_bytes(method.as_str().as_bytes()).expect("valid HTTP method");
        self.dispatch(m, path, body.cloned(), if_match, false).await
    }
    async fn vault_call(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value> {
        let m = Method::from_bytes(method.as_str().as_bytes()).expect("valid HTTP method");
        self.dispatch(m, path, body.cloned(), None, true).await
    }
    fn tool_profile(&self) -> ToolProfile {
        self.tool_profile
    }
}

// ── Server (served by the engine, over its in-process router) ─────────────────

/// Serve the engine's router over one accepted private-channel connection.
///
/// Each framed request becomes a synthetic `http::Request`, dispatched to the
/// router via `oneshot` — so the SAME handlers and middleware run, with no TCP
/// listener. Returns when the peer closes the connection.
#[cfg(unix)]
pub async fn serve_connection(stream: tokio::net::UnixStream, router: axum::Router) -> Result<()> {
    let (mut reader, mut writer) = stream.into_split();
    while let Some(frame) = read_frame(&mut reader)
        .await
        .context("read channel frame")?
    {
        let req: ChannelRequest = match serde_json::from_slice(&frame) {
            Ok(r) => r,
            Err(e) => {
                let resp = ChannelResponse {
                    status: StatusCode::BAD_REQUEST.as_u16(),
                    body: Some(serde_json::json!({ "error": format!("bad frame: {e}") })),
                };
                let bytes = serde_json::to_vec(&resp)?;
                write_frame(&mut writer, &bytes).await.ok();
                continue;
            }
        };
        let resp = dispatch_to_router(router.clone(), req).await;
        let bytes = serde_json::to_vec(&resp).context("serialize channel response")?;
        write_frame(&mut writer, &bytes)
            .await
            .context("write channel frame")?;
    }
    Ok(())
}

#[cfg(unix)]
async fn dispatch_to_router(router: axum::Router, req: ChannelRequest) -> ChannelResponse {
    let method = match Method::from_bytes(req.method.as_bytes()) {
        Ok(m) => m,
        Err(e) => {
            return ChannelResponse {
                status: StatusCode::BAD_REQUEST.as_u16(),
                body: Some(serde_json::json!({ "error": format!("bad method: {e}") })),
            }
        }
    };
    let mut builder = axum::http::Request::builder()
        .method(method)
        .uri(req.path.as_str());
    for (k, v) in &req.headers {
        builder = builder.header(k.as_str(), v.as_str());
    }
    let body = match req.body {
        Some(v) => Body::from(serde_json::to_vec(&v).unwrap_or_default()),
        None => Body::empty(),
    };
    let http_req = match builder.body(body) {
        Ok(r) => r,
        Err(e) => {
            return ChannelResponse {
                status: StatusCode::BAD_REQUEST.as_u16(),
                body: Some(serde_json::json!({ "error": format!("bad request: {e}") })),
            }
        }
    };
    use tower::ServiceExt;
    let resp = match router.oneshot(http_req).await {
        Ok(r) => r,
        Err(e) => {
            return ChannelResponse {
                status: StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                body: Some(serde_json::json!({ "error": format!("dispatch failed: {e}") })),
            }
        }
    };
    let status = resp.status().as_u16();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    let body = if bytes.is_empty() {
        None
    } else {
        serde_json::from_slice(&bytes).ok()
    };
    ChannelResponse { status, body }
}

// ── Engine-side helpers (bootstrap wiring) ───────────────────────────────────

/// Prepare a `0700` directory and return the socket path inside it (Unix).
#[cfg(unix)]
pub fn prepare_endpoint(dir: &std::path::Path) -> Result<std::path::PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).context("create channel dir")?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
        .context("chmod 0700 channel dir")?;
    let sock = dir.join("po-mcp.sock");
    let _ = std::fs::remove_file(&sock); // stale from a previous run
    Ok(sock)
}

/// Bind the private-channel Unix listener.
#[cfg(unix)]
pub fn bind(sock: &std::path::Path) -> Result<tokio::net::UnixListener> {
    tokio::net::UnixListener::bind(sock).context("bind private channel socket")
}

/// Serve the engine's router over the private channel (accept loop).
#[cfg(unix)]
pub async fn serve(listener: tokio::net::UnixListener, router: axum::Router) -> Result<()> {
    loop {
        let (stream, _) = listener.accept().await.context("accept channel")?;
        let router = router.clone();
        tokio::spawn(async move {
            if let Err(e) = serve_connection(stream, router).await {
                tracing::warn!("private channel connection ended: {e}");
            }
        });
    }
}

/// The common MCP env a child `mcp_server` needs to reach the engine over the
/// private channel — shared by Claude and Nexus wiring. Sets `PO_MCP_CHANNEL`
/// (never `PO_SERVER_URL`: no HTTP fallback in OFF) plus the per-session token,
/// id, vault token and tool profile.
pub fn po_mcp_env(
    channel_path: &std::path::Path,
    auth_token: Option<&str>,
    session_id: Option<&str>,
    vault_token: Option<&str>,
    tool_profile: Option<&str>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert(
        CHANNEL_ENV.to_string(),
        channel_path.to_string_lossy().into_owned(),
    );
    if let Some(t) = auth_token.filter(|s| !s.is_empty()) {
        env.insert("PO_AUTH_TOKEN".to_string(), t.to_string());
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Framing round-trips across an in-memory duplex — the transport beneath the
    /// socket, proven independent of any listener.
    #[tokio::test]
    async fn framing_round_trips_over_a_duplex() {
        let (mut a, mut b) = tokio::io::duplex(4096);
        let req = ChannelRequest {
            method: "GET".to_string(),
            path: "/api/projects".to_string(),
            headers: build_headers(Some("tok"), Some("sid"), Some(3), false),
            body: None,
        };
        let bytes = serde_json::to_vec(&req).unwrap();
        write_frame(&mut a, &bytes).await.unwrap();
        let frame = read_frame(&mut b).await.unwrap().expect("a frame");
        let got: ChannelRequest = serde_json::from_slice(&frame).unwrap();
        assert_eq!(got.method, "GET");
        assert_eq!(got.path, "/api/projects");
        assert_eq!(
            got.headers.get("authorization").map(String::as_str),
            Some("Bearer tok")
        );
        assert_eq!(
            got.headers.get("if-match").map(String::as_str),
            Some("\"3\"")
        );
    }

    /// Full path over a real Unix socket: ChannelClient -> ChannelServer ->
    /// authenticated router -> handler, with NO TCP listener anywhere.
    #[cfg(unix)]
    #[tokio::test]
    async fn client_reaches_the_authenticated_router_over_a_socket() {
        use crate::neo4j::mock::MockGraphStore;
        use crate::test_helpers::{router_with_auth, test_bearer_token};
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        let sock = prepare_endpoint(dir.path()).unwrap();
        let listener = bind(&sock).unwrap();
        let router = router_with_auth(Arc::new(MockGraphStore::new())).await;
        tokio::spawn(serve(listener, router));

        let token = test_bearer_token()
            .strip_prefix("Bearer ")
            .unwrap()
            .to_string();

        // Authenticated: a real tool call resolves through the router, socket-only.
        let authed = ChannelClient::new(sock.clone(), Some(token.clone()), ToolProfile::Full);
        let value = authed.get("/api/projects").await.expect("channel GET");
        assert_eq!(value["total"], 0);

        // Scope preserved: no token over the same channel is refused (401).
        let anon = ChannelClient::new(sock, None, ToolProfile::Full);
        let err = anon.get("/api/projects").await.unwrap_err();
        assert!(err.to_string().contains("401"), "expected 401, got: {err}");
    }

    /// 204 and empty-body responses keep the HTTP client's contract.
    #[test]
    fn response_to_value_matches_http_contract() {
        assert_eq!(
            response_to_value(
                "GET",
                "/x",
                ChannelResponse {
                    status: 204,
                    body: None
                }
            )
            .unwrap(),
            Value::Null
        );
        assert!(response_to_value(
            "POST",
            "/x",
            ChannelResponse {
                status: 401,
                body: Some(serde_json::json!({"error":"no"}))
            }
        )
        .is_err());
        assert_eq!(
            response_to_value(
                "GET",
                "/x",
                ChannelResponse {
                    status: 200,
                    body: Some(serde_json::json!({"n":1}))
                }
            )
            .unwrap(),
            serde_json::json!({"n":1})
        );
    }
}
