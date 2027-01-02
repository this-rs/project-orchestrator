//! HTTP client for MCP → REST API proxy
//!
//! Used in HTTP mode where the MCP server delegates tool calls to the REST API
//! instead of directly using the Orchestrator. The auth token (JWT session token)
//! is read from the `PO_AUTH_TOKEN` env var and injected as `Authorization: Bearer`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::transport::ToolTransport;
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use reqwest::{Client, Response, StatusCode};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tracing::{debug, warn};

/// HTTP client that proxies MCP tool calls to the REST API.
///
/// Created when `PO_SERVER_URL` is set, indicating the MCP server should
/// operate in HTTP wrapper mode instead of direct Orchestrator access.
#[derive(Clone)]
pub struct McpHttpClient {
    client: Client,
    base_url: String,
    /// Shared so a clone sees a renewal the other performed (one lock, one
    /// token): a 401 re-reads the file and updates every clone at once.
    auth_token: Arc<RwLock<Option<String>>>,
    /// `PO_TOKEN_FILE`, the file the server rewrites when it renews the token;
    /// re-read on a 401 and retried once (#1398, lot 2).
    token_file: Option<PathBuf>,
    /// Session ID injected by ChatManager via `PO_SESSION_ID` env var.
    /// Sent as `X-Session-Id` header on all requests to enable server-side
    /// auto-linking of chat sessions to tasks/plans.
    session_id: Option<String>,
}

impl McpHttpClient {
    /// Create a new HTTP client for the REST API.
    ///
    /// - `base_url`: REST server URL (e.g. `http://127.0.0.1:8080`)
    /// - `auth_token`: JWT session token from `PO_AUTH_TOKEN` env var (optional for no-auth mode)
    pub fn new(base_url: String, auth_token: Option<String>) -> Self {
        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .expect("Failed to build HTTP client");

        // Strip trailing slash for consistent URL joining
        let base_url = base_url.trim_end_matches('/').to_string();

        let token_file = std::env::var("PO_TOKEN_FILE")
            .ok()
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());

        Self {
            client,
            base_url,
            auth_token: Arc::new(RwLock::new(auth_token)),
            token_file,
            session_id: None,
        }
    }

    /// Test-only: point the client at a token file, as the server does via
    /// `PO_TOKEN_FILE`.
    #[cfg(test)]
    fn with_token_file(mut self, path: std::path::PathBuf) -> Self {
        self.token_file = Some(path);
        self
    }

    /// MCP tool profile of the session this client authenticates as, read from
    /// the session token (signed by the server; see [`crate::auth::tool_profile`]).
    /// No token = the full profile (no-auth mode, standalone use).
    pub fn tool_profile(&self) -> crate::auth::tool_profile::ToolProfile {
        use crate::auth::tool_profile::{ToolProfile, READ_ONLY, TOOL_PROFILE_ENV};
        // The harness also repeats a read-only session in the environment, for a
        // session that has no token (auth off). Read-only is narrower than any other
        // profile, so it wins whatever the token says.
        if std::env::var(TOOL_PROFILE_ENV).is_ok_and(|v| v == READ_ONLY) {
            return ToolProfile::ReadOnly;
        }
        let guard = self.auth_token.read().unwrap_or_else(|e| e.into_inner());
        match guard.as_deref() {
            Some(token) => ToolProfile::from_unverified_token(token),
            None => ToolProfile::Full,
        }
    }

    /// Create from environment variables.
    ///
    /// Returns `Some` if `PO_SERVER_URL` is set, `None` otherwise.
    /// This is the primary constructor used by `mcp_server` binary.
    ///
    /// Token resolution order:
    /// 1. `PO_AUTH_TOKEN` (explicit JWT, injected by ChatManager)
    /// 2. `PO_JWT_SECRET` (auto-generate JWT from shared secret)
    /// 3. No auth (open access / no-auth mode)
    pub fn from_env() -> Option<Self> {
        let base_url = std::env::var("PO_SERVER_URL").ok()?;
        let auth_token = Self::resolve_auth_token();
        let session_id = std::env::var("PO_SESSION_ID")
            .ok()
            .filter(|s| !s.is_empty());

        if auth_token.is_none() {
            warn!(
                "No auth token available — HTTP client will operate without authentication. \
                 Set PO_AUTH_TOKEN or PO_JWT_SECRET."
            );
        }

        debug!(
            "McpHttpClient initialized: base_url={}, auth={}, session_id={:?}",
            base_url,
            auth_token.is_some(),
            session_id.as_deref()
        );

        let mut client = Self::new(base_url, auth_token);
        client.session_id = session_id;
        Some(client)
    }

    /// Resolve auth token from environment.
    ///
    /// Priority: `PO_AUTH_TOKEN` (explicit) > `PO_JWT_SECRET` (auto-generate).
    fn resolve_auth_token() -> Option<String> {
        // 1. Explicit token (from ChatManager injection or manual config)
        if let Ok(token) = std::env::var("PO_AUTH_TOKEN") {
            if !token.is_empty() {
                debug!("Using explicit PO_AUTH_TOKEN");
                return Some(token);
            }
        }

        // 2. Auto-generate from jwt_secret (for standalone MCP usage via setup_claude)
        if let Ok(secret) = std::env::var("PO_JWT_SECRET") {
            if !secret.is_empty() {
                match crate::auth::jwt::encode_jwt(
                    crate::auth::jwt::ANONYMOUS_USER_ID,
                    "mcp-server@local",
                    "MCP Server",
                    &secret,
                    7 * 86400, // 7 days
                ) {
                    Ok(token) => {
                        debug!("Auto-generated auth token from PO_JWT_SECRET (7-day expiry)");
                        return Some(token);
                    }
                    Err(e) => {
                        warn!("Failed to generate token from PO_JWT_SECRET: {}", e);
                    }
                }
            }
        }

        None
    }

    /// GET request returning JSON.
    pub async fn get(&self, path: &str) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("GET {}", url);

        let req = self.client.get(&url);
        self.execute(req, "GET", &url).await
    }

    /// GET request with query parameters.
    pub async fn get_with_query(&self, path: &str, query: &[(String, String)]) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("GET {} ?{:?}", url, query);

        let req = self.client.get(&url).query(query);
        self.execute(req, "GET", &url).await
    }

    /// POST request with JSON body.
    pub async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("POST {}", url);

        let req = self.client.post(&url).json(body);
        self.execute(req, "POST", &url).await
    }

    /// PUT request with JSON body.
    pub async fn put(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("PUT {}", url);

        let req = self.client.put(&url).json(body);
        self.execute(req, "PUT", &url).await
    }

    /// PATCH request with JSON body.
    pub async fn patch(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("PATCH {}", url);

        let req = self.client.patch(&url).json(body);
        self.execute(req, "PATCH", &url).await
    }

    /// DELETE request.
    pub async fn delete(&self, path: &str) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("DELETE {}", url);

        let req = self.client.delete(&url);
        self.execute(req, "DELETE", &url).await
    }

    /// DELETE request with JSON body.
    pub async fn delete_with_body(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("DELETE {} (with body)", url);

        let req = self.client.delete(&url).json(body);
        self.execute(req, "DELETE", &url).await
    }

    /// A request with an optional JSON body and an optional `If-Match` header
    /// (optimistic concurrency of the anchors API: the `version` a previous
    /// answer carried).
    pub async fn send_if_match(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        if_match: Option<u64>,
    ) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        debug!("{} {} (If-Match: {:?})", method, url, if_match);

        let mut req = self.client.request(method.clone(), &url);
        if let Some(b) = body {
            req = req.json(b);
        }
        if let Some(v) = if_match {
            req = req.header(reqwest::header::IF_MATCH, format!("\"{v}\""));
        }

        self.execute(req, method.as_str(), &url).await
    }

    // ── Helpers ──────────────────────────────────────────────────────────

    /// Inject Authorization: Bearer header and X-Session-Id header if available, and say that the tools are asking.
    fn inject_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let req = req.header(crate::chat::envelope::THROUGH_TOOLS_HEADER, "true");
        let req = {
            let guard = self.auth_token.read().unwrap_or_else(|e| e.into_inner());
            match guard.as_deref() {
                Some(token) => req.bearer_auth(token.to_string()),
                None => req,
            }
        };
        match &self.session_id {
            Some(sid) => req.header("X-Session-Id", sid),
            None => req,
        }
    }

    /// Re-read the session token from `PO_TOKEN_FILE` and adopt it if it
    /// changed. Returns whether it changed (so the caller retries the 401 once).
    fn refresh_token_from_file(&self) -> bool {
        let Some(path) = self.token_file.as_deref() else {
            return false;
        };
        let Ok(raw) = std::fs::read_to_string(path) else {
            return false;
        };
        let fresh = raw.trim().to_string();
        if fresh.is_empty() {
            return false;
        }
        let mut guard = self.auth_token.write().unwrap_or_else(|e| e.into_inner());
        if guard.as_deref() == Some(fresh.as_str()) {
            return false;
        }
        *guard = Some(fresh);
        true
    }

    /// Send, and on a 401 re-read the token file once (the server may have
    /// renewed it) and retry exactly once. The child cannot renew by itself: a
    /// dead token is only ever rescued by the server's rewrite (#1398, lot 2).
    async fn execute(
        &self,
        req: reqwest::RequestBuilder,
        method: &str,
        url: &str,
    ) -> Result<Value> {
        let retry_template = req.try_clone();
        let resp = self
            .inject_auth(req)
            .send()
            .await
            .context("HTTP request failed")?;
        if resp.status() == StatusCode::UNAUTHORIZED {
            if let Some(template) = retry_template {
                if self.refresh_token_from_file() {
                    let retry = self.inject_auth(template);
                    let resp = retry.send().await.context("HTTP retry failed")?;
                    return self.handle_response(resp, method, url).await;
                }
            }
        }
        self.handle_response(resp, method, url).await
    }

    /// Call a vault agent route. These accept only the session's vault token
    /// (`PO_VAULT_TOKEN`), never the MCP session token.
    pub async fn vault_call(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value> {
        let token = std::env::var("PO_VAULT_TOKEN").ok().filter(|t| !t.is_empty()).ok_or_else(|| {
            anyhow::anyhow!(
                "No vault access here: PO_VAULT_TOKEN is set only for Project Orchestrator chat sessions (with auth enabled)."
            )
        })?;
        let url = format!("{}{}", self.base_url, path);
        let mut req = self.client.request(method.clone(), &url).bearer_auth(token);
        if let Some(b) = body {
            req = req.json(b);
        }
        let resp = req.send().await.context("HTTP vault request failed")?;
        self.handle_response(resp, method.as_str(), &url).await
    }

    /// Process HTTP response: check status, parse JSON, provide context on errors.
    async fn handle_response(&self, resp: Response, method: &str, url: &str) -> Result<Value> {
        let status = resp.status();

        if status.is_success() {
            // 204 No Content → return null
            if status == StatusCode::NO_CONTENT {
                return Ok(Value::Null);
            }

            let body = resp.text().await.context("Failed to read response body")?;

            // Empty body → return a generic success
            if body.is_empty() {
                return Ok(serde_json::json!({ "success": true }));
            }

            serde_json::from_str(&body).context("Failed to parse JSON response")
        } else {
            let body = resp
                .text()
                .await
                .unwrap_or_else(|_| "<unreadable body>".to_string());

            // Truncate body for error messages (avoid flooding logs with huge HTML errors)
            let body_excerpt = if body.chars().count() > 500 {
                let truncated: String = body.chars().take(500).collect();
                format!("{truncated}...")
            } else {
                body
            };

            Err(anyhow!(
                "{} {} returned {} — {}",
                method,
                url,
                status.as_u16(),
                body_excerpt
            ))
        }
    }
}

#[async_trait]
impl ToolTransport for McpHttpClient {
    async fn get(&self, path: &str) -> Result<Value> {
        McpHttpClient::get(self, path).await
    }
    async fn get_with_query(&self, path: &str, query: &[(String, String)]) -> Result<Value> {
        McpHttpClient::get_with_query(self, path, query).await
    }
    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        McpHttpClient::post(self, path, body).await
    }
    async fn put(&self, path: &str, body: &Value) -> Result<Value> {
        McpHttpClient::put(self, path, body).await
    }
    async fn patch(&self, path: &str, body: &Value) -> Result<Value> {
        McpHttpClient::patch(self, path, body).await
    }
    async fn delete(&self, path: &str) -> Result<Value> {
        McpHttpClient::delete(self, path).await
    }
    async fn delete_with_body(&self, path: &str, body: &Value) -> Result<Value> {
        McpHttpClient::delete_with_body(self, path, body).await
    }
    async fn send_if_match(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        if_match: Option<u64>,
    ) -> Result<Value> {
        McpHttpClient::send_if_match(self, method, path, body, if_match).await
    }
    async fn vault_call(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value> {
        McpHttpClient::vault_call(self, method, path, body).await
    }
    fn tool_profile(&self) -> crate::auth::tool_profile::ToolProfile {
        McpHttpClient::tool_profile(self)
    }
}

// ── Arg extraction helpers ──────────────────────────────────────────────────

/// Extract a required string field from tool arguments.
pub fn extract_string(args: &Value, field: &str) -> Result<String> {
    args.get(field)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("{} is required", field))
}

/// Extract an optional string field from tool arguments.
pub fn extract_optional_string(args: &Value, field: &str) -> Option<String> {
    args.get(field)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// Extract a required UUID string field from tool arguments.
pub fn extract_id(args: &Value, field: &str) -> Result<String> {
    let value = extract_string(args, field)?;
    // Validate UUID format
    uuid::Uuid::parse_str(&value).context(format!("{} must be a valid UUID", field))?;
    Ok(value)
}

/// Extract an optional integer field from tool arguments.
pub fn extract_optional_i64(args: &Value, field: &str) -> Option<i64> {
    args.get(field).and_then(|v| v.as_i64())
}

/// Extract an optional boolean field from tool arguments.
pub fn extract_optional_bool(args: &Value, field: &str) -> Option<bool> {
    args.get(field).and_then(|v| v.as_bool())
}

/// Extract an optional array of strings from tool arguments.
pub fn extract_string_array(args: &Value, field: &str) -> Option<Vec<String>> {
    args.get(field).and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use serde_json::json;

    #[test]
    fn test_extract_string() {
        let args = json!({"name": "test", "id": "123"});
        assert_eq!(extract_string(&args, "name").unwrap(), "test");
        assert!(extract_string(&args, "missing").is_err());
    }

    #[test]
    fn test_extract_optional_string() {
        let args = json!({"name": "test"});
        assert_eq!(
            extract_optional_string(&args, "name"),
            Some("test".to_string())
        );
        assert_eq!(extract_optional_string(&args, "missing"), None);
    }

    #[test]
    fn test_extract_id() {
        let args = json!({"task_id": "4ee35887-fe28-4536-9c55-411c3559dbb6"});
        assert!(extract_id(&args, "task_id").is_ok());

        let bad = json!({"task_id": "not-a-uuid"});
        assert!(extract_id(&bad, "task_id").is_err());
    }

    #[test]
    fn test_extract_optional_i64() {
        let args = json!({"limit": 50, "name": "test"});
        assert_eq!(extract_optional_i64(&args, "limit"), Some(50));
        assert_eq!(extract_optional_i64(&args, "name"), None);
        assert_eq!(extract_optional_i64(&args, "missing"), None);
    }

    #[test]
    fn test_extract_string_array() {
        let args = json!({"tags": ["a", "b", "c"]});
        assert_eq!(
            extract_string_array(&args, "tags"),
            Some(vec!["a".to_string(), "b".to_string(), "c".to_string()])
        );
        assert_eq!(extract_string_array(&args, "missing"), None);
    }

    #[test]
    fn test_new_strips_trailing_slash() {
        let client = McpHttpClient::new("http://localhost:8080/".to_string(), None);
        assert_eq!(client.base_url, "http://localhost:8080");
    }

    #[test]
    fn test_new_no_trailing_slash() {
        let client = McpHttpClient::new("http://localhost:8080".to_string(), None);
        assert_eq!(client.base_url, "http://localhost:8080");
    }

    // ── extract_optional_bool ────────────────────────────────────────────

    #[test]
    fn test_extract_optional_bool_true() {
        let args = json!({"flag": true});
        assert_eq!(extract_optional_bool(&args, "flag"), Some(true));
    }

    #[test]
    fn test_extract_optional_bool_false() {
        let args = json!({"flag": false});
        assert_eq!(extract_optional_bool(&args, "flag"), Some(false));
    }

    #[test]
    fn test_extract_optional_bool_missing() {
        let args = json!({"other": 42});
        assert_eq!(extract_optional_bool(&args, "flag"), None);
    }

    #[test]
    fn test_extract_optional_bool_wrong_type() {
        let args = json!({"flag": "yes"});
        assert_eq!(extract_optional_bool(&args, "flag"), None);
    }

    // ── handle_response (mock axum server) ───────────────────────────────

    use axum::{
        body::Body, extract::Request, http::StatusCode as AxumStatusCode, routing::get, Router,
    };
    use tokio::net::TcpListener;

    /// Helper: spin up a one-route axum server and return an McpHttpClient pointed at it.
    async fn make_test_server(handler: axum::routing::MethodRouter) -> McpHttpClient {
        let app = Router::new().route("/test", handler);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        McpHttpClient::new(base_url, Some("test-token".to_string()))
    }

    #[tokio::test]
    async fn transport_preserves_conditional_http_updates() {
        let client = make_test_server(axum::routing::patch(
            |headers: axum::http::HeaderMap, axum::Json(body): axum::Json<Value>| async move {
                let version = headers["if-match"].to_str().unwrap();
                let authorization = headers["authorization"].to_str().unwrap();
                axum::Json(
                    json!({"version": version, "authorization": authorization, "body": body}),
                )
            },
        ))
        .await;
        let body = json!({"title": "sample"});
        let response = ToolTransport::send_if_match(
            &client,
            reqwest::Method::PATCH,
            "/test",
            Some(&body),
            Some(2),
        )
        .await
        .unwrap();
        assert_eq!(response["version"], "\"2\"");
        assert_eq!(response["authorization"], "Bearer test-token");
        assert_eq!(response["body"], body);
    }

    #[tokio::test]
    async fn test_handle_response_200_valid_json() {
        let client = make_test_server(get(|| async {
            (
                AxumStatusCode::OK,
                axum::Json(json!({"id": 1, "name": "ok"})),
            )
        }))
        .await;

        let result = client.get("/test").await.unwrap();
        assert_eq!(result["id"], 1);
        assert_eq!(result["name"], "ok");
    }

    #[tokio::test]
    async fn test_handle_response_204_no_content() {
        let client = make_test_server(get(|| async { (AxumStatusCode::NO_CONTENT, "") })).await;

        let result = client.get("/test").await.unwrap();
        assert_eq!(result, Value::Null);
    }

    #[tokio::test]
    async fn test_handle_response_200_empty_body() {
        let client = make_test_server(get(|| async { (AxumStatusCode::OK, "") })).await;

        let result = client.get("/test").await.unwrap();
        assert_eq!(result, json!({"success": true}));
    }

    #[tokio::test]
    async fn test_handle_response_400_error() {
        let client = make_test_server(get(|| async {
            (AxumStatusCode::BAD_REQUEST, "missing required field")
        }))
        .await;

        let err = client.get("/test").await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("400"), "expected status 400 in: {msg}");
        assert!(
            msg.contains("missing required field"),
            "expected body excerpt in: {msg}"
        );
    }

    #[tokio::test]
    async fn test_handle_response_200_invalid_json() {
        let client = make_test_server(get(|| async { (AxumStatusCode::OK, "not json {{{") })).await;

        let err = client.get("/test").await.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Failed to parse JSON response"),
            "expected JSON parse error in: {msg}"
        );
    }

    // ── inject_auth ──────────────────────────────────────────────────────

    /// Verify Bearer token is sent when auth_token is Some.
    #[tokio::test]
    async fn test_inject_auth_sends_bearer() {
        let app = Router::new().route(
            "/auth-check",
            get(|req: Request<Body>| async move {
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                (AxumStatusCode::OK, axum::Json(json!({"auth": auth})))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let client = McpHttpClient::new(base_url, Some("my-secret-jwt".to_string()));
        let result = client.get("/auth-check").await.unwrap();
        assert_eq!(result["auth"], "Bearer my-secret-jwt");
    }

    /// Verify no Authorization header is sent when auth_token is None.
    #[tokio::test]
    async fn test_inject_auth_none_sends_no_header() {
        let app = Router::new().route(
            "/auth-check",
            get(|req: Request<Body>| async move {
                let has_auth = req.headers().contains_key("authorization");
                (
                    AxumStatusCode::OK,
                    axum::Json(json!({"has_auth": has_auth})),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let client = McpHttpClient::new(base_url, None);
        let result = client.get("/auth-check").await.unwrap();
        assert_eq!(result["has_auth"], false);
    }

    // ── resolve_auth_token ─────────────────────────────────────────────
    // Combined into a single test to avoid env var race conditions
    // (Rust runs tests in parallel by default, and env vars are global).

    #[test]
    fn test_resolve_auth_token_lifecycle() {
        // Phase 1: explicit PO_AUTH_TOKEN takes priority over PO_JWT_SECRET
        std::env::set_var("PO_AUTH_TOKEN", "explicit-token-123");
        std::env::set_var("PO_JWT_SECRET", "some-secret-key-minimum-32-chars!!");
        let token = McpHttpClient::resolve_auth_token();
        assert_eq!(token, Some("explicit-token-123".to_string()));

        // Phase 2: when PO_AUTH_TOKEN is absent, auto-generate from PO_JWT_SECRET
        std::env::remove_var("PO_AUTH_TOKEN");
        let token = McpHttpClient::resolve_auth_token();
        assert!(token.is_some(), "should auto-generate token from secret");
        let t = token.unwrap();
        assert_eq!(t.split('.').count(), 3, "should be a valid JWT format");

        // Phase 3: no env vars → None
        std::env::remove_var("PO_JWT_SECRET");
        let token = McpHttpClient::resolve_auth_token();
        assert!(token.is_none(), "no env vars should return None");

        // Phase 4: empty values should be treated as absent
        std::env::set_var("PO_AUTH_TOKEN", "");
        std::env::set_var("PO_JWT_SECRET", "");
        let token = McpHttpClient::resolve_auth_token();
        assert!(
            token.is_none(),
            "empty env vars should be treated as absent"
        );

        // Cleanup
        std::env::remove_var("PO_AUTH_TOKEN");
        std::env::remove_var("PO_JWT_SECRET");
    }

    // ── session_id / X-Session-Id ───────────────────────────────────────

    #[test]
    fn test_new_has_no_session_id() {
        let client = McpHttpClient::new("http://localhost:8080".to_string(), None);
        assert!(client.session_id.is_none());
    }

    #[test]
    fn test_session_id_can_be_set() {
        let mut client = McpHttpClient::new("http://localhost:8080".to_string(), None);
        client.session_id = Some("test-session-123".to_string());
        assert_eq!(client.session_id.as_deref(), Some("test-session-123"));
    }

    /// Verify X-Session-Id header is sent when session_id is set.
    #[tokio::test]
    async fn test_inject_session_id_sends_header() {
        let app = Router::new().route(
            "/session-check",
            get(|req: Request<Body>| async move {
                let session_id = req
                    .headers()
                    .get("x-session-id")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                (
                    AxumStatusCode::OK,
                    axum::Json(json!({"session_id": session_id})),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let mut client = McpHttpClient::new(base_url, Some("jwt-token".to_string()));
        client.session_id = Some("abc-def-123".to_string());

        let result = client.get("/session-check").await.unwrap();
        assert_eq!(result["session_id"], "abc-def-123");
    }

    /// Verify no X-Session-Id header is sent when session_id is None.
    #[tokio::test]
    async fn test_no_session_id_sends_no_header() {
        let app = Router::new().route(
            "/session-check",
            get(|req: Request<Body>| async move {
                let has_header = req.headers().contains_key("x-session-id");
                (
                    AxumStatusCode::OK,
                    axum::Json(json!({"has_session_id": has_header})),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let client = McpHttpClient::new(base_url, None);
        let result = client.get("/session-check").await.unwrap();
        assert_eq!(result["has_session_id"], false);
    }

    /// Verify X-Session-Id is sent on POST requests too (not just GET).
    #[tokio::test]
    async fn test_session_id_on_post_request() {
        let app = Router::new().route(
            "/session-check",
            axum::routing::post(|req: Request<Body>| async move {
                let session_id = req
                    .headers()
                    .get("x-session-id")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                (
                    AxumStatusCode::OK,
                    axum::Json(json!({"session_id": session_id})),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let mut client = McpHttpClient::new(base_url, Some("token".to_string()));
        client.session_id = Some("post-session-456".to_string());

        let result = client.post("/session-check", &json!({})).await.unwrap();
        assert_eq!(result["session_id"], "post-session-456");
    }

    /// Verify X-Session-Id is sent on PATCH requests (used by task updates).
    #[tokio::test]
    async fn test_session_id_on_patch_request() {
        let app = Router::new().route(
            "/session-check",
            axum::routing::patch(|req: Request<Body>| async move {
                let session_id = req
                    .headers()
                    .get("x-session-id")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                (
                    AxumStatusCode::OK,
                    axum::Json(json!({"session_id": session_id, "auth": auth})),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let mut client = McpHttpClient::new(base_url, Some("jwt-abc".to_string()));
        client.session_id = Some("patch-session-789".to_string());

        let result = client.patch("/session-check", &json!({})).await.unwrap();
        assert_eq!(result["session_id"], "patch-session-789");
        assert_eq!(result["auth"], "Bearer jwt-abc");
    }

    /// #1398: an agent reads its TOOL RESULT, not the server's log — so the
    /// `code` the middleware emits must survive `handle_response`. It forwards
    /// the error body (truncated at 500 chars), which is exactly how an agent
    /// whose token expired learns that resuming the session is the way out.
    #[tokio::test]
    async fn an_agent_session_expired_body_reaches_the_caller() {
        let app = Router::new().route(
            "/notes",
            get(|| async {
                (
                    AxumStatusCode::UNAUTHORIZED,
                    axum::Json(json!({
                        "error": "agent session token expired after 24 h: resume the session",
                        "code": crate::api::handlers::AGENT_SESSION_EXPIRED_CODE,
                    })),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let client = McpHttpClient::new(base_url, Some("expired-token".to_string()));
        let err = client
            .get("/notes")
            .await
            .expect_err("a 401 must be an error");
        let text = format!("{err}");
        assert!(
            text.contains(crate::api::handlers::AGENT_SESSION_EXPIRED_CODE),
            "the code must reach the agent's tool result, got: {text}"
        );
        assert!(text.contains("401"), "got: {text}");
    }

    /// #1398, lot 2 : a 401 with a renewed token already on disk is retried
    /// once, with the NEW token — the child cannot renew by itself, the file is
    /// the channel the server uses to hand it over.
    #[tokio::test]
    async fn a_401_is_retried_once_with_the_renewed_token_from_the_file() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let dir = std::env::temp_dir().join(format!("po-token-retry-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("sess.token");
        std::fs::write(&file, "old-token\n").unwrap();

        let hits = Arc::new(AtomicUsize::new(0));
        let hits2 = hits.clone();
        let app = Router::new().route(
            "/notes",
            get(move |req: Request<Body>| async move {
                hits2.fetch_add(1, Ordering::SeqCst);
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                if auth == "Bearer renewed-token" {
                    (AxumStatusCode::OK, axum::Json(json!({ "ok": true })))
                } else {
                    (
                        AxumStatusCode::UNAUTHORIZED,
                        axum::Json(json!({
                            "error": "agent session token expired",
                            "code": "agent_session_expired",
                        })),
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        // The client still holds the old token; the server has already renewed
        // it on disk.
        std::fs::write(&file, "renewed-token\n").unwrap();
        let client = McpHttpClient::new(base_url, Some("old-token".to_string()))
            .with_token_file(file.clone());

        let result = client
            .get("/notes")
            .await
            .expect("retried with the new token");
        assert_eq!(result["ok"], true);
        assert_eq!(hits.load(Ordering::SeqCst), 2, "one 401, then one retry");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Les trois sorties silencieuses de `refresh_token_from_file` : on ne décide jamais de
    /// rejouer une requête sur du vide. Aucune ne mérite un serveur — et le gate de
    /// couverture du diff les compte (lot 2 de #1398).
    #[test]
    fn a_refresh_from_a_missing_empty_or_unchanged_file_never_retries() {
        let dir = std::env::temp_dir().join(format!("po-http-refresh-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let base = "http://127.0.0.1:1".to_string();

        // Fichier absent : rien à relire.
        let missing = dir.join("absent");
        assert!(!McpHttpClient::new(base.clone(), Some("t".to_string()))
            .with_token_file(missing)
            .refresh_token_from_file());

        // Fichier vide (ou blanc) : rien à relire non plus.
        let empty = dir.join("empty");
        std::fs::write(&empty, "   \n").unwrap();
        assert!(!McpHttpClient::new(base.clone(), Some("t".to_string()))
            .with_token_file(empty)
            .refresh_token_from_file());

        // Même jeton que celui déjà porté : aucune raison de rejouer la requête.
        let same = dir.join("same");
        std::fs::write(&same, "t\n").unwrap();
        assert!(!McpHttpClient::new(base, Some("t".to_string()))
            .with_token_file(same)
            .refresh_token_from_file());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
