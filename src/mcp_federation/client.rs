//! MCP Client trait and transport implementations.
//!
//! Three transports per the MCP spec:
//! - **Stdio**: spawn a child process, JSON-RPC 2.0 over stdin/stdout
//! - **SSE**: legacy HTTP GET (server→client SSE) + HTTP POST (client→server)
//! - **StreamableHTTP**: POST with optional SSE response (MCP 2025-03)
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::{Mutex, OnceCell};
use tracing::{debug, trace, warn};

use super::McpTransport;

mod events;
mod program;
mod questions;
mod stream;

pub use program::StdioMcpClient;
pub use stream::SseMcpClient;

// ─────────────────────────────────────────────────────────────────────────────
// Client trait
// ─────────────────────────────────────────────────────────────────────────────

/// Configuration passed to [`McpClient::connect`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpTransportConfig {
    pub server_id: String,
    pub display_name: Option<String>,
    pub transport: McpTransport,
}

/// Result of the MCP `initialize` handshake.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    pub protocol_version: String,
    #[serde(default)]
    pub capabilities: Value,
    #[serde(default)]
    pub server_info: Option<ServerInfoResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerInfoResult {
    pub name: String,
    #[serde(default)]
    pub version: Option<String>,
}

/// Result entry from `tools/list`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Value,
}

/// A connected MCP client that can communicate with an external server.
#[async_trait::async_trait]
pub trait McpClient: Send + Sync + std::fmt::Debug {
    /// Perform the initialize handshake.
    async fn initialize(&self) -> Result<InitializeResult>;

    /// Send `notifications/initialized` (no response expected).
    async fn initialized_notification(&self) -> Result<()>;

    /// List available tools via `tools/list`.
    async fn tools_list(&self) -> Result<Vec<McpToolDef>>;

    /// Call a tool via `tools/call`.
    async fn call_tool(&self, name: &str, arguments: Option<Value>) -> Result<Value>;

    /// Ping the server (`ping` method).
    async fn ping(&self) -> Result<()>;

    /// Gracefully shut down the connection.
    async fn shutdown(&self) -> Result<()>;

    /// Get the transport type name for logging.
    fn transport_name(&self) -> &'static str;

    /// What the server said last beside its answers, when that can be heard: a program that waits for something else
    /// than us, a download or a sign-in, says so there.
    fn last_words(&self) -> Option<String> {
        None
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Factory
// ─────────────────────────────────────────────────────────────────────────────

/// Create an MCP client from a transport configuration.
pub async fn create_client(transport: &McpTransport) -> Result<Box<dyn McpClient>> {
    match transport {
        McpTransport::Stdio { command, args, env } => {
            let client = StdioMcpClient::spawn(command, args, env).await?;
            Ok(Box::new(client))
        }
        McpTransport::StreamableHttp { url, headers } => {
            let client = StreamableHttpMcpClient::new(url, headers.clone());
            Ok(Box::new(client))
        }
        McpTransport::Sse { url, headers } => {
            let client = SseMcpClient::new(url, headers.clone());
            Ok(Box::new(client))
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// JSON-RPC helpers (client-side — we SEND requests and RECEIVE responses)
// ─────────────────────────────────────────────────────────────────────────────

/// JSON-RPC 2.0 request (client → server).
#[derive(Debug, Clone, Serialize)]
struct JsonRpcRequest {
    jsonrpc: &'static str,
    method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<Value>,
    id: u64,
}

/// JSON-RPC 2.0 response (server → client).
#[derive(Debug, Deserialize)]
struct JsonRpcClientResponse {
    result: Option<Value>,
    error: Option<JsonRpcClientError>,
    id: Option<Value>,
    /// On the same line, a server also asks and tells: such a message names a method, and answers nothing.
    method: Option<String>,
}

#[derive(Debug, Deserialize)]
struct JsonRpcClientError {
    code: i32,
    message: String,
    #[allow(dead_code)]
    data: Option<Value>,
}

impl std::fmt::Display for JsonRpcClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JSON-RPC error {}: {}", self.code, self.message)
    }
}

/// Monotonically incrementing request ID generator (shared across all clients).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_request_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

fn make_request(method: &str, params: Option<Value>) -> JsonRpcRequest {
    JsonRpcRequest {
        jsonrpc: "2.0",
        method: method.to_string(),
        params,
        id: next_request_id(),
    }
}

/// Parse a JSON-RPC response, extracting the result or returning an error.
fn parse_response(response: JsonRpcClientResponse) -> Result<Value> {
    if let Some(err) = response.error {
        return Err(anyhow!("{}", err));
    }
    response
        .result
        .ok_or_else(|| anyhow!("JSON-RPC response has neither result nor error"))
}

/// The answer that an event holds, or nothing: a server also says there how far it is, and what it logs.
fn answer_in(event: &str) -> Option<Result<Value>> {
    let mut whole_then_lines = std::iter::once(event).chain(event.lines());
    whole_then_lines.find_map(|message| {
        let said = serde_json::from_str::<JsonRpcClientResponse>(message).ok()?;
        let answers = said.method.is_none() && (said.result.is_some() || said.error.is_some());
        answers.then(|| parse_response(said))
    })
}

fn no_answer(method: &str) -> anyhow::Error {
    anyhow!("No valid JSON-RPC response found in SSE stream for {method}")
}

/// Parse a JSON-RPC response from the body of an SSE event stream.
fn parse_sse_body(body: &str, method: &str) -> Result<Value> {
    let (mut cut, mut events) = (events::Cut::default(), Vec::new());
    cut.push(body.as_bytes(), &mut events);
    // The last one may lack the empty line that ends it.
    cut.push(b"\n\n", &mut events);
    let answer = events.iter().find_map(|event| answer_in(&event.data));
    answer.unwrap_or_else(|| Err(no_answer(method)))
}

/// The answer among the events of a stream. It is read until there: the server may keep the stream open.
async fn answer_of(stream: reqwest::Response, method: &str) -> Result<Value> {
    let mut events = events::Events::of(stream);
    while let Some(event) = events.next().await? {
        if let Some(answer) = answer_in(&event.data) {
            return answer;
        }
    }
    Err(no_answer(method))
}

/// What a server says with a refusal, as far as it helps: not a whole page.
fn said_with(refusal: &str) -> String {
    const AT_MOST: usize = 500;
    let refusal = refusal.trim();
    if refusal.is_empty() || refusal.starts_with('<') {
        return String::new();
    }
    let mut said: String = refusal.chars().take(AT_MOST).collect();
    if said.len() < refusal.len() {
        said.push('…');
    }
    format!(": {said}")
}

/// Parse a response body based on its Content-Type.
fn parse_body(body: &str, content_type: &str, method: &str) -> Result<Value> {
    if content_type.contains("text/event-stream") {
        parse_sse_body(body, method)
    } else if content_type.contains("application/json") {
        let response: JsonRpcClientResponse = serde_json::from_str(body)
            .with_context(|| format!("Failed to parse JSON response for {}", method))?;
        parse_response(response)
    } else {
        // Unknown Content-Type — try JSON first, then SSE as fallback
        debug!(
            method = %method,
            content_type = %content_type,
            "Unknown Content-Type, trying JSON then SSE fallback"
        );
        if let Ok(response) = serde_json::from_str::<JsonRpcClientResponse>(body) {
            return parse_response(response);
        }
        parse_sse_body(body, method)
    }
}

fn initialized() -> Value {
    serde_json::json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
}

fn call_of(name: &str, arguments: Option<Value>) -> JsonRpcRequest {
    let arguments = arguments.unwrap_or_else(|| serde_json::json!({}));
    let params = serde_json::json!({ "name": name, "arguments": arguments });
    make_request("tools/call", Some(params))
}

/// Every tool of a server, which may give them page by page.
async fn every_tool<A>(ask: impl Fn(JsonRpcRequest) -> A) -> Result<Vec<McpToolDef>>
where
    A: std::future::Future<Output = Result<Value>>,
{
    /// A server that always has another page is not followed for ever.
    const PAGES: usize = 100;
    let mut tools = Vec::new();
    let mut params = None;
    for _ in 0..PAGES {
        let mut page = ask(make_request("tools/list", params)).await?;
        if let Some(listed) = page.get_mut("tools") {
            tools.extend(serde_json::from_value::<Vec<McpToolDef>>(listed.take())?);
        }
        let next = page.get("nextCursor").and_then(Value::as_str);
        match next.filter(|next| !next.is_empty()) {
            Some(next) => params = Some(serde_json::json!({ "cursor": next })),
            None => break,
        }
    }
    Ok(tools)
}

/// Apply custom headers to an HTTP request builder.
fn apply_headers(
    mut builder: reqwest::RequestBuilder,
    headers: &HashMap<String, String>,
) -> reqwest::RequestBuilder {
    for (k, v) in headers {
        builder = builder.header(k, v);
    }
    builder
}

// ─────────────────────────────────────────────────────────────────────────────
// Streamable HTTP transport (MCP 2025-03)
// ─────────────────────────────────────────────────────────────────────────────

/// The server does not know the session any more.
#[derive(Debug, thiserror::Error)]
#[error("MCP session expired (HTTP 404)")]
struct SessionExpired;

/// MCP client over Streamable HTTP (POST JSON-RPC, receive JSON or SSE).
#[derive(Debug)]
pub struct StreamableHttpMcpClient {
    url: String,
    headers: HashMap<String, String>,
    http: reqwest::Client,
    /// Session ID assigned by the server during initialize (MCP 2025-03).
    session_id: Mutex<Option<String>>,
    /// Set when the server turns out to speak the first protocol: it is asked through this one from then on.
    legacy: OnceCell<SseMcpClient>,
}

impl StreamableHttpMcpClient {
    pub fn new(url: &str, headers: HashMap<String, String>) -> Self {
        Self {
            url: url.trim_end_matches('/').to_string(),
            headers,
            http: reqwest::Client::new(),
            session_id: Mutex::new(None),
            legacy: OnceCell::new(),
        }
    }

    /// Build an HTTP POST request with common headers (Accept, Session-Id, user headers).
    async fn build_post(&self, body: &impl Serialize) -> reqwest::RequestBuilder {
        let mut builder = self
            .http
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .json(body);

        // Include Mcp-Session-Id if we have one (MCP 2025-03 session management)
        if let Some(ref sid) = *self.session_id.lock().await {
            builder = builder.header("Mcp-Session-Id", sid.as_str());
        }

        apply_headers(builder, &self.headers)
    }

    /// A server of the first protocol answers on a stream, and refuses what it is asked here.
    async fn as_legacy(&self, refused: anyhow::Error) -> Result<InitializeResult> {
        debug!(error = %refused, "Not a streamable HTTP server: trying the first protocol");
        let legacy = SseMcpClient::new(&self.url, self.headers.clone());
        let itself = legacy.initialize().await;
        let itself = itself.map_err(|why| anyhow!("{refused:#}, and {why:#}"))?;
        let _ = self.legacy.set(legacy);
        Ok(itself)
    }

    /// Send a JSON-RPC request, returning both the parsed value and response headers.
    ///
    /// This is the single internal method that handles all POST logic:
    /// status checks, 404 session expiry, Content-Type dispatch.
    async fn post_rpc_inner(
        &self,
        req: JsonRpcRequest,
    ) -> Result<(Value, reqwest::header::HeaderMap)> {
        let method = req.method.clone();
        trace!(method = %method, url = %self.url, "→ HTTP POST request");

        let session = self.session_id.lock().await.clone();
        let builder = self.build_post(&req).await;

        let resp = builder
            .send()
            .await
            .with_context(|| format!("HTTP POST failed for {}", method))?;

        let status = resp.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            // MCP 2025-03: 404 means session expired — single lock
            let mut sid = self.session_id.lock().await;
            if session.is_some() {
                warn!(method = %method, "Server returned 404 — session expired, clearing session ID");
                // Another call may have opened the next one already.
                if *sid == session {
                    *sid = None;
                }
                return Err(SessionExpired.into());
            }
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!(
                "HTTP {status} from MCP server (method: {method}){}",
                said_with(&body)
            ));
        }

        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();
        let headers = resp.headers().clone();
        if stream::is_a_stream(&resp) {
            return Ok((answer_of(resp, &method).await?, headers));
        }

        let body = resp.text().await?;
        trace!(method = %method, content_type = %content_type, "← HTTP response ({} bytes)", body.len());

        let value = parse_body(&body, &content_type, &method)?;
        Ok((value, headers))
    }

    /// Send a JSON-RPC request and parse the response. Returns the parsed result value.
    ///
    /// A server that started again knows nothing of the session: it did nothing of what it was asked, so another
    /// session is opened and it is asked once more.
    async fn post_rpc(&self, req: JsonRpcRequest) -> Result<Value> {
        let answer = match self.post_rpc_inner(req.clone()).await {
            Err(error) if error.is::<SessionExpired>() => {
                if self.session_id.lock().await.is_none() {
                    self.initialize().await.context(SessionExpired)?;
                    self.initialized_notification().await?;
                }
                self.post_rpc_inner(req).await
            }
            answer => answer,
        };
        answer.map(|(value, _)| value)
    }

    /// Send a JSON-RPC request and return both the parsed value AND the raw response headers.
    /// Used by initialize() to capture the Mcp-Session-Id header.
    async fn post_rpc_with_headers(
        &self,
        req: JsonRpcRequest,
    ) -> Result<(Value, reqwest::header::HeaderMap)> {
        self.post_rpc_inner(req).await
    }
}

#[async_trait::async_trait]
impl McpClient for StreamableHttpMcpClient {
    async fn initialize(&self) -> Result<InitializeResult> {
        if let Some(legacy) = self.legacy.get() {
            return legacy.initialize().await;
        }
        let req = make_request("initialize", Some(super::initialize_params()));

        match self.post_rpc_with_headers(req).await {
            Ok((result, headers)) => {
                // MCP 2025-03: capture Mcp-Session-Id from response headers
                if let Some(sid) = headers.get("mcp-session-id").and_then(|v| v.to_str().ok()) {
                    debug!(session_id = %sid, "Captured MCP session ID from server");
                    *self.session_id.lock().await = Some(sid.to_string());
                }
                let init: InitializeResult = serde_json::from_value(result)?;
                Ok(init)
            }
            Err(e) => {
                let err_str = e.to_string();
                // MCP backward compatibility: if POST returns 4xx (404/405),
                // fall back to legacy SSE transport discovery
                if err_str.contains("HTTP 404") || err_str.contains("HTTP 405") {
                    self.as_legacy(e).await
                } else {
                    Err(e)
                }
            }
        }
    }

    async fn initialized_notification(&self) -> Result<()> {
        if let Some(legacy) = self.legacy.get() {
            return legacy.initialized_notification().await;
        }
        // MCP 2025-03: notifications get 202 Accepted with no body
        let builder = self.build_post(&initialized()).await;
        let resp = builder.send().await;

        if let Ok(resp) = resp {
            let status = resp.status();
            if status != reqwest::StatusCode::ACCEPTED && !status.is_success() {
                warn!(status = %status, "initialized notification got unexpected status (expected 202)");
            }
        }
        Ok(())
    }

    async fn tools_list(&self) -> Result<Vec<McpToolDef>> {
        if let Some(legacy) = self.legacy.get() {
            return legacy.tools_list().await;
        }
        every_tool(|request| self.post_rpc(request)).await
    }

    async fn call_tool(&self, name: &str, arguments: Option<Value>) -> Result<Value> {
        if let Some(legacy) = self.legacy.get() {
            return legacy.call_tool(name, arguments).await;
        }
        self.post_rpc(call_of(name, arguments)).await
    }

    async fn ping(&self) -> Result<()> {
        if let Some(legacy) = self.legacy.get() {
            return legacy.ping().await;
        }
        self.post_rpc(make_request("ping", None)).await.map(drop)
    }

    async fn shutdown(&self) -> Result<()> {
        if let Some(legacy) = self.legacy.get() {
            return legacy.shutdown().await;
        }
        // MCP 2025-03: if we have a session, send HTTP DELETE to terminate it
        let sid = self.session_id.lock().await.clone();
        if let Some(ref session_id) = sid {
            debug!(session_id = %session_id, "Terminating MCP session via HTTP DELETE");
            let builder = apply_headers(
                self.http
                    .delete(&self.url)
                    .header("Mcp-Session-Id", session_id.as_str()),
                &self.headers,
            );
            match builder.send().await {
                Ok(resp) if resp.status() == reqwest::StatusCode::METHOD_NOT_ALLOWED => {
                    debug!("Server does not support session termination (405), ignoring");
                }
                Ok(resp) if resp.status().is_success() => {
                    debug!("MCP session terminated successfully");
                }
                Ok(resp) => {
                    debug!(status = %resp.status(), "Unexpected response to session DELETE");
                }
                Err(e) => {
                    debug!(error = %e, "Failed to send session DELETE (non-fatal)");
                }
            }
            *self.session_id.lock().await = None;
        }
        Ok(())
    }

    fn transport_name(&self) -> &'static str {
        "streamable_http"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn test_make_request() {
        let req = make_request("tools/list", None);
        assert_eq!(req.method, "tools/list");
        assert_eq!(req.jsonrpc, "2.0");
        assert!(req.id > 0);
    }

    #[test]
    fn test_make_request_with_params() {
        let params = serde_json::json!({"name": "test_tool"});
        let req = make_request("tools/call", Some(params.clone()));
        assert_eq!(req.params, Some(params));
    }

    #[test]
    fn test_parse_success_response() {
        let response = JsonRpcClientResponse {
            result: Some(serde_json::json!({"tools": []})),
            error: None,
            id: Some(Value::Number(1.into())),
            method: None,
        };
        let result = parse_response(response).unwrap();
        assert!(result.get("tools").is_some());
    }

    #[test]
    fn test_parse_error_response() {
        let response = JsonRpcClientResponse {
            result: None,
            error: Some(JsonRpcClientError {
                code: -32601,
                message: "Method not found".to_string(),
                data: None,
            }),
            id: Some(Value::Number(1.into())),
            method: None,
        };
        let err = parse_response(response).unwrap_err();
        assert!(err.to_string().contains("-32601"));
    }

    #[test]
    fn test_parse_initialize_result() {
        let json = serde_json::json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {"listChanged": true}},
            "serverInfo": {"name": "test-server", "version": "1.0"}
        });
        let result: InitializeResult = serde_json::from_value(json).unwrap();
        assert_eq!(result.protocol_version, "2024-11-05");
        assert_eq!(result.server_info.unwrap().name, "test-server");
    }

    #[test]
    fn test_parse_tool_def() {
        let json = serde_json::json!({
            "name": "run_query",
            "description": "Execute a query",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        });
        let tool: McpToolDef = serde_json::from_value(json).unwrap();
        assert_eq!(tool.name, "run_query");
        assert_eq!(tool.description, Some("Execute a query".to_string()));
    }

    #[test]
    fn test_streamable_http_client_creation() {
        let client = StreamableHttpMcpClient::new("https://example.com/mcp", HashMap::new());
        assert_eq!(client.url, "https://example.com/mcp");
    }

    #[test]
    fn test_transport_config_serde() {
        let config = McpTransportConfig {
            server_id: "grafeo".to_string(),
            display_name: Some("GrafeoDB".to_string()),
            transport: McpTransport::StreamableHttp {
                url: "https://grafeo.example.com/mcp".to_string(),
                headers: HashMap::new(),
            },
        };
        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains("streamable_http"));
        let roundtrip: McpTransportConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip.server_id, "grafeo");
    }

    #[test]
    fn test_create_client_streamable_http() {
        // StreamableHttpMcpClient::new() does not require network
        let client = StreamableHttpMcpClient::new("https://example.com/mcp", HashMap::new());
        assert_eq!(client.url, "https://example.com/mcp");
        assert_eq!(client.transport_name(), "streamable_http");
    }

    #[test]
    fn test_create_client_sse() {
        let client = SseMcpClient::new("https://example.com/sse", HashMap::new());
        assert_eq!(client.transport_name(), "sse");
    }

    #[test]
    fn test_next_request_id_increments() {
        let id1 = next_request_id();
        let id2 = next_request_id();
        assert!(
            id2 > id1,
            "Second ID ({}) should be greater than first ({})",
            id2,
            id1
        );
    }

    #[test]
    fn test_make_request_notification() {
        let req = make_request("notifications/initialized", None);
        assert_eq!(req.method, "notifications/initialized");
        assert!(req.params.is_none());
        assert_eq!(req.jsonrpc, "2.0");
    }

    #[test]
    fn test_parse_response_error() {
        let response = JsonRpcClientResponse {
            result: None,
            error: Some(JsonRpcClientError {
                code: -32600,
                message: "Invalid Request".to_string(),
                data: None,
            }),
            id: Some(Value::Number(42.into())),
            method: None,
        };
        let err = parse_response(response).unwrap_err();
        assert!(err.to_string().contains("-32600"));
        assert!(err.to_string().contains("Invalid Request"));
    }

    #[test]
    fn test_parse_response_no_result_no_error() {
        let response = JsonRpcClientResponse {
            result: None,
            error: None,
            id: Some(Value::Number(1.into())),
            method: None,
        };
        let err = parse_response(response).unwrap_err();
        assert!(
            err.to_string().contains("neither result nor error"),
            "Expected 'neither result nor error' in: {}",
            err
        );
    }

    #[test]
    fn test_json_rpc_error_display() {
        let error = JsonRpcClientError {
            code: -32601,
            message: "Method not found".to_string(),
            data: Some(serde_json::json!({"detail": "unknown"})),
        };
        let display = format!("{}", error);
        assert_eq!(display, "JSON-RPC error -32601: Method not found");
    }

    #[test]
    fn test_transport_config_serde_roundtrip() {
        let config = McpTransportConfig {
            server_id: "test-srv".to_string(),
            display_name: None,
            transport: McpTransport::Sse {
                url: "https://example.com/sse".to_string(),
                headers: {
                    let mut h = HashMap::new();
                    h.insert("Authorization".to_string(), "Bearer tok".to_string());
                    h
                },
            },
        };
        let json = serde_json::to_string(&config).unwrap();
        let roundtrip: McpTransportConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip.server_id, "test-srv");
        assert!(roundtrip.display_name.is_none());
        match roundtrip.transport {
            McpTransport::Sse {
                ref url,
                ref headers,
            } => {
                assert_eq!(url, "https://example.com/sse");
                assert_eq!(headers.get("Authorization").unwrap(), "Bearer tok");
            }
            _ => panic!("Expected Sse transport"),
        }
    }

    #[test]
    fn test_initialize_result_serde() {
        let result = InitializeResult {
            protocol_version: "2024-11-05".to_string(),
            capabilities: serde_json::json!({"tools": {"listChanged": true}}),
            server_info: Some(ServerInfoResult {
                name: "my-server".to_string(),
                version: Some("1.2.3".to_string()),
            }),
        };
        let json = serde_json::to_string(&result).unwrap();
        let roundtrip: InitializeResult = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip.protocol_version, "2024-11-05");
        assert_eq!(roundtrip.server_info.as_ref().unwrap().name, "my-server");
        assert_eq!(
            roundtrip.server_info.as_ref().unwrap().version,
            Some("1.2.3".to_string())
        );
    }

    #[test]
    fn test_mcp_tool_def_serde_minimal() {
        // McpToolDef with only name — description and input_schema use defaults
        let json = serde_json::json!({"name": "bare_tool"});
        let tool: McpToolDef = serde_json::from_value(json).unwrap();
        assert_eq!(tool.name, "bare_tool");
        assert!(tool.description.is_none());
        assert_eq!(tool.input_schema, Value::Null);

        // Roundtrip
        let serialized = serde_json::to_string(&tool).unwrap();
        let back: McpToolDef = serde_json::from_str(&serialized).unwrap();
        assert_eq!(back.name, "bare_tool");
    }

    #[test]
    fn test_parse_sse_body_single_event() {
        let body = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"serverInfo\":{\"name\":\"test\"}},\"id\":1}\n\n";
        let result = parse_sse_body(body, "initialize").unwrap();
        assert_eq!(result["protocolVersion"], "2025-03-26");
        assert_eq!(result["serverInfo"]["name"], "test");
    }

    #[test]
    fn test_parse_sse_body_no_space_after_data_prefix() {
        let body = "data:{\"jsonrpc\":\"2.0\",\"result\":{\"tools\":[]},\"id\":2}\n\n";
        let result = parse_sse_body(body, "tools/list").unwrap();
        assert!(result.get("tools").is_some());
    }

    #[test]
    fn test_parse_sse_body_empty_data_lines_skipped() {
        let body =
            "data: \ndata: \ndata: {\"jsonrpc\":\"2.0\",\"result\":{\"ok\":true},\"id\":3}\n\n";
        let result = parse_sse_body(body, "test").unwrap();
        assert_eq!(result["ok"], true);
    }

    #[test]
    fn test_parse_sse_body_no_valid_response() {
        let body = "event: ping\n: comment\n\n";
        let err = parse_sse_body(body, "initialize").unwrap_err();
        assert!(err.to_string().contains("No valid JSON-RPC response"));
    }

    #[test]
    fn test_parse_sse_body_with_error_response() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"error\":{\"code\":-32601,\"message\":\"Method not found\"},\"id\":4}\n\n";
        let err = parse_sse_body(body, "unknown").unwrap_err();
        assert!(err.to_string().contains("-32601"));
    }

    #[test]
    fn test_parse_sse_body_multiple_events_takes_first_valid() {
        let body = "data: not-json\ndata: {\"jsonrpc\":\"2.0\",\"result\":{\"first\":true},\"id\":5}\ndata: {\"jsonrpc\":\"2.0\",\"result\":{\"second\":true},\"id\":6}\n\n";
        let result = parse_sse_body(body, "test").unwrap();
        assert_eq!(result["first"], true);
    }

    // ========================================================================
    // parse_body (Content-Type dispatch)
    // ========================================================================

    #[test]
    fn test_parse_body_json_content_type() {
        let body = r#"{"jsonrpc":"2.0","result":{"ok":true},"id":1}"#;
        let result = parse_body(body, "application/json", "test").unwrap();
        assert_eq!(result["ok"], true);
    }

    #[test]
    fn test_parse_body_json_with_charset() {
        let body = r#"{"jsonrpc":"2.0","result":{"ok":true},"id":1}"#;
        let result = parse_body(body, "application/json; charset=utf-8", "test").unwrap();
        assert_eq!(result["ok"], true);
    }

    #[test]
    fn test_parse_body_sse_content_type() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"result\":{\"tools\":[]},\"id\":1}\n\n";
        let result = parse_body(body, "text/event-stream", "tools/list").unwrap();
        assert!(result.get("tools").is_some());
    }

    #[test]
    fn test_parse_body_unknown_content_type_falls_back_to_json() {
        let body = r#"{"jsonrpc":"2.0","result":{"fallback":true},"id":1}"#;
        let result = parse_body(body, "text/plain", "test").unwrap();
        assert_eq!(result["fallback"], true);
    }

    #[test]
    fn test_parse_body_unknown_content_type_falls_back_to_sse() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"result\":{\"sse_fallback\":true},\"id\":1}\n\n";
        let result = parse_body(body, "text/plain", "test").unwrap();
        assert_eq!(result["sse_fallback"], true);
    }

    #[test]
    fn test_parse_body_empty_content_type_falls_back() {
        let body = r#"{"jsonrpc":"2.0","result":{"empty_ct":true},"id":1}"#;
        let result = parse_body(body, "", "test").unwrap();
        assert_eq!(result["empty_ct"], true);
    }

    #[test]
    fn test_parse_body_json_error_response() {
        let body = r#"{"jsonrpc":"2.0","error":{"code":-32600,"message":"Bad Request"},"id":1}"#;
        let err = parse_body(body, "application/json", "test").unwrap_err();
        assert!(err.to_string().contains("-32600"));
    }

    #[test]
    fn test_parse_body_invalid_json_in_json_content_type() {
        let body = "not valid json at all";
        let err = parse_body(body, "application/json", "test").unwrap_err();
        assert!(err.to_string().contains("Failed to parse JSON response"));
    }

    // ========================================================================
    // StreamableHttpMcpClient construction
    // ========================================================================

    #[test]
    fn test_streamable_http_client_strips_trailing_slash() {
        let client = StreamableHttpMcpClient::new("https://example.com/mcp/", HashMap::new());
        assert_eq!(client.url, "https://example.com/mcp");
    }

    #[test]
    fn test_streamable_http_client_initial_state() {
        let client = StreamableHttpMcpClient::new("https://example.com/mcp", HashMap::new());
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            assert!(client.session_id.lock().await.is_none());
            assert!(client.legacy.get().is_none());
        });
    }

    #[tokio::test]
    async fn test_build_post_includes_session_id() {
        let client = StreamableHttpMcpClient::new("https://example.com/mcp", HashMap::new());
        *client.session_id.lock().await = Some("test-session-123".to_string());

        let body = serde_json::json!({"test": true});
        let request = client.build_post(&body).await.build().unwrap();

        assert_eq!(
            request.headers().get("Mcp-Session-Id").unwrap(),
            "test-session-123"
        );
        assert!(request
            .headers()
            .get("Accept")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream"));
    }

    #[tokio::test]
    async fn test_build_post_without_session_id() {
        let client = StreamableHttpMcpClient::new("https://example.com/mcp", HashMap::new());

        let body = serde_json::json!({"test": true});
        let request = client.build_post(&body).await.build().unwrap();

        assert!(request.headers().get("Mcp-Session-Id").is_none());
    }

    #[tokio::test]
    async fn test_build_post_includes_custom_headers() {
        let mut headers = HashMap::new();
        headers.insert("Authorization".to_string(), "Bearer tok123".to_string());
        let client = StreamableHttpMcpClient::new("https://example.com/mcp", headers);

        let body = serde_json::json!({"test": true});
        let request = client.build_post(&body).await.build().unwrap();

        assert_eq!(
            request.headers().get("Authorization").unwrap(),
            "Bearer tok123"
        );
    }

    // ========================================================================
    // Wiremock-based async tests (post_rpc, initialize, shutdown, etc.)
    // ========================================================================

    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn json_rpc_ok(result: Value) -> String {
        serde_json::json!({"jsonrpc":"2.0","result":result,"id":1}).to_string()
    }

    fn json_rpc_error(code: i64, message: &str) -> String {
        serde_json::json!({"jsonrpc":"2.0","error":{"code":code,"message":message},"id":1})
            .to_string()
    }

    fn init_result_json() -> Value {
        serde_json::json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {"listChanged": true}},
            "serverInfo": {"name": "mock-server", "version": "1.0"}
        })
    }

    // ── post_rpc ────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_post_rpc_json_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                json_rpc_ok(serde_json::json!({"ok":true})),
                "application/json",
            ))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let result = client.post_rpc(make_request("test", None)).await.unwrap();
        assert_eq!(result["ok"], true);
    }

    #[tokio::test]
    async fn test_post_rpc_sse_response() {
        let server = MockServer::start().await;
        let sse_body = format!("data: {}\n\n", json_rpc_ok(serde_json::json!({"sse":true})));
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let result = client.post_rpc(make_request("test", None)).await.unwrap();
        assert_eq!(result["sse"], true);
    }

    #[tokio::test]
    async fn test_post_rpc_http_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal Server Error"))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let err = client
            .post_rpc(make_request("test", None))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("HTTP 500"));
    }

    #[tokio::test]
    async fn test_post_rpc_404_with_session_clears_session() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        *client.session_id.lock().await = Some("old-session".to_string());

        let err = client
            .post_rpc(make_request("test", None))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("session expired"));
        assert!(client.session_id.lock().await.is_none());
    }

    /// The server started again: it is asked once more, in a session that it knows.
    #[tokio::test]
    async fn a_session_that_ended_is_opened_again() {
        use wiremock::matchers::{body_partial_json, header};
        let server = MockServer::start().await;
        let answers = |result: Value| {
            let says = serde_json::json!({"jsonrpc": "2.0", "id": 1, "result": result});
            ResponseTemplate::new(200).set_body_json(says)
        };
        Mock::given(header("mcp-session-id", "old"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(body_partial_json(
            serde_json::json!({"method": "initialize"}),
        ))
        .respond_with(
            answers(serde_json::json!({"protocolVersion": "2025-03-26"}))
                .insert_header("mcp-session-id", "new"),
        )
        .expect(1)
        .mount(&server)
        .await;
        Mock::given(header("mcp-session-id", "new"))
            .respond_with(answers(serde_json::json!({"done": true})))
            .mount(&server)
            .await;
        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        *client.session_id.lock().await = Some("old".to_string());
        for _ in 0..2 {
            let done = client.call_tool("it", None).await.unwrap();
            assert_eq!(done["done"], true);
        }
    }

    #[tokio::test]
    async fn test_post_rpc_404_without_session_is_normal_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(404).set_body_string("Not Found"))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let err = client
            .post_rpc(make_request("test", None))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("HTTP 404"));
        assert!(!err.to_string().contains("session expired"));
    }

    // ── post_rpc_with_headers ───────────────────────────────────────────

    #[tokio::test]
    async fn test_post_rpc_with_headers_returns_headers() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(json_rpc_ok(serde_json::json!({"v":1})), "application/json")
                    .append_header("X-Custom", "hello"),
            )
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let (result, headers) = client
            .post_rpc_with_headers(make_request("test", None))
            .await
            .unwrap();
        assert_eq!(result["v"], 1);
        assert_eq!(headers.get("X-Custom").unwrap(), "hello");
    }

    #[tokio::test]
    async fn test_post_rpc_with_headers_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503).set_body_string("Unavailable"))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let err = client
            .post_rpc_with_headers(make_request("test", None))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("HTTP 503"));
    }

    // ── initialize ──────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_initialize_captures_session_id() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(json_rpc_ok(init_result_json()), "application/json")
                    .append_header("mcp-session-id", "sess-abc-123"),
            )
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let init = client.initialize().await.unwrap();
        assert_eq!(init.protocol_version, "2025-03-26");
        assert_eq!(init.server_info.unwrap().name, "mock-server");
        assert_eq!(
            *client.session_id.lock().await,
            Some("sess-abc-123".to_string())
        );
    }

    #[tokio::test]
    async fn test_initialize_without_session_id_header() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(json_rpc_ok(init_result_json()), "application/json"),
            )
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let init = client.initialize().await.unwrap();
        assert_eq!(init.protocol_version, "2025-03-26");
        assert!(client.session_id.lock().await.is_none());
    }

    #[tokio::test]
    async fn test_initialize_sse_response() {
        let server = MockServer::start().await;
        let sse_body = format!("data: {}\n\n", json_rpc_ok(init_result_json()));
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let init = client.initialize().await.unwrap();
        assert_eq!(init.protocol_version, "2025-03-26");
    }

    #[tokio::test]
    async fn test_initialize_non_4xx_error_propagates() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let err = client.initialize().await.unwrap_err();
        assert!(err.to_string().contains("HTTP 500"));
    }

    // ── initialize with legacy SSE fallback ─────────────────────────────

    // ── initialized_notification ────────────────────────────────────────

    #[tokio::test]
    async fn test_initialized_notification_202() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(202))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        client.initialized_notification().await.unwrap();
    }

    #[tokio::test]
    async fn test_initialized_notification_200_ok() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        client.initialized_notification().await.unwrap();
    }

    #[tokio::test]
    async fn test_initialized_notification_unexpected_status() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        // Should still return Ok — notification failures are non-fatal
        client.initialized_notification().await.unwrap();
    }

    // ── tools_list ──────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_tools_list() {
        let server = MockServer::start().await;
        let tools_result = serde_json::json!({
            "tools": [
                {"name": "run_query", "description": "Execute a query", "inputSchema": {}},
                {"name": "list_tables", "description": "List tables"}
            ]
        });
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(json_rpc_ok(tools_result), "application/json"),
            )
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let tools = client.tools_list().await.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "run_query");
        assert_eq!(tools[1].name, "list_tables");
    }

    #[tokio::test]
    async fn test_tools_list_empty() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(json_rpc_ok(serde_json::json!({})), "application/json"),
            )
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let tools = client.tools_list().await.unwrap();
        assert!(tools.is_empty());
    }

    // ── call_tool ───────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_call_tool_success() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                json_rpc_ok(serde_json::json!({"content": [{"type":"text","text":"hello"}]})),
                "application/json",
            ))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let result = client
            .call_tool("my_tool", Some(serde_json::json!({"arg": 42})))
            .await
            .unwrap();
        assert_eq!(result["content"][0]["text"], "hello");
    }

    #[tokio::test]
    async fn test_call_tool_no_args() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                json_rpc_ok(serde_json::json!({"done":true})),
                "application/json",
            ))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let result = client.call_tool("bare_tool", None).await.unwrap();
        assert_eq!(result["done"], true);
    }

    // ── ping ────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_ping_success() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(json_rpc_ok(serde_json::json!({})), "application/json"),
            )
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        client.ping().await.unwrap();
    }

    #[tokio::test]
    async fn test_ping_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                json_rpc_error(-32601, "Method not found"),
                "application/json",
            ))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let err = client.ping().await.unwrap_err();
        assert!(err.to_string().contains("-32601"));
    }

    // ── shutdown ─────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_shutdown_no_session() {
        let client = StreamableHttpMcpClient::new("https://example.com/mcp", HashMap::new());
        // No session → no HTTP call, just returns Ok
        client.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn test_shutdown_with_session_success() {
        let server = MockServer::start().await;
        Mock::given(method("DELETE"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        *client.session_id.lock().await = Some("sess-to-delete".to_string());

        client.shutdown().await.unwrap();
        assert!(client.session_id.lock().await.is_none());
    }

    #[tokio::test]
    async fn test_shutdown_with_session_405() {
        let server = MockServer::start().await;
        Mock::given(method("DELETE"))
            .respond_with(ResponseTemplate::new(405))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        *client.session_id.lock().await = Some("sess-405".to_string());

        // 405 is handled gracefully
        client.shutdown().await.unwrap();
        assert!(client.session_id.lock().await.is_none());
    }

    #[tokio::test]
    async fn test_shutdown_with_session_unexpected_status() {
        let server = MockServer::start().await;
        Mock::given(method("DELETE"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;

        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        *client.session_id.lock().await = Some("sess-503".to_string());

        // Non-fatal — still clears session
        client.shutdown().await.unwrap();
        assert!(client.session_id.lock().await.is_none());
    }

    // ── transport_name ──────────────────────────────────────────────────

    #[test]
    fn test_streamable_http_transport_name() {
        let client = StreamableHttpMcpClient::new("https://example.com", HashMap::new());
        assert_eq!(client.transport_name(), "streamable_http");
    }

    /// How far it is, what it logs, then the answer: and the stream may stay open after it.
    #[tokio::test]
    async fn the_answer_is_found_among_what_a_stream_says() {
        let server = MockServer::start().await;
        let said = format!(
            "data: {}\n\ndata: {}\n\n",
            serde_json::json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}),
            json_rpc_ok(serde_json::json!({"content": "done"}))
        );
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(said, "text/event-stream"))
            .mount(&server)
            .await;
        let client = StreamableHttpMcpClient::new(&server.uri(), HashMap::new());
        let answer = client.call_tool("slow", None).await.unwrap();
        assert_eq!(answer["content"], "done");
    }

    #[test]
    fn a_refusal_is_said_but_not_its_page() {
        assert_eq!(said_with(" no such key "), ": no such key");
        assert_eq!(said_with("<!DOCTYPE html><html>…"), "");
        assert_eq!(said_with(&"é".repeat(600)).chars().count(), 2 + 500 + 1);
    }
}
