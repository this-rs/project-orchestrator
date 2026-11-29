//! MCP Server implementation
//!
//! Implements the MCP server that communicates over stdio using JSON-RPC 2.0.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::formatter::json_to_compact;
use super::handlers::ToolHandler;
use super::protocol::*;
use super::tools::all_tools;
use super::transport::ToolTransport;
use crate::auth::tool_profile::ToolProfile;
use anyhow::Result;
use serde_json::{json, Value};
use tracing::{debug, error, info, warn};

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "project-orchestrator";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// MCP Server that handles JSON-RPC 2.0 requests over stdio
pub struct McpServer {
    tool_handler: ToolHandler,
    initialized: bool,
    /// Which tools this session sees — read from its signed token. This shapes
    /// the list and refuses calls early; the boundary is the REST middleware.
    tool_profile: ToolProfile,
}

impl McpServer {
    /// Create a new MCP server over a transport (HTTP client or in-process router).
    pub fn new<T: ToolTransport + 'static>(transport: T) -> Self {
        let tool_profile = transport.tool_profile();
        let tool_handler = ToolHandler::new(transport);
        Self {
            tool_handler,
            initialized: false,
            tool_profile,
        }
    }

    /// Run the MCP loop over process stdin/stdout (the packaged stdio binary).
    pub async fn run(&mut self) -> Result<()> {
        let reader = tokio::io::BufReader::new(tokio::io::stdin());
        let mut writer = tokio::io::stdout();
        self.run_on(reader, &mut writer).await
    }

    /// Run the MCP loop over any `AsyncRead`/`AsyncWrite`: stdin/stdout for the
    /// packaged binary, or an in-memory duplex / provider-supplied IPC for tests
    /// and native embeds. The backend hop is decided by the transport, not here.
    pub async fn run_on<R, W>(&mut self, reader: R, mut writer: W) -> Result<()>
    where
        R: tokio::io::AsyncBufRead + Unpin,
        W: tokio::io::AsyncWrite + Unpin,
    {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

        info!("MCP server starting (async IO)");
        let mut lines = reader.lines();
        while let Some(line) = lines.next_line().await? {
            if line.is_empty() {
                continue;
            }
            debug!("Received: {}", line);
            if let Some(resp) = self.handle_message(&line).await {
                let json = serde_json::to_string(&resp)?;
                debug!("Sending: {}", json);
                writer.write_all(json.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;
            }
        }
        info!("MCP server shutting down");
        Ok(())
    }

    /// Handle a single JSON-RPC message
    pub(crate) async fn handle_message(&mut self, message: &str) -> Option<JsonRpcResponse> {
        // Parse the request
        let request: JsonRpcRequest = match serde_json::from_str(message) {
            Ok(r) => r,
            Err(e) => {
                return Some(JsonRpcResponse::error(
                    Value::Null,
                    JsonRpcError::parse_error(e.to_string()),
                ));
            }
        };

        // Get the request ID (notifications have no ID)
        let id = match &request.id {
            Some(id) => id.clone(),
            None => {
                // This is a notification, handle but don't respond
                self.handle_notification(&request).await;
                return None;
            }
        };

        // Handle the method
        let result = self.handle_request(&request).await;

        Some(match result {
            Ok(value) => JsonRpcResponse::success(id, value),
            Err(error) => JsonRpcResponse::error(id, error),
        })
    }

    /// Handle a notification (no response expected)
    async fn handle_notification(&mut self, request: &JsonRpcRequest) {
        match request.method.as_str() {
            "notifications/initialized" => {
                info!("Client confirmed initialization");
            }
            "notifications/cancelled" => {
                warn!("Request cancelled by client");
            }
            _ => {
                debug!("Unknown notification: {}", request.method);
            }
        }
    }

    /// Handle a request and return the result or error
    async fn handle_request(&mut self, request: &JsonRpcRequest) -> Result<Value, JsonRpcError> {
        match request.method.as_str() {
            // MCP Protocol methods
            "initialize" => self.handle_initialize(&request.params),
            "ping" => Ok(json!({})),
            "tools/list" => self.handle_tools_list(),
            "tools/call" => self.handle_tools_call(&request.params).await,

            // Unknown method
            _ => Err(JsonRpcError::method_not_found(&request.method)),
        }
    }

    /// Handle initialize request
    fn handle_initialize(&mut self, params: &Option<Value>) -> Result<Value, JsonRpcError> {
        let params: InitializeParams = params
            .as_ref()
            .map(|p| serde_json::from_value(p.clone()))
            .transpose()
            .map_err(|e| JsonRpcError::invalid_params(e.to_string()))?
            .unwrap_or(InitializeParams {
                protocol_version: PROTOCOL_VERSION.to_string(),
                capabilities: ClientCapabilities::default(),
                client_info: None,
            });

        info!(
            "Initializing MCP server (client protocol: {})",
            params.protocol_version
        );

        if let Some(ref client) = params.client_info {
            info!(
                "Client: {} v{}",
                client.name,
                client.version.as_deref().unwrap_or("unknown")
            );
        }

        self.initialized = true;

        let result = InitializeResult {
            protocol_version: PROTOCOL_VERSION.to_string(),
            capabilities: ServerCapabilities {
                tools: ToolsCapability {
                    list_changed: false,
                },
            },
            server_info: ServerInfo {
                name: SERVER_NAME.to_string(),
                version: SERVER_VERSION.to_string(),
            },
        };

        serde_json::to_value(result).map_err(|e| JsonRpcError::internal_error(e.to_string()))
    }

    /// Handle tools/list request
    fn handle_tools_list(&self) -> Result<Value, JsonRpcError> {
        if !self.initialized {
            return Err(JsonRpcError::invalid_request("Server not initialized"));
        }

        let tools = self.tool_profile.filter_tools(all_tools());
        let result = ToolsListResult { tools };

        serde_json::to_value(result).map_err(|e| JsonRpcError::internal_error(e.to_string()))
    }

    /// Handle tools/call request
    async fn handle_tools_call(&self, params: &Option<Value>) -> Result<Value, JsonRpcError> {
        if !self.initialized {
            return Err(JsonRpcError::invalid_request("Server not initialized"));
        }

        let params: ToolCallParams = params
            .as_ref()
            .ok_or_else(|| JsonRpcError::invalid_params("params required"))?
            .clone()
            .pipe(serde_json::from_value)
            .map_err(|e| JsonRpcError::invalid_params(e.to_string()))?;

        info!("Tool call: {}", params.name);
        debug!("Arguments: {:?}", params.arguments);

        if let Some(refusal) = profile_refusal(self.tool_profile, &params) {
            warn!("Tool call refused by profile: {}", params.name);
            return serde_json::to_value(ToolCallResult::error(refusal))
                .map_err(|e| JsonRpcError::internal_error(e.to_string()));
        }

        let result = self
            .tool_handler
            .handle(&params.name, params.arguments)
            .await;

        let tool_result = match result {
            Ok(value) => ToolCallResult::success(render_tool_result(&value)),
            Err(e) => {
                error!("Tool error: {}", e);
                ToolCallResult::error(e.to_string())
            }
        };

        serde_json::to_value(tool_result).map_err(|e| JsonRpcError::internal_error(e.to_string()))
    }
}

/// How one tool result reaches the model.
///
/// A tool that answers with TEXT answers with text: rendered through the structured
/// formatter, a text result would be JSON-escaped onto a single line, and the line
/// ranges of `validate read` would mean nothing — the reconstruction of an artefact
/// depends on them (review of #1337, case 2).
pub(crate) fn render_tool_result(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => json_to_compact(other),
    }
}

/// Why this call is outside the session's tool profile, if it is. Refusal by
/// default: a withheld tool, or a withheld action of a tool that stays.
pub(crate) fn profile_refusal(profile: ToolProfile, params: &ToolCallParams) -> Option<String> {
    let action = params
        .arguments
        .as_ref()
        .and_then(|a| a.get("action"))
        .and_then(|a| a.as_str());
    let allowed = match action {
        Some(action) => profile.allows_action(&params.name, action),
        None => profile.allows_call_without_action(&params.name),
    };
    (!allowed).then(|| {
        let call = format!(
            "{}{}",
            params.name,
            action.map(|a| format!(".{a}")).unwrap_or_default()
        );
        if profile == ToolProfile::ReadOnly {
            return format!(
                "tool_not_in_profile: {call} is refused: this session is read-only \
                 (session en lecture seule), only actions that read are available \
                 (tool profile: {})",
                profile.name()
            );
        }
        format!(
            "tool_not_in_profile: {call} is not available to this session (tool profile: {})",
            profile.name()
        )
    })
}

/// Extension trait for pipe operator
trait Pipe: Sized {
    fn pipe<F, R>(self, f: F) -> R
    where
        F: FnOnce(Self) -> R,
    {
        f(self)
    }
}

impl<T> Pipe for T {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::router_client::RouterClient;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    fn call(name: &str, action: Option<&str>) -> ToolCallParams {
        let arguments = action.map(|a| json!({ "action": a }));
        serde_json::from_value(json!({ "name": name, "arguments": arguments })).unwrap()
    }

    #[tokio::test]
    async fn stream_only_writes_newline_delimited_responses_for_requests() {
        let mut server = McpServer::new(RouterClient::new(axum::Router::new(), None));
        let input = concat!(
            "\n",
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
            "\n"
        );
        let mut output = Vec::new();
        server.run_on(input.as_bytes(), &mut output).await.unwrap();
        let output = std::str::from_utf8(&output).unwrap();
        assert!(output.ends_with('\n'));
        let replies: Vec<Value> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(replies.len(), 2);
        assert_eq!(replies[0]["id"], 1);
        assert_eq!(replies[0]["result"]["serverInfo"]["name"], SERVER_NAME);
        assert_eq!(replies[1], json!({"jsonrpc": "2.0", "id": 2, "result": {}}));
    }

    #[test]
    fn a_restricted_session_is_refused_the_withheld_calls() {
        let r = ToolProfile::Restricted;
        for (tool, action) in [
            ("plan", Some("run")),
            ("plan", Some("delegate_task")),
            ("chat", Some("send_message")),
            ("admin", Some("sync_directory")),
            ("admin", None),
        ] {
            let refusal = profile_refusal(r, &call(tool, action));
            assert!(
                refusal
                    .as_deref()
                    .is_some_and(|m| m.starts_with("tool_not_in_profile")),
                "{tool} {action:?} must be refused, got {refusal:?}"
            );
        }
        assert_eq!(profile_refusal(r, &call("plan", Some("get"))), None);
        assert_eq!(profile_refusal(r, &call("note", Some("create"))), None);
    }

    fn refusal_text(profile: ToolProfile, tool: &str, action: Option<&str>) -> Option<String> {
        profile_refusal(profile, &call(tool, action))
    }

    /// One test over every mixed tool: a write action is refused with the
    /// read-only message, a read action goes through. Driven by the table that
    /// `every_action_of_the_tool_list_is_classified` keeps complete.
    #[test]
    fn a_read_only_session_runs_the_reads_of_every_mixed_tool_and_refuses_its_writes() {
        use crate::auth::tool_profile::ACTION_CLASSES;
        let r = ToolProfile::ReadOnly;
        for (tool, reads, writes) in ACTION_CLASSES {
            assert!(!reads.is_empty() && !writes.is_empty(), "{tool} is mixed");
            for read in *reads {
                let allowed = refusal_text(r, tool, Some(read));
                // The restricted profile's own withholdings (rfc status) still apply.
                if ToolProfile::Restricted.allows_action(tool, read) {
                    assert_eq!(allowed, None, "{tool}.{read} reads");
                }
            }
            for write in *writes {
                let refusal = refusal_text(r, tool, Some(write)).unwrap_or_else(|| {
                    panic!("{tool}.{write} writes and must be refused to a read-only session")
                });
                assert!(
                    refusal.starts_with("tool_not_in_profile")
                        && refusal.contains("read-only")
                        && refusal.contains("session en lecture seule")
                        && refusal.contains(&format!("{tool}.{write}")),
                    "{refusal}"
                );
                // The same call is fine for a session that is not read-only.
                assert_eq!(refusal_text(ToolProfile::Full, tool, Some(write)), None);
            }
        }
    }

    #[test]
    fn the_named_mixed_tools_of_the_task_are_cut_at_the_action() {
        let r = ToolProfile::ReadOnly;
        for (tool, write, read) in [
            ("task", "create", "list"),
            ("plan", "update_status", "get"),
            ("step", "update", "list"),
            ("note", "create", "search"),
            ("decision", "add", "get"),
            ("milestone", "add_task", "get_progress"),
            ("release", "create", "list"),
            ("project", "sync", "get"),
            ("workspace", "update", "get_overview"),
            ("commit", "create", "get_file_history"),
            ("constraint", "add", "list"),
            ("resource", "create", "list"),
            ("component", "create", "get"),
            ("chat", "send_message", "list_messages"),
        ] {
            assert!(
                refusal_text(r, tool, Some(write)).is_some(),
                "{tool}.{write}"
            );
            assert_eq!(refusal_text(r, tool, Some(read)), None, "{tool}.{read}");
        }
    }

    #[test]
    fn a_read_only_session_refuses_what_it_cannot_classify() {
        let r = ToolProfile::ReadOnly;
        // No action, a non-string action, an unknown action, an unknown tool, a legacy
        // alias that reaches the same handler, an external server's tool.
        assert!(refusal_text(r, "task", None).is_some());
        let numeric: ToolCallParams =
            serde_json::from_value(json!({ "name": "task", "arguments": { "action": 7 } }))
                .unwrap();
        assert!(profile_refusal(r, &numeric).is_some());
        assert!(refusal_text(r, "task", Some("an_action_added_tomorrow")).is_some());
        assert!(refusal_text(r, "a_tool_added_tomorrow", Some("list")).is_some());
        assert!(refusal_text(r, "create_task", Some("create")).is_some());
        assert!(refusal_text(r, "list_tasks", None).is_some());
        assert!(refusal_text(r, "other::create_thing", None).is_some());
        // The tools the restricted profile withholds stay withheld.
        assert!(refusal_text(r, "admin", Some("watch_status")).is_some());
        assert!(refusal_text(r, "vault", Some("list_available")).is_some());
    }

    #[test]
    fn the_full_profile_refuses_nothing() {
        for (tool, action) in [
            ("plan", Some("run")),
            ("admin", None),
            ("chat", Some("send_message")),
        ] {
            assert_eq!(
                profile_refusal(ToolProfile::Full, &call(tool, action)),
                None
            );
        }
    }

    #[test]
    fn test_parse_initialize_request() {
        let request = r#"{"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"claude-code","version":"1.0"}},"id":1}"#;
        let req: JsonRpcRequest = serde_json::from_str(request).unwrap();
        assert_eq!(req.method, "initialize");
        assert!(req.params.is_some());
    }

    #[test]
    fn test_parse_tools_list_request() {
        let request = r#"{"jsonrpc":"2.0","method":"tools/list","id":2}"#;
        let req: JsonRpcRequest = serde_json::from_str(request).unwrap();
        assert_eq!(req.method, "tools/list");
    }

    #[test]
    fn test_parse_tools_call_request() {
        let request = r#"{"jsonrpc":"2.0","method":"tools/call","params":{"name":"list_projects","arguments":{}},"id":3}"#;
        let req: JsonRpcRequest = serde_json::from_str(request).unwrap();
        assert_eq!(req.method, "tools/call");

        let params: ToolCallParams = serde_json::from_value(req.params.unwrap()).unwrap();
        assert_eq!(params.name, "list_projects");
    }

    #[test]
    fn test_success_response() {
        let resp = JsonRpcResponse::success(Value::Number(1.into()), json!({"status": "ok"}));
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("\"result\""));
        assert!(json.contains("\"status\""));
    }

    #[test]
    fn test_error_response() {
        let resp = JsonRpcResponse::error(
            Value::Number(1.into()),
            JsonRpcError::method_not_found("unknown"),
        );
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("\"error\""));
        assert!(json.contains("-32601"));
    }
}
