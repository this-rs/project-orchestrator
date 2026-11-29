//! MCP Server Binary — HTTP Proxy Mode
//!
//! This binary runs a lightweight MCP server that proxies tool calls to the
//! project-orchestrator REST API. It communicates over stdio for integration
//! with Claude Code and other MCP clients.
//!
//! # Environment Variables
//!
//! - `PO_SERVER_URL` (required): REST API base URL (e.g. `http://127.0.0.1:8080`)
//! - `PO_AUTH_TOKEN` (optional): JWT session token for authenticated requests
//!
//! # Architecture
//!
//! The MCP server is a thin proxy: it receives MCP tool calls over stdio,
//! translates them to HTTP REST requests, and returns the results. It does NOT
//! connect to Neo4j, Meilisearch, or any other backend directly — all state
//! lives in the REST API server.
//!
//! # Claude Code Integration
//!
//! Add to your Claude Code MCP settings (e.g., `~/.claude/mcp.json`):
//!
//! ```json
//! {
//!   "mcpServers": {
//!     "project-orchestrator": {
//!       "command": "/path/to/mcp_server",
//!       "env": {
//!         "PO_SERVER_URL": "http://127.0.0.1:8080",
//!         "PO_AUTH_TOKEN": "<jwt-session-token>"
//!       }
//!     }
//!   }
//! }
//! ```
#[allow(unused_imports)]
use project_orchestrator::neo4j::traits::*;

use anyhow::Result;
use project_orchestrator::mcp::{McpHttpClient, McpServer};
use tracing::{error, info};
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

#[tokio::main]
async fn main() -> Result<()> {
    // Load .env if present
    let _ = dotenvy::dotenv();

    // Initialize logging (to stderr to keep stdout clean for MCP)
    tracing_subscriber::registry()
        .with(fmt::layer().with_writer(std::io::stderr))
        .with(EnvFilter::from_default_env().add_directive("project_orchestrator=info".parse()?))
        .init();

    // Native mode: relay MCP JSON-RPC between stdio and the engine's private
    // channel. The ENGINE runs the McpServer/ToolHandler (it enforces the tool
    // profile and reaches its in-process router); this process interprets nothing.
    #[cfg(any(unix, windows))]
    if let Some((endpoint, token)) = project_orchestrator::mcp::channel::endpoint_from_env() {
        info!("MCP server in native relay mode (private channel, no HTTP)");
        project_orchestrator::mcp::channel::relay(endpoint, token).await?;
        return Ok(());
    }

    // The engine marked this child native (no HTTP listener there): never HTTP, whatever
    // its environment holds (a `.env` in the chat's directory may supply PO_SERVER_URL).
    if project_orchestrator::mcp::channel_caps::native_marked(|k| std::env::var(k).ok()) {
        anyhow::bail!(
            "Native desktop: the engine's private channel is not reachable (PO_MCP_CHANNEL unset). There is no HTTP fallback."
        );
    }

    // HTTP mode is the explicit opt-in (standalone / server enabled). No HTTP
    // fallback when neither variable is set: a desktop OFF install has a channel.
    let http_client = match McpHttpClient::from_env() {
        Some(client) => client,
        None => anyhow::bail!(
            "Neither PO_MCP_CHANNEL (native) nor PO_SERVER_URL (HTTP) is set. \
             A desktop install exposes a private channel; a standalone server sets PO_SERVER_URL. \
             There is no HTTP fallback in desktop OFF mode."
        ),
    };
    info!("MCP server in HTTP mode (PO_SERVER_URL)");
    let mut server = McpServer::new(http_client);
    if let Err(e) = server.run().await {
        error!("MCP server error: {}", e);
        return Err(e);
    }

    Ok(())
}
