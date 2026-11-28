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
#[cfg(unix)]
use project_orchestrator::mcp::ChannelClient;
use project_orchestrator::mcp::{McpHttpClient, McpServer};
use tracing::{error, info};
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

/// Choose the backend hop: the private channel (native desktop, no HTTP) when
/// the engine injected one, else the explicit HTTP opt-in. There is **no** HTTP
/// fallback when neither is set: a desktop OFF install has a channel and nothing
/// else, and a standalone server sets `PO_SERVER_URL` on purpose.
fn build_server() -> Result<McpServer> {
    #[cfg(unix)]
    if let Some(client) = ChannelClient::from_env() {
        info!("MCP server in native mode (private channel, no HTTP)");
        return Ok(McpServer::new(client));
    }
    if let Some(http_client) = McpHttpClient::from_env() {
        info!("MCP server in HTTP mode (PO_SERVER_URL)");
        return Ok(McpServer::new(http_client));
    }
    anyhow::bail!(
        "Neither PO_MCP_CHANNEL (native) nor PO_SERVER_URL (HTTP) is set. \
         A desktop install exposes a private channel; a standalone server sets PO_SERVER_URL. \
         There is no HTTP fallback in desktop OFF mode."
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    // Load .env if present
    let _ = dotenvy::dotenv();

    // Initialize logging (to stderr to keep stdout clean for MCP)
    tracing_subscriber::registry()
        .with(fmt::layer().with_writer(std::io::stderr))
        .with(EnvFilter::from_default_env().add_directive("project_orchestrator=info".parse()?))
        .init();

    let mut server = build_server()?;

    if let Err(e) = server.run().await {
        error!("MCP server error: {}", e);
        return Err(e);
    }

    Ok(())
}
