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
    // Native mode is decided BEFORE dotenv, from the REAL env the engine injects:
    // PO_MCP_TRANSPORT=native is the bootstrap's marker (preserved here) and
    // PO_MCP_CHANNEL names the endpoint. A leftover .env must never flip the child
    // to HTTP, nor to a decoy PO_SERVER_URL.
    let native_requested = std::env::var("PO_MCP_TRANSPORT")
        .map(|v| v.eq_ignore_ascii_case("native"))
        .unwrap_or(false);
    #[cfg(any(unix, windows))]
    {
        if let Some((endpoint, token)) = project_orchestrator::mcp::channel::endpoint_from_env() {
            init_logging();
            info!("MCP server in native relay mode (private channel, no HTTP)");
            // Force the exit on BOTH outcomes: a normal return leaves the relay's
            // blocked stdin read pending (tokio::io::stdin cannot cancel it), which
            // would stall runtime shutdown and the parent's EOF wait — and the error
            // path must not fall back to HTTP either.
            match project_orchestrator::mcp::channel::relay(endpoint, token).await {
                Ok(()) => std::process::exit(0),
                Err(e) => {
                    error!("MCP native relay failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        if native_requested {
            // PO_MCP_TRANSPORT=native but no channel endpoint: never fall back to
            // HTTP / a decoy URL; fail loudly.
            init_logging();
            error!("PO_MCP_TRANSPORT=native is set but PO_MCP_CHANNEL is unset");
            std::process::exit(2);
        }
    }
    #[cfg(not(any(unix, windows)))]
    let _ = native_requested;

    // Standalone / server mode is the explicit opt-in; dotenv may supply
    // PO_SERVER_URL here (it never decides the native path above).
    let _ = dotenvy::dotenv();
    init_logging();

    let http_client = match McpHttpClient::from_env() {
        Some(client) => client,
        None => anyhow::bail!(
            "Neither PO_MCP_TRANSPORT=native/PO_MCP_CHANNEL (native) nor PO_SERVER_URL (HTTP) is set. \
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

/// Initialise stderr logging. `try_init` keeps a double call harmless; the native
/// and HTTP branches are mutually exclusive.
fn init_logging() {
    let _ = tracing_subscriber::registry()
        .with(fmt::layer().with_writer(std::io::stderr))
        .with(
            EnvFilter::from_default_env().add_directive(
                "project_orchestrator=info"
                    .parse()
                    .expect("static directive"),
            ),
        )
        .try_init();
}
