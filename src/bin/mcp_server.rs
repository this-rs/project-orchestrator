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
    // NATIVE MODE IS DECIDED BEFORE dotenv: the engine injects PO_MCP_CHANNEL into
    // the REAL environment; a leftover .env must never flip the child to HTTP, nor
    // to a decoy PO_SERVER_URL. If the channel is set but its endpoint is
    // unavailable, the relay errors and the process exits — never an HTTP fallback.
    #[cfg(any(unix, windows))]
    if let Some((endpoint, token)) = project_orchestrator::mcp::channel::endpoint_from_env() {
        init_logging();
        info!("MCP server in native relay mode (private channel, no HTTP)");
        // The stdin read is blocking and cannot be cancelled by Tokio. Exit directly
        // on both outcomes so a lingering read cannot stall the parent's EOF wait.
        match project_orchestrator::mcp::channel::relay(endpoint, token).await {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                error!("MCP native relay failed: {e}");
                std::process::exit(1);
            }
        }
    }

    // The engine marked this child native, yet handed it no channel (bind failed, no
    // token for the session): refuse HERE, from the real environment and before
    // dotenv, so a `.env` in the chat's directory can never supply a PO_SERVER_URL.
    if project_orchestrator::mcp::channel_caps::native_marked(|k| std::env::var(k).ok()) {
        init_logging();
        anyhow::bail!(
            "Native desktop: the engine's private channel is not reachable (PO_MCP_CHANNEL unset). There is no HTTP fallback."
        );
    }

    // Standalone / server mode is the explicit opt-in; dotenv may supply
    // PO_SERVER_URL here (it never decides the native path above).
    let _ = dotenvy::dotenv();
    init_logging();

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
