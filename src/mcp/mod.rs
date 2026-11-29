//! MCP (Model Context Protocol) server implementation
//!
//! This module provides an MCP server that exposes the orchestrator API
//! as tools for Claude Code and other MCP clients.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod channel;
pub mod channel_caps;
pub mod formatter;
pub mod handlers;
pub mod http_client;
pub mod http_transport;
pub mod pipeline_handler;
pub mod protocol;
pub mod response_budget;
pub mod router_client;
pub mod server;
pub mod tools;
pub mod transport;

pub use http_client::McpHttpClient;
pub use protocol::*;
pub use router_client::RouterClient;
pub use server::McpServer;
pub use transport::ToolTransport;
