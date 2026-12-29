//! The tool servers of others that this one is plugged into: their tools are given to the agents with those of PO.
//!
//! - `GET`, `POST`   `/api/mcp-federation/servers`
//! - `GET`, `DELETE` `/api/mcp-federation/servers/{id}`
//! - `GET   /api/mcp-federation/servers/{id}/tools`
//! - `POST  /api/mcp-federation/servers/{id}/probe`, `/reconnect`
//!
//! Those that are plugged in are in the memory of this server ([`registry`]); the base remembers them, for when it
//! starts again ([`saved`]).

use std::collections::{HashMap, HashSet};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use super::code::{Answer, Server};
use super::{said, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::mcp_federation::client::McpTransportConfig;
use crate::mcp_federation::registry::{self, FederationError, ServerSummary};
use crate::mcp_federation::{saved, DiscoveredTool, McpTransport};
use crate::neo4j::models::McpServerNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "federation",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let servers = Router::new()
        .route("/api/mcp-federation/servers", get(servers).post(plug_in))
        .route(
            "/api/mcp-federation/servers/{id}",
            get(one).delete(take_out),
        )
        .route("/api/mcp-federation/servers/{id}/tools", get(tools))
        .route("/api/mcp-federation/servers/{id}/probe", post(probe))
        .route(
            "/api/mcp-federation/servers/{id}/reconnect",
            post(reconnect),
        )
        .with_state(state.clone());
    vec![Entity::new("tool_server", "tool_servers", servers)]
}

impl From<FederationError> for AppError {
    fn from(why: FederationError) -> Self {
        let says = why.to_string();
        match why {
            FederationError::Taken(_) => Self::Conflict(says),
            FederationError::Unknown(_) => Self::NotFound(says),
            // Who plugs it in is told why: its command is not there, it does not answer, it refuses the token.
            FederationError::Unreachable(..) => Self::BadGateway(says),
        }
    }
}

fn unknown(id: &str) -> AppError {
    AppError::NotFound(format!("MCP server '{id}' not found"))
}

/// What the base remembers of a server.
async fn remembered(state: &OrchestratorState, id: &str) -> Result<Option<McpServerNode>> {
    let saved = state.orchestrator.neo4j().list_all_mcp_servers().await?;
    Ok(saved.into_iter().find(|server| server.server_id == id))
}

/// Those that are plugged in, and those that did not answer when this server started: they are tried again, or forgotten.
async fn servers(State(state): Server) -> Answer<Vec<ServerSummary>> {
    let mut servers = state.mcp_registry.read().await.list();
    let mut known: HashSet<String> = servers.iter().map(|server| server.id.clone()).collect();
    for server in state.orchestrator.neo4j().list_all_mcp_servers().await? {
        if known.insert(server.server_id.clone()) {
            servers.push(saved::out(server));
        }
    }
    servers.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(Json(servers))
}

async fn one(State(state): Server, Path(id): Path<String>) -> Answer<ServerSummary> {
    let plugged_in = state.mcp_registry.read().await.list();
    if let Some(server) = plugged_in.into_iter().find(|server| server.id == id) {
        return Ok(Json(server));
    }
    let out = remembered(&state, &id).await?.map(saved::out);
    out.map(Json).ok_or_else(|| unknown(&id))
}

#[derive(Deserialize)]
struct ToPlugIn {
    /// Its name here: that of its tools starts with it.
    server_id: String,
    display_name: Option<String>,
    /// `stdio` with `command`, `args` and `env`; `sse` or `streamable_http` with `url` and `headers`.
    transport: String,
    command: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: HashMap<String, String>,
    url: Option<String>,
    #[serde(default)]
    headers: HashMap<String, String>,
}

impl ToPlugIn {
    fn config(self) -> Result<McpTransportConfig> {
        said("server_id", &self.server_id)?;
        let kind = self.transport.as_str();
        let needed = |what: &str, given: Option<String>| {
            let why = || AppError::BadRequest(format!("'{what}' is required for {kind} transport"));
            given.ok_or_else(why)
        };
        let transport = match kind {
            "stdio" => McpTransport::Stdio {
                command: needed("command", self.command)?,
                args: self.args,
                env: self.env,
            },
            "sse" => McpTransport::Sse {
                url: needed("url", self.url)?,
                headers: self.headers,
            },
            "streamable_http" => McpTransport::StreamableHttp {
                url: needed("url", self.url)?,
                headers: self.headers,
            },
            other => {
                let why =
                    format!("Unknown transport '{other}'. Expected: stdio, sse, streamable_http");
                return Err(AppError::BadRequest(why));
            }
        };
        Ok(McpTransportConfig {
            server_id: self.server_id,
            display_name: self.display_name,
            transport,
        })
    }
}

/// Goes to its end when nobody waits for it any more: a server that was started is not left behind.
async fn plug_in(
    State(state): Server,
    Json(asked): Json<ToPlugIn>,
) -> Result<(StatusCode, Json<ServerSummary>)> {
    let config = asked.config()?;
    let plugged = tokio::spawn(async move {
        let server = registry::connect(&state.mcp_registry, config.clone()).await?;
        // One that the base does not keep serves until this server stops.
        let node = saved::node_of(&config, &server);
        if let Err(error) = remember(&state, &node).await {
            tracing::warn!(server = %node.server_id, %error, "a tool server will not be plugged in again");
        }
        Ok::<_, FederationError>(server)
    });
    let server = plugged.await.map_err(|e| AppError::Internal(e.into()))??;
    Ok((StatusCode::CREATED, Json(server)))
}

/// In the place of the one that had this name, if it did not answer when this server started.
async fn remember(state: &OrchestratorState, server: &McpServerNode) -> anyhow::Result<()> {
    let store = state.orchestrator.neo4j();
    let id = &server.server_id;
    store.delete_mcp_server_by_server_id(id).await?;
    store.create_mcp_server(server).await
}

fn done(id: String, message: &str) -> Json<Value> {
    Json(json!({"success": true, "server_id": id, "message": message}))
}

/// Out of this server, and out of what the base remembers: one that does not answer can be forgotten too.
async fn take_out(State(state): Server, Path(id): Path<String>) -> Answer<Value> {
    let known = remembered(&state, &id).await?;
    match registry::disconnect(&state.mcp_registry, &id).await {
        Err(FederationError::Unknown(_)) if known.is_some() => {}
        taken => taken?,
    }
    let store = state.orchestrator.neo4j();
    store.delete_mcp_server_by_server_id(&id).await?;
    Ok(done(id, "Server disconnected successfully"))
}

async fn tools(State(state): Server, Path(id): Path<String>) -> Answer<Value> {
    let there = {
        let registry = state.mcp_registry.read().await;
        let policy = registry.security_policy();
        // An assistant that calls one that is refused is told so: whoever looks at them is told before.
        let said = |tool: &DiscoveredTool| {
            let allowed = policy.enforce(&id, &tool.name, &tool.category);
            let mut said = json!(tool);
            said["refused_by"] = json!(allowed.err().map(|why| why.rule));
            said
        };
        let there = registry.get(&id);
        there.map(|server| Value::from_iter(server.discovered_tools.iter().map(said)))
    };
    match there {
        Some(tools) => Ok(Json(tools)),
        // It is known, and gives nothing.
        None if remembered(&state, &id).await?.is_some() => Ok(Json(json!([]))),
        None => Err(unknown(&id)),
    }
}

/// Tries those of its tools that only read.
async fn probe(State(state): Server, Path(id): Path<String>) -> Answer<Value> {
    let (probed, total) = registry::probe(&state.mcp_registry, &id).await?;
    let says = json!({"server_id": id, "probed": probed, "total": total});
    Ok(Json(says))
}

/// The way it was plugged in, whether it is still there or did not answer when this server started.
async fn reconnect(State(state): Server, Path(id): Path<String>) -> Answer<Value> {
    let known = remembered(&state, &id).await?;
    let again = registry::reconnect(&state.mcp_registry, &id).await;
    match (again, &known) {
        (Err(FederationError::Unknown(_)), Some(node)) => {
            registry::connect(&state.mcp_registry, saved::config_of(node)?).await?;
        }
        (again, _) => drop(again?),
    }
    if let Some(node) = known {
        let store = state.orchestrator.neo4j();
        store.update_mcp_server_status(node.id, "connected").await?;
    }
    Ok(done(id, "Server reconnected successfully"))
}
