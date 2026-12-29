//! The tool servers that the base remembers: they are plugged in again when this one starts, and those that do not answer
//! then are still known, to be tried again or forgotten.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use chrono::Utc;
use serde_json::{json, Value};
use uuid::Uuid;

use super::circuit_breaker::CircuitState;
use super::client::McpTransportConfig;
use super::registry::{self, ConnectionStatus, ServerStats, ServerSummary, SharedRegistry};
use super::McpTransport;
use crate::neo4j::models::McpServerNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;

/// What the base keeps of a server that has just been plugged in: all that it takes to do it again.
pub fn node_of(config: &McpTransportConfig, server: &ServerSummary) -> McpServerNode {
    let nothing = HashMap::new();
    let (kind, url, command, args, env, headers) = match &config.transport {
        McpTransport::Stdio { command, args, env } => (
            "stdio",
            None,
            Some(command),
            Some(json!(args)),
            env,
            &nothing,
        ),
        McpTransport::Sse { url, headers } => ("sse", Some(url), None, None, &nothing, headers),
        McpTransport::StreamableHttp { url, headers } => {
            let kind = "streamable_http";
            (kind, Some(url), None, None, &nothing, headers)
        }
    };
    let secrets = json!({"env": env, "headers": headers});
    let now = Utc::now();
    McpServerNode {
        id: Uuid::new_v4(),
        // Of no project: it serves them all.
        project_id: Uuid::nil(),
        server_id: config.server_id.clone(),
        display_name: server.display_name.clone(),
        transport_type: kind.to_string(),
        transport_url: url.cloned(),
        transport_command: command.cloned(),
        transport_args: args.map(|args| args.to_string()),
        transport_secrets: (!env.is_empty() || !headers.is_empty()).then(|| secrets.to_string()),
        status: "connected".to_string(),
        protocol_version: server.protocol_version.clone(),
        server_name: server.server_name.clone(),
        tool_count: server.tool_count,
        created_at: now,
        updated_at: Some(now),
        last_connected_at: Some(now),
    }
}

/// How to plug in again a server that the base remembers.
pub fn config_of(node: &McpServerNode) -> anyhow::Result<McpTransportConfig> {
    let read = |json: &Option<String>| -> Value {
        let read = json.as_deref().and_then(|it| serde_json::from_str(it).ok());
        read.unwrap_or_default()
    };
    let secrets = read(&node.transport_secrets);
    let map = |of: &str| -> HashMap<String, String> {
        serde_json::from_value(secrets[of].clone()).unwrap_or_default()
    };
    let url = || node.transport_url.clone().context("its URL is missing");
    let transport = match node.transport_type.as_str() {
        "stdio" => McpTransport::Stdio {
            command: node
                .transport_command
                .clone()
                .context("its command is missing")?,
            args: serde_json::from_value(read(&node.transport_args)).unwrap_or_default(),
            env: map("env"),
        },
        "sse" => McpTransport::Sse {
            url: url()?,
            headers: map("headers"),
        },
        "streamable_http" => McpTransport::StreamableHttp {
            url: url()?,
            headers: map("headers"),
        },
        other => anyhow::bail!("unknown transport type '{other}'"),
    };
    Ok(McpTransportConfig {
        server_id: node.server_id.clone(),
        display_name: Some(node.display_name.clone()),
        transport,
    })
}

/// A server that is known, and not plugged in.
pub fn out(node: McpServerNode) -> ServerSummary {
    ServerSummary {
        id: node.server_id,
        display_name: node.display_name,
        status: ConnectionStatus::Disconnected,
        transport_type: node.transport_type,
        tool_count: node.tool_count,
        connected_at: node.last_connected_at.unwrap_or(node.created_at),
        stats: ServerStats::new().into(),
        circuit_breaker_state: CircuitState::Closed,
        server_name: node.server_name,
        protocol_version: node.protocol_version,
    }
}

/// At start, the network, the package runner or the PATH may not be there on the first try.
const TRIES: u32 = 3;
const A_TRY: Duration = Duration::from_secs(30);

/// Plugs in again every server that the base remembers.
pub async fn restore(registry: SharedRegistry, store: Arc<dyn GraphStore>) {
    let saved = match store.list_all_mcp_servers().await {
        Ok(saved) => saved,
        Err(error) => {
            tracing::warn!(%error, "MCP federation: failed to load saved servers");
            return;
        }
    };
    // Several projects may have named the same one.
    let mut seen = HashSet::new();
    for server in saved {
        if !seen.insert(server.server_id.clone()) {
            continue;
        }
        let id = &server.server_id;
        match plug_in_again(&registry, &server).await {
            Ok(()) => tracing::info!(server = %id, "MCP federation: restored"),
            Err(error) => {
                tracing::warn!(server = %id, "MCP federation: failed to restore: {error:#}");
                let status = store.update_mcp_server_status(server.id, "disconnected");
                if let Err(error) = status.await {
                    tracing::debug!(server = %id, %error, "its status stays");
                }
            }
        }
    }
}

async fn plug_in_again(registry: &SharedRegistry, server: &McpServerNode) -> anyhow::Result<()> {
    let config = config_of(server)?;
    let mut tried = 0;
    loop {
        tried += 1;
        let plugged = registry::connect(registry, config.clone());
        let why = match tokio::time::timeout(A_TRY, plugged).await {
            Ok(Ok(_)) => return Ok(()),
            Ok(Err(why)) => why.into(),
            Err(_) => anyhow::anyhow!("no answer in {}s", A_TRY.as_secs()),
        };
        if tried == TRIES {
            return Err(why);
        }
        tokio::time::sleep(Duration::from_secs(10) * tried).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is kept of a server is what it takes to plug it in again, whatever it is reached by.
    #[test]
    fn a_server_is_plugged_in_again_the_way_it_was() {
        let map = |of: &str| HashMap::from([(of.to_string(), "value".to_string())]);
        for transport in [
            McpTransport::Stdio {
                command: "npx".into(),
                args: vec!["-y".into(), "a server".into()],
                env: map("TOKEN"),
            },
            McpTransport::Sse {
                url: "http://there/sse".into(),
                headers: map("authorization"),
            },
            McpTransport::StreamableHttp {
                url: "http://there/mcp".into(),
                headers: HashMap::new(),
            },
        ] {
            let config = McpTransportConfig {
                server_id: "there".into(),
                display_name: Some("There".into()),
                transport,
            };
            let mut server = out(node_of(
                &config,
                &ServerSummary {
                    id: "there".into(),
                    display_name: "There".into(),
                    status: ConnectionStatus::Connected,
                    transport_type: "any".into(),
                    tool_count: 2,
                    connected_at: Utc::now(),
                    stats: ServerStats::new().into(),
                    circuit_breaker_state: CircuitState::Closed,
                    server_name: Some("a server".into()),
                    protocol_version: Some("2025-03-26".into()),
                },
            ));
            assert_eq!(server.status, ConnectionStatus::Disconnected);
            server.status = ConnectionStatus::Connected;
            let node = node_of(&config, &server);
            let names = (
                node.server_name.as_deref(),
                node.protocol_version.as_deref(),
            );
            assert_eq!(names, (Some("a server"), Some("2025-03-26")));
            let again = config_of(&node).unwrap();
            assert_eq!(json!(again), json!(config));
        }
        let lost = McpServerNode {
            transport_type: "pigeon".into(),
            ..node_without_transport()
        };
        assert!(config_of(&lost).is_err());
        assert!(config_of(&node_without_transport()).is_err());
    }

    fn node_without_transport() -> McpServerNode {
        McpServerNode {
            id: Uuid::new_v4(),
            project_id: Uuid::nil(),
            server_id: "lost".into(),
            display_name: "lost".into(),
            transport_type: "stdio".into(),
            transport_url: None,
            transport_command: None,
            transport_args: None,
            transport_secrets: None,
            status: "connected".into(),
            protocol_version: None,
            server_name: None,
            tool_count: 0,
            created_at: Utc::now(),
            updated_at: None,
            last_connected_at: None,
        }
    }
}
