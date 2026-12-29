//! The tool servers of others that PO is plugged into: their tools are given to the assistants with its own.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ToolServer {
    /// Its name for the assistants: that of its tools starts with it.
    pub id: String,
    pub display_name: String,
    pub status: Plugged,
    /// `stdio`, `sse`, `streamable_http`.
    pub transport_type: String,
    pub tool_count: usize,
    pub connected_at: DateTime<Utc>,
    pub stats: Calls,
    pub circuit_breaker_state: Circuit,
    /// What it calls itself.
    pub server_name: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Plugged {
    Connected,
    Disconnected,
    Error,
    Reconnecting,
}

/// Whether calls go through: after too many failures they are stopped for a while, then a few are tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Circuit {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Calls {
    pub call_count: u64,
    pub error_count: u64,
    /// In milliseconds. None: nobody called it yet.
    pub latency_p50: Option<u64>,
    pub latency_p95: Option<u64>,
    /// From 0 to 1.
    pub error_rate: f64,
    pub last_call_at: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
}

/// One of its tools, and what was learnt of it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ServedTool {
    pub name: String,
    /// `server::tool`.
    pub fqn: String,
    pub description: String,
    /// A JSON schema.
    pub input_schema: Value,
    pub category: Does,
    /// Those of PO that look like it, the closest first, from 0 to 1.
    pub similar_internal: Vec<(String, f32)>,
    /// Those that only read are tried when it is plugged in.
    pub profile: Option<Tried>,
    /// The rule by which an assistant that calls it is refused.
    pub refused_by: Option<Refusal>,
}

/// What a tool does, as its name lets one think.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Does {
    Query,
    Search,
    Create,
    Mutation,
    Delete,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Tried {
    pub latency_ms: u64,
    /// `object`, `array`, `scalar`, `error`, `not_probed`.
    pub response_shape: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    /// It changes something, or nothing says what it does.
    AllowMutations,
    /// Its server is not one of those that are named.
    AllowedServers,
    #[serde(other)]
    Other,
}

impl ServedTool {
    /// What it takes: each name, and whether it cannot do without it. Those first.
    pub fn takes(&self) -> Vec<(String, bool)> {
        let needed = self.input_schema["required"].as_array();
        let needed = |name: &str| needed.is_some_and(|all| all.iter().any(|it| it == name));
        let all = self.input_schema["properties"].as_object();
        let all = all.into_iter().flat_map(|all| all.keys());
        let mut all: Vec<_> = all.map(|name| (name.clone(), needed(name))).collect();
        all.sort_by_key(|it| !it.1);
        all
    }
}

/// How to reach one: a program that the server starts, or an address.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "transport", rename_all = "snake_case")]
pub enum Reached {
    Stdio {
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
    },
    Sse {
        url: String,
        headers: BTreeMap<String, String>,
    },
    StreamableHttp {
        url: String,
        headers: BTreeMap<String, String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToPlugIn {
    pub server_id: String,
    pub display_name: String,
    #[serde(flatten)]
    pub reached: Reached,
}

/// How many of its tools were tried again, of how many.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct TriedAgain {
    pub probed: usize,
    pub total: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn how_one_is_reached_is_said_beside_its_name() {
        let env = BTreeMap::from([("TOKEN".to_string(), "x".to_string())]);
        let asked = ToPlugIn {
            server_id: "files".into(),
            display_name: "Files".into(),
            reached: Reached::Stdio {
                command: "npx".into(),
                args: vec!["-y".into()],
                env,
            },
        };
        let says = json!({
            "server_id": "files", "display_name": "Files", "transport": "stdio",
            "command": "npx", "args": ["-y"], "env": {"TOKEN": "x"},
        });
        assert_eq!(json!(asked), says);
        let url = Reached::StreamableHttp {
            url: "http://a".into(),
            headers: BTreeMap::new(),
        };
        assert_eq!(json!(url)["transport"], "streamable_http");
    }
}
