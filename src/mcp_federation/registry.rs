//! MCP Server Registry — manages connections to external MCP servers.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use super::circuit_breaker::{CircuitBreaker, CircuitState};
use super::client::{create_client, McpClient, McpTransportConfig};
use super::discovery::{
    DiscoveredTool, InferredCategory, InternalToolDescriptor, IntrospectorConfig, ToolIntrospector,
};
use super::prober::{ProberConfig, ToolProber};
use super::security::{McpSecurityPolicy, PolicyViolation, SecurityEnforcer};
use super::{ExternalToolInfo, McpTransport, ServerId, ToolFqn};
use crate::embeddings::EmbeddingProvider;

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

/// Connection status of an external MCP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionStatus {
    Connected,
    Disconnected,
    Error,
    Reconnecting,
}

/// Statistics for an external MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerStats {
    pub call_count: u64,
    pub error_count: u64,
    pub latency_samples: Vec<u64>,
    pub last_call_at: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
}

impl ServerStats {
    pub fn new() -> Self {
        Self {
            call_count: 0,
            error_count: 0,
            latency_samples: Vec::new(),
            last_call_at: None,
            last_error: None,
        }
    }

    /// Record a call outcome.
    pub fn record_call(&mut self, latency_ms: u64, success: bool) {
        self.call_count += 1;
        self.last_call_at = Some(Utc::now());

        // Keep last 100 latency samples
        if self.latency_samples.len() >= 100 {
            self.latency_samples.remove(0);
        }
        self.latency_samples.push(latency_ms);

        if !success {
            self.error_count += 1;
        }
    }

    /// Record an error message.
    pub fn record_error(&mut self, error: String) {
        self.last_error = Some(error);
    }

    /// Get p50 latency in ms.
    pub fn latency_p50(&self) -> u64 {
        percentile(&self.latency_samples, 50)
    }

    /// Get p95 latency in ms.
    pub fn latency_p95(&self) -> u64 {
        percentile(&self.latency_samples, 95)
    }

    /// Get error rate (0.0–1.0).
    pub fn error_rate(&self) -> f64 {
        if self.call_count == 0 {
            0.0
        } else {
            self.error_count as f64 / self.call_count as f64
        }
    }
}

impl Default for ServerStats {
    fn default() -> Self {
        Self::new()
    }
}

/// What is said of its calls: what was counted, and what one reads of it.
#[derive(Debug, Clone, Serialize)]
pub struct CallsSaid {
    #[serde(flatten)]
    pub counted: ServerStats,
    /// In milliseconds. None: nobody called it yet.
    pub latency_p50: Option<u64>,
    pub latency_p95: Option<u64>,
    /// From 0 to 1.
    pub error_rate: f64,
}

impl From<ServerStats> for CallsSaid {
    fn from(counted: ServerStats) -> Self {
        let was_called = !counted.latency_samples.is_empty();
        Self {
            latency_p50: was_called.then(|| counted.latency_p50()),
            latency_p95: was_called.then(|| counted.latency_p95()),
            error_rate: counted.error_rate(),
            counted,
        }
    }
}

fn percentile(samples: &[u64], pct: usize) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let idx = (sorted.len() * pct / 100).min(sorted.len() - 1);
    sorted[idx]
}

/// A connected MCP server with its client, tools, and stats.
pub struct McpServerConnection {
    pub id: ServerId,
    pub display_name: String,
    pub transport: McpTransport,
    pub status: ConnectionStatus,
    /// Shared: a call goes on without the registry, which nobody else then waits for.
    pub client: Arc<dyn McpClient>,
    /// Discovered tools with introspection data (category, embedding, similar_internal).
    pub discovered_tools: Vec<DiscoveredTool>,
    pub circuit_breaker: CircuitBreaker,
    pub stats: ServerStats,
    pub connected_at: DateTime<Utc>,
    pub server_protocol_version: Option<String>,
    pub server_name: Option<String>,
}

// Manual Debug impl: the client says too much of itself.
impl std::fmt::Debug for McpServerConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpServerConnection")
            .field("id", &self.id)
            .field("display_name", &self.display_name)
            .field("status", &self.status)
            .field("tools_count", &self.discovered_tools.len())
            .field("transport", &self.client.transport_name())
            .finish()
    }
}

/// Summary of a connected server (serializable, no client reference).
#[derive(Debug, Clone, Serialize)]
pub struct ServerSummary {
    pub id: ServerId,
    pub display_name: String,
    pub status: ConnectionStatus,
    pub transport_type: String,
    pub tool_count: usize,
    pub connected_at: DateTime<Utc>,
    pub stats: CallsSaid,
    pub circuit_breaker_state: CircuitState,
    pub server_name: Option<String>,
    /// For the base: the API does not say it.
    #[serde(skip)]
    pub protocol_version: Option<String>,
}

// ─────────────────────────────────────────────────────────────────────────────
// Registry
// ─────────────────────────────────────────────────────────────────────────────

/// Configuration for the registry's discovery and probing behavior.
#[derive(Debug, Clone)]
pub struct RegistryConfig {
    /// Whether to probe read-only tools on connect.
    pub probe_on_connect: bool,
    /// Introspector configuration.
    pub introspector: IntrospectorConfig,
    /// Prober configuration.
    pub prober: ProberConfig,
}

impl Default for RegistryConfig {
    fn default() -> Self {
        Self {
            probe_on_connect: true,
            introspector: IntrospectorConfig::default(),
            prober: ProberConfig::default(),
        }
    }
}

/// Thread-safe registry of connected MCP servers.
pub struct McpServerRegistry {
    servers: HashMap<ServerId, McpServerConnection>,
    /// Index: tool FQN → server ID for O(1) dispatch.
    tool_index: HashMap<ToolFqn, ServerId>,
    /// Embedding provider for tool introspection (None = skip embeddings).
    embedding_provider: Option<Arc<dyn EmbeddingProvider>>,
    /// Pre-computed descriptors for our internal MCP tools.
    internal_tools: Vec<InternalToolDescriptor>,
    /// Configuration.
    config: RegistryConfig,
    /// Security policy + rate limiter applied to every external tool call
    /// (see [`Self::enforce_call`]).
    enforcer: SecurityEnforcer,
}

impl std::fmt::Debug for McpServerRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpServerRegistry")
            .field("server_count", &self.servers.len())
            .field("tool_count", &self.tool_index.len())
            .field("has_embedding_provider", &self.embedding_provider.is_some())
            .field("internal_tools_count", &self.internal_tools.len())
            .finish()
    }
}

impl Default for McpServerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl McpServerRegistry {
    pub fn new() -> Self {
        Self {
            servers: HashMap::new(),
            tool_index: HashMap::new(),
            embedding_provider: None,
            internal_tools: vec![],
            config: RegistryConfig::default(),
            enforcer: SecurityEnforcer::default(),
        }
    }

    /// Replace the security policy (and reset the rate limiter to its rate).
    pub fn set_security_policy(&mut self, policy: McpSecurityPolicy) {
        self.enforcer = SecurityEnforcer::new(policy);
    }

    /// The security policy currently enforced on external tool calls.
    pub fn security_policy(&self) -> &McpSecurityPolicy {
        &self.enforcer.policy
    }

    /// Apply the security policy to one external tool call, and count it
    /// against the server's rate limit when it is allowed.
    ///
    /// The category is the one inferred at discovery. A tool the server never
    /// declared has no category, so it is treated as `Unknown` — which the
    /// default policy refuses: an undeclared tool cannot be assumed read-only.
    pub fn enforce_call(
        &mut self,
        server_id: &str,
        tool_name: &str,
    ) -> std::result::Result<(), PolicyViolation> {
        let category = self
            .servers
            .get(server_id)
            .and_then(|conn| conn.discovered_tools.iter().find(|t| t.name == tool_name))
            .map(|t| t.category)
            .unwrap_or(InferredCategory::Unknown);
        self.enforcer.enforce(server_id, tool_name, &category)
    }

    /// Create a registry with full introspection capabilities.
    pub fn with_introspection(
        embedding_provider: Option<Arc<dyn EmbeddingProvider>>,
        internal_tools: Vec<InternalToolDescriptor>,
        config: RegistryConfig,
    ) -> Self {
        Self {
            servers: HashMap::new(),
            tool_index: HashMap::new(),
            embedding_provider,
            internal_tools,
            config,
            enforcer: SecurityEnforcer::default(),
        }
    }

    /// What it takes to plug a tool server in, apart from the registry.
    fn introduction(&self) -> Introduction {
        Introduction {
            embedding_provider: self.embedding_provider.clone(),
            internal_tools: self.internal_tools.clone(),
            config: self.config.clone(),
        }
    }

    /// Keeps a server that answered. When there is one of this name already, it stays, and the other is given back.
    fn keep(
        &mut self,
        connection: McpServerConnection,
    ) -> std::result::Result<ServerSummary, Box<McpServerConnection>> {
        if self.servers.contains_key(&connection.id) {
            return Err(Box::new(connection));
        }
        for tool in &connection.discovered_tools {
            let of = connection.id.clone();
            self.tool_index.insert(tool.fqn.clone(), of);
        }
        let summary = connection.summary();
        self.servers.insert(connection.id.clone(), connection);
        Ok(summary)
    }

    /// Takes a server out, with its tools. It still runs.
    fn take(&mut self, server_id: &str) -> Option<McpServerConnection> {
        let connection = self.servers.remove(server_id)?;
        for tool in &connection.discovered_tools {
            self.tool_index.remove(&tool.fqn);
        }
        Some(connection)
    }

    /// Get a reference to a connected server.
    pub fn get(&self, server_id: &str) -> Option<&McpServerConnection> {
        self.servers.get(server_id)
    }

    /// Get a mutable reference to a connected server.
    pub fn get_mut(&mut self, server_id: &str) -> Option<&mut McpServerConnection> {
        self.servers.get_mut(server_id)
    }

    /// Look up which server owns a tool FQN.
    pub fn resolve_tool(&self, fqn: &str) -> Option<&str> {
        self.tool_index.get(fqn).map(|s| s.as_str())
    }

    /// List all connected servers, by name.
    pub fn list(&self) -> Vec<ServerSummary> {
        let mut servers: Vec<_> = self.servers.values().map(|conn| conn.summary()).collect();
        servers.sort_by(|a, b| a.id.cmp(&b.id));
        servers
    }

    /// List all discovered tools from all connected servers.
    pub fn all_tools(&self) -> Vec<&DiscoveredTool> {
        self.servers
            .values()
            .flat_map(|conn| conn.discovered_tools.iter())
            .collect()
    }

    /// Get all discovered tools for a specific server.
    pub fn tools_for_server(&self, server_id: &str) -> Vec<&DiscoveredTool> {
        self.servers
            .get(server_id)
            .map(|conn| conn.discovered_tools.iter().collect())
            .unwrap_or_default()
    }

    /// Convert discovered tools to legacy ExternalToolInfo (for backward compatibility).
    pub fn all_external_tool_infos(&self) -> Vec<ExternalToolInfo> {
        self.servers
            .values()
            .flat_map(|conn| {
                conn.discovered_tools.iter().map(|dt| ExternalToolInfo {
                    name: dt.name.clone(),
                    fqn: dt.fqn.clone(),
                    description: dt.description.clone(),
                    input_schema: dt.input_schema.clone(),
                })
            })
            .collect()
    }

    /// Check if any servers are connected.
    pub fn is_empty(&self) -> bool {
        self.servers.is_empty()
    }

    /// Number of connected servers.
    pub fn len(&self) -> usize {
        self.servers.len()
    }

    /// Get all connected server IDs.
    pub fn server_ids(&self) -> Vec<&str> {
        self.servers.keys().map(|s| s.as_str()).collect()
    }

    /// Insert a pre-built connection directly (for testing without handshake).
    #[cfg(test)]
    pub fn insert_connection_for_test(&mut self, conn: McpServerConnection) {
        self.take(&conn.id);
        self.keep(conn).expect("its name is free");
    }

    /// Plug a pre-built client in (for testing without real transports).
    #[cfg(test)]
    pub async fn connect_with_client(
        &mut self,
        server_id: String,
        display_name: Option<String>,
        transport: McpTransport,
        client: Box<dyn McpClient>,
    ) -> Result<ServerSummary> {
        let config = McpTransportConfig {
            server_id,
            display_name,
            transport,
        };
        let made = self.introduction().make(config, client.into()).await?;
        let kept = self.keep(made);
        kept.map_err(|refused| FederationError::Taken(refused.id).into())
    }

    #[cfg(test)]
    pub async fn disconnect(&mut self, server_id: &str) -> Result<()> {
        let gone = self.take(server_id);
        let gone = gone.ok_or_else(|| FederationError::Unknown(server_id.to_string()))?;
        gone.shut_down().await;
        Ok(())
    }
}

impl McpServerConnection {
    fn summary(&self) -> ServerSummary {
        ServerSummary {
            id: self.id.clone(),
            display_name: self.display_name.clone(),
            status: self.status,
            transport_type: self.client.transport_name().to_string(),
            tool_count: self.discovered_tools.len(),
            connected_at: self.connected_at,
            stats: self.stats.clone().into(),
            circuit_breaker_state: self.circuit_breaker.state(),
            server_name: self.server_name.clone(),
            protocol_version: self.server_protocol_version.clone(),
        }
    }

    async fn shut_down(&self) {
        if let Err(e) = self.client.shutdown().await {
            warn!(server_id = %self.id, error = %e, "Error during MCP server shutdown (non-fatal)");
        }
    }
}

/// Making the acquaintance of a tool server: what it is, which tools it has, and which of them answer.
struct Introduction {
    embedding_provider: Option<Arc<dyn EmbeddingProvider>>,
    internal_tools: Vec<InternalToolDescriptor>,
    config: RegistryConfig,
}

/// How long a server has to say who it is, then which tools it has.
const TO_INTRODUCE_ITSELF: Duration = Duration::from_secs(30);
const TO_LIST_ITS_TOOLS: Duration = Duration::from_secs(15);

impl Introduction {
    /// initialize → tools/list → introspect → probe.
    async fn make(
        self,
        config: McpTransportConfig,
        client: Arc<dyn McpClient>,
    ) -> Result<McpServerConnection> {
        let McpTransportConfig {
            server_id,
            display_name,
            transport,
        } = config;
        info!(server_id = %server_id, transport = client.transport_name(), "Connecting to MCP server");

        // What it said meanwhile tells what it waits for.
        let too_long = |what: &str| match client.last_words() {
            Some(said) => anyhow!("{what}: {said}"),
            None => anyhow!("{what}"),
        };
        let itself = tokio::time::timeout(TO_INTRODUCE_ITSELF, client.initialize())
            .await
            .map_err(|_| too_long("Initialize handshake timed out (30s)"))?
            .map_err(|e| anyhow!("Initialize handshake failed: {}", e))?;
        if let Err(e) = client.initialized_notification().await {
            debug!(error = %e, "Failed to send initialized notification (non-fatal)");
        }
        let tools = tokio::time::timeout(TO_LIST_ITS_TOOLS, client.tools_list())
            .await
            .map_err(|_| too_long("tools/list timed out (15s)"))?
            .map_err(|e| anyhow!("tools/list failed: {}", e))?;

        // Classified, compared with those of PO, and tried when they only read.
        let introspector = ToolIntrospector::new(
            self.embedding_provider,
            self.internal_tools,
            self.config.introspector,
        );
        let mut discovered_tools = introspector.introspect(&server_id, &tools).await;
        if self.config.probe_on_connect {
            let prober = ToolProber::new(self.config.prober);
            prober
                .probe_batch(client.as_ref(), &mut discovered_tools)
                .await;
        }
        info!(server_id = %server_id, tool_count = discovered_tools.len(), "MCP server connected");

        Ok(McpServerConnection {
            display_name: display_name.unwrap_or_else(|| server_id.clone()),
            id: server_id,
            transport,
            status: ConnectionStatus::Connected,
            client,
            discovered_tools,
            circuit_breaker: CircuitBreaker::new(),
            stats: ServerStats::new(),
            connected_at: Utc::now(),
            server_protocol_version: Some(itself.protocol_version),
            server_name: itself.server_info.map(|info| info.name),
        })
    }
}

/// Why a tool server is not plugged in, or out.
#[derive(Debug, thiserror::Error)]
pub enum FederationError {
    #[error("MCP server '{0}' is already connected. Disconnect first.")]
    Taken(ServerId),
    #[error("MCP server '{0}' is not connected")]
    Unknown(ServerId),
    #[error("MCP server '{0}' could not be connected: {1:#}")]
    Unreachable(ServerId, anyhow::Error),
}

type Federated<T> = std::result::Result<T, FederationError>;

/// What a server is asked when it is plugged in, before the registry knows of it.
async fn introduced(
    introduction: Introduction,
    config: McpTransportConfig,
) -> Federated<McpServerConnection> {
    let id = config.server_id.clone();
    let made = async {
        let client = create_client(&config.transport).await?;
        introduction.make(config, client.into()).await
    };
    made.await
        .map_err(|why| FederationError::Unreachable(id, why))
}

/// Plugs a tool server in. The registry is not held meanwhile: each conversation that opens reads it, and would wait for
/// a server that is slow to answer.
pub async fn connect(
    registry: &SharedRegistry,
    config: McpTransportConfig,
) -> Federated<ServerSummary> {
    let introduction = {
        let registry = registry.read().await;
        if registry.get(&config.server_id).is_some() {
            return Err(FederationError::Taken(config.server_id));
        }
        registry.introduction()
    };
    let made = introduced(introduction, config).await?;
    let kept = registry.write().await.keep(made);
    match kept {
        Ok(summary) => Ok(summary),
        // Another of this name was plugged in meanwhile.
        Err(refused) => {
            refused.shut_down().await;
            Err(FederationError::Taken(refused.id))
        }
    }
}

/// Takes a tool server out, and stops it.
pub async fn disconnect(registry: &SharedRegistry, server_id: &str) -> Federated<()> {
    let gone = registry.write().await.take(server_id);
    let gone = gone.ok_or_else(|| FederationError::Unknown(server_id.to_string()))?;
    info!(server_id = %server_id, "Disconnecting MCP server");
    gone.shut_down().await;
    Ok(())
}

/// Plugs a tool server in again, the way it was. While the new one has not answered, the one that is there stays.
pub async fn reconnect(registry: &SharedRegistry, server_id: &str) -> Federated<ServerSummary> {
    let unknown = || FederationError::Unknown(server_id.to_string());
    let (introduction, config) = {
        let registry = registry.read().await;
        let there = registry.get(server_id).ok_or_else(unknown)?;
        let config = McpTransportConfig {
            server_id: there.id.clone(),
            display_name: Some(there.display_name.clone()),
            transport: there.transport.clone(),
        };
        (registry.introduction(), config)
    };
    let made = introduced(introduction, config).await?;
    let mut held = registry.write().await;
    let Some(old) = held.take(server_id) else {
        // It was taken out meanwhile: it stays out.
        drop(held);
        made.shut_down().await;
        return Err(unknown());
    };
    let kept = held.keep(made);
    drop(held);
    old.shut_down().await;
    kept.map_err(|refused| FederationError::Taken(refused.id))
}

/// Tries again the tools of a server that only read: how many of them answered, and how many it has.
pub async fn probe(registry: &SharedRegistry, server_id: &str) -> Federated<(usize, usize)> {
    let (client, mut tools) = {
        let registry = registry.read().await;
        let there = registry.get(server_id);
        let there = there.ok_or_else(|| FederationError::Unknown(server_id.to_string()))?;
        (there.client.clone(), there.discovered_tools.clone())
    };
    let prober = ToolProber::new(ProberConfig::default());
    prober.probe_batch(client.as_ref(), &mut tools).await;
    let answered = tools.iter().filter(|tool| tool.profile.is_some()).count();
    let counted = (answered, tools.len());
    // Not those of another that was plugged in meanwhile.
    if let Some(there) = registry.write().await.get_mut(server_id) {
        if Arc::ptr_eq(&there.client, &client) {
            there.discovered_tools = tools;
        }
    }
    Ok(counted)
}

/// Thread-safe wrapper for the registry (used in AppState).
pub type SharedRegistry = Arc<RwLock<McpServerRegistry>>;

/// Create a new shared registry, enforcing the security policy configured in
/// the environment (see [`McpSecurityPolicy::from_env`]).
pub fn new_shared_registry() -> SharedRegistry {
    let mut registry = McpServerRegistry::new();
    registry.set_security_policy(McpSecurityPolicy::from_env());
    Arc::new(RwLock::new(registry))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn test_new_registry_is_empty() {
        let registry = McpServerRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert!(registry.list().is_empty());
    }

    #[test]
    fn test_server_stats_new() {
        let stats = ServerStats::new();
        assert_eq!(stats.call_count, 0);
        assert_eq!(stats.error_count, 0);
        assert_eq!(stats.error_rate(), 0.0);
        assert_eq!(stats.latency_p50(), 0);
    }

    #[test]
    fn test_server_stats_recording() {
        let mut stats = ServerStats::new();
        stats.record_call(10, true);
        stats.record_call(20, true);
        stats.record_call(100, false);

        assert_eq!(stats.call_count, 3);
        assert_eq!(stats.error_count, 1);
        assert!((stats.error_rate() - 0.333).abs() < 0.01);
        assert!(stats.last_call_at.is_some());
    }

    #[test]
    fn test_latency_percentiles() {
        let mut stats = ServerStats::new();
        for ms in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50] {
            stats.record_call(ms, true);
        }
        assert!(stats.latency_p50() > 0);
        assert!(stats.latency_p95() > stats.latency_p50());
    }

    #[test]
    fn test_server_summary_serialization() {
        let summary = ServerSummary {
            id: "test".to_string(),
            display_name: "Test Server".to_string(),
            status: ConnectionStatus::Connected,
            transport_type: "stdio".to_string(),
            tool_count: 5,
            connected_at: Utc::now(),
            stats: ServerStats::new().into(),
            circuit_breaker_state: CircuitState::Closed,
            server_name: Some("TestMCP".to_string()),
            protocol_version: None,
        };
        let json = serde_json::to_string(&summary).unwrap();
        assert!(json.contains("\"status\":\"connected\""));
        assert!(json.contains("\"tool_count\":5"));
    }

    #[test]
    fn test_connection_status_serde() {
        let status = ConnectionStatus::Connected;
        let json = serde_json::to_string(&status).unwrap();
        assert_eq!(json, "\"connected\"");
        let back: ConnectionStatus = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ConnectionStatus::Connected);
    }

    #[test]
    fn test_shared_registry_creation() {
        let registry = new_shared_registry();
        // Just verify it compiles and creates
        assert!(Arc::strong_count(&registry) == 1);
    }

    // ── Mock MCP client for lifecycle tests ──────────────────────────────

    #[derive(Debug)]
    struct MockLifecycleClient {
        should_fail: bool,
        /// Tools to return from tools_list (for connect_with_client tests).
        tools: Vec<super::super::client::McpToolDef>,
    }

    impl MockLifecycleClient {
        fn new(should_fail: bool) -> Self {
            Self {
                should_fail,
                tools: vec![],
            }
        }

        fn with_tools(mut self, tools: Vec<super::super::client::McpToolDef>) -> Self {
            self.tools = tools;
            self
        }
    }

    #[async_trait::async_trait]
    impl super::super::client::McpClient for MockLifecycleClient {
        async fn initialize(&self) -> anyhow::Result<super::super::client::InitializeResult> {
            if self.should_fail {
                return Err(anyhow::anyhow!("initialize failed"));
            }
            Ok(super::super::client::InitializeResult {
                protocol_version: "2024-11-05".to_string(),
                capabilities: serde_json::json!({}),
                server_info: Some(super::super::client::ServerInfoResult {
                    name: "MockServer".to_string(),
                    version: Some("1.0.0".to_string()),
                }),
            })
        }
        async fn initialized_notification(&self) -> anyhow::Result<()> {
            Ok(())
        }
        async fn tools_list(&self) -> anyhow::Result<Vec<super::super::client::McpToolDef>> {
            if self.should_fail {
                return Err(anyhow::anyhow!("tools_list failed"));
            }
            Ok(self.tools.clone())
        }
        async fn call_tool(
            &self,
            _name: &str,
            _arguments: Option<serde_json::Value>,
        ) -> anyhow::Result<serde_json::Value> {
            if self.should_fail {
                Err(anyhow::anyhow!("simulated failure"))
            } else {
                Ok(serde_json::json!({"ok": true}))
            }
        }
        async fn ping(&self) -> anyhow::Result<()> {
            if self.should_fail {
                Err(anyhow::anyhow!("ping failed"))
            } else {
                Ok(())
            }
        }
        async fn shutdown(&self) -> anyhow::Result<()> {
            Ok(())
        }
        fn transport_name(&self) -> &'static str {
            "mock"
        }
    }

    /// Helper: build a test McpServerConnection with the mock client.
    fn mock_connection(server_id: &str, tool_count: usize) -> McpServerConnection {
        let tools: Vec<super::super::discovery::DiscoveredTool> = (0..tool_count)
            .map(|i| super::super::discovery::DiscoveredTool {
                name: format!("tool_{}", i),
                fqn: format!("{}::tool_{}", server_id, i),
                description: format!("Mock tool {}", i),
                input_schema: serde_json::json!({"type": "object"}),
                category: if i % 2 == 0 {
                    super::super::discovery::InferredCategory::Query
                } else {
                    super::super::discovery::InferredCategory::Mutation
                },
                embedding: None,
                similar_internal: vec![],
                profile: None,
            })
            .collect();

        McpServerConnection {
            id: server_id.to_string(),
            display_name: format!("Test {}", server_id),
            transport: super::super::McpTransport::Stdio {
                command: "echo".to_string(),
                args: vec![],
                env: std::collections::HashMap::new(),
            },
            status: ConnectionStatus::Connected,
            client: Arc::new(MockLifecycleClient::new(false)),
            discovered_tools: tools,
            circuit_breaker: super::super::circuit_breaker::CircuitBreaker::default(),
            stats: ServerStats::new(),
            connected_at: chrono::Utc::now(),
            server_protocol_version: Some("2024-11-05".to_string()),
            server_name: Some("MockServer".to_string()),
        }
    }

    // ── Lifecycle Integration Tests ──────────────────────────────────────

    #[test]
    fn test_lifecycle_insert_list_disconnect() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let mut registry = McpServerRegistry::new();

            // Insert a mock connection
            let conn = mock_connection("test-server", 3);
            registry.insert_connection_for_test(conn);

            // List should return 1 server
            let servers = registry.list();
            assert_eq!(servers.len(), 1);
            assert_eq!(servers[0].id, "test-server");
            assert_eq!(servers[0].tool_count, 3);
            assert_eq!(servers[0].status, ConnectionStatus::Connected);

            // Tools should be indexed
            assert_eq!(registry.all_tools().len(), 3);
            assert!(!registry.is_empty());
            assert_eq!(registry.len(), 1);

            // Disconnect
            registry.disconnect("test-server").await.unwrap();
            assert!(registry.is_empty());
            assert!(registry.list().is_empty());
            assert!(registry.all_tools().is_empty());
        });
    }

    #[test]
    fn test_lifecycle_tools_for_server() {
        let mut registry = McpServerRegistry::new();
        let conn = mock_connection("alpha", 4);
        registry.insert_connection_for_test(conn);

        let tools = registry.tools_for_server("alpha");
        assert_eq!(tools.len(), 4);
        assert_eq!(tools[0].fqn, "alpha::tool_0");

        // Non-existent server returns empty
        assert!(registry.tools_for_server("nonexistent").is_empty());
    }

    #[test]
    fn test_lifecycle_resolve_tool_fqn() {
        let mut registry = McpServerRegistry::new();
        let conn = mock_connection("beta", 2);
        registry.insert_connection_for_test(conn);

        // Resolve existing tool FQN
        let server_id = registry.resolve_tool("beta::tool_0");
        assert_eq!(server_id, Some("beta"));

        // Non-existent tool
        assert!(registry.resolve_tool("beta::nonexistent").is_none());
        assert!(registry.resolve_tool("gamma::tool_0").is_none());
    }

    #[test]
    fn test_lifecycle_multiple_servers() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let mut registry = McpServerRegistry::new();

            registry.insert_connection_for_test(mock_connection("server-a", 2));
            registry.insert_connection_for_test(mock_connection("server-b", 3));

            assert_eq!(registry.len(), 2);
            assert_eq!(registry.all_tools().len(), 5); // 2 + 3

            // List returns both
            let servers = registry.list();
            assert_eq!(servers.len(), 2);

            // Disconnect one
            registry.disconnect("server-a").await.unwrap();
            assert_eq!(registry.len(), 1);
            assert_eq!(registry.all_tools().len(), 3); // only server-b's tools

            // server-b tools still accessible
            assert!(registry.resolve_tool("server-b::tool_0").is_some());
            // server-a tools gone
            assert!(registry.resolve_tool("server-a::tool_0").is_none());
        });
    }

    #[test]
    fn test_lifecycle_disconnect_nonexistent_fails() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let mut registry = McpServerRegistry::new();
            let result = registry.disconnect("ghost").await;
            assert!(result.is_err());
        });
    }

    #[test]
    fn test_lifecycle_server_ids() {
        let mut registry = McpServerRegistry::new();
        registry.insert_connection_for_test(mock_connection("x", 1));
        registry.insert_connection_for_test(mock_connection("y", 1));

        let mut ids = registry.server_ids();
        ids.sort();
        assert_eq!(ids, vec!["x", "y"]);
    }

    #[test]
    fn test_lifecycle_get_and_get_mut() {
        let mut registry = McpServerRegistry::new();
        registry.insert_connection_for_test(mock_connection("srv", 2));

        // get (immutable)
        let conn = registry.get("srv").unwrap();
        assert_eq!(conn.display_name, "Test srv");
        assert_eq!(conn.discovered_tools.len(), 2);

        // get non-existent
        assert!(registry.get("nope").is_none());

        // get_mut
        let conn_mut = registry.get_mut("srv").unwrap();
        conn_mut.stats.record_call(42, true);
        assert_eq!(conn_mut.stats.call_count, 1);
    }

    #[test]
    fn test_lifecycle_security_policy_integration() {
        use super::super::security::{McpSecurityPolicy, SecurityEnforcer};

        let mut registry = McpServerRegistry::new();
        let conn = mock_connection("secure-srv", 4);
        registry.insert_connection_for_test(conn);

        // Default policy blocks mutations
        let mut enforcer = SecurityEnforcer::new(McpSecurityPolicy::default());

        let tools = registry.tools_for_server("secure-srv");
        for tool in &tools {
            let result = enforcer.enforce("secure-srv", &tool.name, &tool.category);
            if tool.category.is_mutating() {
                assert!(
                    result.is_err(),
                    "Mutation tool {} should be blocked",
                    tool.name
                );
            } else {
                assert!(result.is_ok(), "Query tool {} should pass", tool.name);
            }
        }
    }

    #[test]
    fn test_lifecycle_circuit_breaker_integration() {
        let mut registry = McpServerRegistry::new();
        registry.insert_connection_for_test(mock_connection("cb-srv", 1));

        let conn = registry.get_mut("cb-srv").unwrap();

        // Circuit breaker starts closed
        assert!(conn.circuit_breaker.allow_request());

        // Record failures to trip it
        for _ in 0..10 {
            conn.circuit_breaker.record_failure();
        }
        assert!(!conn.circuit_breaker.allow_request());

        // Record success to start recovery
        conn.circuit_breaker.record_success();
    }

    #[test]
    fn test_lifecycle_all_external_tool_infos() {
        let mut registry = McpServerRegistry::new();
        registry.insert_connection_for_test(mock_connection("ext-srv", 3));

        let infos = registry.all_external_tool_infos();
        assert_eq!(infos.len(), 3);
        assert_eq!(infos[0].fqn, "ext-srv::tool_0");
        assert_eq!(infos[0].description, "Mock tool 0");
    }

    /// Two of the same name: the second is refused, and nobody is called.
    #[tokio::test]
    async fn a_name_that_is_taken_is_refused() {
        let registry = new_shared_registry();
        let there = mock_connection("dup-srv", 1);
        registry.write().await.insert_connection_for_test(there);
        let config = McpTransportConfig {
            server_id: "dup-srv".to_string(),
            display_name: Some("Duplicate".to_string()),
            transport: McpTransport::StreamableHttp {
                url: "https://example.com/mcp".to_string(),
                headers: std::collections::HashMap::new(),
            },
        };
        let refused = connect(&registry, config).await.unwrap_err();
        assert!(
            matches!(&refused, FederationError::Taken(name) if name == "dup-srv"),
            "{refused:?}"
        );
    }

    #[test]
    fn test_with_introspection_constructor() {
        let registry =
            McpServerRegistry::with_introspection(None, vec![], RegistryConfig::default());
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
    }

    #[test]
    fn test_registry_debug_impl() {
        let registry = McpServerRegistry::new();
        let debug_str = format!("{:?}", registry);
        assert!(
            debug_str.contains("McpServerRegistry"),
            "Debug output should contain 'McpServerRegistry', got: {}",
            debug_str
        );
        assert!(debug_str.contains("server_count"));
        assert!(debug_str.contains("tool_count"));
    }

    #[test]
    fn test_connection_debug_impl() {
        let conn = mock_connection("dbg-srv", 2);
        let debug_str = format!("{:?}", conn);
        assert!(
            debug_str.contains("McpServerConnection"),
            "Debug output should contain 'McpServerConnection', got: {}",
            debug_str
        );
        assert!(debug_str.contains("dbg-srv"));
        assert!(debug_str.contains("tools_count"));
    }

    #[test]
    fn test_registry_config_default() {
        let config = RegistryConfig::default();
        assert!(config.probe_on_connect);
    }

    #[test]
    fn test_server_stats_record_error() {
        let mut stats = ServerStats::new();
        assert!(stats.last_error.is_none());

        stats.record_error("connection timeout".to_string());
        assert_eq!(stats.last_error, Some("connection timeout".to_string()));

        // Recording another error overwrites
        stats.record_error("parse failure".to_string());
        assert_eq!(stats.last_error, Some("parse failure".to_string()));
    }

    #[test]
    fn test_server_stats_error_rate_no_calls() {
        let stats = ServerStats::new();
        assert_eq!(stats.call_count, 0);
        assert_eq!(stats.error_rate(), 0.0);
    }

    #[test]
    fn test_server_stats_latency_sample_cap() {
        let mut stats = ServerStats::new();
        // Record 150 calls — latency_samples should be capped at 100
        for i in 0..150 {
            stats.record_call(i as u64, true);
        }
        assert_eq!(stats.call_count, 150);
        assert_eq!(stats.latency_samples.len(), 100);
        // The first 50 should have been evicted; smallest remaining is 50
        assert_eq!(stats.latency_samples[0], 50);
    }

    #[test]
    fn test_percentile_empty() {
        assert_eq!(percentile(&[], 50), 0);
        assert_eq!(percentile(&[], 95), 0);
        assert_eq!(percentile(&[], 0), 0);
    }

    // ── connect_with_client tests ───────────────────────────────────────

    fn mock_transport() -> super::super::McpTransport {
        super::super::McpTransport::Stdio {
            command: "echo".to_string(),
            args: vec![],
            env: std::collections::HashMap::new(),
        }
    }

    fn mock_tool_defs(n: usize) -> Vec<super::super::client::McpToolDef> {
        (0..n)
            .map(|i| super::super::client::McpToolDef {
                name: format!("get_item_{}", i),
                description: Some(format!("Query item {}", i)),
                input_schema: serde_json::json!({"type": "object"}),
            })
            .collect()
    }

    #[tokio::test]
    async fn test_connect_with_client_success() {
        let mut registry = McpServerRegistry::new();
        let client = MockLifecycleClient::new(false).with_tools(mock_tool_defs(3));

        let summary = registry
            .connect_with_client(
                "test-srv".to_string(),
                Some("Test Server".to_string()),
                mock_transport(),
                Box::new(client),
            )
            .await
            .unwrap();

        assert_eq!(summary.id, "test-srv");
        assert_eq!(summary.display_name, "Test Server");
        assert_eq!(summary.status, ConnectionStatus::Connected);
        assert_eq!(summary.tool_count, 3);
        assert_eq!(summary.server_name, Some("MockServer".to_string()));
        assert_eq!(summary.circuit_breaker_state, CircuitState::Closed);

        // Registry should have the server
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.all_tools().len(), 3);

        // Tool index should work
        assert!(registry.resolve_tool("test-srv::get_item_0").is_some());
        assert!(registry.resolve_tool("test-srv::get_item_1").is_some());
        assert!(registry.resolve_tool("test-srv::get_item_2").is_some());
    }

    #[tokio::test]
    async fn test_connect_with_client_no_display_name() {
        let mut registry = McpServerRegistry::new();
        let client = MockLifecycleClient::new(false).with_tools(mock_tool_defs(1));

        let summary = registry
            .connect_with_client(
                "auto-name".to_string(),
                None, // display_name = None → uses server_id
                mock_transport(),
                Box::new(client),
            )
            .await
            .unwrap();

        assert_eq!(summary.display_name, "auto-name");
    }

    #[tokio::test]
    async fn test_connect_with_client_zero_tools() {
        let mut registry = McpServerRegistry::new();
        let client = MockLifecycleClient::new(false).with_tools(vec![]);

        let summary = registry
            .connect_with_client(
                "empty-srv".to_string(),
                None,
                mock_transport(),
                Box::new(client),
            )
            .await
            .unwrap();

        assert_eq!(summary.tool_count, 0);
        assert!(registry.all_tools().is_empty());
    }

    #[tokio::test]
    async fn test_connect_with_client_duplicate_rejected() {
        let mut registry = McpServerRegistry::new();
        let client1 = MockLifecycleClient::new(false).with_tools(mock_tool_defs(1));
        registry
            .connect_with_client("dup".to_string(), None, mock_transport(), Box::new(client1))
            .await
            .unwrap();

        let client2 = MockLifecycleClient::new(false).with_tools(mock_tool_defs(1));
        let result = registry
            .connect_with_client("dup".to_string(), None, mock_transport(), Box::new(client2))
            .await;
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("already connected"));
    }

    #[tokio::test]
    async fn test_connect_with_client_initialize_fails() {
        let mut registry = McpServerRegistry::new();
        let client = MockLifecycleClient::new(true); // should_fail = true

        let result = registry
            .connect_with_client(
                "fail-srv".to_string(),
                None,
                mock_transport(),
                Box::new(client),
            )
            .await;
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("initialize failed"));
        // Server should NOT be in registry
        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn test_connect_with_client_then_disconnect() {
        let mut registry = McpServerRegistry::new();
        let client = MockLifecycleClient::new(false).with_tools(mock_tool_defs(2));

        registry
            .connect_with_client(
                "conn-disc".to_string(),
                None,
                mock_transport(),
                Box::new(client),
            )
            .await
            .unwrap();

        assert_eq!(registry.len(), 1);
        assert_eq!(registry.all_tools().len(), 2);

        // Disconnect
        registry.disconnect("conn-disc").await.unwrap();
        assert!(registry.is_empty());
        assert!(registry.all_tools().is_empty());
        assert!(registry.resolve_tool("conn-disc::get_item_0").is_none());
    }

    #[tokio::test]
    async fn test_connect_with_client_probe_disabled() {
        let config = RegistryConfig {
            probe_on_connect: false,
            ..Default::default()
        };
        let mut registry = McpServerRegistry::with_introspection(None, vec![], config);
        let client = MockLifecycleClient::new(false).with_tools(mock_tool_defs(2));

        let summary = registry
            .connect_with_client(
                "no-probe".to_string(),
                None,
                mock_transport(),
                Box::new(client),
            )
            .await
            .unwrap();

        assert_eq!(summary.tool_count, 2);
        // All tools should have profile = None since probing was disabled
        let conn = registry.get("no-probe").unwrap();
        for tool in &conn.discovered_tools {
            assert!(
                tool.profile.is_none(),
                "Tool {} should not be probed",
                tool.name
            );
        }
    }

    #[tokio::test]
    async fn test_connect_with_client_list_summary() {
        let mut registry = McpServerRegistry::new();
        let client = MockLifecycleClient::new(false).with_tools(mock_tool_defs(3));

        registry
            .connect_with_client(
                "listed".to_string(),
                Some("Listed Server".to_string()),
                mock_transport(),
                Box::new(client),
            )
            .await
            .unwrap();

        let list = registry.list();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "listed");
        assert_eq!(list[0].display_name, "Listed Server");
        assert_eq!(list[0].tool_count, 3);
        assert_eq!(list[0].transport_type, "mock");
        assert!(list[0].server_name.is_some());
    }

    #[tokio::test]
    async fn test_connect_with_client_external_tool_infos() {
        let mut registry = McpServerRegistry::new();
        let client = MockLifecycleClient::new(false).with_tools(mock_tool_defs(2));

        registry
            .connect_with_client(
                "info-srv".to_string(),
                None,
                mock_transport(),
                Box::new(client),
            )
            .await
            .unwrap();

        let infos = registry.all_external_tool_infos();
        assert_eq!(infos.len(), 2);
        assert!(infos[0].fqn.starts_with("info-srv::"));
    }
}
