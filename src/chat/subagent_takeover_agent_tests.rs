//! Manager wiring, not `apply_agent` in isolation: stored session facts and real
//! instance records feed the real candidate filter before the backend builds a
//! Claude Code/Codex spec. Catalog/health are in-memory; open/resume are forbidden.

use super::*;
use crate::chat::agent_runtime::ProviderSource;
use crate::chat::process_env::LaunchSnapshot;
use crate::chat::provider::cognitive::decider::CognitiveRouting;
use crate::chat::provider::cognitive::store::InMemoryRoutingStore;
use crate::chat::provider::settings::{InstanceRecord, GLOBAL, INSTANCE_PREFIX};
use crate::chat::types::SpawnedBy;
use crate::neo4j::mock::MockGraphStore;
use async_trait::async_trait;
use nexus_claude::agent::{
    AgentProvider, AgentSession, Capabilities, ContextWindow, ContextWindowSource, CostBasis,
    ModelInfo, ProviderError, ProviderHealth, ProviderKind, ResumeToken, SessionSpec,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CatalogProvider {
    id: &'static str,
    kind: ProviderKind,
    healthy: bool,
    health_calls: AtomicUsize,
    catalog_calls: AtomicUsize,
}

#[async_trait]
impl AgentProvider for CatalogProvider {
    fn id(&self) -> &str {
        self.id
    }
    fn kind(&self) -> ProviderKind {
        self.kind
    }
    async fn health(&self) -> ProviderHealth {
        self.health_calls.fetch_add(1, Ordering::SeqCst);
        if self.healthy {
            ProviderHealth::ok(None)
        } else {
            ProviderHealth {
                status: nexus_claude::agent::HealthStatus::Unavailable,
                version: None,
                detail: None,
                error: None,
                login_hint: None,
                checked_at_ms: 0,
            }
        }
    }
    async fn catalog(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        self.catalog_calls.fetch_add(1, Ordering::SeqCst);
        Ok(vec![ModelInfo::new("m")])
    }
    fn capabilities(&self, _model: Option<&str>) -> Capabilities {
        let mut caps = Capabilities::none();
        caps.tools = true;
        caps.per_session_mcp = true;
        caps.context_window = Some(ContextWindow {
            value: 200_000,
            source: ContextWindowSource::Configured,
        });
        caps.cost = CostBasis::Free;
        caps
    }
    async fn open(&self, _spec: SessionSpec) -> Result<Arc<dyn AgentSession>, ProviderError> {
        panic!("a manager-spec test must never open a provider")
    }
    async fn resume(
        &self,
        _spec: SessionSpec,
        _token: ResumeToken,
    ) -> Result<Arc<dyn AgentSession>, ProviderError> {
        panic!("a manager-spec test must never resume a provider")
    }
}

struct Catalogs(Vec<Arc<CatalogProvider>>);
impl ProviderSource for Catalogs {
    fn get(&self, id: &str) -> Option<Arc<dyn AgentProvider>> {
        self.0
            .iter()
            .find(|provider| provider.id == id)
            .map(|provider| provider.clone() as Arc<dyn AgentProvider>)
    }
}

struct Rig {
    graph: Arc<MockGraphStore>,
    manager: ChatManager,
    node: ChatSessionNode,
    _cwd: tempfile::TempDir,
}

impl Rig {
    async fn new(kind: ProviderKind, two_eligible: bool) -> Self {
        let graph = Arc::new(MockGraphStore::new());
        let record = InstanceRecord {
            id: "codex".into(),
            kind: "codex".into(),
            default_model: Some("m".into()),
            credential_ref: "none".into(),
            auto_consent: true,
            ..Default::default()
        };
        graph
            .put_llm_setting(
                GLOBAL,
                &format!("{INSTANCE_PREFIX}codex"),
                &serde_json::to_string(&record).unwrap(),
            )
            .await
            .unwrap();
        let catalogs = [
            ("claude-code", ProviderKind::ClaudeCode),
            ("codex", ProviderKind::Codex),
        ]
        .into_iter()
        .map(|(id, provider_kind)| {
            Arc::new(CatalogProvider {
                id,
                kind: provider_kind,
                healthy: two_eligible || provider_kind == kind,
                health_calls: AtomicUsize::new(0),
                catalog_calls: AtomicUsize::new(0),
            })
        })
        .collect();
        let manager = ChatManager::new_without_memory(
            graph.clone(),
            crate::test_helpers::mock_app_state().meili,
            ChatConfig {
                provider_path: crate::chat::config::ProviderPath::Agent,
                mcp_server_path: PathBuf::from("/nonexistent/mcp"),
                nexus_tools_path: None,
                nexus_browser_path: None,
                obscura_path: None,
                ..Default::default()
            },
        )
        .with_provider_source(Arc::new(Catalogs(catalogs)))
        .with_cognitive_routing(CognitiveRouting::new(Arc::new(InMemoryRoutingStore::new())));
        let cwd = tempfile::tempdir().unwrap();
        let mut node = crate::test_helpers::test_chat_session(None);
        node.cwd = cwd.path().to_string_lossy().into_owned();
        node.provider_id = Some(
            if kind == ProviderKind::Codex {
                "codex"
            } else {
                "claude-code"
            }
            .into(),
        );
        node.model = "m".into();
        node.routed_by = Some("auto".into());
        node.routing_mode = Some("full".into());
        // Verify the fixture through the real pool and eligibility filter. An
        // accidentally cold/unsupported fake must not make all negative cases pass.
        let pool = manager.routing_pool_known(None).await;
        let engines = crate::chat::subagent_takeover::eligible_engines(
            &pool,
            None,
            &crate::chat::subagent_takeover::subagent_signature(None),
        );
        assert_eq!(engines, if two_eligible { 2 } else { 1 }, "{pool:?}");
        graph.create_chat_session(&node).await.unwrap();
        Self {
            graph,
            manager,
            node,
            _cwd: cwd,
        }
    }

    async fn persist(&self) {
        self.graph
            .chat_sessions
            .write()
            .await
            .insert(self.node.id, self.node.clone());
    }

    async fn build(&self, kind: ProviderKind, runner: bool, mcp: bool) -> SessionSpec {
        self.manager
            .build_agent_spec_with_launch(
                AgentSpecInput {
                    cwd: &self.node.cwd,
                    model: &self.node.model,
                    system_prompt: "manager-wiring-witness",
                    permission_mode: Some("default"),
                    add_dirs: &[],
                    user_claims: None,
                    session_id: &self.node.id.to_string(),
                    third_party: kind == ProviderKind::Codex,
                    max_tokens: None,
                    max_cost_usd: None,
                    kind,
                    remote_cwd: None,
                    per_session_mcp: mcp,
                    file_scope_lifted: false,
                    hooks: Some(AgentHookScope {
                        project_slug: None,
                        task_id: None,
                        runner,
                    }),
                },
                crate::chat::provider::policy::SessionAccess::Normal,
                &LaunchSnapshot::default(),
            )
            .await
            .expect("the real manager builds the spec without opening any provider")
    }
}

fn assert_taken_over(spec: &SessionSpec, kind: ProviderKind, taken: bool) {
    if kind == ProviderKind::Codex {
        assert_eq!(
            spec.extension("codex")
                .and_then(|value| value.get("disable_native_subagents"))
                .and_then(serde_json::Value::as_bool),
            taken.then_some(true),
        );
    } else {
        for tool in ["Task", "Agent"] {
            assert_eq!(
                spec.policy
                    .deny
                    .iter()
                    .any(|entry| entry.matches(tool, None)),
                taken,
                "{tool}"
            );
        }
    }
    let prompt = &spec.system_prompt.as_ref().unwrap().text;
    assert_eq!(
        prompt.contains("action: \"run_subagent\""),
        taken,
        "{prompt}"
    );
}

#[tokio::test]
async fn auto_roots_on_both_agent_harnesses_receive_the_wired_substitute() {
    for kind in [ProviderKind::ClaudeCode, ProviderKind::Codex] {
        let rig = Rig::new(kind, true).await;
        let spec = rig.build(kind, false, true).await;
        assert!(spec.mcp_servers.contains_key(PO_MCP_SERVER));
        assert_taken_over(&spec, kind, true);
    }
}

#[tokio::test]
async fn a_rehydrated_auto_node_rebuilds_the_same_harness_controls() {
    for kind in [ProviderKind::ClaudeCode, ProviderKind::Codex] {
        let mut rig = Rig::new(kind, true).await;
        assert_taken_over(&rig.build(kind, false, true).await, kind, true);
        // This is the SPEC reconstruction shared by open and resume, not an
        // assertion that an external CLI actually resumed a live conversation.
        rig.node.engine = Some("agent".into());
        rig.node.cli_session_id = Some("stored-provider-thread".into());
        rig.node.resume_token = Some("{\"thread_id\":\"stored-provider-thread\"}".into());
        rig.persist().await;
        assert_taken_over(&rig.build(kind, false, true).await, kind, true);
    }
}

#[tokio::test]
async fn strict_mono_child_runner_and_unwired_agent_specs_keep_native_delegation() {
    for kind in [ProviderKind::ClaudeCode, ProviderKind::Codex] {
        for case in [
            "strict",
            "mono",
            "child",
            "runner",
            "no_mcp",
            "no_transport",
        ] {
            let mut rig = Rig::new(kind, case != "mono").await;
            match case {
                "strict" => {
                    rig.node.routing_mode = Some("primary".into());
                    rig.node.routed_by = Some("request".into());
                }
                "child" => {
                    rig.node.spawned_by = Some(
                        SpawnedBy::Conversation {
                            parent_session_id: Uuid::new_v4(),
                            tool_use_id: Some("origin".into()),
                        }
                        .to_json_string(),
                    )
                }
                "runner" => {
                    rig.node.spawned_by = Some(
                        SpawnedBy::Runner {
                            run_id: Uuid::new_v4(),
                            task_id: Uuid::new_v4(),
                            parent_session_id: None,
                        }
                        .to_json_string(),
                    )
                }
                "no_transport" => rig.manager = rig.manager.with_native_mcp(None),
                _ => {}
            }
            rig.persist().await;
            let spec = rig.build(kind, case == "runner", case != "no_mcp").await;
            if matches!(case, "no_mcp" | "no_transport") {
                assert!(!spec.mcp_servers.contains_key(PO_MCP_SERVER));
            }
            assert_taken_over(&spec, kind, false);
        }
    }
}
