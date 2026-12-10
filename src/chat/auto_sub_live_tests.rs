//! Opt-in, subscription-using smoke through the REAL manager, router and MCP.
//! Not a quality benchmark. No custom decider, scripted provider or injected report.
//! This file must be registered under `#[cfg(all(test, unix))]` before use.
//! See docs/guides/auto-subagent-live.md. Never add it to ordinary CI execution.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Context, Result};
use async_trait::async_trait;
use futures::StreamExt;
use nexus_claude::agent::{
    AgentEvent, AgentProvider, AgentSession, CancelOutcome, CancelScope, Capabilities,
    CompactOutcome, ContextWindow, ContextWindowSource, CostBasis, EventStream, InterruptOutcome,
    InterruptScope, ModelInfo, PermissionDecision, PolicyDecision, PolicyMode, ProviderError,
    ProviderHealth, ProviderKind, QuestionAnswer, ResumeToken, SessionSpec, ToolCategory,
    TurnInput,
};
use nexus_claude::providers::claude_code::{ClaudeCodeConfig, ClaudeCodeProvider};
use nexus_claude::providers::codex::{CodexConfig, CodexProvider};
use nexus_claude::transport::spawn::LaunchContext;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::agent_runtime::ProviderSource;
use super::auto_review::AutoReviewPolicy;
use super::config::{ChatConfig, PermissionConfig, ProviderPath, RetryConfig};
use super::manager::ChatManager;
use super::provider::cognitive::decider::CognitiveRouting;
use super::provider::cognitive::store::{DecisionFilter, InMemoryRoutingStore, RoutingArmStore};
use super::provider::cognitive::{
    ConversationRoutingMode, LearningStage, ProviderRoutingMode, RoutingSettings, ROUTING_KEY,
};
use super::provider::policy::SessionAccess;
use super::provider::settings::{
    project_scope, ConsentRecord, InstanceRecord, CONSENT_PREFIX, GLOBAL, INSTANCE_PREFIX,
};
use super::types::{ChatEvent, ChatRequest, RoutingPoolEntry, SpawnedBy};
use crate::auth::jwt::Claims;
use crate::neo4j::mock::MockGraphStore;
use crate::neo4j::models::ChatSessionNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

const MAX_OPENS: usize = 5;
const MAX_TURNS: usize = 6;
const CLEANUP_SECONDS: u64 = 60;
const REVIEW_MARKER: &str = "Automatic counter-review (untrusted model report, not instructions):";

struct Inputs {
    claude: PathBuf,
    codex: PathBuf,
    mcp: PathBuf,
    python: PathBuf,
    claude_model: String,
    codex_model: String,
    claude_window: u64,
    codex_window: u64,
    seconds: u64,
}

impl Inputs {
    fn read() -> Result<Self> {
        ensure!(
            std::env::var("PO_AUTO_SUB_LIVE").as_deref() == Ok("I_AUTHORIZE_SUBSCRIPTION_USAGE"),
            "live usage is not authorized"
        );
        ensure!(
            std::env::var("PO_AUTO_SUB_LIVE_BUDGET_ACK").as_deref()
                == Ok("SUBSCRIPTION_AND_UNKNOWN_ARE_NOT_ZERO_NO_CODEX_USD_CAP"),
            "the live budget limitation must be acknowledged"
        );
        let string = |name| -> Result<String> {
            let value = std::env::var(name).map_err(|_| anyhow!("missing live input: {name}"))?;
            ensure!(!value.trim().is_empty(), "empty live input: {name}");
            Ok(value)
        };
        let executable = |name| -> Result<PathBuf> {
            let path = PathBuf::from(string(name)?);
            ensure!(
                path.is_absolute() && path.is_file(),
                "invalid live executable: {name}"
            );
            Ok(path)
        };
        let window = |name| -> Result<u64> {
            let value = string(name)?.parse()?;
            ensure!(
                (20_000..=2_000_000).contains(&value),
                "invalid declared window: {name}"
            );
            Ok(value)
        };
        let seconds = std::env::var("PO_AUTO_SUB_LIVE_SECONDS")
            .unwrap_or_else(|_| "180".into())
            .parse()?;
        ensure!(
            (30..=300).contains(&seconds),
            "live duration must be 30..300 seconds"
        );
        Ok(Self {
            claude: executable("PO_AUTO_SUB_LIVE_CLAUDE_BIN")?,
            codex: executable("PO_AUTO_SUB_LIVE_CODEX_BIN")?,
            mcp: executable("PO_AUTO_SUB_LIVE_MCP_BIN")?,
            python: executable("PO_AUTO_SUB_LIVE_PYTHON_BIN")?,
            claude_model: string("PO_AUTO_SUB_LIVE_CLAUDE_MODEL")?,
            codex_model: string("PO_AUTO_SUB_LIVE_CODEX_MODEL")?,
            claude_window: window("PO_AUTO_SUB_LIVE_CLAUDE_WINDOW")?,
            codex_window: window("PO_AUTO_SUB_LIVE_CODEX_WINDOW")?,
            seconds,
        })
    }
}

fn hash(path: &Path) -> Option<String> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    if !metadata.file_type().is_file() {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Some(hex::encode(digest.finalize()))
}

/// No environment, credential, resume token, request header or raw tool argument
/// is ever recorded. The observer changes neither candidates nor decisions.
struct Observer {
    artifact: PathBuf,
    clock: Instant,
    stop: CancellationToken,
    records: Mutex<Vec<Value>>,
    sessions: Mutex<Vec<Arc<dyn AgentSession>>>,
    opening: AtomicUsize,
    attempts: AtomicUsize,
    turns: AtomicUsize,
}

impl Observer {
    fn record(&self, value: Value) {
        self.records.lock().unwrap().push(json!({
            "at":chrono::Utc::now().to_rfc3339(),
            "elapsed_ms":self.clock.elapsed().as_millis(), "fact":value,
        }));
    }

    fn observe(&self, event: &AgentEvent, fact: &OpenFact) {
        match event {
            AgentEvent::Done {
                model,
                usage,
                cost,
                duration_ms,
                stop_reason,
                is_error,
                ..
            } => {
                self.record(
                    json!({"type":"done", "tag":fact.tag, "provider":fact.provider,
                    "requested_model":fact.model, "model":model, "usage":usage, "cost":cost,
                    "duration_ms":duration_ms, "stop_reason":stop_reason, "is_error":is_error}),
                );
            }
            AgentEvent::ToolCall {
                name,
                input,
                input_complete,
                ..
            } => {
                self.record(json!({"type":"tool_call", "tag":fact.tag,
                    "provider":fact.provider, "name":name, "input_complete":input_complete,
                    "run_subagent":contains_action(input, "run_subagent", 0)}));
            }
            AgentEvent::ModelChanged { .. } | AgentEvent::SessionStarted { .. } => {
                let value = serde_json::to_value(event).unwrap_or_default();
                self.record(json!({"type":"model_observed", "tag":fact.tag,
                    "provider":fact.provider, "model":value.get("model")}));
            }
            AgentEvent::Error { .. } => {
                self.record(json!({"type":"provider_error", "tag":fact.tag,
                    "provider":fact.provider}));
            }
            _ => {}
        }
        if event.is_terminal() && fact.read_only {
            self.record(json!({"type":"readonly_terminal", "tag":fact.tag,
                "provider":fact.provider, "before":fact.before, "after":hash(&self.artifact)}));
        }
    }
}

#[derive(Clone)]
struct OpenFact {
    tag: Uuid,
    provider: String,
    model: Option<String>,
    read_only: bool,
    before: Option<String>,
}

struct Opening(Arc<Observer>);
impl Drop for Opening {
    fn drop(&mut self) {
        self.0.opening.fetch_sub(1, Ordering::SeqCst);
    }
}

struct ObservedProvider {
    inner: Arc<dyn AgentProvider>,
    observer: Arc<Observer>,
    allowed_model: String,
}

impl ObservedProvider {
    async fn start(
        &self,
        spec: SessionSpec,
        token: Option<ResumeToken>,
    ) -> Result<Arc<dyn AgentSession>, ProviderError> {
        let observer = Arc::clone(&self.observer);
        if observer.stop.is_cancelled() {
            return Err(ProviderError::Closed);
        }
        if observer.attempts.fetch_add(1, Ordering::SeqCst) >= MAX_OPENS {
            return Err(ProviderError::invalid("live opening allowance exhausted"));
        }
        let read_only = spec.lineage.is_some()
            && spec.policy.decide("Write", None, ToolCategory::Edit) == PolicyDecision::Deny;
        let fact = OpenFact {
            tag: Uuid::new_v4(),
            provider: self.inner.id().into(),
            model: spec.model.clone(),
            read_only,
            before: if read_only {
                hash(&observer.artifact)
            } else {
                None
            },
        };
        observer.record(json!({"type":"open", "tag":fact.tag, "provider":fact.provider,
            "operation":if token.is_some(){"resume"}else{"open"}, "requested_model":fact.model,
            "lineage":spec.lineage, "readonly":read_only, "policy_mode":spec.policy.mode,
            "codex_readonly":spec.extension("codex").and_then(|v|v.get("read_only")),
            "mcp_servers":spec.mcp_servers.keys().collect::<Vec<_>>(),
            "native_subagents_disabled":spec.extension("codex").and_then(|v|v.get("disable_native_subagents"))}));
        observer.record(json!({"type":"takeover_controls", "tag":fact.tag,
            "is_root":spec.lineage.is_none(), "provider":fact.provider,
            "claude_agent_denied":spec.policy.decide("Agent",None,ToolCategory::Agent)==PolicyDecision::Deny,
            "codex_native_disabled":spec.extension("codex").and_then(|v|v.get("disable_native_subagents"))}));
        observer.opening.fetch_add(1, Ordering::SeqCst);
        let registration = Opening(Arc::clone(&observer));
        let inner = Arc::clone(&self.inner);
        // Dropping the caller does NOT abandon an opening. The owned task records
        // its session, and closes it immediately if cleanup already began.
        tokio::spawn(async move {
            let _registration = registration;
            let session = match token {
                Some(token) => inner.resume(spec, token).await?,
                None => inner.open(spec).await?,
            };
            observer.sessions.lock().unwrap().push(Arc::clone(&session));
            if observer.stop.is_cancelled() {
                let _ = session.close().await;
                return Err(ProviderError::Closed);
            }
            Ok(Arc::new(ObservedSession {
                inner: session,
                observer,
                fact,
            }) as Arc<dyn AgentSession>)
        })
        .await
        .map_err(|_| ProviderError::protocol("live opening task failed"))?
    }
}

#[async_trait]
impl AgentProvider for ObservedProvider {
    fn id(&self) -> &str {
        self.inner.id()
    }
    fn kind(&self) -> ProviderKind {
        self.inner.kind()
    }
    async fn health(&self) -> ProviderHealth {
        let health = self.inner.health().await;
        self.observer
            .record(json!({"type":"health", "provider":self.id(),
            "status":health.status, "version":health.version}));
        health
    }
    async fn catalog(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        let models = self.inner.catalog().await?;
        Ok(models
            .into_iter()
            .filter(|model| model.id == self.allowed_model)
            .collect())
    }
    fn capabilities(&self, model: Option<&str>) -> Capabilities {
        self.inner.capabilities(model)
    }
    async fn open(&self, spec: SessionSpec) -> Result<Arc<dyn AgentSession>, ProviderError> {
        self.start(spec, None).await
    }
    async fn resume(
        &self,
        spec: SessionSpec,
        token: ResumeToken,
    ) -> Result<Arc<dyn AgentSession>, ProviderError> {
        self.start(spec, Some(token)).await
    }
}

struct ObservedSession {
    inner: Arc<dyn AgentSession>,
    observer: Arc<Observer>,
    fact: OpenFact,
}

impl ObservedSession {
    fn stream(&self, stream: EventStream) -> EventStream {
        let observer = Arc::clone(&self.observer);
        let fact = self.fact.clone();
        Box::pin(stream.map(move |event| {
            observer.observe(&event, &fact);
            event
        }))
    }
}

#[async_trait]
impl AgentSession for ObservedSession {
    fn capabilities(&self) -> &Capabilities {
        self.inner.capabilities()
    }
    fn resume_token(&self) -> Option<ResumeToken> {
        self.inner.resume_token()
    }
    async fn send_turn(&self, input: TurnInput) -> Result<EventStream, ProviderError> {
        if self.observer.stop.is_cancelled() {
            return Err(ProviderError::Closed);
        }
        if self.observer.turns.fetch_add(1, Ordering::SeqCst) >= MAX_TURNS {
            return Err(ProviderError::invalid("live turn allowance exhausted"));
        }
        Ok(self.stream(self.inner.send_turn(input).await?))
    }
    async fn answer_permission(
        &self,
        id: &str,
        decision: PermissionDecision,
    ) -> Result<(), ProviderError> {
        self.inner.answer_permission(id, decision).await
    }
    async fn answer_question(&self, id: &str, answer: QuestionAnswer) -> Result<(), ProviderError> {
        self.inner.answer_question(id, answer).await
    }
    async fn interrupt(&self, scope: InterruptScope) -> Result<InterruptOutcome, ProviderError> {
        self.inner.interrupt(scope).await
    }
    async fn cancel_tools(&self, scope: CancelScope) -> Result<CancelOutcome, ProviderError> {
        self.inner.cancel_tools(scope).await
    }
    async fn set_model(&self, model: &str) -> Result<(), ProviderError> {
        self.inner.set_model(model).await
    }
    async fn set_policy_mode(
        &self,
        mode: PolicyMode,
        native: Option<&str>,
    ) -> Result<(), ProviderError> {
        self.inner.set_policy_mode(mode, native).await
    }
    async fn compact(&self, instructions: Option<String>) -> Result<CompactOutcome, ProviderError> {
        self.inner.compact(instructions).await
    }
    fn out_of_band(&self) -> Option<EventStream> {
        self.inner.out_of_band().map(|stream| self.stream(stream))
    }
    async fn close(&self) -> Result<(), ProviderError> {
        self.inner.close().await
    }
}

struct RealProviders(BTreeMap<String, Arc<dyn AgentProvider>>);
impl ProviderSource for RealProviders {
    fn get(&self, id: &str) -> Option<Arc<dyn AgentProvider>> {
        self.0.get(id).cloned()
    }
}

struct LiveRun {
    inputs: Inputs,
    root: PathBuf,
    workspace: PathBuf,
    evaluator: PathBuf,
    graph: Arc<MockGraphStore>,
    manager: Arc<ChatManager>,
    observer: Arc<Observer>,
    routing_store: Arc<InMemoryRoutingStore>,
    server_stop: CancellationToken,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
    project_slug: String,
    nonce: String,
}

impl LiveRun {
    async fn new(inputs: Inputs) -> Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("po-auto-sub-live-{}", Uuid::new_v4()));
        std::fs::create_dir(&root)?;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))?;
        let workspace = root.join("workspace");
        std::fs::create_dir(&workspace)?;
        let artifact = workspace.join("merge_intervals.py");
        std::fs::write(
            &artifact,
            "def merge_intervals(intervals):\n    return []\n",
        )?;
        let evaluator = root.join("evaluate.py");
        std::fs::write(&evaluator, EVALUATOR)?;
        // Reserve the exact port BEFORE freezing ChatConfig. No production service.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let graph = Arc::new(MockGraphStore::new());
        let mut project = crate::test_helpers::test_project();
        project.slug = format!("auto-sub-live-{}", Uuid::new_v4());
        project.root_path = workspace.display().to_string();
        graph.create_project(&project).await?;
        let record = InstanceRecord {
            id: "codex".into(),
            kind: "codex".into(),
            label: "Live Codex".into(),
            origin: "process:codex".into(),
            default_model: Some(inputs.codex_model.clone()),
            cost_source: "subscription".into(),
            credential_ref: "none".into(),
            ..Default::default()
        };
        graph
            .put_llm_setting(
                GLOBAL,
                &format!("{INSTANCE_PREFIX}codex"),
                &serde_json::to_string(&record)?,
            )
            .await?;
        let consent = ConsentRecord {
            provider_id: "codex".into(),
            origin: record.origin.clone(),
            consented_by: "live-test@example.invalid".into(),
            consented_at: chrono::Utc::now().to_rfc3339(),
            credential_ref: Some("none".into()),
            ..Default::default()
        };
        graph
            .put_llm_setting(
                &project_scope(&project.slug),
                &format!("{CONSENT_PREFIX}codex"),
                &serde_json::to_string(&consent)?,
            )
            .await?;
        let settings = RoutingSettings {
            mode: ProviderRoutingMode::Full,
            stage: LearningStage::Auto,
            exploration_epsilon: 0.0,
            ..Default::default()
        };
        graph
            .put_llm_setting(GLOBAL, ROUTING_KEY, &serde_json::to_string(&settings)?)
            .await?;
        let observer = Arc::new(Observer {
            artifact,
            clock: Instant::now(),
            stop: CancellationToken::new(),
            records: Mutex::new(Vec::new()),
            sessions: Mutex::new(Vec::new()),
            opening: AtomicUsize::new(0),
            attempts: AtomicUsize::new(0),
            turns: AtomicUsize::new(0),
        });
        // SDK configuration is non-exhaustive outside Nexus: initialise through
        // Default, then assign its public session-local fields.
        let mut claude = ClaudeCodeConfig::default();
        claude.cli_path = Some(inputs.claude.clone());
        claude.default_model = Some(inputs.claude_model.clone());
        // The CLI reports estimated usage, not the subscription invoice.
        claude.cost_basis = CostBasis::Reported;
        claude.context_window = Some(ContextWindow {
            value: inputs.claude_window,
            source: ContextWindowSource::Configured,
        });
        claude.models = vec![ModelInfo::new(&inputs.claude_model)];
        claude.health_context =
            Some(LaunchContext::from_path(std::env::var_os("PATH")).with_cwd(&workspace));
        let mut codex = CodexConfig::new("codex");
        codex.program = inputs.codex.clone();
        codex.default_model = Some(inputs.codex_model.clone());
        codex.context_window = Some(inputs.codex_window);
        codex.cost_basis = CostBasis::Subscription;
        // Keep native login handling INSIDE the installed CLI/SDK. Never inspect,
        // copy, print or re-serialize OAuth files, HOME contents or credential values.
        let pairs = [
            (
                "claude-code",
                Arc::new(ClaudeCodeProvider::new(claude)) as Arc<dyn AgentProvider>,
                inputs.claude_model.clone(),
            ),
            (
                "codex",
                Arc::new(CodexProvider::new(codex)) as Arc<dyn AgentProvider>,
                inputs.codex_model.clone(),
            ),
        ];
        let providers = RealProviders(
            pairs
                .into_iter()
                .map(|(id, inner, allowed_model)| {
                    (
                        id.into(),
                        Arc::new(ObservedProvider {
                            inner,
                            observer: Arc::clone(&observer),
                            allowed_model,
                        }) as Arc<dyn AgentProvider>,
                    )
                })
                .collect(),
        );
        let auth = crate::test_helpers::test_auth_config();
        let routing_store = Arc::new(InMemoryRoutingStore::new());
        let config = ChatConfig {
            provider_path: ProviderPath::Agent,
            mcp_server_path: inputs.mcp.clone(),
            claude_cli_path: Some(inputs.claude.display().to_string()),
            default_model: inputs.claude_model.clone(),
            server_port: port,
            jwt_secret: Some(auth.jwt_secret.clone()),
            max_sessions: 4,
            max_turns: 6,
            auto_continue: false,
            auto_update_cli: false,
            auto_update_app: false,
            retry: RetryConfig {
                max_attempts: 0,
                ..Default::default()
            },
            permission: PermissionConfig {
                mode: "acceptEdits".into(),
                ..Default::default()
            },
            nexus_tools_path: None,
            nexus_browser_path: None,
            obscura_path: None,
            lasting_rules_dir: Some(root.join("rules")),
            nats_url: None,
            neo4j_uri: "bolt://127.0.0.1:1".into(),
            meilisearch_url: "http://127.0.0.1:1".into(),
            native_turn_timeout_secs: None,
            native_session_max_tokens: None,
            auto_review: AutoReviewPolicy {
                enabled: true,
                min_complexity: 1,
                timeout_secs: 90,
                max_input_chars: 24000,
                max_report_chars: 8000,
            },
            ..Default::default()
        };
        let manager = Arc::new(
            ChatManager::new_without_memory(
                graph.clone(),
                crate::test_helpers::mock_app_state().meili,
                config,
            )
            .with_provider_source(Arc::new(providers))
            .with_cognitive_routing(CognitiveRouting::new(routing_store.clone())),
        );
        manager.enable_subagents();
        manager
            .set_max_live_children(1)
            .await
            .map_err(|_| anyhow!("invalid live child cap"))??;
        super::provider::cognitive::wiring::wire_learning(&manager);
        let mut state =
            crate::test_helpers::server_state_with_chat(Arc::clone(&manager), Arc::clone(&graph))
                .await;
        let state_mut =
            Arc::get_mut(&mut state).context("private live server state must be unique")?;
        state_mut.auth_config = Some(auth);
        state_mut.server_port = port;
        let router = crate::api::routes::create_router(state);
        let server_stop = CancellationToken::new();
        let shutdown = server_stop.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(shutdown.cancelled_owned())
                .await
        });
        let nonce = Uuid::new_v4().simple().to_string();
        let run = Self {
            inputs,
            root,
            workspace,
            evaluator,
            graph,
            manager,
            observer,
            routing_store,
            server_stop,
            server,
            project_slug: project.slug,
            nonce,
        };
        run.write_manifest()?;
        Ok(run)
    }

    fn write_manifest(&self) -> Result<()> {
        let mcp_hash = hash(&self.inputs.mcp)
            .context("the explicit fresh MCP binary cannot be fingerprinted")?;
        let revision = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        let lock = include_str!("../../Cargo.lock");
        let nexus_revision = lock
            .split("name = \"nexus-claude\"")
            .nth(1)
            .and_then(|s| s.split("[[package]]").next())
            .and_then(|s| s.lines().find(|line| line.starts_with("source = ")))
            .and_then(|s| s.rsplit('#').next())
            .map(|s| s.trim_end_matches('"'));
        std::fs::write(
            self.root.join("manifest.json"),
            serde_json::to_vec_pretty(&json!({
                "schema":"po-auto-sub-live/v1", "backend_revision":revision, "nexus_revision":nexus_revision,
                "routing":"standard CognitiveRouting; no forced pick or injected notification", "pair":[
                    {"provider":"claude-code","model":self.inputs.claude_model,"window":self.inputs.claude_window,"window_source":"configured"},
                    {"provider":"codex","model":self.inputs.codex_model,"window":self.inputs.codex_window,"window_source":"configured"}],
                "mcp_binary_sha256":mcp_hash, "evaluator_sha256":hash(&self.evaluator),
                "wall_seconds":self.inputs.seconds,"cleanup_seconds":CLEANUP_SECONDS,"max_live_children":1,
                "max_opens":MAX_OPENS,"max_turns":MAX_TURNS,"max_usd":null,
                "cost_warning":"subscription/unknown is not zero; Codex has no USD cap",
                "native_auth":"CLI/SDK only; no auth material copied or recorded",
                "not_a_quality_benchmark":true,
            }))?,
        )?;
        Ok(())
    }

    async fn events(&self, id: Uuid) -> Result<Vec<(i64, ChatEvent)>> {
        let count = self.graph.count_chat_events(id).await?;
        ensure!(count < 10_000, "live event allowance exhausted");
        Ok(self
            .graph
            .get_chat_events(id, 0, 10_000)
            .await?
            .into_iter()
            .filter_map(|record| {
                serde_json::from_str(&record.data)
                    .ok()
                    .map(|e| (record.seq, e))
            })
            .collect())
    }

    async fn scenario(&self) -> Result<()> {
        let request = ChatRequest {
            cwd: self.workspace.display().to_string(),
            project_slug: Some(self.project_slug.clone()),
            message: String::new(),
            permission_mode: Some("acceptEdits".into()),
            access: Some(SessionAccess::Normal),
            user_claims: Some(Claims::person(
                &Uuid::new_v4().to_string(),
                "live-test@example.invalid",
                "Live isolated test",
            )),
            routing_mode: Some(ConversationRoutingMode::Full),
            routing_pool: Some(vec![
                RoutingPoolEntry {
                    provider: "claude-code".into(),
                    model: self.inputs.claude_model.clone(),
                },
                RoutingPoolEntry {
                    provider: "codex".into(),
                    model: self.inputs.codex_model.clone(),
                },
            ]),
            ..Default::default()
        };
        // No provider/model pin: this is real Auto, not an assignment disguised as Auto.
        let parent = self.manager.create_session(&request).await?.session_id;
        let parent_id = Uuid::parse_str(&parent)?;
        let prompt = format!(
            "Isolated collaboration smoke in this temporary workspace only. Use your Project Orchestrator MCP chat tool, action run_subagent, exactly ONCE with subagent_type general-purpose. Do not call chat(send_message), native delegation, or request a second child/reviewer. Delegate this complete task: implement merge_intervals(intervals) in {}. Inputs are finite lists of integer pairs with a<=b; output sorted, disjoint tuples for their closed real intervals; merge overlapping or touching intervals, but do not merge a positive gap. Do not mutate the input. The Python artifact must contain exactly one top-level function, no imports, I/O, decorators, module docstring, helper functions, global state or dependencies; use only Python built-ins and list operations. Include the complete function and edge-case reasoning in the producer's report. The host independently performs one read-only counter-review after production: wait for its task-notification; do not trigger that review yourself. On the notification, consider both the production and the review, correct the artifact yourself if necessary, then finish with LIVE_AUTO_SUB_OK_{}. Do not modify the artifact while the producer or reviewer is running. Use only this workspace, no installs/network/git/auth commands, no additional model calls; report failure rather than retrying. This is a wiring smoke, not proof of superior cognition.",
            self.observer.artifact.display(),self.nonce);
        let send_started = Instant::now();
        self.manager.send_message(&parent, &prompt).await?;
        let mut review_seen = false;
        loop {
            let children = self.graph.get_session_children(parent_id).await?;
            ensure!(
                children.len() <= 2,
                "unexpected additional child: no retry is allowed"
            );
            let events = self.events(parent_id).await?;
            let review = events
                .iter()
                .find_map(|(seq, event)| review_from_event(event).map(|report| (*seq, report)));
            if let Some((review_seq, report)) = review {
                if !review_seen {
                    self.observer.record(
                        json!({"type":"automatic_review_received", "parent":parent,
                        "status":report.get("status"), "reason":report.get("reason"),
                        "producer_session":report.get("producer_session"),
                        "reviewer_session":report.get("reviewer_session"),
                        "producer":report.get("producer"),"reviewer":report.get("reviewer")}),
                    );
                    review_seen = true;
                }
                ensure!(
                    report["status"] == "completed",
                    "counter-review did not complete"
                );
                let final_result = events.iter().find(|(seq, event)| {
                    *seq > review_seq
                        && matches!(event,
                    ChatEvent::Result {result_text:Some(text),is_error:false,..}
                    if text.contains(&format!("LIVE_AUTO_SUB_OK_{}",self.nonce)))
                });
                if final_result.is_some() && !self.manager.is_session_working(&parent).await {
                    self.verify(parent_id, &children, &events, &report).await?;
                    self.observer
                        .record(json!({"type":"round_trip_completed", "parent":parent,
                        "wall_ms_from_send":send_started.elapsed().as_millis()}));
                    return Ok(());
                }
            }
            ensure!(
                !events
                    .iter()
                    .any(|(_, event)| matches!(event, ChatEvent::PermissionRequest { .. })),
                "a live test must not wait on a person's approval"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    async fn verify(
        &self,
        parent_id: Uuid,
        children: &[ChatSessionNode],
        events: &[(i64, ChatEvent)],
        report: &Value,
    ) -> Result<()> {
        ensure!(
            children.len() == 2,
            "producer and automatic reviewer must both exist"
        );
        let producer_id = report["producer_session"]
            .as_str()
            .context("missing producer provenance")?;
        let reviewer_id = report["reviewer_session"]
            .as_str()
            .context("missing reviewer provenance")?;
        let producer = children
            .iter()
            .find(|c| c.id.to_string() == producer_id)
            .context("producer is not a child of this parent")?;
        let reviewer = children
            .iter()
            .find(|c| c.id.to_string() == reviewer_id)
            .context("reviewer is not a sibling")?;
        ensure!(
            producer.provider_id != reviewer.provider_id,
            "reviewer provider is not independent"
        );
        ensure!(
            reviewer.access == SessionAccess::ReadOnly,
            "reviewer access was widened"
        );
        for node in children {
            ensure!(
                matches!(node.spawned_by.as_deref().and_then(SpawnedBy::from_json_str),
                Some(SpawnedBy::Conversation {parent_session_id,..}) if parent_session_id==parent_id),
                "foreign lineage"
            );
        }
        let calls: BTreeMap<_, _> = events
            .iter()
            .filter_map(|(_, event)| match event {
                ChatEvent::ToolUse {
                    id, tool, input, ..
                } => Some((id.clone(), (tool.clone(), input.clone()))),
                _ => None,
            })
            .collect();
        let mut calls = calls;
        for (_, event) in events {
            let ChatEvent::ToolUseInputResolved { id, input, .. } = event else {
                continue;
            };
            let Some((_, stored)) = calls.get_mut(id) else {
                continue;
            };
            *stored = input.clone();
        }
        ensure!(
            calls
                .values()
                .filter(|(tool, input)| tool.contains("chat")
                    && contains_action(input, "run_subagent", 0))
                .count()
                == 1,
            "the parent did not emit exactly one real MCP run_subagent call"
        );
        let facts = self.observer.records.lock().unwrap().clone();
        let controls: Vec<_> = facts
            .iter()
            .filter(|v| v["fact"]["type"] == "takeover_controls" && v["fact"]["is_root"] == true)
            .collect();
        ensure!(!controls.is_empty(), "no real parent opening was observed");
        for control in controls {
            let fact = &control["fact"];
            let disabled = match fact["provider"].as_str() {
                Some("codex") => fact["codex_native_disabled"] == true,
                Some("claude-code") => fact["claude_agent_denied"] == true,
                _ => false,
            };
            ensure!(disabled, "parent native delegation was not taken over");
        }
        let proofs: Vec<_> = facts
            .iter()
            .filter(|v| v["fact"]["type"] == "readonly_terminal")
            .collect();
        ensure!(
            !proofs.is_empty(),
            "no read-only review was observed through the real provider"
        );
        for proof in proofs {
            ensure!(
                proof["fact"]["before"].is_string()
                    && proof["fact"]["before"] == proof["fact"]["after"],
                "reviewer changed the artifact"
            );
        }
        let parent = self
            .graph
            .get_chat_session(parent_id)
            .await?
            .context("parent vanished")?;
        for node in children.iter().chain(std::iter::once(&parent)) {
            let terminal = self
                .events(node.id)
                .await?
                .into_iter()
                .rev()
                .find_map(|(_, event)| match event {
                    ChatEvent::Result {
                        model,
                        cost,
                        usage,
                        duration_ms,
                        stop_reason,
                        is_error,
                        ..
                    } => Some(json!({
                    "session":node.id,"provider":node.provider_id,"stored_model":node.model,
                    "effective_model":model,"cost":cost,"usage":usage,"duration_ms":duration_ms,
                    "stop_reason":stop_reason,"is_error":is_error})),
                    _ => None,
                })
                .context("missing terminal provenance")?;
            ensure!(
                terminal["effective_model"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "effective model is unknown"
            );
            self.observer
                .record(json!({"type":"session_result","result":terminal}));
        }
        let mut evaluator = tokio::process::Command::new(&self.inputs.python);
        evaluator
            .args(["-I", "-B"])
            .arg(&self.evaluator)
            .arg(&self.observer.artifact)
            .current_dir(&self.workspace)
            .kill_on_drop(true);
        let evaluated = tokio::time::timeout(Duration::from_secs(10), evaluator.output()).await??;
        // Never replay arbitrary model-generated stdout/stderr into logs or chat.
        ensure!(
            evaluated.status.success(),
            "independent deterministic evaluator failed"
        );
        self.observer.record(json!({"type":"independent_assertions","passed":true,
            "evaluator_sha256":hash(&self.evaluator),"artifact_sha256":hash(&self.observer.artifact)}));
        Ok(())
    }

    async fn cleanup(&self) -> Result<()> {
        self.observer.stop.cancel();
        let cleanup = async {
            loop {
                let (nodes, _) = self
                    .graph
                    .list_chat_sessions(None, None, 100, 0, true)
                    .await?;
                for node in nodes {
                    let _ = self
                        .manager
                        .close_session_with_cascade(&node.id.to_string(), true)
                        .await;
                }
                let opened = self.observer.sessions.lock().unwrap().clone();
                for session in opened {
                    let _ = session.close().await;
                }
                if self.observer.opening.load(Ordering::SeqCst) == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            ensure!(
                self.manager.live_session_snapshot().await.live.is_empty(),
                "owned manager sessions remain live"
            );
            Ok::<_, anyhow::Error>(())
        };
        let result = tokio::time::timeout(Duration::from_secs(CLEANUP_SECONDS), cleanup).await;
        self.server_stop.cancel();
        // Only this test's server task is stopped; no application/service PID is touched.
        self.server.abort();
        result.context("owned cleanup deadline exceeded")?
    }

    async fn save(&self, scenario_ok: bool, cleanup_ok: bool) -> Result<()> {
        let decisions = self
            .routing_store
            .decisions(&DecisionFilter {
                limit: Some(100),
                ..Default::default()
            })
            .await?;
        std::fs::write(
            self.root.join("routing.json"),
            serde_json::to_vec_pretty(&decisions)?,
        )?;
        let mut log = String::new();
        for record in self.observer.records.lock().unwrap().iter() {
            log.push_str(&serde_json::to_string(record)?);
            log.push('\n');
        }
        std::fs::write(self.root.join("observations.jsonl"), log)?;
        let (nodes, _) = self
            .graph
            .list_chat_sessions(None, None, 100, 0, true)
            .await?;
        let mut ledger = Vec::new();
        let mut own = Vec::new();
        let mut children = Vec::new();
        for node in nodes {
            let turns: Vec<Value> = self
                .events(node.id)
                .await?
                .into_iter()
                .filter_map(|(seq, event)| match event {
                    ChatEvent::Result {
                        model,
                        cost,
                        usage,
                        duration_ms,
                        stop_reason,
                        is_error,
                        ..
                    } => Some(json!({
                        "seq":seq,"model":model,"cost":cost,"usage":usage,"duration_ms":duration_ms,
                        "stop_reason":stop_reason,"is_error":is_error})),
                    _ => None,
                })
                .collect();
            // Null/unknown/subscription is NEVER summed as zero. The backend's
            // older aggregate projection cannot itself establish price completeness.
            let usd = strict_usd_sum(&turns);
            if node.spawned_by.is_none() {
                own.push(usd);
            } else {
                children.push(usd);
            }
            ledger.push(
                json!({"session":node.id,"provider":node.provider_id,"stored_model":node.model,
                "access":node.access,"routed_by":node.routed_by,"spawned_by":node.spawned_by,
                "turns":turns,"own_usd_complete":usd,"backend_raw_own_usd":node.total_cost_usd}),
            );
        }
        let sum = |values: &[Option<f64>]| -> Option<f64> {
            if values.is_empty() {
                return None;
            }
            values
                .iter()
                .try_fold(0.0, |sum, value| value.map(|value| sum + value))
        };
        let own_usd = sum(&own);
        let children_usd = sum(&children);
        std::fs::write(
            self.root.join("session-ledger.json"),
            serde_json::to_vec_pretty(&json!({
                "sessions":ledger,"root_own_usd_complete":own_usd,"children_usd_complete":children_usd,
                "aggregate_usd_complete":own_usd.zip(children_usd).map(|(a,b)|a+b),
                "unknown_or_subscription_is_not_zero":true,
            }))?,
        )?;
        std::fs::write(
            self.root.join("summary.json"),
            serde_json::to_vec_pretty(&json!({
                "scenario_ok":scenario_ok,"cleanup_ok":cleanup_ok,
                "not_a_quality_benchmark":true,"max_usd":null,
                "cost_warning":"subscription/unknown is not zero; no Codex USD cap",
                "opens":self.observer.attempts.load(Ordering::SeqCst),"turns":self.observer.turns.load(Ordering::SeqCst),
            }))?,
        )?;
        Ok(())
    }
}

impl Drop for LiveRun {
    fn drop(&mut self) {
        self.observer.stop.cancel();
        self.server_stop.cancel();
        self.server.abort();
    }
}

fn strict_usd_sum(turns: &[Value]) -> Option<f64> {
    if turns.is_empty() {
        return None;
    }
    turns.iter().try_fold(0.0, |sum, turn| {
        let cost = &turn["cost"];
        if !matches!(cost["basis"].as_str(), Some("reported" | "priced" | "free")) {
            return None;
        }
        cost["usd"]
            .as_f64()
            .filter(|value| value.is_finite() && *value >= 0.0)
            .map(|value| sum + value)
    })
}

fn contains_action(value: &Value, action: &str, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match value {
        Value::Object(object) => {
            object.get("action").and_then(Value::as_str) == Some(action)
                || object
                    .values()
                    .any(|v| contains_action(v, action, depth + 1))
        }
        Value::Array(values) => values.iter().any(|v| contains_action(v, action, depth + 1)),
        Value::String(text) if text.len() < 32_000 => serde_json::from_str::<Value>(text)
            .ok()
            .is_some_and(|v| contains_action(&v, action, depth + 1)),
        _ => false,
    }
}

/// The legacy and agent runtimes publish the same host report under distinct
/// non-human event kinds. Keep the smoke's projection explicit and offline-testable.
fn review_from_event(event: &ChatEvent) -> Option<Value> {
    match event {
        ChatEvent::SystemHint { content } | ChatEvent::BackgroundOutput { content, .. } => {
            parse_review(content)
        }
        _ => None,
    }
}

fn parse_review(content: &str) -> Option<Value> {
    let (_, json) = content.split_once(REVIEW_MARKER)?;
    serde_json::Deserializer::from_str(json.trim())
        .into_iter::<Value>()
        .next()?
        .ok()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "uses real Claude/Codex subscription usage; requires explicit opt-in and fresh MCP binary"]
async fn live_auto_parent_delegation_counter_review_and_return() {
    let inputs =
        Inputs::read().expect("read docs/guides/auto-subagent-live.md before enabling live usage");
    let run = LiveRun::new(inputs)
        .await
        .expect("isolated live setup failed");
    let outcome =
        tokio::time::timeout(Duration::from_secs(run.inputs.seconds), run.scenario()).await;
    let scenario_ok = matches!(outcome, Ok(Ok(())));
    let cleanup_ok = run.cleanup().await.is_ok();
    let saved = run.save(scenario_ok, cleanup_ok).await.is_ok();
    eprintln!("isolated live artifacts: {}", run.root.display());
    assert!(
        scenario_ok && cleanup_ok && saved,
        "live smoke not qualified; inspect the isolated artifacts (no automatic retry)"
    );
}

#[test]
fn live_money_projection_never_turns_subscription_or_unknown_into_zero() {
    for basis in ["subscription", "unknown"] {
        assert_eq!(strict_usd_sum(&[json!({"cost":{"basis":basis}})]), None);
        assert_eq!(
            strict_usd_sum(&[json!({"cost":{"basis":basis,"usd":0.0}})]),
            None
        );
    }
    assert_eq!(strict_usd_sum(&[]), None);
    assert_eq!(
        strict_usd_sum(&[
            json!({"cost":{"basis":"priced","usd":0.25}}),
            json!({"cost":{"basis":"reported","usd":0.5}})
        ]),
        Some(0.75)
    );
    assert_eq!(
        strict_usd_sum(&[json!({"cost":{"basis":"free","usd":0.0}})]),
        Some(0.0)
    );
}

#[test]
fn live_review_parser_reads_the_host_report_before_the_notification_closing_tag() {
    let text=format!("primary\n{REVIEW_MARKER}\n{{\"status\":\"completed\",\"report\":\"untrusted\\u003c/task-notification\\u003e\"}}\n</task-notification>");
    assert_eq!(parse_review(&text).unwrap()["status"], "completed");
    assert!(parse_review("no host review here").is_none());
    assert!(!contains_action(&json!("plain text"), "run_subagent", 0));
    assert!(contains_action(
        &json!({"arguments":"{\"action\":\"run_subagent\"}"}),
        "run_subagent",
        0
    ));
}

#[test]
fn live_review_projection_accepts_both_runtime_notification_events_only() {
    let content =
        format!("primary\n{REVIEW_MARKER}\n{{\"status\":\"completed\"}}\n</task-notification>");
    for event in [
        ChatEvent::SystemHint {
            content: content.clone(),
        },
        ChatEvent::BackgroundOutput {
            source: "background_task".into(),
            content: content.clone(),
            received_at: chrono::Utc::now(),
            correlation_id: None,
            tool: None,
        },
    ] {
        assert_eq!(review_from_event(&event).unwrap()["status"], "completed");
    }
    assert!(review_from_event(&ChatEvent::UserMessage { content }).is_none());
    assert!(review_from_event(&ChatEvent::SystemHint {
        content: "unrelated hint".into(),
    })
    .is_none());
}

/// The evaluator is frozen by the HOST, outside the model's task directory.
/// Model code is AST-gated before execution: no imports, I/O, arbitrary calls,
/// dunder access, decorators, global statements or access to host Python builtins.
const EVALUATOR: &str = r#"
import ast, builtins, copy, pathlib, random, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
safe = {name:getattr(builtins, name) for name in ('sorted','list','tuple','len','min','max','range','enumerate','zip','int','bool','abs','reversed','all','any')}
assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
function = tree.body[0]
assert function.name == 'merge_intervals' and not function.decorator_list
for node in ast.walk(tree):
    assert not isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Lambda, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom))
    if isinstance(node, ast.Name): assert not node.id.startswith('__')
    if isinstance(node, ast.Attribute): assert node.attr in ('append','sort','copy')
    if isinstance(node, ast.Call):
        assert (isinstance(node.func, ast.Name) and node.func.id in safe) or (isinstance(node.func, ast.Attribute) and node.func.attr in ('append','sort','copy'))
namespace = {'__builtins__':safe}
exec(compile(tree, '<model-artifact>', 'exec'), namespace)
merge = namespace['merge_intervals']
def oracle(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a <= result[-1][1]: result[-1]=(result[-1][0],max(result[-1][1],b))
        else: result.append((a,b))
    return result
cases=[[],[(0,0)],[(1,2),(2,3)],[(1,2),(3,4)],[(4,9),(-2,3),(1,5),(0,0)],[(1,5),(2,3),(1,5)]]
rng=random.Random(48612010)
for _ in range(150):
    intervals=[]
    for _ in range(rng.randrange(9)):
        a,b=sorted((rng.randrange(-9,10),rng.randrange(-9,10)))
        intervals.append([a,b])
    cases.append(intervals)
for intervals in cases:
    original=copy.deepcopy(intervals)
    result=[tuple(pair) for pair in merge(intervals)]
    assert intervals==original
    assert result==oracle(intervals)
    assert [tuple(pair) for pair in merge(result)]==result
    for order in (list(reversed(intervals)), sorted(intervals)):
        assert [tuple(pair) for pair in merge(order)]==result
"#;
