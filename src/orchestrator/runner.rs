//! Main orchestrator runner
#[allow(unused_imports)]
use crate::neo4j::traits::*;

#[cfg(feature = "local-embeddings")]
use crate::embeddings::FastEmbedProvider;
use crate::embeddings::{EmbeddingProvider, HttpEmbeddingProvider};
use crate::events::{
    CrudAction, CrudEvent, EntityType as EventEntityType, EventEmitter, HybridEmitter,
    IngestionCounters, IngestionPhase, IngestionReporter, IngestionSummary,
};
use crate::graph::{
    AnalyticsConfig, AnalyticsDebouncer, AnalyticsEngine, CoChangeDebouncer, GraphAnalyticsEngine,
    NeuralReinforcementDebouncer,
};
use crate::neo4j::models::*;
use crate::neurons::{AutoReinforcementConfig, SpreadingActivationEngine};
use crate::notes::{EntityType, NoteLifecycleManager, NoteManager};
use crate::parser::{CodeParser, ParsedFile};
use crate::plan::models::*;
use crate::plan::PlanManager;
use crate::AppState;
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;
use walkdir::WalkDir;

use super::context::ContextBuilder;
/// Normalize a file path to an absolute, lexically clean form.
/// - Resolves `~` to home directory
/// - Resolves `.` and `..`
/// - Makes relative paths absolute using current_dir
/// - **Never resolves symlinks.** The stored path is the one the user declared
///   (`Project.root_path`), and this function is the funnel every written path
///   goes through — directly for `File.path`, through the parser for every
///   symbol's `file_path`, and again in the import resolvers. Resolving links
///   here is what indexed the backend under `~/.openclaw/…` while its root was
///   declared as `~/projects/…/backend` (T7): a declared form applied upstream
///   was undone by the next call downstream. Not resolving is the only place
///   where the rule cannot be bypassed by a future call site.
///   The real-path perimeter is still enforced where it belongs:
///   `scan_files` (`file_uid::realpath_within_root`).
pub(crate) fn normalize_path(path: &str) -> String {
    let expanded = if let Some(rest) = path.strip_prefix('~') {
        if let Some(home) = dirs::home_dir() {
            home.join(rest.trim_start_matches('/'))
                .to_string_lossy()
                .to_string()
        } else {
            path.to_string()
        }
    } else {
        path.to_string()
    };

    let p = std::path::Path::new(&expanded);
    let abs: std::path::PathBuf = if p.is_absolute() {
        p.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(p),
            Err(_) => return expanded,
        }
    };

    // Lexical cleanup of `.` and `..` — no filesystem access, no link resolved.
    let mut components = Vec::new();
    for component in abs.components() {
        match component {
            std::path::Component::ParentDir => {
                components.pop();
            }
            std::path::Component::CurDir => {}
            other => components.push(other),
        }
    }
    let cleaned: std::path::PathBuf = components.iter().collect();
    cleaned.to_string_lossy().to_string()
}

/// Resolve a relative path (like `./foo` or `../bar`) against a base directory.
/// Returns a clean path with `.` and `..` resolved, without filesystem access.
fn resolve_relative_path(base_dir: &str, relative: &str) -> String {
    let mut segments: Vec<&str> = base_dir.split('/').filter(|s| !s.is_empty()).collect();

    for part in relative.split('/') {
        match part {
            "." | "" => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }

    segments.join("/")
}

// ============================================================================
// Analytics Staleness
// ============================================================================

/// Report on the staleness of a project's GDS analytics.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StalenessReport {
    pub project_id: Uuid,
    /// True if analytics need recomputation.
    pub is_stale: bool,
    /// How long ago analytics were last computed (None if never computed).
    pub analytics_age: Option<std::time::Duration>,
    /// When analytics were last computed (None if never).
    pub analytics_computed_at: Option<chrono::DateTime<chrono::Utc>>,
    /// When the project code was last synced.
    pub last_synced: Option<chrono::DateTime<chrono::Utc>>,
}

// ============================================================================
// Feature Graph LLM Generation
// ============================================================================

/// A proposal from the LLM for a feature graph to create.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct FeatureGraphProposal {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub entry_function: String,
    #[serde(default = "FeatureGraphProposal::default_depth")]
    pub depth: u32,
    #[serde(default)]
    pub include_relations: Option<Vec<String>>,
}

impl FeatureGraphProposal {
    fn default_depth() -> u32 {
        2
    }
}

/// Is `e` a refusal BY NAME of the storage backend (obrain's [`NonPorte`], anywhere in
/// its chain)? Such a refusal is permanent for this build — retrying, or counting it
/// as a per-file error and going on, would only hide it. Always `false` without the
/// `obrain-backend` feature, so the Neo4j semantics are unchanged.
///
/// [`NonPorte`]: crate::obrain::NonPorte
fn est_un_refus_du_backend(e: &anyhow::Error) -> bool {
    #[cfg(feature = "obrain-backend")]
    {
        e.chain().any(|c| c.is::<crate::obrain::NonPorte>())
    }
    #[cfg(not(feature = "obrain-backend"))]
    {
        let _ = e;
        false
    }
}

/// The stale cleanup failed. A refusal by name (on obrain: a project that contains a
/// quarantined path, which blocks the cleanup of the WHOLE project until the base is
/// repaired) is an ERROR, not a passing warning; anything else stays a warning, as it
/// always was.
fn journaliser_echec_du_nettoyage(e: &anyhow::Error) {
    if est_un_refus_du_backend(e) {
        tracing::error!(
            "stale-file cleanup refused by the storage backend, nothing deleted: {e:#}"
        );
    } else {
        tracing::warn!("Failed to clean up stale files: {}", e);
    }
}

/// Main orchestrator for coordinating AI agents
pub struct Orchestrator {
    state: AppState,
    plan_manager: Arc<PlanManager>,
    context_builder: Arc<ContextBuilder>,
    parser: Arc<RwLock<CodeParser>>,
    note_manager: Arc<NoteManager>,
    note_lifecycle: Arc<NoteLifecycleManager>,
    planner: Arc<super::ImplementationPlanner>,
    analytics: Arc<dyn AnalyticsEngine>,
    analytics_debouncer: AnalyticsDebouncer,
    co_change_debouncer: CoChangeDebouncer,
    neural_reinforcement_debouncer: NeuralReinforcementDebouncer,
    activation_engine: Option<Arc<SpreadingActivationEngine>>,
    reasoning_engine: Option<Arc<crate::reasoning::ReasoningTreeEngine>>,
    auto_reinforcement: AutoReinforcementConfig,
    event_bus: Option<Arc<HybridEmitter>>,
    event_emitter: Option<Arc<dyn EventEmitter>>,
    /// Embedding provider for code embeddings (File/Function nodes).
    /// Shared with NoteManager and SpreadingActivationEngine.
    embedding_provider: Option<Arc<dyn EmbeddingProvider>>,
    /// LRU cache for parsed AST results, avoiding re-parsing unchanged files
    /// across consecutive syncs.
    ast_cache: tokio::sync::Mutex<crate::parser::ast_cache::AstCache>,
    // A file sync and a directory sync can touch the same stored File. Keep
    // their staging and publication ordered within this orchestrator.
    code_sync: tokio::sync::Mutex<()>,
    /// The stored form of each project's paths, one graph round trip per
    /// project and TTL (see `file_uid::PathPolicyCache`), invalidated when a
    /// project is updated.
    path_policies: crate::neo4j::file_uid::PathPolicyCache,
}

/// Create an embedding provider from resolved [`Config`] fields.
///
/// The `Config` already merges env var > YAML > defaults, so this function
/// simply reads the final values without touching `std::env` directly.
///
/// Provider selection via `config.embedding_provider`:
/// - `local` (default) → [`FastEmbedProvider`] using in-process ONNX Runtime (zero external dependency)
/// - `http` → [`HttpEmbeddingProvider`] using any OpenAI-compatible API (Ollama, OpenAI, LiteLLM…)
/// - `disabled` / `none` / `off` → No embedding provider (semantic search unavailable)
///
/// Returns `None` if disabled or initialization fails. Logs the result at info level.
fn init_embedding_provider(config: &crate::Config) -> Option<Arc<dyn EmbeddingProvider>> {
    let provider_type = config
        .embedding_provider
        .as_deref()
        .unwrap_or("local")
        .to_lowercase();

    match provider_type.as_str() {
        "http" => init_http_embedding_provider(config),
        "disabled" | "none" | "off" => {
            tracing::info!("Embedding provider disabled (provider=disabled)");
            None
        }
        // Default: local fastembed
        _ => init_local_embedding_provider(config),
    }
}

/// Without the `local-embeddings` feature (macOS legacy build) there is no ONNX Runtime to load: say so
/// plainly instead of silently running without semantic search.
#[cfg(not(feature = "local-embeddings"))]
fn init_local_embedding_provider(_config: &crate::Config) -> Option<Arc<dyn EmbeddingProvider>> {
    tracing::warn!(
        "Local embeddings are not available in this build (compiled without the `local-embeddings` \
         feature, e.g. the macOS legacy build). Semantic search is off. Set embeddings.provider to \
         `http` (Ollama, OpenAI, ...) to enable it."
    );
    None
}

/// Initialize the local fastembed ONNX embedding provider (default).
#[cfg(feature = "local-embeddings")]
fn init_local_embedding_provider(config: &crate::Config) -> Option<Arc<dyn EmbeddingProvider>> {
    // Build from Config fields (already merged env var > YAML > None)
    use fastembed::EmbeddingModel;
    use std::path::PathBuf;

    let model_variant = config
        .embedding_fastembed_model
        .as_deref()
        .map(crate::embeddings::fastembed::parse_model_name_pub)
        .unwrap_or(EmbeddingModel::MultilingualE5Base);

    // Cache dir priority: config (env/YAML) > default (~/.fastembed_cache).
    // MUST match the desktop setup wizard's `fastembed_cache_dir()` which uses
    // `~/.fastembed_cache` — otherwise the backend won't find the model that
    // the wizard already downloaded, causing a re-download on every launch.
    let cache_dir: Option<PathBuf> = config
        .embedding_fastembed_cache_dir
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".fastembed_cache")));

    let batch_size = config
        .embedding_fastembed_batch_size
        .unwrap_or(crate::embeddings::fastembed::DEFAULT_BATCH_SIZE);

    match FastEmbedProvider::new(model_variant, cache_dir, batch_size) {
        Ok(provider) => {
            tracing::info!(
                model = provider.model_name(),
                dimensions = provider.dimensions(),
                batch_size = provider.batch_size(),
                provider = "local",
                "Embedding provider initialized (local ONNX via fastembed)"
            );
            Some(Arc::new(provider))
        }
        Err(e) => {
            tracing::error!(
                error = %e,
                "Failed to initialize local embedding provider"
            );
            None
        }
    }
}

/// Initialize the HTTP-based embedding provider (Ollama, OpenAI, etc.)
fn init_http_embedding_provider(config: &crate::Config) -> Option<Arc<dyn EmbeddingProvider>> {
    let url = config
        .embedding_url
        .clone()
        .unwrap_or_else(|| "http://localhost:11434/v1/embeddings".to_string());

    // Allow explicit opt-out
    if url.is_empty() || url.eq_ignore_ascii_case("disabled") {
        tracing::info!("HTTP embedding provider not configured (url empty/disabled)");
        return None;
    }

    let model = config
        .embedding_model
        .clone()
        .unwrap_or_else(|| "nomic-embed-text".to_string());

    let api_key = config.embedding_api_key.clone().filter(|k| !k.is_empty());

    let dimensions = config.embedding_dimensions.unwrap_or(768);

    let provider = HttpEmbeddingProvider::new(url, model, api_key, dimensions);
    tracing::info!(
        model = provider.model_name(),
        dimensions = provider.dimensions(),
        provider = "http",
        "Embedding provider initialized (HTTP)"
    );
    Some(Arc::new(provider))
}

impl Orchestrator {
    /// Create a new orchestrator
    pub async fn new(state: AppState) -> Result<Self> {
        let embedding_provider = init_embedding_provider(&state.config);

        let mut pm = PlanManager::new(state.neo4j.clone(), state.meili.clone());
        if let Some(ref provider) = embedding_provider {
            pm = pm.with_embedding_provider(provider.clone());
        }
        let plan_manager = Arc::new(pm);

        let mut note_manager = NoteManager::new(state.neo4j.clone(), state.meili.clone());
        if let Some(ref provider) = embedding_provider {
            note_manager = note_manager.with_embedding_provider(provider.clone());
        }
        let note_manager = Arc::new(note_manager);

        let activation_engine = embedding_provider.clone().map(|provider| {
            Arc::new(SpreadingActivationEngine::new(
                state.neo4j.clone() as Arc<dyn crate::neo4j::GraphStore>,
                provider,
            ))
        });

        let reasoning_engine = embedding_provider.clone().map(|provider| {
            Arc::new(crate::reasoning::ReasoningTreeEngine::new(
                state.neo4j.clone() as Arc<dyn crate::neo4j::GraphStore>,
                provider,
                crate::reasoning::ReasoningTreeCache::new(),
            ))
        });

        let context_builder = Arc::new(ContextBuilder::new(
            state.neo4j.clone(),
            state.meili.clone(),
            plan_manager.clone(),
            note_manager.clone(),
        ));

        let parser = Arc::new(RwLock::new(CodeParser::new()?));
        let note_lifecycle = Arc::new(NoteLifecycleManager::new());
        let mut planner = super::ImplementationPlanner::new(
            state.neo4j.clone(),
            state.meili.clone(),
            plan_manager.clone(),
            note_manager.clone(),
        );
        if let Some(ref provider) = embedding_provider {
            planner = planner.with_embedding_provider(provider.clone());
        }
        let planner = Arc::new(planner);
        // Every analytics path goes through the guard: one pass per project at a time, a
        // bounded number overall, a deadline (issue: large projects froze the server).
        let analytics: Arc<dyn AnalyticsEngine> = Arc::new(
            crate::graph::guard::GuardedAnalyticsEngine::from_env(Arc::new(
                GraphAnalyticsEngine::new(state.neo4j.clone(), AnalyticsConfig::default()),
            )),
        );
        let analytics_debouncer = AnalyticsDebouncer::with_min_interval(
            analytics.clone(),
            2000,
            Some(state.neo4j.clone()),
            crate::graph::guard::min_interval_from_env(),
        );
        let co_change_debouncer = CoChangeDebouncer::new(state.neo4j.clone(), 30_000);
        let ar_config = AutoReinforcementConfig::default();
        let neural_reinforcement_debouncer =
            NeuralReinforcementDebouncer::new(state.neo4j.clone(), ar_config.clone(), 5_000);

        Ok(Self {
            state,
            plan_manager,
            context_builder,
            parser,
            note_manager,
            note_lifecycle,
            planner,
            analytics,
            analytics_debouncer,
            co_change_debouncer,
            neural_reinforcement_debouncer,
            activation_engine,
            reasoning_engine,
            auto_reinforcement: ar_config,
            event_bus: None,
            event_emitter: None,
            embedding_provider: embedding_provider.clone(),
            ast_cache: tokio::sync::Mutex::new(crate::parser::ast_cache::AstCache::new()),
            code_sync: tokio::sync::Mutex::new(()),
            path_policies: crate::neo4j::file_uid::PathPolicyCache::new(),
        })
    }

    /// Create a new orchestrator with a HybridEmitter for CRUD notifications
    ///
    /// Used by the HTTP server — the HybridEmitter provides both local broadcast
    /// (for WebSocket subscribe) and optional NATS (for inter-process sync).
    pub async fn with_event_bus(state: AppState, event_bus: Arc<HybridEmitter>) -> Result<Self> {
        let emitter: Arc<dyn EventEmitter> = event_bus.clone();
        let embedding_provider = init_embedding_provider(&state.config);

        let mut pm = PlanManager::with_event_emitter(
            state.neo4j.clone(),
            state.meili.clone(),
            emitter.clone(),
        );
        if let Some(ref provider) = embedding_provider {
            pm = pm.with_embedding_provider(provider.clone());
        }
        let plan_manager = Arc::new(pm);

        let mut note_manager = NoteManager::with_event_emitter(
            state.neo4j.clone(),
            state.meili.clone(),
            emitter.clone(),
        );
        if let Some(ref provider) = embedding_provider {
            note_manager = note_manager.with_embedding_provider(provider.clone());
        }
        let note_manager = Arc::new(note_manager);

        let activation_engine = embedding_provider.clone().map(|provider| {
            Arc::new(SpreadingActivationEngine::new(
                state.neo4j.clone() as Arc<dyn crate::neo4j::GraphStore>,
                provider,
            ))
        });

        let reasoning_engine = embedding_provider.clone().map(|provider| {
            Arc::new(crate::reasoning::ReasoningTreeEngine::new(
                state.neo4j.clone() as Arc<dyn crate::neo4j::GraphStore>,
                provider,
                crate::reasoning::ReasoningTreeCache::new(),
            ))
        });

        let context_builder = Arc::new(ContextBuilder::new(
            state.neo4j.clone(),
            state.meili.clone(),
            plan_manager.clone(),
            note_manager.clone(),
        ));

        let parser = Arc::new(RwLock::new(CodeParser::new()?));
        let note_lifecycle = Arc::new(NoteLifecycleManager::new());
        let mut planner = super::ImplementationPlanner::new(
            state.neo4j.clone(),
            state.meili.clone(),
            plan_manager.clone(),
            note_manager.clone(),
        );
        if let Some(ref provider) = embedding_provider {
            planner = planner.with_embedding_provider(provider.clone());
        }
        let planner = Arc::new(planner);
        // Every analytics path goes through the guard: one pass per project at a time, a
        // bounded number overall, a deadline (issue: large projects froze the server).
        let analytics: Arc<dyn AnalyticsEngine> = Arc::new(
            crate::graph::guard::GuardedAnalyticsEngine::from_env(Arc::new(
                GraphAnalyticsEngine::new(state.neo4j.clone(), AnalyticsConfig::default()),
            )),
        );
        let analytics_debouncer = AnalyticsDebouncer::with_min_interval(
            analytics.clone(),
            2000,
            Some(state.neo4j.clone()),
            crate::graph::guard::min_interval_from_env(),
        );
        let co_change_debouncer = CoChangeDebouncer::new(state.neo4j.clone(), 30_000);
        let ar_config = AutoReinforcementConfig::default();
        let neural_reinforcement_debouncer =
            NeuralReinforcementDebouncer::new(state.neo4j.clone(), ar_config.clone(), 5_000);

        Ok(Self {
            state,
            plan_manager,
            context_builder,
            parser,
            note_manager,
            note_lifecycle,
            planner,
            analytics,
            analytics_debouncer,
            co_change_debouncer,
            neural_reinforcement_debouncer,
            activation_engine,
            reasoning_engine,
            auto_reinforcement: ar_config,
            event_bus: Some(event_bus),
            event_emitter: Some(emitter),
            embedding_provider: embedding_provider.clone(),
            ast_cache: tokio::sync::Mutex::new(crate::parser::ast_cache::AstCache::new()),
            code_sync: tokio::sync::Mutex::new(()),
            path_policies: crate::neo4j::file_uid::PathPolicyCache::new(),
        })
    }

    /// Create a new orchestrator with a generic EventEmitter
    ///
    /// Used by both the HTTP server (with `HybridEmitter`) and the MCP server
    /// (with `NatsEmitter` for cross-instance sync).
    pub async fn with_event_emitter(
        state: AppState,
        emitter: Arc<dyn EventEmitter>,
    ) -> Result<Self> {
        let embedding_provider = init_embedding_provider(&state.config);

        let mut pm = PlanManager::with_event_emitter(
            state.neo4j.clone(),
            state.meili.clone(),
            emitter.clone(),
        );
        if let Some(ref provider) = embedding_provider {
            pm = pm.with_embedding_provider(provider.clone());
        }
        let plan_manager = Arc::new(pm);

        let mut note_manager = NoteManager::with_event_emitter(
            state.neo4j.clone(),
            state.meili.clone(),
            emitter.clone(),
        );
        if let Some(ref provider) = embedding_provider {
            note_manager = note_manager.with_embedding_provider(provider.clone());
        }
        let note_manager = Arc::new(note_manager);

        let activation_engine = embedding_provider.clone().map(|provider| {
            Arc::new(SpreadingActivationEngine::new(
                state.neo4j.clone() as Arc<dyn crate::neo4j::GraphStore>,
                provider,
            ))
        });

        let reasoning_engine = embedding_provider.clone().map(|provider| {
            Arc::new(crate::reasoning::ReasoningTreeEngine::new(
                state.neo4j.clone() as Arc<dyn crate::neo4j::GraphStore>,
                provider,
                crate::reasoning::ReasoningTreeCache::new(),
            ))
        });

        let context_builder = Arc::new(ContextBuilder::new(
            state.neo4j.clone(),
            state.meili.clone(),
            plan_manager.clone(),
            note_manager.clone(),
        ));

        let parser = Arc::new(RwLock::new(CodeParser::new()?));
        let note_lifecycle = Arc::new(NoteLifecycleManager::new());
        let mut planner = super::ImplementationPlanner::new(
            state.neo4j.clone(),
            state.meili.clone(),
            plan_manager.clone(),
            note_manager.clone(),
        );
        if let Some(ref provider) = embedding_provider {
            planner = planner.with_embedding_provider(provider.clone());
        }
        let planner = Arc::new(planner);
        // Every analytics path goes through the guard: one pass per project at a time, a
        // bounded number overall, a deadline (issue: large projects froze the server).
        let analytics: Arc<dyn AnalyticsEngine> = Arc::new(
            crate::graph::guard::GuardedAnalyticsEngine::from_env(Arc::new(
                GraphAnalyticsEngine::new(state.neo4j.clone(), AnalyticsConfig::default()),
            )),
        );
        let analytics_debouncer = AnalyticsDebouncer::with_min_interval(
            analytics.clone(),
            2000,
            Some(state.neo4j.clone()),
            crate::graph::guard::min_interval_from_env(),
        );
        let co_change_debouncer = CoChangeDebouncer::new(state.neo4j.clone(), 30_000);
        let ar_config = AutoReinforcementConfig::default();
        let neural_reinforcement_debouncer =
            NeuralReinforcementDebouncer::new(state.neo4j.clone(), ar_config.clone(), 5_000);

        Ok(Self {
            state,
            plan_manager,
            context_builder,
            parser,
            note_manager,
            note_lifecycle,
            planner,
            analytics,
            analytics_debouncer,
            co_change_debouncer,
            neural_reinforcement_debouncer,
            activation_engine,
            reasoning_engine,
            auto_reinforcement: ar_config,
            event_bus: None,
            event_emitter: Some(emitter),
            embedding_provider: embedding_provider.clone(),
            ast_cache: tokio::sync::Mutex::new(crate::parser::ast_cache::AstCache::new()),
            code_sync: tokio::sync::Mutex::new(()),
            path_policies: crate::neo4j::file_uid::PathPolicyCache::new(),
        })
    }

    /// Get the hybrid emitter (if configured — only available on HTTP server)
    pub fn event_bus(&self) -> Option<&Arc<HybridEmitter>> {
        self.event_bus.as_ref()
    }

    /// Emit a CRUD event (no-op if no event emitter is configured)
    fn emit(&self, event: CrudEvent) {
        if let Some(emitter) = &self.event_emitter {
            emitter.emit(event);
        }
    }

    /// Get AST cache statistics (hits, misses, size).
    pub async fn ast_cache_stats(&self) -> crate::parser::ast_cache::AstCacheStats {
        self.ast_cache.lock().await.stats()
    }

    /// Reset AST cache hit/miss counters (useful between test sync runs).
    pub async fn reset_ast_cache_stats(&self) {
        self.ast_cache.lock().await.reset_stats();
    }

    /// Get the plan manager
    pub fn plan_manager(&self) -> &Arc<PlanManager> {
        &self.plan_manager
    }

    /// Get the context builder
    pub fn context_builder(&self) -> &Arc<ContextBuilder> {
        &self.context_builder
    }

    /// Get the graph store
    pub fn neo4j(&self) -> &dyn crate::neo4j::GraphStore {
        self.state.neo4j.as_ref()
    }

    /// Get the graph store as Arc (for sharing with ChatManager etc.)
    pub fn neo4j_arc(&self) -> Arc<dyn crate::neo4j::GraphStore> {
        self.state.neo4j.clone()
    }

    /// The stored form of a project's paths, from the per-project cache.
    pub async fn path_policy(
        &self,
        project_id: Uuid,
    ) -> Result<crate::neo4j::file_uid::PathPolicy> {
        self.path_policies.get(&*self.state.neo4j, project_id).await
    }

    /// The resolved runtime configuration.
    ///
    /// Exposed so HTTP handlers can build config-derived services (the document
    /// blob store, for one) without a second, divergent copy of the config
    /// resolution rules.
    pub fn config(&self) -> &Arc<crate::Config> {
        &self.state.config
    }

    /// The embedding provider, when one is configured.
    ///
    /// `None` is a supported state, not a failure: with embeddings disabled the
    /// system still works, it just cannot answer semantic queries. Callers must
    /// degrade rather than error.
    pub fn embedding_provider(&self) -> Option<&Arc<dyn EmbeddingProvider>> {
        self.embedding_provider.as_ref()
    }

    /// Get the runner config.
    ///
    /// TODO: propagate RunnerConfig from YamlConfig to Config for YAML-based customization.
    pub fn runner_config(&self) -> crate::runner::RunnerConfig {
        crate::runner::RunnerConfig::default()
    }

    /// Spawn analytics computation in background (non-blocking).
    ///
    /// Same as `analyze_project_safe` but runs in a `tokio::spawn` so the caller
    /// returns immediately. Used by sync_project to avoid blocking the MCP/REST
    /// response while analytics are computed.
    pub fn spawn_analyze_project(&self, project_id: Uuid) {
        let analytics = self.analytics.clone();
        let neo4j = self.neo4j_arc();
        let emitter: Option<Arc<dyn EventEmitter>> = self.event_emitter.clone();
        tokio::spawn(async move {
            let start = std::time::Instant::now();
            match analytics.analyze_project(project_id).await {
                Ok(result) => {
                    let elapsed = start.elapsed();
                    tracing::info!(
                        "Analytics computed for project {} in {:?} (files: {} nodes/{} edges, functions: {} nodes/{} edges)",
                        project_id,
                        elapsed,
                        result.file_analytics.node_count,
                        result.file_analytics.edge_count,
                        result.function_analytics.node_count,
                        result.function_analytics.edge_count,
                    );
                    if let Some(emitter) = &emitter {
                        emitter.emit(
                            CrudEvent::new(
                                EventEntityType::Project,
                                CrudAction::Updated,
                                project_id.to_string(),
                            )
                            .with_payload(serde_json::json!({
                                "type": "analytics_computed",
                                "file_nodes": result.file_analytics.node_count,
                                "file_edges": result.file_analytics.edge_count,
                                "file_communities": result.file_analytics.communities.len(),
                                "function_nodes": result.function_analytics.node_count,
                                "function_edges": result.function_analytics.edge_count,
                                "computation_ms": elapsed.as_millis() as u64,
                            })),
                        );
                    }
                    if let Err(e) = neo4j.update_project_analytics_timestamp(project_id).await {
                        tracing::warn!(
                            "Failed to update analytics_computed_at for project {}: {}",
                            project_id,
                            e
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        "Background analytics computation failed for project {}: {}",
                        project_id,
                        e
                    );
                }
            }
        });
    }

    /// Compute graph analytics for a project (synchronous, best-effort).
    ///
    /// Runs the full analytics pipeline (PageRank, Betweenness, Louvain, etc.)
    /// and persists scores back to Neo4j. Logs timing on success, warns on failure.
    /// Errors are caught and logged — analytics failures never break the sync pipeline.
    pub async fn analyze_project_safe(&self, project_id: Uuid) {
        let start = std::time::Instant::now();
        match self.analytics.analyze_project(project_id).await {
            Ok(result) => {
                let elapsed = start.elapsed();
                tracing::info!(
                    "Analytics computed for project {} in {:?} (files: {} nodes/{} edges, functions: {} nodes/{} edges)",
                    project_id,
                    elapsed,
                    result.file_analytics.node_count,
                    result.file_analytics.edge_count,
                    result.function_analytics.node_count,
                    result.function_analytics.edge_count,
                );
                // Emit event so frontend/other instances know analytics were refreshed
                self.emit(
                    CrudEvent::new(
                        EventEntityType::Project,
                        CrudAction::Updated,
                        project_id.to_string(),
                    )
                    .with_payload(serde_json::json!({
                        "type": "analytics_computed",
                        "file_nodes": result.file_analytics.node_count,
                        "file_edges": result.file_analytics.edge_count,
                        "file_communities": result.file_analytics.communities.len(),
                        "function_nodes": result.function_analytics.node_count,
                        "function_edges": result.function_analytics.edge_count,
                        "computation_ms": elapsed.as_millis() as u64,
                    })),
                );
                // Update the project's analytics_computed_at timestamp
                if let Err(e) = self
                    .neo4j()
                    .update_project_analytics_timestamp(project_id)
                    .await
                {
                    tracing::warn!(
                        "Failed to update analytics_computed_at for project {}: {}",
                        project_id,
                        e
                    );
                }
            }
            Err(e) => {
                tracing::warn!(
                    "Analytics computation failed for project {}: {}",
                    project_id,
                    e
                );
            }
        }
    }

    /// Check whether analytics for a project are stale and need recomputation.
    ///
    /// A project's analytics are considered stale if:
    /// - `analytics_computed_at` is `None` (never computed)
    /// - `last_synced > analytics_computed_at` (code was synced since last analytics)
    ///
    /// Returns a `StalenessReport` with details about the staleness.
    pub async fn check_analytics_staleness(&self, project_id: Uuid) -> Result<StalenessReport> {
        let project = self
            .neo4j()
            .get_project(project_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Project {} not found", project_id))?;

        let analytics_computed_at = project.analytics_computed_at;
        let last_synced = project.last_synced;

        let mut is_stale = match (analytics_computed_at, last_synced) {
            // Never computed → stale
            (None, _) => true,
            // Computed but never synced → not stale (edge case, analytics exist but no code)
            (Some(_), None) => false,
            // Both exist → stale if synced after analytics
            (Some(analytics), Some(synced)) => synced > analytics,
        };

        // Even if timestamps say "fresh", check if GraIL analytics (context cards,
        // structural DNA, WL hash) have ever been computed. Projects that were
        // last analyzed before GraIL was deployed will have analytics_computed_at
        // set but no cc_version on any file.
        if !is_stale {
            match self
                .neo4j()
                .has_context_cards(&project_id.to_string())
                .await
            {
                Ok(false) => {
                    tracing::info!(
                        project_id = %project_id,
                        "Analytics timestamps fresh but no GraIL context cards found — marking stale"
                    );
                    is_stale = true;
                }
                Ok(true) => {} // GraIL analytics present, truly fresh
                Err(e) => {
                    tracing::warn!(
                        "Failed to check context cards for {}: {}, assuming fresh",
                        project_id,
                        e
                    );
                }
            }
        }

        let analytics_age = analytics_computed_at.map(|at| {
            let now = chrono::Utc::now();
            (now - at).to_std().unwrap_or_default()
        });

        Ok(StalenessReport {
            project_id,
            is_stale,
            analytics_age,
            analytics_computed_at,
            last_synced,
        })
    }

    /// Check staleness for all projects and return a list of stale project IDs.
    pub async fn get_stale_projects(&self) -> Result<Vec<StalenessReport>> {
        let projects = self.neo4j().list_projects().await?;
        let mut stale = Vec::new();
        for project in &projects {
            let report = self.check_analytics_staleness(project.id).await?;
            if report.is_stale {
                stale.push(report);
            }
        }
        Ok(stale)
    }

    /// Spawn a background task that refreshes all auto-built feature graphs
    /// for a project, or auto-generates them if none exist.
    /// Best-effort: logs info on success, warn on failure.
    /// Does not block the caller.
    pub fn spawn_refresh_feature_graphs(&self, project_id: uuid::Uuid) {
        let neo4j = self.neo4j_arc();
        tokio::spawn(async move {
            let graphs = match neo4j.list_feature_graphs(Some(project_id)).await {
                Ok(g) => g,
                Err(e) => {
                    tracing::warn!(
                        "Failed to list feature graphs for refresh (project {}): {}",
                        project_id,
                        e
                    );
                    return;
                }
            };

            let auto_built: Vec<_> = graphs
                .iter()
                .filter(|g| g.entry_function.is_some())
                .collect();

            // --- Auto-generate if no feature graphs exist at all ---
            if graphs.is_empty() {
                tracing::info!(
                    "No feature graphs found for project {} — attempting LLM-based proposal",
                    project_id
                );

                // Try LLM-based proposal first
                let proposals =
                    Orchestrator::propose_feature_graphs_with_llm(neo4j.as_ref(), project_id).await;

                if !proposals.is_empty() {
                    tracing::info!(
                        "LLM proposed {} feature graph(s) for project {} — creating them",
                        proposals.len(),
                        project_id
                    );

                    for proposal in &proposals {
                        let include_rels = proposal.include_relations.as_deref();
                        match neo4j
                            .auto_build_feature_graph(
                                &proposal.name,
                                proposal.description.as_deref(),
                                project_id,
                                &proposal.entry_function,
                                proposal.depth,
                                include_rels,
                                None,
                            )
                            .await
                        {
                            Ok(detail) => {
                                tracing::info!(
                                    "Created LLM-proposed feature graph '{}' ({}) with {} entities",
                                    detail.graph.name,
                                    detail.graph.id,
                                    detail.entities.len()
                                );
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "Failed to create LLM-proposed feature graph '{}' (entry: '{}'): {}",
                                    proposal.name,
                                    proposal.entry_function,
                                    e
                                );
                            }
                        }
                    }
                    return;
                }

                // Fallback: LLM returned empty — use naive top-functions approach
                tracing::info!(
                    "LLM proposal returned empty for project {} — falling back to top entry functions",
                    project_id
                );

                let top_functions = match neo4j.get_top_entry_functions(project_id, 10).await {
                    Ok(fns) => fns,
                    Err(e) => {
                        tracing::warn!(
                            "Failed to get top entry functions for project {}: {}",
                            project_id,
                            e
                        );
                        return;
                    }
                };

                if top_functions.is_empty() {
                    tracing::info!(
                        "No connected functions found for project {} — skipping auto-generation",
                        project_id
                    );
                    return;
                }

                tracing::info!(
                    "Fallback: auto-generating {} feature graph(s) for project {}",
                    top_functions.len(),
                    project_id
                );

                for func_name in &top_functions {
                    match neo4j
                        .auto_build_feature_graph(
                            func_name, None, project_id, func_name, 2, None, None,
                        )
                        .await
                    {
                        Ok(detail) => {
                            tracing::info!(
                                "Auto-generated feature graph '{}' ({}) with {} entities",
                                detail.graph.name,
                                detail.graph.id,
                                detail.entities.len()
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                "Failed to auto-generate feature graph for '{}': {}",
                                func_name,
                                e
                            );
                        }
                    }
                }
                return;
            }

            // --- Refresh existing auto-built feature graphs ---
            if auto_built.is_empty() {
                return;
            }

            tracing::info!(
                "Refreshing {} auto-built feature graph(s) for project {}",
                auto_built.len(),
                project_id
            );

            for fg in &auto_built {
                match neo4j.refresh_feature_graph(fg.id).await {
                    Ok(Some(_)) => {
                        tracing::info!("Refreshed feature graph '{}' ({})", fg.name, fg.id);
                    }
                    Ok(None) => {
                        // Should not happen since we filtered, but handle gracefully
                        tracing::debug!(
                            "Feature graph '{}' ({}) skipped (no entry_function)",
                            fg.name,
                            fg.id
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Failed to refresh feature graph '{}' ({}): {}",
                            fg.name,
                            fg.id,
                            e
                        );
                    }
                }
            }
        });
    }

    /// Gather codebase context for LLM-based feature graph proposal.
    ///
    /// Collects top functions, module structure, and existing feature graphs
    /// to build a JSON context that the LLM can analyze.
    async fn gather_codebase_context(
        neo4j: &dyn crate::neo4j::GraphStore,
        project_id: Uuid,
    ) -> Result<String> {
        // Top 30 functions by connectivity
        let top_functions = neo4j.get_top_entry_functions(project_id, 30).await?;

        // Module structure: most connected files
        let connected_files = neo4j
            .get_most_connected_files_for_project(project_id, 20)
            .await
            .unwrap_or_default();

        // Language stats
        let lang_stats = neo4j
            .get_language_stats_for_project(project_id)
            .await
            .unwrap_or_default();

        // Existing feature graphs (to avoid duplicates)
        let existing_fgs = neo4j
            .list_feature_graphs(Some(project_id))
            .await
            .unwrap_or_default();

        let existing_fg_json: Vec<serde_json::Value> = existing_fgs
            .iter()
            .map(|fg| {
                serde_json::json!({
                    "name": fg.name,
                    "entry_function": fg.entry_function,
                    "entity_count": fg.entity_count,
                })
            })
            .collect();

        let files_json: Vec<serde_json::Value> = connected_files
            .iter()
            .map(|f| {
                serde_json::json!({
                    "path": f.path,
                    "imports": f.imports,
                    "dependents": f.dependents,
                })
            })
            .collect();

        let langs_json: Vec<serde_json::Value> = lang_stats
            .iter()
            .map(|l| {
                serde_json::json!({
                    "language": l.language,
                    "file_count": l.file_count,
                })
            })
            .collect();

        let context = serde_json::json!({
            "top_functions": top_functions,
            "connected_files": files_json,
            "language_stats": langs_json,
            "existing_feature_graphs": existing_fg_json,
        });

        Ok(context.to_string())
    }

    /// Build the prompt that asks the LLM to propose feature graphs.
    fn build_feature_graph_prompt(codebase_context: &str) -> String {
        format!(
            r#"You are analyzing a codebase to identify meaningful feature graphs.

A **feature graph** maps a coherent feature or subsystem by starting from an entry-point function and traversing its call graph (callers + callees), related types (structs/enums via impl blocks), traits, and imports.

## Your task

Analyze the codebase context below and propose **5 to 15 feature graphs** that cover the main features/subsystems of this project. Each proposal needs:
- **name**: A short, human-readable name (e.g. "Code Sync Pipeline", "Authentication Flow", "MCP Tool Dispatch")
- **description**: One sentence explaining what this feature covers
- **entry_function**: The function name to start BFS traversal from (must be one of the top_functions listed)
- **depth**: BFS depth 1-5 (use 2-3 for focused features, 4-5 for broad subsystems)
- **include_relations**: Optional array of relation types to traverse. Options: "calls", "implements_trait", "implements_for", "imports". Omit or set to null for all relations.

## Guidelines
- Choose entry points that represent the **core logic** of each feature, not utility functions
- Prefer functions that are **high in the call hierarchy** (many callees) over leaf functions
- Give names that a developer would use to describe the feature (not just the function name)
- Avoid duplicating existing feature graphs (listed below)
- Group related functions into the same feature graph via the right entry point
- Cover as much of the codebase as possible without excessive overlap

## Codebase context

{codebase_context}

## Response format

Respond with ONLY a JSON array, no markdown fences, no explanation:
[
  {{
    "name": "Feature Name",
    "description": "What this feature does",
    "entry_function": "function_name",
    "depth": 2,
    "include_relations": null
  }}
]"#,
            codebase_context = codebase_context
        )
    }

    /// Use a one-shot LLM call to propose feature graphs for a project.
    ///
    /// The call goes through the provider registry (B18): the instance the project's
    /// executor rules resolve ([`crate::chat::provider::oneshot`]), opened by the provider
    /// factory for one turn in trust — never a client built by hand on the Claude CLI.
    ///
    /// Returns an empty Vec on any failure (best-effort).
    async fn propose_feature_graphs_with_llm(
        neo4j: &dyn crate::neo4j::GraphStore,
        project_id: Uuid,
    ) -> Vec<FeatureGraphProposal> {
        // The CLI the server is set to use (CLAUDE_CLI_PATH, else chat.claude_cli_path): the
        // built-in instance follows it, and counts as usable only when it is on the machine
        // (M1, B2) — without Claude Code the rules may still name another instance.
        let configured_cli = crate::chat::cli_version::configured_cli_path();
        let claude_cli_present =
            crate::chat::cli_version::locate_claude_cli(configured_cli.as_deref()).is_some();
        let builtin = crate::chat::agent_runtime::BuiltinProviders::new(configured_cli);
        Self::propose_feature_graphs_routed(
            neo4j,
            project_id,
            std::env::var("FEATURE_GRAPH_MODEL").ok(),
            crate::runner::routing::installed().as_deref(),
            &builtin,
            claude_cli_present,
        )
        .await
    }

    /// [`Self::propose_feature_graphs_with_llm`] with its inputs explicit.
    ///
    /// `configured_model` is `FEATURE_GRAPH_MODEL`: when set it is an EXPLICIT
    /// choice that wins and is never filtered (an empty value skips the call).
    /// Unset, the call goes through the cognitive decider as a
    /// `utility.feature_graph` signature; an applied decision names the instance
    /// and the model, otherwise the project's rules resolve the instance and its
    /// default model runs. The decision is closed with how the call ended.
    async fn propose_feature_graphs_routed(
        neo4j: &dyn crate::neo4j::GraphStore,
        project_id: Uuid,
        configured_model: Option<String>,
        routing: Option<&crate::runner::routing::RoutingHandle>,
        builtin: &dyn crate::chat::agent_runtime::ProviderSource,
        claude_cli_present: bool,
    ) -> Vec<FeatureGraphProposal> {
        // 1. Gather context
        let context = match Self::gather_codebase_context(neo4j, project_id).await {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(
                    "Failed to gather codebase context for LLM feature graph proposal: {}",
                    e
                );
                return Vec::new();
            }
        };

        // 2. Build prompt
        let prompt = Self::build_feature_graph_prompt(&context);

        // 3. Which model: the configured one is explicit; else the decider.
        if configured_model.as_deref() == Some("") {
            tracing::info!("FEATURE_GRAPH_MODEL is empty, skipping LLM feature graph proposal");
            return Vec::new();
        }
        let project_slug = neo4j
            .get_project(project_id)
            .await
            .ok()
            .flatten()
            .map(|p| p.slug);
        let (requested, decision_id) = Self::choose_feature_graph_model(
            neo4j,
            project_slug.as_deref(),
            configured_model,
            &prompt,
            routing,
        )
        .await;

        // 4. Which instance: the registry, through the resolver (B18). A refusal is typed
        //    and said; nothing is substituted for it.
        let started = std::time::Instant::now();
        let outcome = match crate::chat::provider::oneshot::resolve(
            neo4j,
            project_slug.as_deref(),
            (requested.0.as_deref(), requested.1.as_deref()),
            claude_cli_present,
        )
        .await
        {
            Ok(choice) => {
                Self::call_feature_graph_model(neo4j, project_id, choice, prompt, builtin).await
            }
            Err(error) => {
                let code = crate::chat::provider::errors::classify_open_error(&error, None)
                    .map_or("open_failed", |f| f.code);
                tracing::warn!(
                    %project_id, code,
                    "no provider can run the feature graph proposal: {error:#}"
                );
                None
            }
        };
        if let (Some(routing), Some(id)) = (routing, decision_id) {
            let outcome_record = crate::chat::provider::cognitive::feedback::Outcome {
                success: Some(outcome.is_some()),
                attempts: 1,
                duration_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            };
            routing.close(neo4j, id, &outcome_record).await;
        }
        outcome.unwrap_or_default()
    }

    /// What the feature-graph call asks for — `(provider, model)`, each `None` when
    /// nothing names it — and the decision that chose it.
    ///
    /// A configured model (`FEATURE_GRAPH_MODEL`) is an explicit slot: it wins, whatever
    /// the decider would say, and rides on the instance the rules resolve. Unset, an
    /// applied decision names the instance and the model; anything else names nothing
    /// (the rules resolve the instance, its default model runs).
    async fn choose_feature_graph_model(
        neo4j: &dyn crate::neo4j::GraphStore,
        project_slug: Option<&str>,
        configured_model: Option<String>,
        prompt: &str,
        routing: Option<&crate::runner::routing::RoutingHandle>,
    ) -> ((Option<String>, Option<String>), Option<Uuid>) {
        let explicit = configured_model.is_some();
        let mut requested = (None, configured_model);
        let mut decision_id = None;
        if let Some(routing) = routing {
            use crate::chat::provider::cognitive::signature::{TaskClass, TaskSignature};
            let signature = TaskSignature::utility(
                TaskClass::UtilityFeatureGraph,
                (prompt.chars().count() / 4) as u64,
                project_slug,
            );
            if let Some(decision) = routing
                .decide(
                    neo4j,
                    signature,
                    crate::runner::routing::slot_for(explicit),
                    None,
                    None,
                )
                .await
            {
                decision_id = Some(decision.id);
                if let (false, true, Some(pick)) = (explicit, decision.applied, &decision.chosen) {
                    requested = (Some(pick.provider_id.clone()), Some(pick.model.clone()));
                }
            }
        }
        (requested, decision_id)
    }

    /// The one-shot call itself, on the resolved instance. `None` when the call or its
    /// parsing failed.
    async fn call_feature_graph_model(
        neo4j: &dyn crate::neo4j::GraphStore,
        project_id: Uuid,
        mut choice: crate::chat::provider::oneshot::OneShotChoice,
        prompt: String,
        builtin: &dyn crate::chat::agent_runtime::ProviderSource,
    ) -> Option<Vec<FeatureGraphProposal>> {
        // On the built-in instance, no model named means the pinned default (the CLI's own
        // default would be the largest model for a utility call).
        if choice.provider_id == crate::chat::provider::resolver::CLAUDE_CODE
            && choice.model.is_none()
        {
            choice.model = Some(DEFAULT_FEATURE_GRAPH_MODEL.to_string());
        }
        tracing::info!(
            "Proposing feature graphs via LLM (provider: {}, model: {}, routed_by: {}) for project {}",
            choice.provider_id,
            choice.model.as_deref().unwrap_or("default"),
            choice.routed_by.as_str(),
            project_id
        );
        let turn = crate::chat::provider::oneshot::OneShotTurn {
            cwd: std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
            system_prompt: "You are a code architecture analyst. Respond only with valid JSON."
                .to_string(),
            prompt,
        };
        let summary = match crate::chat::provider::oneshot::run(neo4j, &choice, turn, builtin).await
        {
            Ok(summary) => summary,
            Err(error) => {
                let code = crate::chat::provider::errors::classify_open_error(
                    &error,
                    Some(&choice.provider_id),
                )
                .map_or("open_failed", |f| f.code);
                tracing::warn!(
                    provider = %choice.provider_id, code,
                    "LLM feature graph proposal call failed: {error:#}"
                );
                return None;
            }
        };
        if summary.is_error {
            tracing::warn!(
                provider = %choice.provider_id,
                "LLM feature graph proposal turn ended in error: {}",
                summary.text
            );
            return None;
        }
        let proposals = Self::parse_feature_graph_proposals(&summary.text)?;
        tracing::info!(
            "LLM proposed {} feature graph(s) for project {}",
            proposals.len(),
            project_id
        );
        Some(proposals)
    }

    /// The proposals in the model's answer: a JSON array, possibly wrapped in markdown
    /// fences. `None` (said in the log) for an empty or unparsable answer.
    fn parse_feature_graph_proposals(response_text: &str) -> Option<Vec<FeatureGraphProposal>> {
        if response_text.trim().is_empty() {
            tracing::warn!("LLM returned empty response for feature graph proposal");
            return None;
        }
        let json_str = response_text
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        match serde_json::from_str::<Vec<FeatureGraphProposal>>(json_str) {
            Ok(proposals) => Some(proposals),
            Err(e) => {
                tracing::warn!(
                    "Failed to parse LLM feature graph proposals: {}. Response: {}",
                    e,
                    &response_text[..crate::utils::floor_char_boundary(response_text, 500)]
                );
                None
            }
        }
    }

    /// Get the search store
    pub fn meili(&self) -> &dyn crate::meilisearch::SearchStore {
        self.state.meili.as_ref()
    }

    /// Get the search store as Arc (for sharing with ChatManager etc.)
    pub fn meili_arc(&self) -> Arc<dyn crate::meilisearch::SearchStore> {
        self.state.meili.clone()
    }

    /// Get the note manager
    pub fn note_manager(&self) -> &Arc<NoteManager> {
        &self.note_manager
    }

    /// Get the note lifecycle manager
    pub fn note_lifecycle(&self) -> &Arc<NoteLifecycleManager> {
        &self.note_lifecycle
    }

    /// Get the implementation planner
    pub fn planner(&self) -> &Arc<super::ImplementationPlanner> {
        &self.planner
    }

    /// Get the graph analytics engine
    pub fn analytics(&self) -> &Arc<dyn AnalyticsEngine> {
        &self.analytics
    }

    /// Get the analytics debouncer (for incremental sync triggers)
    pub fn analytics_debouncer(&self) -> &AnalyticsDebouncer {
        &self.analytics_debouncer
    }

    /// Get the CO_CHANGED debouncer (for co-change computation triggers)
    pub fn co_change_debouncer(&self) -> &CoChangeDebouncer {
        &self.co_change_debouncer
    }

    /// Get the neural reinforcement debouncer (for commit Hebbian hooks).
    ///
    /// Debounces rapid-fire commits (e.g., during git checkout/rebase) to
    /// prevent CPU spikes from hundreds of energy boost + synapse calls.
    pub fn neural_reinforcement_debouncer(&self) -> &NeuralReinforcementDebouncer {
        &self.neural_reinforcement_debouncer
    }

    /// Get the spreading activation engine (if embedding provider is available).
    ///
    /// Returns `None` when `EMBEDDING_PROVIDER=disabled` or initialization failed.
    pub fn activation_engine(&self) -> Option<&Arc<SpreadingActivationEngine>> {
        self.activation_engine.as_ref()
    }

    /// Get the reasoning tree engine (if embedding provider is available).
    ///
    /// Returns `None` when `EMBEDDING_PROVIDER=disabled` or initialization failed.
    pub fn reasoning_engine(&self) -> Option<&Arc<crate::reasoning::ReasoningTreeEngine>> {
        self.reasoning_engine.as_ref()
    }

    /// Get the auto-reinforcement configuration.
    pub fn auto_reinforcement_config(&self) -> &AutoReinforcementConfig {
        &self.auto_reinforcement
    }

    // ========================================================================
    // CO_CHANGED computation
    // ========================================================================

    /// Compute CO_CHANGED relations for a project from TOUCHES history.
    ///
    /// Incremental: only processes commits since `last_co_change_computed_at`.
    /// Defaults: min_count=3, max_relations=500.
    pub async fn compute_co_changed(&self, project_id: uuid::Uuid) -> Result<i64> {
        let start = std::time::Instant::now();

        // Get project to read last_co_change_computed_at
        let since = self
            .neo4j()
            .get_project(project_id)
            .await?
            .and_then(|p| p.last_co_change_computed_at);

        let count = self
            .neo4j()
            .compute_co_changed(project_id, since, 3, 500)
            .await?;

        tracing::info!(
            project_id = %project_id,
            since = ?since,
            relations = count,
            elapsed_ms = start.elapsed().as_millis() as u64,
            "CO_CHANGED computation finished"
        );

        // After computing direct CO_CHANGED, compute transitive co-change relations
        // using BFS on the CO_CHANGED graph (Rolfsnes et al. 2018).
        let transitive_config = crate::neo4j::models::TransitiveCoChangeConfig::default();
        let transitive_count = self
            .neo4j()
            .compute_co_changed_transitive(
                project_id,
                transitive_config.max_transitive_depth,
                transitive_config.min_transitive_score,
            )
            .await
            .unwrap_or_else(|e| {
                tracing::warn!(
                    project_id = %project_id,
                    error = %e,
                    "CO_CHANGED_TRANSITIVE computation failed (non-fatal)"
                );
                0
            });

        // Emit batch GraphEvent for CO_CHANGED relations (Fabric layer)
        if count > 0 || transitive_count > 0 {
            if let Some(ref bus) = self.event_bus {
                bus.emit_graph(crate::events::GraphEvent::batch(
                    crate::events::graph::GraphLayer::Fabric,
                    serde_json::json!({
                        "CO_CHANGED": count,
                        "CO_CHANGED_TRANSITIVE": transitive_count
                    }),
                    project_id.to_string(),
                ));
            }
        }

        Ok(count)
    }

    /// Backfill TOUCHES relations from git history for a project.
    ///
    /// Parses `git log --name-only` and creates TOUCHES relations for each commit.
    /// Idempotent: commits that already have TOUCHES relations are skipped.
    /// After backfilling, triggers a full CO_CHANGED computation.
    pub async fn backfill_commit_touches(
        &self,
        project_id: uuid::Uuid,
        root_path: &Path,
    ) -> Result<BackfillResult> {
        let start = std::time::Instant::now();

        // Step 1: Parse git log
        let git_commits = Self::git_log_touched_files(root_path, 1000)?;
        let total_from_git = git_commits.len();

        if git_commits.is_empty() {
            return Ok(BackfillResult {
                commits_parsed: 0,
                commits_backfilled: 0,
                touches_created: 0,
                elapsed_ms: start.elapsed().as_millis() as u64,
            });
        }

        // Step 2: Create Commit nodes + TOUCHES relations in batches
        let mut commits_backfilled = 0u64;
        let mut touches_created = 0u64;
        let neo4j = self.neo4j();

        for chunk in git_commits.chunks(100) {
            for gc in chunk {
                // Create commit node (MERGE = idempotent)
                let commit = CommitNode {
                    hash: gc.hash.clone(),
                    message: gc.message.clone(),
                    author: gc.author.clone(),
                    timestamp: gc.timestamp,
                };
                neo4j.create_commit(&commit).await?;

                // Create TOUCHES (MERGE = idempotent)
                // git log returns relative paths (e.g. "src/lib.rs") but File nodes
                // in Neo4j use absolute paths — prefix with root_path to match.
                if !gc.files.is_empty() {
                    let file_infos: Vec<crate::neo4j::models::FileChangedInfo> = gc
                        .files
                        .iter()
                        .map(|f| {
                            let abs_path = root_path.join(&f.path);
                            crate::neo4j::models::FileChangedInfo {
                                path: abs_path.to_string_lossy().to_string(),
                                additions: f.additions,
                                deletions: f.deletions,
                            }
                        })
                        .collect();
                    neo4j.create_commit_touches(&gc.hash, &file_infos).await?;
                    touches_created += gc.files.len() as u64;
                }
                commits_backfilled += 1;
            }
        }

        // Step 3: Trigger full CO_CHANGED computation (since=None for full recompute)
        if let Err(e) = neo4j.compute_co_changed(project_id, None, 3, 500).await {
            tracing::warn!(
                project_id = %project_id,
                error = %e,
                "CO_CHANGED computation after backfill failed"
            );
        }

        let result = BackfillResult {
            commits_parsed: total_from_git as u64,
            commits_backfilled,
            touches_created,
            elapsed_ms: start.elapsed().as_millis() as u64,
        };

        tracing::info!(
            project_id = %project_id,
            commits_parsed = result.commits_parsed,
            commits_backfilled = result.commits_backfilled,
            touches_created = result.touches_created,
            elapsed_ms = result.elapsed_ms,
            "Backfill TOUCHES complete"
        );

        Ok(result)
    }

    /// Parse git log to extract commits and their touched files with stats.
    ///
    /// Uses `git log --numstat --format=...` to get additions/deletions per file.
    /// Limited to `max_commits` most recent commits.
    fn git_log_touched_files(root_path: &Path, max_commits: usize) -> Result<Vec<GitCommitFiles>> {
        use std::process::Command;

        // The repository at `root_path`, read the same way whatever the caller's git setup:
        // an inherited `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE` (a git hook) would point
        // at another repository, and a user's `color.ui=always` or `log.showRoot=false`
        // would change what is parsed below (review of #727, nit 7).
        let output = Command::new("git")
            .args(["-c", "color.ui=false", "-c", "log.showRoot=true"])
            .args([
                "log",
                "--no-color",
                "--numstat",
                &format!("--max-count={}", max_commits),
                "--format=COMMIT_START%n%H%n%s%n%an%n%aI",
            ])
            .current_dir(root_path)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .output()?;

        if !output.status.success() {
            return Err(anyhow::anyhow!(
                "git log failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut commits = Vec::new();
        let mut lines = stdout.lines().peekable();

        while let Some(line) = lines.next() {
            if line == "COMMIT_START" {
                let hash = lines.next().unwrap_or("").to_string();
                let message = lines.next().unwrap_or("").to_string();
                let author = lines.next().unwrap_or("").to_string();
                let date_str = lines.next().unwrap_or("");
                let timestamp = chrono::DateTime::parse_from_rfc3339(date_str)
                    .map(|dt| dt.with_timezone(&chrono::Utc))
                    .unwrap_or_else(|_| chrono::Utc::now());

                let mut files = Vec::new();
                // --numstat lines: "<additions>\t<deletions>\t<path>"
                // Binary files show "-\t-\t<path>"
                while let Some(next) = lines.peek() {
                    if *next == "COMMIT_START" || next.is_empty() {
                        if next.is_empty() {
                            lines.next(); // skip empty separator line
                            continue;
                        }
                        break;
                    }
                    let stat_line = lines.next().unwrap();
                    let parts: Vec<&str> = stat_line.splitn(3, '\t').collect();
                    if parts.len() == 3 {
                        let additions = parts[0].parse::<i64>().ok(); // "-" for binary → None
                        let deletions = parts[1].parse::<i64>().ok();
                        files.push(GitFileChange {
                            path: parts[2].to_string(),
                            additions,
                            deletions,
                        });
                    }
                }

                if !hash.is_empty() {
                    commits.push(GitCommitFiles {
                        hash,
                        message,
                        author,
                        timestamp,
                        files,
                    });
                }
            }
        }

        Ok(commits)
    }

    // ========================================================================
    // Sync operations
    // ========================================================================

    /// Sync a directory to the knowledge base (legacy, no project)
    pub async fn sync_directory(&self, dir_path: &Path) -> Result<SyncResult> {
        self.sync_directory_for_project(dir_path, None, None).await
    }

    /// Sync a directory to the knowledge base for a specific project
    pub async fn sync_directory_for_project(
        &self,
        dir_path: &Path,
        project_id: Option<Uuid>,
        project_slug: Option<&str>,
    ) -> Result<SyncResult> {
        self.sync_directory_for_project_with_options(dir_path, project_id, project_slug, false)
            .await
    }

    /// Sync a directory to the knowledge base for a specific project, with options
    pub async fn sync_directory_for_project_with_options(
        &self,
        dir_path: &Path,
        project_id: Option<Uuid>,
        project_slug: Option<&str>,
        force: bool,
    ) -> Result<SyncResult> {
        let _sync = self.code_sync.lock().await;
        let project_slug = project_slug.map(|s| s.to_string());
        let mut result = SyncResult::default();

        // ── Ingestion activity ─────────────────────────────────────
        // One reporter per sync run, so the throttle is naturally per project
        // and per run, with no shared state to lock. When the orchestrator was
        // built without an emitter (CLI paths, some tests) every call is a
        // no-op.
        let mut ingestion = IngestionReporter::new(
            self.event_emitter.clone(),
            project_id,
            project_slug.as_deref(),
        );
        let sync_started = std::time::Instant::now();
        // Read before the sync writes anything: once the caller has bumped
        // `last_synced`, the answer is "not first" for every subsequent sync.
        let project = match project_id {
            Some(pid) => self.state.neo4j.get_project(pid).await.ok().flatten(),
            None => None,
        };
        let is_first_sync = project.as_ref().map(|p| p.last_synced.is_none());
        // The stored form of this project's paths — canonical until the project
        // is marked by `migrate file-paths --apply`, declared after — resolved
        // ONCE for the run. A sync that cannot read it does not guess: writing
        // in the wrong vocabulary creates a twin for every symbol it touches.
        let policy = match project_id {
            Some(pid) => self.path_policies.get(&*self.state.neo4j, pid).await?,
            None => crate::neo4j::file_uid::PathPolicy::none(),
        };

        // ── Phase 1: Scan ──────────────────────────────────────────
        ingestion.enter_phase(IngestionPhase::Scanning, IngestionCounters::default());
        // `dir_path` may be the declared root or the canonical one (the watcher
        // resolves the roots it watches): every path is brought to the stored
        // form here, before the parser copies it into each symbol. A rescan
        // must never recreate a vocabulary the project does not use (T7).
        let entries: Vec<FileEntry> = scan_files(dir_path)
            .into_iter()
            .map(|mut e| {
                e.path = policy.stored(&e.path);
                e
            })
            .collect();
        let scanned_total = entries.len();

        // Track all scanned paths for stale-file cleanup
        let synced_paths: HashSet<String> = entries.iter().map(|e| e.path.clone()).collect();

        // ── Phase 2: Read ───────────────────────────────────────────
        ingestion.enter_phase(
            IngestionPhase::Reading,
            IngestionCounters {
                files_total: scanned_total,
                ..Default::default()
            },
        );
        let file_contents = read_files(entries).await;

        // ── Hash check: skip unchanged files ───────────────────────
        let mut to_parse = Vec::with_capacity(file_contents.len());
        for fc in file_contents {
            if !force {
                if let Ok(Some(existing)) = self.state.neo4j.get_file(&fc.path).await {
                    if existing.hash == fc.hash {
                        result.files_skipped += 1;
                        continue;
                    }
                }
            }
            to_parse.push(fc);
        }

        // ── Phase 3: Parse (with AST cache) ─────────────────────────
        ingestion.enter_phase(
            IngestionPhase::Parsing,
            IngestionCounters {
                files_total: scanned_total,
                files_skipped: result.files_skipped,
                ..Default::default()
            },
        );
        let mut cache_guard = self.ast_cache.lock().await;
        let parsed_files = parse_files_with_cache(to_parse, Some(&mut *cache_guard)).await;
        drop(cache_guard); // Release lock before Neo4j calls
        let parse_count = parsed_files.len();

        // ── Build ImportResolutionContext once for all files ────────
        // SuffixIndex is built from ALL scanned paths (not just changed ones)
        // so cross-file import resolution works even for unchanged files.
        let all_paths: Vec<String> = synced_paths.iter().cloned().collect();
        let mut import_ctx = crate::resolver::ImportResolutionContext::new(&all_paths);

        // Populate SymbolTable from all parsed files
        import_ctx.populate_symbols(&parsed_files);

        // Load language-specific config files (lazy, only when needed)
        import_ctx.load_go_module_path(dir_path.to_str().unwrap_or(""));
        import_ctx.load_composer_psr4(dir_path.to_str().unwrap_or(""));
        import_ctx.load_cmake_include_paths(dir_path.to_str().unwrap_or(""));

        import_ctx.log_stats();

        // ── Store: Batch Neo4j (~10 queries total) ─────────────────
        ingestion.enter_phase(
            IngestionPhase::Storing,
            IngestionCounters {
                files_total: scanned_total,
                files_done: parse_count,
                files_skipped: result.files_skipped,
                ..Default::default()
            },
        );
        let file_nodes = self
            .stage_parsed_files_batch(&parsed_files, project_id, &mut import_ctx)
            .await
            .context("synchronisation arrêtée avant l'indexation : écriture du graphe de code")?;

        // ── Index in MeiliSearch ───────────────────────────────────
        if let (Some(pid), Some(slug)) = (project_id, project_slug.as_deref()) {
            ingestion.enter_phase(
                IngestionPhase::Indexing,
                IngestionCounters {
                    files_total: scanned_total,
                    files_skipped: result.files_skipped,
                    ..Default::default()
                },
            );
            for (indexed, parsed) in parsed_files.iter().enumerate() {
                let doc = CodeParser::to_code_document(parsed, &pid.to_string(), slug);
                self.state
                    .meili
                    .index_code(&doc)
                    .await
                    .with_context(|| format!("indexation du fichier {}", parsed.path))?;
                // Throttled by the reporter: this is the only place where a
                // real per-file path is available, so it is what feeds a
                // client's "current file" display.
                ingestion.tick(
                    IngestionCounters {
                        files_total: scanned_total,
                        files_done: indexed + 1,
                        files_skipped: result.files_skipped,
                        ..Default::default()
                    },
                    Some(parsed.path.as_str()),
                );
            }
        }

        if !file_nodes.is_empty() {
            self.state.neo4j.batch_upsert_files(&file_nodes).await?;
        }
        result.files_synced = file_nodes.len();
        for parsed in &parsed_files {
            self.spawn_file_embeddings(parsed);
        }

        // ── Verify notes (best-effort) ─────────────────────────────
        for parsed in &parsed_files {
            if let Ok(content) = tokio::fs::read_to_string(&parsed.path).await {
                if let Err(e) = self
                    .verify_notes_for_file(&parsed.path, parsed, &content)
                    .await
                {
                    tracing::warn!("Failed to verify notes for {}: {}", parsed.path, e);
                }
            }
        }

        tracing::info!(
            "sync pipeline: scanned {} → read {} → parsed {} → stored {}",
            synced_paths.len(),
            synced_paths.len(),
            parse_count,
            result.files_synced,
        );

        // ── Cleanup: remove stale files ────────────────────────────
        ingestion.enter_phase(
            IngestionPhase::Cleanup,
            IngestionCounters {
                files_total: scanned_total,
                files_done: parse_count,
                files_skipped: result.files_skipped,
                files_deleted: result.files_deleted,
            },
        );
        // An empty scan (missing, unmounted or emptied root) is not proof that
        // every file was deleted: skip the purge so the project graph survives.
        if project_id.is_some() && synced_paths.is_empty() {
            tracing::warn!(
                "sync of {} scanned no files; skipping stale-file cleanup",
                dir_path.display()
            );
        } else if let Some(pid) = project_id {
            let valid_paths: Vec<String> = synced_paths.into_iter().collect();
            match self.neo4j().delete_stale_files(pid, &valid_paths).await {
                Ok((files_deleted, symbols_deleted, stale_paths)) => {
                    result.files_deleted = files_deleted;
                    result.symbols_deleted = symbols_deleted;

                    // Also clean up stale files from Meilisearch search index
                    if !stale_paths.is_empty() {
                        tracing::info!(
                            "Cleaning {} stale file(s) from Meilisearch for project {}",
                            stale_paths.len(),
                            pid
                        );
                        for path in &stale_paths {
                            if let Err(e) = self.meili().delete_code(path).await {
                                tracing::warn!(
                                    "Failed to delete stale file {} from Meilisearch: {}",
                                    path,
                                    e
                                );
                            }
                        }
                    }
                }
                Err(e) => journaliser_echec_du_nettoyage(&e),
            }
        }

        let duration_ms = sync_started.elapsed().as_millis() as u64;
        ingestion.synced(IngestionSummary {
            files_parsed: result.files_synced,
            files_skipped: result.files_skipped,
            files_deleted: result.files_deleted,
            errors: result.errors,
            duration_ms,
            is_first_sync,
        });
        tracing::debug!(
            emitted = ingestion.emitted(),
            duration_ms,
            "sync pipeline: ingestion activity reported"
        );

        // The code layer was just re-indexed: ONE batch event at the end lets a
        // client refresh it without a per-file storm. Counters are what this run
        // really has; the created/updated split and relation counts the contract
        // names would need the sync to track them, which it does not yet.
        if let Some(pid) = project_id {
            if let Some(emitter) = self.event_emitter.as_ref() {
                emitter.emit_graph(crate::events::GraphEvent::batch(
                    crate::events::graph::GraphLayer::Code,
                    serde_json::json!({
                        "files_synced": result.files_synced,
                        "files_deleted": result.files_deleted,
                        "symbols_deleted": result.symbols_deleted,
                    }),
                    pid.to_string(),
                ));
            }
        }

        Ok(result)
    }

    /// Sync a single file to the knowledge base (legacy, no project)
    pub async fn sync_file(&self, path: &Path) -> Result<bool> {
        self.sync_file_for_project(path, None, None).await
    }

    /// Sync a single file to the knowledge base for a specific project
    pub async fn sync_file_for_project(
        &self,
        path: &Path,
        project_id: Option<Uuid>,
        project_slug: Option<&str>,
    ) -> Result<bool> {
        self.sync_file_for_project_with_options(path, project_id, project_slug, false)
            .await
    }

    /// Serialize graph and search deletion with both code ingestion paths.
    pub(super) async fn delete_indexed_file(&self, path: &str, orphan: bool) -> Result<()> {
        let _sync = self.code_sync.lock().await;
        let graph = self.state.neo4j.delete_file(path).await;
        // Orphan cleanup also attempts the search deletion if the graph fails.
        if graph.is_err() && !orphan {
            return graph;
        }
        if let Err(error) = self.state.meili.delete_code(path).await {
            tracing::warn!(%path, %error, "Failed to remove deleted file from the search index");
        }
        graph
    }

    /// Sync a single file with force option (skip hash check when force=true)
    pub async fn sync_file_for_project_with_options(
        &self,
        path: &Path,
        project_id: Option<Uuid>,
        project_slug: Option<&str>,
        force: bool,
    ) -> Result<bool> {
        let _sync = self.code_sync.lock().await;
        let content = tokio::fs::read_to_string(path)
            .await
            .context("Failed to read file")?;

        // Normalize path to absolute form for consistent Neo4j storage, then
        // bring it to the project's STORED form: the watcher hands over real
        // paths (it canonicalizes the roots it watches), and a file written in
        // the other vocabulary would be a second node for every symbol it
        // contains.
        let path_str = normalize_path(&path.to_string_lossy());
        let path_str = match project_id {
            Some(pid) => self
                .path_policies
                .get(&*self.state.neo4j, pid)
                .await?
                .stored(&path_str),
            // No project: the canonical form, the invariant these syncs always had.
            None => crate::neo4j::file_uid::PathPolicy::none().stored(&path_str),
        };
        if !force {
            if let Some(existing) = self.state.neo4j.get_file(&path_str).await? {
                use sha2::{Digest, Sha256};
                let mut hasher = Sha256::new();
                hasher.update(content.as_bytes());
                let hash = hex::encode(hasher.finalize());

                if existing.hash == hash {
                    return Ok(false); // File unchanged
                }
            }
        }

        // Parse the file using normalized path
        let norm_path = std::path::Path::new(&path_str);
        let parsed = {
            let mut parser = self.parser.write().await;
            parser.parse_file(norm_path, &content)?
        };

        let file_node = self.stage_parsed_file(&parsed, project_id).await?;

        // Index in Meilisearch only if project context is available
        if let (Some(pid), Some(slug)) = (project_id, project_slug) {
            let doc = CodeParser::to_code_document(&parsed, &pid.to_string(), slug);
            self.state.meili.index_code(&doc).await?;
        }

        // Verify notes attached to this file
        self.verify_notes_for_file(&path_str, &parsed, &content)
            .await?;

        self.state.neo4j.upsert_file(&file_node).await?;
        self.spawn_file_embeddings(&parsed);

        // One ingestion event per changed file: a commit-triggered resync or a
        // watcher save is the orchestrator working too, at the finest grain a
        // client can show. The early return above means an unchanged file emits
        // nothing. Deliberately no `synced` terminator here — a one-file pass is
        // a blip, not a run.
        let mut ingestion =
            IngestionReporter::new(self.event_emitter.clone(), project_id, project_slug);
        ingestion.enter_phase_at(
            IngestionPhase::Indexing,
            IngestionCounters {
                files_total: 1,
                files_done: 1,
                ..Default::default()
            },
            Some(path_str.as_str()),
        );

        Ok(true)
    }

    /// Verify notes attached to a file after it has been modified
    ///
    /// This checks if any notes anchored to entities in this file need
    /// status updates due to code changes.
    async fn verify_notes_for_file(
        &self,
        file_path: &str,
        parsed: &ParsedFile,
        source: &str,
    ) -> Result<()> {
        // Get all notes attached to this file
        let notes = self
            .state
            .neo4j
            .get_notes_for_entity(&EntityType::File, file_path)
            .await?;

        if notes.is_empty() {
            return Ok(());
        }

        tracing::debug!("Verifying {} notes for file: {}", notes.len(), file_path);

        // Create FileInfo from parsed data
        let file_info = NoteLifecycleManager::create_file_info(parsed, source);

        // Verify each note's anchors
        let results = self
            .note_lifecycle
            .verify_notes_for_file(&notes, &file_info);

        // Process verification results
        for result in results {
            if !result.all_valid {
                if let Some(update) = result.suggested_update {
                    // Update note status
                    self.state
                        .neo4j
                        .update_note(
                            result.note_id,
                            None,
                            None,
                            Some(update.new_status),
                            None,
                            None,
                        )
                        .await?;

                    // Update Meilisearch index
                    self.state
                        .meili
                        .update_note_status(
                            &result.note_id.to_string(),
                            &update.new_status.to_string(),
                        )
                        .await?;

                    tracing::info!(
                        "Note {} status changed to {:?}: {}",
                        result.note_id,
                        update.new_status,
                        update.reason
                    );
                }
            }
        }

        // Also verify notes attached to functions/structs in this file
        self.verify_notes_for_file_symbols(file_path, &file_info)
            .await?;

        // Verify assertion notes (pass already-fetched notes to avoid duplicate query)
        self.verify_assertions_for_file(file_path, &file_info, &notes)
            .await?;

        Ok(())
    }

    /// Verify assertion notes that apply to a file
    async fn verify_assertions_for_file(
        &self,
        file_path: &str,
        file_info: &crate::notes::FileInfo,
        file_notes: &[crate::notes::Note],
    ) -> Result<()> {
        use crate::notes::{NoteStatus, NoteType, ViolationAction};

        // Filter assertion notes from the already-fetched file notes
        let assertion_notes: Vec<_> = file_notes
            .iter()
            .filter(|n| n.note_type == NoteType::Assertion)
            .cloned()
            .collect();

        if assertion_notes.is_empty() {
            return Ok(());
        }

        tracing::debug!(
            "Verifying {} assertion notes for file: {}",
            assertion_notes.len(),
            file_path
        );

        // Verify each assertion
        let results = self
            .note_lifecycle
            .verify_assertions_for_file(&assertion_notes, file_info);

        for result in results {
            // Ces quatre contrôles ne se décident PAS depuis un fichier : ils demandent le
            // graphe (`notes::beliefs` les vérifie au démarrage). Ils rendent désormais
            // « je ne sais pas » au lieu de « c'est vrai » — et un « je ne sais pas » ne
            // sanctionne rien, sinon on transformerait l'ignorance en culpabilité.
            let unverifiable_from_file = matches!(
                result.check_type,
                Some(crate::notes::AssertionCheckType::DependsOn)
                    | Some(crate::notes::AssertionCheckType::Calls)
                    | Some(crate::notes::AssertionCheckType::NoCalls)
                    | Some(crate::notes::AssertionCheckType::Implements)
            );
            if !result.passed && !unverifiable_from_file {
                // Find the note to get the violation action
                let note = assertion_notes.iter().find(|n| n.id == result.note_id);

                if let Some(note) = note {
                    if let Some(ref rule) = note.assertion_rule {
                        match rule.on_violation {
                            ViolationAction::Warn => {
                                tracing::warn!(
                                    "Assertion failed (warning): note {} - {}",
                                    result.note_id,
                                    result.message
                                );
                            }
                            ViolationAction::FlagNote | ViolationAction::Block => {
                                // Update note status to needs_review
                                self.state
                                    .neo4j
                                    .update_note(
                                        result.note_id,
                                        None,
                                        None,
                                        Some(NoteStatus::NeedsReview),
                                        None,
                                        None,
                                    )
                                    .await?;

                                self.state
                                    .meili
                                    .update_note_status(&result.note_id.to_string(), "needs_review")
                                    .await?;

                                tracing::warn!(
                                    "Assertion failed: note {} flagged for review - {}",
                                    result.note_id,
                                    result.message
                                );
                            }
                        }
                    }
                }
            } else {
                tracing::debug!(
                    "Assertion passed: note {} - {}",
                    result.note_id,
                    result.message
                );
            }
        }

        Ok(())
    }

    /// Verify notes attached to symbols (functions, structs) within a file
    async fn verify_notes_for_file_symbols(
        &self,
        file_path: &str,
        file_info: &crate::notes::FileInfo,
    ) -> Result<()> {
        // Verify notes attached to functions
        for func in &file_info.functions {
            let func_id = format!("{}:{}:{}", file_path, func.name, func.line_start);
            let notes = self
                .state
                .neo4j
                .get_notes_for_entity(&EntityType::Function, &func_id)
                .await?;

            if notes.is_empty() {
                continue;
            }

            let results = self.note_lifecycle.verify_notes_for_file(&notes, file_info);

            for result in results {
                if !result.all_valid {
                    if let Some(update) = result.suggested_update {
                        self.state
                            .neo4j
                            .update_note(
                                result.note_id,
                                None,
                                None,
                                Some(update.new_status),
                                None,
                                None,
                            )
                            .await?;

                        self.state
                            .meili
                            .update_note_status(
                                &result.note_id.to_string(),
                                &update.new_status.to_string(),
                            )
                            .await?;

                        tracing::info!(
                            "Note {} (on {}) status changed to {:?}: {}",
                            result.note_id,
                            func.name,
                            update.new_status,
                            update.reason
                        );
                    }
                }
            }
        }

        // Verify notes attached to structs
        for s in &file_info.structs {
            let struct_id = format!("{}:{}", file_path, s.name);
            let notes = self
                .state
                .neo4j
                .get_notes_for_entity(&EntityType::Struct, &struct_id)
                .await?;

            if notes.is_empty() {
                continue;
            }

            let results = self.note_lifecycle.verify_notes_for_file(&notes, file_info);

            for result in results {
                if !result.all_valid {
                    if let Some(update) = result.suggested_update {
                        self.state
                            .neo4j
                            .update_note(
                                result.note_id,
                                None,
                                None,
                                Some(update.new_status),
                                None,
                                None,
                            )
                            .await?;

                        self.state
                            .meili
                            .update_note_status(
                                &result.note_id.to_string(),
                                &update.new_status.to_string(),
                            )
                            .await?;

                        tracing::info!(
                            "Note {} (on {}) status changed to {:?}: {}",
                            result.note_id,
                            s.name,
                            update.new_status,
                            update.reason
                        );
                    }
                }
            }
        }

        Ok(())
    }

    #[cfg(test)]
    async fn store_parsed_file_for_project(
        &self,
        parsed: &ParsedFile,
        project_id: Option<Uuid>,
    ) -> Result<()> {
        let file_node = self.stage_parsed_file(parsed, project_id).await?;
        self.state.neo4j.upsert_file(&file_node).await
    }

    /// Keep the File and its project membership available to graph writes.
    /// An empty hash marks unfinished work, including a forced sync of the
    /// same content. The caller publishes the real hash after indexing.
    async fn stage_parsed_file(
        &self,
        parsed: &ParsedFile,
        project_id: Option<Uuid>,
    ) -> Result<FileNode> {
        let mut file_node = FileNode {
            path: normalize_path(&parsed.path),
            language: parsed.language.clone(),
            hash: String::new(),
            last_parsed: chrono::Utc::now(),
            project_id,
        };
        self.state.neo4j.upsert_file(&file_node).await?;

        // Batch upsert all entity types (UNWIND — one Neo4j query each)
        self.state
            .neo4j
            .batch_upsert_functions(&parsed.functions)
            .await?;
        self.state
            .neo4j
            .batch_upsert_structs(&parsed.structs)
            .await?;
        self.state.neo4j.batch_upsert_traits(&parsed.traits).await?;
        self.state.neo4j.batch_upsert_enums(&parsed.enums).await?;
        // Impls AFTER structs/traits/enums (IMPLEMENTS_FOR/IMPLEMENTS_TRAIT need targets)
        self.state
            .neo4j
            .batch_upsert_impls(&parsed.impl_blocks)
            .await?;

        // ── Plans 5 & 6: Heritage & Process relations ───────────────────
        // When Plans 5 (Heritage) and 6 (Process Detection) are implemented,
        // add the following sequence HERE for each new relationship type:
        //
        // 1. DELETE stale relations for this file:
        //    "MATCH (f:File {path: $path})-[:CONTAINS]->(sym)-[r:EXTENDS]->()
        //     DELETE r"
        //    (same for IMPLEMENTS, STEP_IN_PROCESS)
        //
        // 2. UPSERT new relations via batch helper:
        //    use crate::neo4j::batch::{run_unwind_in_chunks, BoltMap};
        //    let items: Vec<BoltMap> = build_extends_items(&parsed.heritage);
        //    run_unwind_in_chunks(&graph, items, "UNWIND $items AS ...").await?;
        //
        // This DELETE-then-CREATE pattern ensures no stale rels persist when
        // a file's inheritance hierarchy changes on re-sync.
        //
        // NOTE: The current CALLS/IMPORTS/IMPLEMENTS_FOR use MERGE (idempotent)
        // which does NOT clean up removed relations. This is acceptable for now
        // because cleanup_sync_data handles full-project cleanup, and the watcher
        // handles file deletion. Per-file incremental cleanup is a future
        // improvement tracked in the batch audit note.
        // ─────────────────────────────────────────────────────────────────

        // Batch upsert imports, then resolve relationships (logic stays in runner)
        self.state
            .neo4j
            .batch_upsert_imports(&parsed.imports)
            .await?;

        // Collect resolved import relationships in memory, then batch-write
        let mut import_rels: Vec<(String, String, String)> = Vec::new();
        let mut symbol_rels: Vec<(String, String, Option<Uuid>)> = Vec::new();
        // Without a context, the file's SvelteKit app is discovered once, not per import.
        let mut legacy_kit = None;
        for import in &parsed.imports {
            // Resolve imports to file paths (language-aware)
            let resolved_files = self.resolve_imports_for_language(
                import,
                &parsed.path,
                &parsed.language,
                &mut legacy_kit,
            );
            for target_file in &resolved_files {
                import_rels.push((
                    parsed.path.clone(),
                    target_file.clone(),
                    import.path.clone(),
                ));
            }

            // Collect IMPORTS_SYMBOL relationships for imported symbols
            let import_id = format!("{}:{}:{}", import.file_path, import.line, import.path);
            let symbols = Self::extract_imported_symbols(import);
            for symbol_name in &symbols {
                symbol_rels.push((import_id.clone(), symbol_name.clone(), project_id));
            }
        }
        self.state
            .neo4j
            .batch_create_import_relationships(&import_rels)
            .await?;
        self.state
            .neo4j
            .batch_create_imports_symbol_relationships(&symbol_rels)
            .await?;

        // Score confidence for each function call before persisting
        let scored_calls =
            Self::score_function_calls(&parsed.function_calls, parsed, &import_rels, None);

        // Batch create CALLS relationships (scoped to project to prevent cross-project pollution)
        self.state
            .neo4j
            .batch_create_call_relationships(&scored_calls, project_id)
            .await?;

        // ── Heritage relationships (EXTENDS / IMPLEMENTS) ───────────────
        let project_id_str = project_id.map(|id| id.to_string()).unwrap_or_default();

        let mut extends_rels: Vec<(String, String, String, String)> = Vec::new();
        let mut implements_rels: Vec<(String, String, String, String)> = Vec::new();

        for s in &parsed.structs {
            let file_path = normalize_path(&s.file_path);
            if let Some(ref parent) = s.parent_class {
                extends_rels.push((
                    s.name.clone(),
                    file_path.clone(),
                    parent.clone(),
                    project_id_str.clone(),
                ));
            }
            for iface in &s.interfaces {
                implements_rels.push((
                    s.name.clone(),
                    file_path.clone(),
                    iface.clone(),
                    project_id_str.clone(),
                ));
            }
        }

        if !extends_rels.is_empty() {
            self.state
                .neo4j
                .batch_create_extends_relationships(&extends_rels)
                .await?;
        }
        if !implements_rels.is_empty() {
            self.state
                .neo4j
                .batch_create_implements_relationships(&implements_rels)
                .await?;
        }

        file_node.hash.clone_from(&parsed.hash);
        Ok(file_node)
    }

    fn spawn_file_embeddings(&self, parsed: &ParsedFile) {
        if let Some(provider) = self.embedding_provider.clone() {
            let neo4j = self.state.neo4j.clone();
            let parsed = parsed.clone();
            let file_path = normalize_path(&parsed.path);
            tokio::spawn(async move {
                if let Err(e) =
                    Self::embed_parsed_file(&provider, &neo4j, &parsed, &file_path).await
                {
                    tracing::warn!(file = %file_path, error = %e, "Failed to embed file (best-effort)");
                }
            });
        }
    }

    /// Stage multiple parsed files in the graph. Return their File nodes with
    /// complete hashes for the caller to publish after indexing.
    ///
    /// Instead of calling `stage_parsed_file` per file
    /// (which issues ~10 Neo4j queries each), this method accumulates all
    /// entities across files and issues ~10 batch queries total:
    ///
    /// 1. batch_upsert_files
    /// 2. batch_upsert_functions
    /// 3. batch_upsert_structs
    /// 4. batch_upsert_traits
    /// 5. batch_upsert_enums
    /// 6. batch_upsert_impls
    /// 7. batch_upsert_imports
    /// 8. batch_create_import_relationships (per-file resolution, batched write)
    /// 9. batch_create_imports_symbol_relationships
    /// 10. batch_create_call_relationships (per-file scoring, batched write)
    ///
    /// This reduces Neo4j round-trips from O(files × 10) to O(10).
    async fn stage_parsed_files_batch(
        &self,
        parsed_files: &[ParsedFile],
        project_id: Option<Uuid>,
        ctx: &mut crate::resolver::ImportResolutionContext,
    ) -> Result<Vec<FileNode>> {
        if parsed_files.is_empty() {
            return Ok(Vec::new());
        }

        let store_start = std::time::Instant::now();

        // ── 1. Accumulate file nodes ──────────────────────────────────
        let mut file_nodes: Vec<FileNode> = parsed_files
            .iter()
            .map(|p| FileNode {
                path: normalize_path(&p.path),
                language: p.language.clone(),
                hash: String::new(),
                last_parsed: chrono::Utc::now(),
                project_id,
            })
            .collect();
        self.state.neo4j.batch_upsert_files(&file_nodes).await?;

        // ── 2. Accumulate all symbols ─────────────────────────────────
        let all_functions: Vec<_> = parsed_files
            .iter()
            .flat_map(|p| p.functions.iter().cloned())
            .collect();
        let all_structs: Vec<_> = parsed_files
            .iter()
            .flat_map(|p| p.structs.iter().cloned())
            .collect();
        let all_traits: Vec<_> = parsed_files
            .iter()
            .flat_map(|p| p.traits.iter().cloned())
            .collect();
        let all_enums: Vec<_> = parsed_files
            .iter()
            .flat_map(|p| p.enums.iter().cloned())
            .collect();
        let all_impls: Vec<_> = parsed_files
            .iter()
            .flat_map(|p| p.impl_blocks.iter().cloned())
            .collect();
        let all_imports: Vec<_> = parsed_files
            .iter()
            .flat_map(|p| p.imports.iter().cloned())
            .collect();

        self.state
            .neo4j
            .batch_upsert_functions(&all_functions)
            .await?;
        self.state.neo4j.batch_upsert_structs(&all_structs).await?;
        self.state.neo4j.batch_upsert_traits(&all_traits).await?;
        self.state.neo4j.batch_upsert_enums(&all_enums).await?;
        self.state.neo4j.batch_upsert_impls(&all_impls).await?;
        self.state.neo4j.batch_upsert_imports(&all_imports).await?;

        // ── 3. Resolve imports per-file, accumulate relationships ─────
        let mut all_import_rels: Vec<(String, String, String)> = Vec::new();
        let mut all_symbol_rels: Vec<(String, String, Option<Uuid>)> = Vec::new();
        let mut all_scored_calls: Vec<crate::parser::FunctionCall> = Vec::new();
        let mut all_extends_rels: Vec<(String, String, String, String)> = Vec::new();
        let mut all_implements_rels: Vec<(String, String, String, String)> = Vec::new();
        let project_id_str = project_id.map(|id| id.to_string()).unwrap_or_default();

        for parsed in parsed_files {
            // Import resolution (per-file — needs source file path)
            let mut file_import_rels: Vec<(String, String, String)> = Vec::new();
            for import in &parsed.imports {
                let resolved_files = self.resolve_imports_for_language_with_ctx(
                    import,
                    &parsed.path,
                    &parsed.language,
                    Some(ctx),
                );
                for target_file in &resolved_files {
                    file_import_rels.push((
                        parsed.path.clone(),
                        target_file.clone(),
                        import.path.clone(),
                    ));
                }

                // IMPORTS_SYMBOL relationships
                let import_id = format!("{}:{}:{}", import.file_path, import.line, import.path);
                let symbols = Self::extract_imported_symbols(import);
                for symbol_name in &symbols {
                    all_symbol_rels.push((import_id.clone(), symbol_name.clone(), project_id));
                }
            }

            // Score function calls (per-file — needs same-file context)
            let scored_calls = Self::score_function_calls(
                &parsed.function_calls,
                parsed,
                &file_import_rels,
                Some(ctx),
            );
            all_scored_calls.extend(scored_calls);
            all_import_rels.extend(file_import_rels);

            // Heritage (EXTENDS / IMPLEMENTS)
            for s in &parsed.structs {
                let file_path = normalize_path(&s.file_path);
                if let Some(ref parent) = s.parent_class {
                    all_extends_rels.push((
                        s.name.clone(),
                        file_path.clone(),
                        parent.clone(),
                        project_id_str.clone(),
                    ));
                }
                for iface in &s.interfaces {
                    all_implements_rels.push((
                        s.name.clone(),
                        file_path.clone(),
                        iface.clone(),
                        project_id_str.clone(),
                    ));
                }
            }
        }

        // ── 4. Batch write all relationships ──────────────────────────
        self.state
            .neo4j
            .batch_create_import_relationships(&all_import_rels)
            .await?;
        self.state
            .neo4j
            .batch_create_imports_symbol_relationships(&all_symbol_rels)
            .await?;
        self.state
            .neo4j
            .batch_create_call_relationships(&all_scored_calls, project_id)
            .await?;

        // Heritage relationships (EXTENDS / IMPLEMENTS)
        if !all_extends_rels.is_empty() {
            self.state
                .neo4j
                .batch_create_extends_relationships(&all_extends_rels)
                .await?;
        }
        if !all_implements_rels.is_empty() {
            self.state
                .neo4j
                .batch_create_implements_relationships(&all_implements_rels)
                .await?;
        }

        for (file_node, parsed) in file_nodes.iter_mut().zip(parsed_files) {
            file_node.hash.clone_from(&parsed.hash);
        }

        let elapsed = store_start.elapsed();
        tracing::info!(
            "store_parsed_files_batch: stored {} files ({} functions, {} imports, {} calls) \
             in ~10 Neo4j queries, {:?}",
            parsed_files.len(),
            all_functions.len(),
            all_imports.len(),
            all_scored_calls.len(),
            elapsed,
        );

        Ok(file_nodes)
    }

    /// Build a summary text for embedding a file.
    ///
    /// Format: "path (language) — symbols: fn1, fn2, struct1, trait1..."
    /// This captures the semantic identity of the file without its full content.
    fn build_file_embedding_text(parsed: &ParsedFile) -> String {
        let mut symbols = Vec::new();

        for func in &parsed.functions {
            symbols.push(format!("fn {}", func.name));
        }
        for s in &parsed.structs {
            symbols.push(format!("struct {}", s.name));
        }
        for t in &parsed.traits {
            symbols.push(format!("trait {}", t.name));
        }
        for e in &parsed.enums {
            symbols.push(format!("enum {}", e.name));
        }

        let symbols_str = if symbols.is_empty() {
            String::new()
        } else {
            format!(" — symbols: {}", symbols.join(", "))
        };

        format!("{} ({}){}", parsed.path, parsed.language, symbols_str)
    }

    /// Build a summary text for embedding a function.
    ///
    /// Format: "name(param1: Type, param2: Type) -> ReturnType — docstring"
    fn build_function_embedding_text(func: &crate::neo4j::models::FunctionNode) -> String {
        let params = func
            .params
            .iter()
            .map(|p| {
                if let Some(ref ty) = p.type_name {
                    format!("{}: {}", p.name, ty)
                } else {
                    p.name.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");

        let ret = func
            .return_type
            .as_ref()
            .map(|r| format!(" -> {}", r))
            .unwrap_or_default();

        let doc = func
            .docstring
            .as_ref()
            .map(|d| format!(" — {}", d))
            .unwrap_or_default();

        format!("{}({}){}{}", func.name, params, ret, doc)
    }

    /// Embed a parsed file and its public functions into Neo4j.
    ///
    /// Best-effort: logs warnings on failure but never returns errors that block sync.
    /// Uses embed_batch for efficiency (one API call for file + all functions).
    async fn embed_parsed_file(
        provider: &Arc<dyn EmbeddingProvider>,
        neo4j: &Arc<dyn crate::neo4j::GraphStore>,
        parsed: &ParsedFile,
        file_path: &str,
    ) -> Result<()> {
        // Build texts to embed
        let file_text = Self::build_file_embedding_text(parsed);

        // Collect functions that are worth embedding (public or have docstrings)
        let embeddable_functions: Vec<&crate::neo4j::models::FunctionNode> = parsed
            .functions
            .iter()
            .filter(|f| {
                f.docstring.is_some()
                    || matches!(f.visibility, crate::neo4j::models::Visibility::Public)
            })
            .collect();

        let func_texts: Vec<String> = embeddable_functions
            .iter()
            .map(|f| Self::build_function_embedding_text(f))
            .collect();

        // Build batch: file text first, then function texts
        let mut all_texts = vec![file_text];
        all_texts.extend(func_texts.clone());

        // Single batch embed call
        let embeddings = provider.embed_batch(&all_texts).await?;

        if embeddings.is_empty() {
            return Ok(());
        }

        let model = provider.model_name().to_string();

        // Store file embedding (first result)
        neo4j
            .set_file_embedding(file_path, &embeddings[0], &model)
            .await?;

        // Store function embeddings (remaining results)
        for (i, func) in embeddable_functions.iter().enumerate() {
            if let Some(emb) = embeddings.get(i + 1) {
                if let Err(e) = neo4j
                    .set_function_embedding(&func.name, file_path, emb, &model)
                    .await
                {
                    tracing::warn!(
                        function = %func.name,
                        file = %file_path,
                        error = %e,
                        "Failed to store function embedding"
                    );
                }
            }
        }

        tracing::debug!(
            file = %file_path,
            functions = embeddable_functions.len(),
            "Embedded file and functions"
        );

        Ok(())
    }

    /// Extract imported symbol names from an ImportNode.
    ///
    /// Sources:
    /// - `items` field (populated by TS/Python parsers)
    /// - Rust import path terminal segment (e.g., `crate::types::Message` → `Message`)
    /// - Rust grouped imports (e.g., `{Result, SdkError}` → `["Result", "SdkError"]`)
    fn extract_imported_symbols(import: &ImportNode) -> Vec<String> {
        let mut symbols = Vec::new();

        // Use items field if populated (TS/Python parsers)
        if !import.items.is_empty() {
            for item in &import.items {
                let name = item.trim();
                if !name.is_empty()
                    && name
                        .chars()
                        .next()
                        .map(|c| c.is_uppercase())
                        .unwrap_or(false)
                {
                    symbols.push(name.to_string());
                }
            }
        }

        // For Rust, extract from the path
        let path = &import.path;
        if let Some(brace_start) = path.rfind('{') {
            // Grouped: extract names from {A, B, C}
            if let Some(brace_end) = path.rfind('}') {
                let inner = &path[brace_start + 1..brace_end];
                for item in inner.split(',') {
                    let name = item.trim();
                    // Only include type-like names (start with uppercase)
                    if !name.is_empty()
                        && name
                            .chars()
                            .next()
                            .map(|c| c.is_uppercase())
                            .unwrap_or(false)
                    {
                        // Handle nested like `errors::{Result}` — take the last segment
                        let final_name = name.rsplit("::").next().unwrap_or(name).trim();
                        if !final_name.is_empty() && !symbols.contains(&final_name.to_string()) {
                            symbols.push(final_name.to_string());
                        }
                    }
                }
            }
        } else {
            // Flat: take the last segment if it looks like a type
            let last = path.rsplit("::").next().unwrap_or(path);
            if !last.is_empty()
                && last
                    .chars()
                    .next()
                    .map(|c| c.is_uppercase())
                    .unwrap_or(false)
                && !symbols.contains(&last.to_string())
            {
                symbols.push(last.to_string());
            }
        }

        symbols
    }

    /// Flatten grouped Rust imports into individual module paths.
    ///
    /// Examples:
    /// - `crate::{errors::{Result}, transport::Transport}` → `["crate::errors", "crate::transport"]`
    /// - `crate::neo4j::client` → `["crate::neo4j::client"]` (unchanged)
    fn flatten_grouped_import(import_path: &str) -> Vec<String> {
        let trimmed = import_path.trim();

        // If no braces, return as-is
        if !trimmed.contains('{') {
            return vec![trimmed.to_string()];
        }

        // Find the prefix before the first `{`
        let brace_pos = match trimmed.find('{') {
            Some(p) => p,
            None => return vec![trimmed.to_string()],
        };

        let prefix = trimmed[..brace_pos].trim_end_matches("::");

        // Extract content inside the outermost braces
        let inner = &trimmed[brace_pos + 1..];
        let inner = inner.trim();
        // Remove trailing }
        let inner = if let Some(stripped) = inner.strip_suffix('}') {
            stripped
        } else {
            inner
        };

        let mut results = Vec::new();
        let mut depth = 0;
        let mut current = String::new();

        for ch in inner.chars() {
            match ch {
                '{' => {
                    depth += 1;
                    current.push(ch);
                }
                '}' => {
                    depth -= 1;
                    current.push(ch);
                }
                ',' if depth == 0 => {
                    let item = current.trim().to_string();
                    if !item.is_empty() {
                        let full = format!("{}::{}", prefix, item);
                        results.extend(Self::flatten_grouped_import(&full));
                    }
                    current.clear();
                }
                _ => {
                    current.push(ch);
                }
            }
        }

        // Handle last item
        let item = current.trim().to_string();
        if !item.is_empty() {
            let full = format!("{}::{}", prefix, item);
            results.extend(Self::flatten_grouped_import(&full));
        }

        results
    }

    /// Resolve a Rust import path to actual file paths.
    /// Returns multiple paths for grouped imports like `crate::{errors, transport}`.
    ///
    /// Examples:
    /// - `crate::neo4j::client` → `["src/neo4j/client.rs"]`
    /// - `crate::{errors::{Result}, transport::Transport}` → `["src/errors.rs", "src/transport.rs"]`
    /// - External crates (std::, serde::) → `[]`
    fn resolve_rust_imports(&self, import_path: &str, source_file: &str) -> Vec<String> {
        let paths = Self::flatten_grouped_import(import_path);
        let mut resolved = Vec::new();

        for path in paths {
            if let Some(file) = self.resolve_single_rust_import(&path, source_file) {
                if !resolved.contains(&file) {
                    resolved.push(file);
                }
            }
        }

        resolved
    }

    /// Resolve a single (non-grouped) Rust import path to a file path
    fn resolve_single_rust_import(&self, import_path: &str, source_file: &str) -> Option<String> {
        let path: Vec<&str> = import_path.split("::").collect();
        if path.is_empty() {
            return None;
        }

        let first = path[0];

        // External crates - skip
        if !matches!(first, "crate" | "super" | "self") {
            return None;
        }

        // Get the source file's directory
        let source_path = Path::new(source_file);
        let source_dir = source_path.parent()?;

        // Find the project root (where Cargo.toml is)
        let mut project_root = source_dir;
        while !project_root.join("Cargo.toml").exists() {
            project_root = project_root.parent()?;
            if project_root.as_os_str().is_empty() {
                return None;
            }
        }

        let src_dir = project_root.join("src");

        // Build the target path based on import type
        let target_path = match first {
            "crate" => {
                if path.len() < 2 {
                    return None;
                }
                let module_path = &path[1..path.len().saturating_sub(1)];
                if module_path.is_empty() {
                    return None;
                }
                let mut target = src_dir.clone();
                for part in module_path {
                    target = target.join(part);
                }
                target
            }
            "super" => {
                let mut target = source_dir.to_path_buf();
                for part in &path[1..path.len().saturating_sub(1)] {
                    if *part == "super" {
                        target = target.parent()?.to_path_buf();
                    } else {
                        target = target.join(part);
                    }
                }
                target
            }
            "self" => {
                let mut target = source_dir.to_path_buf();
                for part in &path[1..path.len().saturating_sub(1)] {
                    target = target.join(part);
                }
                target
            }
            _ => return None,
        };

        // Try .rs file first, then mod.rs
        let rs_file = target_path.with_extension("rs");
        if rs_file.exists() {
            return Some(normalize_path(&rs_file.to_string_lossy()));
        }

        let mod_file = target_path.join("mod.rs");
        if mod_file.exists() {
            return Some(normalize_path(&mod_file.to_string_lossy()));
        }

        // Also try without removing the last segment (in case it's a module not a type)
        if first == "crate" {
            let module_path = &path[1..];
            let mut target = src_dir;
            for part in module_path {
                target = target.join(part);
            }

            let rs_file = target.with_extension("rs");
            if rs_file.exists() {
                return Some(normalize_path(&rs_file.to_string_lossy()));
            }

            let mod_file = target.join("mod.rs");
            if mod_file.exists() {
                return Some(normalize_path(&mod_file.to_string_lossy()));
            }
        }

        None
    }

    /// Resolve a TypeScript/JavaScript import path to a file path
    ///
    /// Handles: `./relative`, `../parent`, `@/alias` paths.
    /// Tries extensions: .ts, .tsx, .js, .jsx, then /index.ts, /index.js
    /// Skips bare specifiers (npm packages like `react`, `lodash`).
    /// Filesystem-based TypeScript / JavaScript / Svelte resolution (the watcher's
    /// single-file path, which has no project file list).
    ///
    /// `kit` holds the SvelteKit app of `source_file`, discovered on the first
    /// import that needs it and reused for the file's other imports.
    fn resolve_typescript_import(
        &self,
        import_path: &str,
        source_file: &str,
        kit: &mut Option<crate::resolver::sveltekit::SvelteKitApps>,
    ) -> Option<String> {
        use crate::resolver::sveltekit;

        let source_file = source_file.replace('\\', "/");
        let absolute = source_file.starts_with('/');
        let target = Self::typescript_import_target(import_path, &source_file, |source| {
            kit.get_or_insert_with(|| sveltekit::SvelteKitApps::discover(source))
                .app_for(source)
                .and_then(|app| app.expand(import_path))
                .or_else(|| {
                    // `@/x` resolves against the nearest package root, not the cwd.
                    let rest = import_path.strip_prefix("@/")?;
                    let mut root = Path::new(source).parent()?;
                    while !root.join("tsconfig.json").exists()
                        && !root.join("package.json").exists()
                    {
                        root = root.parent()?;
                    }
                    Some(root.join("src").join(rest).to_string_lossy().into_owned())
                })
        })?;
        let target = if absolute {
            format!("/{target}")
        } else {
            target
        };

        sveltekit::module_candidates(&target)
            .into_iter()
            .filter(|c| c != &target || sveltekit::has_module_extension(c))
            .find(|c| Path::new(c).is_file())
            .map(|c| normalize_path(&c))
    }

    /// Resolve a Python import path to a file path
    ///
    /// Handles relative imports (`from . import foo`, `from ..models import Bar`)
    /// and absolute imports starting with project package name.
    /// Tries `module.py` then `module/__init__.py`.
    /// Skips stdlib and pip packages.
    fn resolve_python_import(&self, import_path: &str, source_file: &str) -> Option<String> {
        // Python imports from tree-sitter look like "." or ".models" or "..utils" or "package.module"
        if !import_path.starts_with('.') {
            // Absolute import — might be project-local or external
            // Heuristic: check if the first segment matches a directory in project root
            let source_path = Path::new(source_file);
            let source_dir = source_path.parent()?;

            // Find project root
            let mut root = source_dir;
            loop {
                if root.join("setup.py").exists()
                    || root.join("pyproject.toml").exists()
                    || root.join("setup.cfg").exists()
                {
                    break;
                }
                root = root.parent()?;
                if root.as_os_str().is_empty() {
                    return None; // No project root found — likely external
                }
            }

            let parts: Vec<&str> = import_path.split('.').collect();
            if parts.is_empty() {
                return None;
            }

            // Check if the first part is a local package
            if !root.join(parts[0]).is_dir() {
                return None; // External package
            }

            let mut target = root.to_path_buf();
            for part in &parts {
                target = target.join(part);
            }

            let py_file = target.with_extension("py");
            if py_file.exists() {
                return Some(normalize_path(&py_file.to_string_lossy()));
            }

            let init_file = target.join("__init__.py");
            if init_file.exists() {
                return Some(normalize_path(&init_file.to_string_lossy()));
            }

            return None;
        }

        // Relative import
        let source_path = Path::new(source_file);
        let source_dir = source_path.parent()?;

        // Count leading dots
        let dots = import_path.chars().take_while(|c| *c == '.').count();
        let module_part = &import_path[dots..];

        let mut target = source_dir.to_path_buf();
        for _ in 1..dots {
            target = target.parent()?.to_path_buf();
        }

        if !module_part.is_empty() {
            for part in module_part.split('.') {
                target = target.join(part);
            }
        }

        let py_file = target.with_extension("py");
        if py_file.exists() {
            return Some(normalize_path(&py_file.to_string_lossy()));
        }

        let init_file = target.join("__init__.py");
        if init_file.exists() {
            return Some(normalize_path(&init_file.to_string_lossy()));
        }

        None
    }

    /// Resolve import paths to file paths based on language.
    ///
    /// When a resolution context is provided, uses SuffixIndex for O(1) lookups
    /// and caches results. Falls back to filesystem-based resolution otherwise.
    ///
    /// Legacy filesystem-based resolution, for a file synced on its own.
    /// `kit` caches the file's SvelteKit app across its imports (start with
    /// `None` for each file).
    fn resolve_imports_for_language(
        &self,
        import: &ImportNode,
        parsed_path: &str,
        language: &str,
        kit: &mut Option<crate::resolver::sveltekit::SvelteKitApps>,
    ) -> Vec<String> {
        match language {
            "rust" => self.resolve_rust_imports(&import.path, parsed_path),
            "typescript" | "javascript" | "tsx" | "jsx" | "svelte" => self
                .resolve_typescript_import(&import.path, parsed_path, kit)
                .into_iter()
                .collect(),
            "python" => self
                .resolve_python_import(&import.path, parsed_path)
                .into_iter()
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Resolve import paths using optional ImportResolutionContext.
    fn resolve_imports_for_language_with_ctx(
        &self,
        import: &ImportNode,
        parsed_path: &str,
        language: &str,
        ctx: Option<&mut crate::resolver::ImportResolutionContext>,
    ) -> Vec<String> {
        match ctx {
            Some(ctx) => {
                // Check cache first
                if let Some(cached) = ctx.resolve_cache.get(parsed_path, &import.path) {
                    return cached.clone();
                }

                let result = match language {
                    "rust" => Self::resolve_rust_imports_indexed(
                        &import.path,
                        parsed_path,
                        &ctx.suffix_index,
                    ),
                    "typescript" | "javascript" | "tsx" | "jsx" | "svelte" => {
                        Self::resolve_typescript_import_indexed(
                            &import.path,
                            parsed_path,
                            &ctx.suffix_index,
                            &ctx.sveltekit,
                        )
                        .into_iter()
                        .collect()
                    }
                    "python" => Self::resolve_python_import_indexed(
                        &import.path,
                        parsed_path,
                        &ctx.suffix_index,
                    )
                    .into_iter()
                    .collect(),
                    "go" => Self::resolve_go_import_indexed(
                        &import.path,
                        ctx.go_module_path.as_deref(),
                        &ctx.suffix_index,
                    ),
                    "java" => Self::resolve_java_import_indexed(&import.path, &ctx.suffix_index),
                    "php" => Self::resolve_php_import_indexed(
                        &import.path,
                        &ctx.psr4_mappings,
                        &ctx.suffix_index,
                    ),
                    "c" | "cpp" => Self::resolve_c_include_indexed(
                        &import.path,
                        parsed_path,
                        &ctx.c_include_paths,
                        &ctx.suffix_index,
                    ),
                    "csharp" => {
                        Self::resolve_csharp_import_indexed(&import.path, &ctx.suffix_index)
                    }
                    "ruby" => Self::resolve_ruby_import_indexed(
                        &import.path,
                        parsed_path,
                        &ctx.suffix_index,
                    ),
                    "scala" => {
                        // Expand selective imports: if items are populated (e.g. {A, B}),
                        // resolve each as "base_path.item" individually.
                        if !import.items.is_empty() {
                            import
                                .items
                                .iter()
                                .flat_map(|item| {
                                    let full_path = format!("{}.{}", import.path, item);
                                    Self::resolve_scala_import_indexed(
                                        &full_path,
                                        &ctx.suffix_index,
                                    )
                                })
                                .collect()
                        } else {
                            Self::resolve_scala_import_indexed(&import.path, &ctx.suffix_index)
                        }
                    }
                    "kotlin" => {
                        Self::resolve_kotlin_import_indexed(&import.path, &ctx.suffix_index)
                    }
                    "zig" => Self::resolve_zig_import_indexed(
                        &import.path,
                        parsed_path,
                        &ctx.suffix_index,
                    ),
                    "swift" => Self::resolve_swift_import_indexed(&import.path, &ctx.suffix_index),
                    "bash" => Self::resolve_bash_import_indexed(
                        &import.path,
                        parsed_path,
                        &ctx.suffix_index,
                    ),
                    "hcl" => Self::resolve_hcl_module_indexed(
                        &import.path,
                        parsed_path,
                        &ctx.suffix_index,
                    ),
                    _ => Vec::new(),
                };

                // Cache the full result Vec (empty Vec = negative cache)
                ctx.resolve_cache.insert(
                    parsed_path.to_string(),
                    import.path.clone(),
                    result.clone(),
                );

                result
            }
            // Legacy fallback: filesystem-based resolution
            None => self.resolve_imports_for_language(import, parsed_path, language, &mut None),
        }
    }

    // ========================================================================
    // SuffixIndex-based resolvers (O(1) lookups, no filesystem access)
    // ========================================================================

    /// Resolve Rust imports using SuffixIndex (no filesystem access).
    fn resolve_rust_imports_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let paths = Self::flatten_grouped_import(import_path);
        let mut resolved = Vec::new();

        for path in paths {
            if let Some(file) = Self::resolve_single_rust_import_indexed(&path, source_file, index)
            {
                if !resolved.contains(&file) {
                    resolved.push(file);
                }
            }
        }

        resolved
    }

    /// Resolve a single Rust import using SuffixIndex.
    fn resolve_single_rust_import_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Option<String> {
        let path: Vec<&str> = import_path.split("::").collect();
        if path.is_empty() {
            return None;
        }

        let first = path[0];

        // External crates — skip
        if !matches!(first, "crate" | "super" | "self") {
            return None;
        }

        match first {
            "crate" => {
                if path.len() < 2 {
                    return None;
                }
                // Try full path first (import might target a file directly)
                // e.g., crate::neo4j::client → neo4j/client.rs
                let full_path = path[1..].join("/");
                let rs_suffix = format!("{}.rs", full_path);
                if let Some(resolved) = index.get(&rs_suffix) {
                    return Some(resolved.to_string());
                }
                let mod_suffix = format!("{}/mod.rs", full_path);
                if let Some(resolved) = index.get(&mod_suffix) {
                    return Some(resolved.to_string());
                }
                // Fallback: strip last segment (it's likely a type/function name)
                // e.g., crate::neo4j::client::Client → neo4j/client.rs
                let module_path = &path[1..path.len().saturating_sub(1)];
                if !module_path.is_empty() {
                    let suffix = module_path.join("/");
                    let rs_suffix = format!("{}.rs", suffix);
                    if let Some(resolved) = index.get(&rs_suffix) {
                        return Some(resolved.to_string());
                    }
                    let mod_suffix = format!("{}/mod.rs", suffix);
                    if let Some(resolved) = index.get(&mod_suffix) {
                        return Some(resolved.to_string());
                    }
                }
                None
            }
            "super" | "self" => {
                // For super/self, we need the source file's directory context
                let source_dir = source_file.rsplit_once('/').map(|(dir, _)| dir)?;
                let mut segments: Vec<&str> = source_dir.split('/').collect();

                let start = if first == "self" { 1 } else { 0 };
                for &part in &path[start..] {
                    if part == "super" {
                        segments.pop()?;
                    } else {
                        segments.push(part);
                    }
                }

                // Try full path first (import might target a file directly)
                let suffix = segments.join("/");
                let rs_suffix = format!("{}.rs", suffix);
                if let Some(resolved) = index.get(&rs_suffix) {
                    return Some(resolved.to_string());
                }
                let mod_suffix = format!("{}/mod.rs", suffix);
                if let Some(resolved) = index.get(&mod_suffix) {
                    return Some(resolved.to_string());
                }

                // Fallback: strip last segment (likely a type name)
                if segments.len() > 1 {
                    let try_without_last: Vec<&str> =
                        segments[..segments.len().saturating_sub(1)].to_vec();
                    let suffix = try_without_last.join("/");
                    let rs_suffix = format!("{}.rs", suffix);
                    if let Some(resolved) = index.get(&rs_suffix) {
                        return Some(resolved.to_string());
                    }
                    let mod_suffix = format!("{}/mod.rs", suffix);
                    if let Some(resolved) = index.get(&mod_suffix) {
                        return Some(resolved.to_string());
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Resolve TypeScript/JavaScript import using SuffixIndex.
    fn resolve_typescript_import_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
        sveltekit: &crate::resolver::sveltekit::SvelteKitApps,
    ) -> Option<String> {
        use crate::resolver::sveltekit;

        let target = Self::typescript_import_target(import_path, source_file, |source| {
            sveltekit
                .app_for(source)
                .and_then(|app| app.expand(import_path))
        })?;
        sveltekit::module_candidates(&target)
            .into_iter()
            .filter(|c| c != &target || sveltekit::has_module_extension(c))
            .find_map(|c| index.get(&c).map(str::to_string))
    }

    /// Where a TypeScript / JavaScript / Svelte import points, before any
    /// extension is tried: a path relative to nothing (leading `/` dropped,
    /// `.`/`..` folded), or `None` for a package, a framework module
    /// (`$app/*`, `$env/*`, `./$types`) or an unknown alias.
    ///
    /// `expand_alias` maps a SvelteKit alias (`$lib/x`, `kit.alias`) of the
    /// importing file's app to a path.
    fn typescript_import_target(
        import_path: &str,
        source_file: &str,
        expand_alias: impl FnOnce(&str) -> Option<String>,
    ) -> Option<String> {
        if crate::resolver::sveltekit::is_framework_module(import_path) {
            return None;
        }
        // Windows paths (`C:\\proj\\src\\App.tsx`): the logic below splits on `/`.
        let source_file = source_file.replace('\\', "/");
        let source_file = source_file.as_str();
        if import_path.starts_with('.') {
            let source_dir = source_file
                .rsplit_once('/')
                .map(|(dir, _)| dir)
                .unwrap_or("");
            return Some(resolve_relative_path(source_dir, import_path));
        }
        if let Some(expanded) = expand_alias(source_file) {
            return Some(resolve_relative_path("", &expanded.replace('\\', "/")));
        }
        // `@/x` → `src/x` (Vite/Vue convention); any other bare specifier is a package.
        import_path
            .strip_prefix("@/")
            .map(|rest| resolve_relative_path("src", rest))
    }

    /// Resolve Go import using SuffixIndex and go.mod module path.
    ///
    /// Go imports are full package paths like `github.com/user/project/pkg/foo`.
    /// If the import starts with the go.mod module path, we strip it and look up
    /// the resulting directory in the SuffixIndex to find all `.go` files in that
    /// package (excluding `_test.go`).
    fn resolve_go_import_indexed(
        import_path: &str,
        go_module_path: Option<&str>,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let module_path = match go_module_path {
            Some(mp) => mp,
            None => return Vec::new(), // No go.mod — can't resolve
        };

        // Check if this is an internal import (starts with our module path)
        if !import_path.starts_with(module_path) {
            return Vec::new(); // External package — skip
        }

        // Strip the module path prefix to get the relative package directory
        // e.g. "github.com/user/project/pkg/foo" → "pkg/foo"
        let relative = &import_path[module_path.len()..];
        let relative = relative.trim_start_matches('/');

        if relative.is_empty() {
            // Importing the root package — look for .go files at root
            // This is rare but valid
            return Vec::new();
        }

        // Look up all .go files in this directory
        let go_files = index.get_files_in_dir(relative, "go");

        // Filter out test files (_test.go)
        go_files
            .into_iter()
            .filter(|f| !f.ends_with("_test.go"))
            .map(|f| f.to_string())
            .collect()
    }

    /// Resolve Java import using SuffixIndex.
    ///
    /// Handles 3 cases:
    /// 1. Standard: `import com.example.Foo` → look for `com/example/Foo.java`
    /// 2. Wildcard: `import com.example.*` → all `.java` files in `com/example/`
    /// 3. Static: `import static com.example.Foo.BAR` → strip member, resolve to `Foo.java`
    fn resolve_java_import_indexed(
        import_path: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim();

        // Strip "static " prefix for static imports
        let (is_static, path) = if path.starts_with("static ") {
            (true, path.strip_prefix("static ").unwrap_or(path).trim())
        } else {
            (false, path)
        };

        // Ignore Java stdlib
        if path.starts_with("java.")
            || path.starts_with("javax.")
            || path.starts_with("org.w3c.")
            || path.starts_with("org.xml.")
            || path.starts_with("sun.")
            || path.starts_with("com.sun.")
        {
            return Vec::new();
        }

        // Check for wildcard imports (com.example.*)
        if let Some(package) = path.strip_suffix(".*") {
            let dir = package.replace('.', "/");
            return index
                .get_files_in_dir(&dir, "java")
                .into_iter()
                .map(|f| f.to_string())
                .collect();
        }

        // Convert dots to path separators
        let parts: Vec<&str> = path.split('.').collect();

        if is_static && parts.len() >= 2 {
            // Static import: strip last segment (member name), resolve the class
            // import static com.example.Foo.BAR → com/example/Foo.java
            let class_parts = &parts[..parts.len() - 1];
            let suffix = format!("{}.java", class_parts.join("/"));
            if let Some(resolved) = index.get(&suffix) {
                return vec![resolved.to_string()];
            }
            return Vec::new();
        }

        // Standard import: com.example.Foo → com/example/Foo.java
        let suffix = format!("{}.java", parts.join("/"));
        if let Some(resolved) = index.get(&suffix) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve PHP import using PSR-4 mappings from composer.json.
    ///
    /// PSR-4 resolution: find the longest matching namespace prefix,
    /// replace it with the directory prefix, convert `\` to `/`, append `.php`.
    /// Falls back to direct SuffixIndex lookup if no PSR-4 mapping matches.
    fn resolve_php_import_indexed(
        import_path: &str,
        psr4_mappings: &std::collections::HashMap<String, String>,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim();
        // Strip leading backslash (fully-qualified namespace)
        let path = path.strip_prefix('\\').unwrap_or(path);

        if path.is_empty() {
            return Vec::new();
        }

        // PSR-4: find longest matching namespace prefix
        let mut best_prefix = "";
        let mut best_dir = "";
        for (ns_prefix, dir) in psr4_mappings {
            if path.starts_with(ns_prefix.as_str()) && ns_prefix.len() > best_prefix.len() {
                best_prefix = ns_prefix;
                best_dir = dir;
            }
        }

        if !best_prefix.is_empty() {
            // Strip namespace prefix, convert \ to /, prepend directory, append .php
            let relative = &path[best_prefix.len()..];
            let file_path = format!("{}{}.php", best_dir, relative.replace('\\', "/"));
            if let Some(resolved) = index.get(&file_path) {
                return vec![resolved.to_string()];
            }
            // PSR-4 matched but file not found — don't fallback (the mapping is authoritative)
            return Vec::new();
        }

        // No PSR-4 mapping matched — fallback: convert namespace to path directly
        let suffix = format!("{}.php", path.replace('\\', "/"));
        if let Some(resolved) = index.get(&suffix) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve C/C++ `#include` using relative path, include paths, and SuffixIndex.
    ///
    /// Resolution order:
    /// 1. Relative to source file directory
    /// 2. Each configured include path (from CMakeLists.txt)
    /// 3. Direct SuffixIndex lookup (filename-based)
    ///
    /// System headers (not found in project) naturally return empty.
    fn resolve_c_include_indexed(
        include_path: &str,
        source_file: &str,
        include_paths: &[String],
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = include_path.trim();
        if path.is_empty() {
            return Vec::new();
        }

        // 1. Try relative to source file directory
        let source_dir = source_file
            .rsplit_once('/')
            .map(|(dir, _)| dir)
            .unwrap_or("");
        if !source_dir.is_empty() {
            let relative = format!("{}/{}", source_dir, path);
            if let Some(resolved) = index.get(&relative) {
                return vec![resolved.to_string()];
            }
        }

        // 2. Try each include path
        for inc_dir in include_paths {
            let candidate = format!("{}/{}", inc_dir.trim_end_matches('/'), path);
            if let Some(resolved) = index.get(&candidate) {
                return vec![resolved.to_string()];
            }
        }

        // 3. Direct suffix lookup (handles flat includes like "utils.h")
        if let Some(resolved) = index.get(path) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve C# using directive to project files.
    ///
    /// Handles three patterns:
    /// - `using Namespace.Sub;` → search Namespace/Sub/ directory for .cs files
    /// - `using static Namespace.Class;` → resolve Class.cs
    /// - `using Alias = Namespace.Type;` → resolve the aliased type
    ///
    /// System namespaces (System.*, Microsoft.*) are ignored.
    fn resolve_csharp_import_indexed(
        import_path: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim();
        if path.is_empty() {
            return Vec::new();
        }

        // Ignore system namespaces
        if path.starts_with("System")
            || path.starts_with("Microsoft")
            || path.starts_with("global::")
        {
            return Vec::new();
        }

        // Handle "static Namespace.Class" or "static Namespace.Class.Member"
        if path.starts_with("static ") {
            let static_path = path.strip_prefix("static ").unwrap_or(path).trim();
            let parts: Vec<&str> = static_path.split('.').collect();
            if parts.len() >= 2 {
                // Strip last segment (member name), resolve class file
                let class_parts = &parts[..parts.len() - 1];
                let suffix = format!("{}.cs", class_parts.join("/"));
                if let Some(resolved) = index.get(&suffix) {
                    return vec![resolved.to_string()];
                }
                // Try: last part is the class itself
                let suffix = format!("{}.cs", parts.join("/"));
                if let Some(resolved) = index.get(&suffix) {
                    return vec![resolved.to_string()];
                }
            }
            return Vec::new();
        }

        // Handle "Alias = Namespace.Type"
        if let Some(eq_pos) = path.find('=') {
            let type_path = path[eq_pos + 1..].trim();
            if type_path.starts_with("System") || type_path.starts_with("Microsoft") {
                return Vec::new();
            }
            let suffix = format!("{}.cs", type_path.replace('.', "/"));
            if let Some(resolved) = index.get(&suffix) {
                return vec![resolved.to_string()];
            }
            return Vec::new();
        }

        // Standard using: namespace→directory, try as class file first, then directory
        let parts: Vec<&str> = path.split('.').collect();

        // Try as direct class file: Namespace.Sub.Class → Namespace/Sub/Class.cs
        let suffix = format!("{}.cs", parts.join("/"));
        if let Some(resolved) = index.get(&suffix) {
            return vec![resolved.to_string()];
        }

        // Try as directory (namespace import): get all .cs files in dir
        let dir = parts.join("/");
        let dir_files = index.get_files_in_dir(&dir, "cs");
        if !dir_files.is_empty() {
            return dir_files.into_iter().map(|f| f.to_string()).collect();
        }

        Vec::new()
    }

    /// Resolve Ruby require/require_relative using SuffixIndex.
    ///
    /// - Paths starting with `.` or `..` → resolve relative to source file + `.rb`
    /// - Other paths → append `.rb` and lookup via SuffixIndex
    /// - System gems (not found in index) naturally return empty
    fn resolve_ruby_import_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim();
        if path.is_empty() {
            return Vec::new();
        }

        // Ensure .rb extension
        let with_ext = if path.ends_with(".rb") {
            path.to_string()
        } else {
            format!("{}.rb", path)
        };

        // Relative require (require_relative or path starting with ./)
        if path.starts_with('.') {
            let source_dir = source_file
                .rsplit_once('/')
                .map(|(dir, _)| dir)
                .unwrap_or("");

            // Normalize: strip leading ./ and resolve ../
            let rel_path = with_ext.strip_prefix("./").unwrap_or(&with_ext);

            let candidate = if source_dir.is_empty() {
                rel_path.to_string()
            } else {
                resolve_relative_path(source_dir, rel_path)
            };

            if let Some(resolved) = index.get(&candidate) {
                return vec![resolved.to_string()];
            }
            return Vec::new();
        }

        // Absolute require: try suffix index directly
        if let Some(resolved) = index.get(&with_ext) {
            return vec![resolved.to_string()];
        }

        // Try with lib/ prefix (common Ruby project layout)
        let lib_path = format!("lib/{}", with_ext);
        if let Some(resolved) = index.get(&lib_path) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve Scala import to project files.
    ///
    /// Handles four patterns:
    /// - `import com.example.Foo` → com/example/Foo.scala
    /// - `import com.example._` → all .scala files in com/example/
    /// - `import com.example.{Foo, Bar}` → resolve each selectively
    /// - `import com.example.{Foo => MyFoo}` → resolve Foo (ignore rename)
    ///
    /// Scala stdlib (scala.*, java.*) is ignored.
    fn resolve_scala_import_indexed(
        import_path: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim();
        if path.is_empty() {
            return Vec::new();
        }

        // Ignore Scala/Java stdlib
        if path.starts_with("scala.") || path.starts_with("java.") || path.starts_with("javax.") {
            return Vec::new();
        }

        // Check for selective import: com.example.{Foo, Bar}
        if let Some(brace_start) = path.find('{') {
            let package = &path[..brace_start].trim_end_matches('.');
            let selectors = &path[brace_start + 1..].trim_end_matches('}');

            let mut results = Vec::new();
            for selector in selectors.split(',') {
                let selector = selector.trim();
                // Handle rename: Foo => MyFoo — use original name
                let name = selector.split("=>").next().unwrap_or(selector).trim();

                if name == "_" {
                    // Wildcard within selective import
                    let dir = package.replace('.', "/");
                    let files = index.get_files_in_dir(&dir, "scala");
                    for f in files {
                        let s = f.to_string();
                        if !results.contains(&s) {
                            results.push(s);
                        }
                    }
                } else {
                    let suffix = format!("{}/{}.scala", package.replace('.', "/"), name);
                    if let Some(resolved) = index.get(&suffix) {
                        let s = resolved.to_string();
                        if !results.contains(&s) {
                            results.push(s);
                        }
                    }
                }
            }
            return results;
        }

        // Check for wildcard: com.example._
        if let Some(package) = path.strip_suffix("._") {
            let dir = package.replace('.', "/");
            return index
                .get_files_in_dir(&dir, "scala")
                .into_iter()
                .map(|f| f.to_string())
                .collect();
        }

        // Standard import: com.example.Foo → com/example/Foo.scala
        let suffix = format!("{}.scala", path.replace('.', "/"));
        if let Some(resolved) = index.get(&suffix) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve Kotlin import to project files.
    ///
    /// Same convention as Java (package → directory) with .kt extension:
    /// - `import com.example.Foo` → com/example/Foo.kt
    /// - `import com.example.*` → all .kt files in com/example/
    ///
    /// Kotlin stdlib (kotlin.*, kotlinx.*, java.*) is ignored.
    fn resolve_kotlin_import_indexed(
        import_path: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim();
        if path.is_empty() {
            return Vec::new();
        }

        // Ignore Kotlin/Java stdlib
        if path.starts_with("kotlin.")
            || path.starts_with("kotlinx.")
            || path.starts_with("java.")
            || path.starts_with("javax.")
            || path.starts_with("android.")
        {
            return Vec::new();
        }

        // Wildcard import: com.example.*
        if let Some(package) = path.strip_suffix(".*") {
            let dir = package.replace('.', "/");
            return index
                .get_files_in_dir(&dir, "kt")
                .into_iter()
                .map(|f| f.to_string())
                .collect();
        }

        // Standard import: com.example.Foo → com/example/Foo.kt
        let parts: Vec<&str> = path.split('.').collect();
        let suffix = format!("{}.kt", parts.join("/"));
        if let Some(resolved) = index.get(&suffix) {
            return vec![resolved.to_string()];
        }

        // Try .kts (Gradle script)
        let suffix_kts = format!("{}.kts", parts.join("/"));
        if let Some(resolved) = index.get(&suffix_kts) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve Zig @import using SuffixIndex.
    ///
    /// Zig imports are simple: `@import("file.zig")` imports a file relative
    /// to the source, or `@import("std")` / `@cImport(...)` for stdlib/C interop.
    fn resolve_zig_import_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim().trim_matches('"');
        if path.is_empty() {
            return Vec::new();
        }

        // Ignore standard library and C interop
        if path == "std" || path == "builtin" || path.starts_with("@cImport") {
            return Vec::new();
        }

        // Relative path: resolve from source file directory
        if path.ends_with(".zig") {
            let source_dir = source_file
                .rsplit_once('/')
                .map(|(dir, _)| dir)
                .unwrap_or("");
            let candidate = if source_dir.is_empty() {
                path.to_string()
            } else {
                resolve_relative_path(source_dir, path)
            };

            // Try direct relative resolution via suffix index
            if let Some(resolved) = index.get(&candidate) {
                return vec![resolved.to_string()];
            }

            // Fallback: try suffix-only lookup (basename)
            if let Some(resolved) = index.get(path) {
                return vec![resolved.to_string()];
            }
        }

        Vec::new()
    }

    /// Resolve Swift import using SuffixIndex.
    ///
    /// Swift `import Module` imports an entire module. System frameworks
    /// (Foundation, UIKit, SwiftUI, etc.) are ignored. For local modules,
    /// we look for `.swift` files in a `Sources/<Module>/` directory
    /// (Swift Package Manager convention).
    fn resolve_swift_import_indexed(
        import_path: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim();
        if path.is_empty() {
            return Vec::new();
        }

        // Handle `import class/struct/func Module.Type` → extract module name
        let module = if path.starts_with("class ")
            || path.starts_with("struct ")
            || path.starts_with("enum ")
            || path.starts_with("func ")
            || path.starts_with("var ")
            || path.starts_with("typealias ")
            || path.starts_with("protocol ")
        {
            // e.g. "class Foundation.NSObject" → "Foundation"
            let rest = path.split_whitespace().nth(1).unwrap_or("");
            rest.split('.').next().unwrap_or("")
        } else {
            // e.g. "Foundation" or "MyModule.SubModule"
            path.split('.').next().unwrap_or(path)
        };

        if module.is_empty() {
            return Vec::new();
        }

        // Ignore Apple/system frameworks
        const SYSTEM_FRAMEWORKS: &[&str] = &[
            "Foundation",
            "UIKit",
            "SwiftUI",
            "AppKit",
            "Combine",
            "CoreData",
            "CoreGraphics",
            "CoreLocation",
            "CoreImage",
            "CoreML",
            "MapKit",
            "Metal",
            "MetalKit",
            "SceneKit",
            "SpriteKit",
            "AVFoundation",
            "ARKit",
            "RealityKit",
            "GameplayKit",
            "StoreKit",
            "CloudKit",
            "HealthKit",
            "HomeKit",
            "WatchKit",
            "WidgetKit",
            "ActivityKit",
            "Accelerate",
            "Darwin",
            "Dispatch",
            "ObjectiveC",
            "os",
            "Swift",
            "XCTest",
            "PlaygroundSupport",
            "CryptoKit",
            "Network",
            "NaturalLanguage",
            "Vision",
            "CoreMotion",
            "CoreBluetooth",
            "MultipeerConnectivity",
            "Security",
            "LocalAuthentication",
            "WebKit",
            "SafariServices",
            "MessageUI",
            "Contacts",
            "EventKit",
            "Photos",
            "PhotosUI",
            "UniformTypeIdentifiers",
            "Intents",
            "IntentsUI",
            "UserNotifications",
            "NotificationCenter",
            "SystemConfiguration",
            "IOKit",
            "OSLog",
        ];

        if SYSTEM_FRAMEWORKS.contains(&module) {
            return Vec::new();
        }

        // SPM convention: Sources/<Module>/*.swift
        let dir = format!("Sources/{}", module);
        let files = index.get_files_in_dir(&dir, "swift");
        if !files.is_empty() {
            return files.into_iter().map(|f| f.to_string()).collect();
        }

        // Fallback: try to find <Module>.swift directly
        let suffix = format!("{}.swift", module);
        if let Some(resolved) = index.get(&suffix) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve Bash source/. import using SuffixIndex.
    ///
    /// `source ./script.sh` → relative to source file.
    /// `. /path/to/lib.sh` → resolve relative to source file.
    /// Paths containing shell variables ($HOME, ${DIR}, etc.) are ignored.
    fn resolve_bash_import_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim().trim_matches('"').trim_matches('\'');
        if path.is_empty() {
            return Vec::new();
        }

        // Ignore paths with shell variables
        if path.contains('$') {
            return Vec::new();
        }

        let source_dir = source_file
            .rsplit_once('/')
            .map(|(dir, _)| dir)
            .unwrap_or("");

        // Strip leading ./ if present
        let clean_path = path.strip_prefix("./").unwrap_or(path);

        // Build relative candidate
        let candidate = if source_dir.is_empty() {
            clean_path.to_string()
        } else {
            resolve_relative_path(source_dir, clean_path)
        };

        // Try relative resolution
        if let Some(resolved) = index.get(&candidate) {
            return vec![resolved.to_string()];
        }

        // Fallback: suffix-only lookup (basename)
        if let Some(resolved) = index.get(clean_path) {
            return vec![resolved.to_string()];
        }

        Vec::new()
    }

    /// Resolve HCL/Terraform module imports using SuffixIndex.
    ///
    /// Handles three cases:
    /// 1. `__same_dir__` — resolves to all .tf files in the same directory (excluding self)
    /// 2. Relative paths (`./modules/vpc`, `../networking`) — resolves to .tf files in the target dir
    /// 3. Registry/git modules — returns empty (external, not in codebase)
    fn resolve_hcl_module_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Vec<String> {
        let path = import_path.trim().trim_matches('"');
        if path.is_empty() {
            return Vec::new();
        }

        let source_dir = source_file
            .rsplit_once('/')
            .map(|(dir, _)| dir)
            .unwrap_or("");

        // Case 1: Implicit same-directory scope
        if path == "__same_dir__" {
            let files = index.get_files_in_dir(source_dir, "tf");
            return files
                .into_iter()
                .filter(|f| *f != source_file)
                .map(|f| f.to_string())
                .collect();
        }

        // Case 2: Relative paths → resolve to .tf files in target directory
        if path.starts_with("./") || path.starts_with("../") {
            let clean_path = path.strip_prefix("./").unwrap_or(path);
            let resolved_dir = if source_dir.is_empty() {
                clean_path.to_string()
            } else {
                resolve_relative_path(source_dir, clean_path)
            };

            return index
                .get_files_in_dir(&resolved_dir, "tf")
                .into_iter()
                .map(|f| f.to_string())
                .collect();
        }

        // Case 3: Registry modules (e.g. "terraform-aws-modules/vpc/aws"),
        // git sources (e.g. "git::https://..."), S3/GCS, etc. → not resolvable
        Vec::new()
    }

    /// Resolve Python import using SuffixIndex.
    fn resolve_python_import_indexed(
        import_path: &str,
        source_file: &str,
        index: &crate::resolver::SuffixIndex,
    ) -> Option<String> {
        if import_path.starts_with('.') {
            // Relative import
            let source_dir = source_file
                .rsplit_once('/')
                .map(|(dir, _)| dir)
                .unwrap_or("");
            let dots = import_path.chars().take_while(|c| *c == '.').count();
            let module_part = &import_path[dots..];

            // Navigate up for each extra dot
            let mut segments: Vec<&str> = source_dir.split('/').collect();
            for _ in 1..dots {
                if segments.is_empty() {
                    break;
                }
                segments.pop();
            }

            if !module_part.is_empty() {
                for part in module_part.split('.') {
                    segments.push(part);
                }
            }

            let suffix = segments.join("/");

            // Try module.py
            let py_suffix = format!("{}.py", suffix);
            if let Some(resolved) = index.get(&py_suffix) {
                return Some(resolved.to_string());
            }
            // Try module/__init__.py
            let init_suffix = format!("{}/__init__.py", suffix);
            if let Some(resolved) = index.get(&init_suffix) {
                return Some(resolved.to_string());
            }
        } else {
            // Absolute import — convert dots to path
            let suffix = import_path.replace('.', "/");

            let py_suffix = format!("{}.py", suffix);
            if let Some(resolved) = index.get(&py_suffix) {
                return Some(resolved.to_string());
            }
            let init_suffix = format!("{}/__init__.py", suffix);
            if let Some(resolved) = index.get(&init_suffix) {
                return Some(resolved.to_string());
            }
        }

        None
    }

    // ========================================================================
    // Confidence scoring for CALLS relationships
    // ========================================================================

    /// Score each function call with a confidence level based on how the callee was resolved.
    ///
    /// Scoring levels:
    /// - **import-resolved** (0.90): callee is defined in a file that the caller's file imports
    /// - **same-file** (0.85): callee is defined in the same file as the caller
    /// - **fuzzy-unique** (0.50): callee name found exactly once in the SymbolTable
    /// - **fuzzy-ambiguous** (0.30): callee name found in multiple files
    /// - **unscored** (0.50): no SymbolTable available (legacy fallback)
    fn score_function_calls(
        calls: &[crate::parser::FunctionCall],
        parsed: &ParsedFile,
        import_rels: &[(String, String, String)], // (source_file, target_file, import_path)
        ctx: Option<&crate::resolver::ImportResolutionContext>,
    ) -> Vec<crate::parser::FunctionCall> {
        // Build set of function names defined in this file
        let same_file_names: std::collections::HashSet<&str> =
            parsed.functions.iter().map(|f| f.name.as_str()).collect();

        // Build set of imported file paths from this file
        let imported_files: std::collections::HashSet<&str> = import_rels
            .iter()
            .filter(|(src, _, _)| *src == parsed.path)
            .map(|(_, target, _)| target.as_str())
            .collect();

        calls
            .iter()
            .map(|call| {
                let (confidence, reason) = Self::score_single_call(
                    &call.callee_name,
                    &call.caller_id,
                    &same_file_names,
                    &imported_files,
                    ctx,
                );

                crate::parser::FunctionCall {
                    caller_id: call.caller_id.clone(),
                    callee_name: call.callee_name.clone(),
                    line: call.line,
                    confidence,
                    reason,
                }
            })
            .collect()
    }

    /// Score a single function call.
    fn score_single_call(
        callee_name: &str,
        caller_id: &str,
        same_file_names: &std::collections::HashSet<&str>,
        imported_files: &std::collections::HashSet<&str>,
        ctx: Option<&crate::resolver::ImportResolutionContext>,
    ) -> (f64, String) {
        // Priority 1: same-file match (callee defined in same file as caller)
        if same_file_names.contains(callee_name) {
            return (0.85, "same-file".to_string());
        }

        // Use SymbolTable from context for deeper resolution
        if let Some(ctx) = ctx {
            let defs = ctx.symbol_table.lookup_fuzzy(callee_name);

            if defs.is_empty() {
                // Not found in any parsed file — could be external
                return (0.30, "fuzzy-unresolved".to_string());
            }

            // Check if any definition is in an imported file
            let caller_file = caller_id.rsplitn(3, ':').last().unwrap_or(caller_id);
            for def in defs {
                // Normalize: imported_files may have full paths, def.file_path may be relative
                let def_path = def.file_path.as_str();
                if imported_files.contains(def_path)
                    || imported_files
                        .iter()
                        .any(|f| f.ends_with(def_path) || def_path.ends_with(f))
                {
                    return (0.90, "import-resolved".to_string());
                }
                // Also check if the def is in the same file (by file_path comparison)
                if def_path == caller_file
                    || caller_file.ends_with(def_path)
                    || def_path.ends_with(caller_file)
                {
                    return (0.85, "same-file".to_string());
                }
            }

            // Fuzzy: callee found but not in imported or same file
            if defs.len() == 1 {
                return (0.50, "fuzzy-unique".to_string());
            } else {
                return (0.30, "fuzzy-ambiguous".to_string());
            }
        }

        // No context available — keep the default
        (0.50, "unscored".to_string())
    }

    // ========================================================================
    // Agent dispatch
    // ========================================================================

    /// Dispatch a task to an agent
    pub async fn dispatch_task(
        &self,
        task_id: Uuid,
        plan_id: Uuid,
        agent_id: &str,
    ) -> Result<String> {
        // Mark task as in progress
        self.plan_manager
            .update_task(
                task_id,
                UpdateTaskRequest {
                    status: Some(TaskStatus::InProgress),
                    assigned_to: Some(agent_id.to_string()),
                    ..Default::default()
                },
            )
            .await?;

        // Build context
        let context = self.context_builder.build_context(task_id, plan_id).await?;

        // Generate prompt
        let prompt = self.context_builder.generate_prompt(&context);

        Ok(prompt)
    }

    /// Handle task completion from an agent
    pub async fn handle_task_completion(
        &self,
        task_id: Uuid,
        success: bool,
        summary: &str,
        files_modified: &[String],
    ) -> Result<()> {
        let status = if success {
            TaskStatus::Completed
        } else {
            TaskStatus::Failed
        };

        // Update task status
        self.plan_manager
            .update_task(
                task_id,
                UpdateTaskRequest {
                    status: Some(status),
                    ..Default::default()
                },
            )
            .await?;

        // Link modified files
        if !files_modified.is_empty() {
            self.plan_manager
                .link_task_to_files(task_id, files_modified)
                .await?;
        }

        // Re-sync modified files
        for file_path in files_modified {
            let path = Path::new(file_path);
            if path.exists() {
                if let Err(e) = self.sync_file(path).await {
                    tracing::warn!("Failed to re-sync {}: {}", file_path, e);
                }
            }
        }

        tracing::info!("Task {} completed: {}", task_id, summary);
        Ok(())
    }

    // ========================================================================
    // Orchestration loop
    // ========================================================================

    /// Run the main orchestration loop
    pub async fn run_loop(&self, plan_id: Uuid) -> Result<()> {
        loop {
            // Check for next available task
            let next_task = self.plan_manager.get_next_available_task(plan_id).await?;

            match next_task {
                Some(task) => {
                    tracing::info!("Found available task: {}", task.description);
                    // In a real implementation, this would dispatch to an actual agent
                    // For now, we just log it
                }
                None => {
                    // Check if plan is complete
                    let details = self.plan_manager.get_plan_details(plan_id).await?;
                    if let Some(d) = details {
                        let all_complete = d
                            .tasks
                            .iter()
                            .all(|t| t.task.status == TaskStatus::Completed);

                        if all_complete {
                            tracing::info!("Plan {} completed!", plan_id);
                            self.plan_manager
                                .update_plan_status(plan_id, PlanStatus::Completed)
                                .await?;
                            break;
                        }
                    }

                    // Wait before checking again
                    tokio::time::sleep(tokio::time::Duration::from_secs(30)).await;
                }
            }
        }

        Ok(())
    }

    // ========================================================================
    // CRUD wrappers — mutation + event emission
    // ========================================================================

    // --- Projects ---

    /// Create a project and emit event
    pub async fn create_project(&self, project: &ProjectNode) -> Result<()> {
        self.neo4j().create_project(project).await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Project,
                CrudAction::Created,
                project.id.to_string(),
            )
            .with_payload(serde_json::json!({"name": &project.name, "slug": &project.slug, "root_path": &project.root_path, "profile": project.profile.as_str()})),
        );
        Ok(())
    }

    /// Update a project and emit event
    pub async fn update_project(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<Option<String>>,
        root_path: Option<String>,
        profile: Option<ProjectProfile>,
    ) -> Result<()> {
        self.neo4j()
            .update_project(id, name.clone(), description, root_path.clone(), profile)
            .await?;
        // The roots may have changed: the cached stored form must not outlive them.
        self.path_policies.invalidate(id).await;
        let mut payload = serde_json::Map::new();
        if let Some(ref n) = name {
            payload.insert("name".into(), serde_json::json!(n));
        }
        if let Some(ref rp) = root_path {
            payload.insert("root_path".into(), serde_json::json!(rp));
        }
        if let Some(pr) = profile {
            payload.insert("profile".into(), serde_json::json!(pr.as_str()));
        }
        self.emit(
            CrudEvent::new(
                EventEntityType::Project,
                CrudAction::Updated,
                id.to_string(),
            )
            .with_payload(serde_json::Value::Object(payload)),
        );
        Ok(())
    }

    /// Delete a project and emit event.
    ///
    /// Cleanup order:
    /// 1. Lookup project (get name + slug before deletion)
    /// 2. Graph: archive notes/decisions, cascade delete structural entities
    /// 3. Search: delete code documents (best-effort), only once the graph
    ///    deletion SUCCEEDED — a refused or failed deletion leaves the project,
    ///    and it must keep its code index (the obrain graph refuses the cascade).
    /// 4. Emit CrudEvent with slug in payload
    pub async fn delete_project(&self, id: Uuid) -> Result<()> {
        let _sync = self.code_sync.lock().await;
        // Lookup project before deleting — we need the name and slug
        let project = self
            .neo4j()
            .get_project(id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Project {} not found", id))?;

        // Graph cascade delete (archives notes/decisions, deletes everything else)
        self.neo4j().delete_project(id, &project.name).await?;

        // Search cleanup — best-effort, the project is already gone
        if let Err(e) = self.meili().delete_code_for_project(&project.slug).await {
            tracing::warn!(
                "Failed to delete MeiliSearch code documents for project '{}': {}",
                project.slug,
                e
            );
        }

        // Emit event with slug in payload for subscribers (watcher bridge, etc.)
        let mut payload = serde_json::Map::new();
        payload.insert("slug".to_string(), serde_json::Value::String(project.slug));
        self.emit(
            CrudEvent::new(
                EventEntityType::Project,
                CrudAction::Deleted,
                id.to_string(),
            )
            .with_payload(serde_json::Value::Object(payload)),
        );
        Ok(())
    }

    /// Remove the graph and search data for code ingestion in one writer scope.
    pub async fn cleanup_sync_data(&self) -> Result<i64> {
        let _sync = self.code_sync.lock().await;
        let deleted = self.neo4j().cleanup_sync_data().await?;
        if let Err(error) = self.meili().delete_all_code().await {
            tracing::warn!(%error, "Failed to clean Meilisearch code index");
        }
        Ok(deleted)
    }

    // --- Plans (link/unlink only — CRUD is in PlanManager) ---

    /// Link a plan to a project and emit event
    pub async fn link_plan_to_project(&self, plan_id: Uuid, project_id: Uuid) -> Result<()> {
        self.neo4j()
            .link_plan_to_project(plan_id, project_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Plan,
                CrudAction::Linked,
                plan_id.to_string(),
            )
            .with_payload(serde_json::json!({"project_id": project_id.to_string()})),
        );
        Ok(())
    }

    /// Unlink a plan from its project and emit event
    pub async fn unlink_plan_from_project(&self, plan_id: Uuid) -> Result<()> {
        self.neo4j().unlink_plan_from_project(plan_id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Plan,
            CrudAction::Unlinked,
            plan_id.to_string(),
        ));
        Ok(())
    }

    // --- Task dependencies ---

    /// Add a task dependency and emit event
    pub async fn add_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()> {
        self.neo4j()
            .add_task_dependency(task_id, depends_on_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Task,
                CrudAction::Linked,
                task_id.to_string(),
            )
            .with_payload(serde_json::json!({"depends_on": depends_on_id.to_string()})),
        );
        Ok(())
    }

    /// Remove a task dependency and emit event
    pub async fn remove_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()> {
        self.neo4j()
            .remove_task_dependency(task_id, depends_on_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Task,
                CrudAction::Unlinked,
                task_id.to_string(),
            )
            .with_payload(serde_json::json!({"depends_on": depends_on_id.to_string()})),
        );
        Ok(())
    }

    // --- Steps/Decisions/Constraints (delete + update only — create is in PlanManager) ---

    /// Delete a step and emit event
    pub async fn delete_step(&self, step_id: Uuid) -> Result<()> {
        self.neo4j().delete_step(step_id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Step,
            CrudAction::Deleted,
            step_id.to_string(),
        ));
        Ok(())
    }

    /// Update a decision and emit event
    pub async fn update_decision(
        &self,
        decision_id: Uuid,
        description: Option<String>,
        rationale: Option<String>,
        chosen_option: Option<String>,
        status: Option<DecisionStatus>,
    ) -> Result<()> {
        self.neo4j()
            .update_decision(decision_id, description, rationale, chosen_option, status)
            .await?;
        self.emit(CrudEvent::new(
            EventEntityType::Decision,
            CrudAction::Updated,
            decision_id.to_string(),
        ));
        Ok(())
    }

    /// Delete a decision and emit event
    pub async fn delete_decision(&self, decision_id: Uuid) -> Result<()> {
        self.neo4j().delete_decision(decision_id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Decision,
            CrudAction::Deleted,
            decision_id.to_string(),
        ));
        Ok(())
    }

    /// Update a constraint and emit event
    pub async fn update_constraint(
        &self,
        constraint_id: Uuid,
        description: Option<String>,
        constraint_type: Option<ConstraintType>,
        enforced_by: Option<String>,
    ) -> Result<()> {
        self.neo4j()
            .update_constraint(constraint_id, description, constraint_type, enforced_by)
            .await?;
        self.emit(CrudEvent::new(
            EventEntityType::Constraint,
            CrudAction::Updated,
            constraint_id.to_string(),
        ));
        Ok(())
    }

    /// Delete a constraint and emit event
    pub async fn delete_constraint(&self, constraint_id: Uuid) -> Result<()> {
        self.neo4j().delete_constraint(constraint_id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Constraint,
            CrudAction::Deleted,
            constraint_id.to_string(),
        ));
        Ok(())
    }

    // --- Commits ---

    /// Create a commit and emit event
    pub async fn create_commit(&self, commit: &CommitNode) -> Result<()> {
        self.neo4j().create_commit(commit).await?;
        self.emit(
            CrudEvent::new(EventEntityType::Commit, CrudAction::Created, &commit.hash)
                .with_payload(serde_json::json!({"message": &commit.message})),
        );
        Ok(())
    }

    /// Link a commit to a task and emit event
    pub async fn link_commit_to_task(&self, commit_hash: &str, task_id: Uuid) -> Result<()> {
        self.neo4j()
            .link_commit_to_task(commit_hash, task_id)
            .await?;
        self.emit(
            CrudEvent::new(EventEntityType::Commit, CrudAction::Linked, commit_hash)
                .with_payload(serde_json::json!({"task_id": task_id.to_string()})),
        );
        Ok(())
    }

    /// Link a commit to a plan and emit event
    pub async fn link_commit_to_plan(&self, commit_hash: &str, plan_id: Uuid) -> Result<()> {
        self.neo4j()
            .link_commit_to_plan(commit_hash, plan_id)
            .await?;
        self.emit(
            CrudEvent::new(EventEntityType::Commit, CrudAction::Linked, commit_hash)
                .with_payload(serde_json::json!({"plan_id": plan_id.to_string()})),
        );
        Ok(())
    }

    // --- Releases ---

    /// Create a release and emit event
    pub async fn create_release(&self, release: &ReleaseNode) -> Result<()> {
        self.neo4j().create_release(release).await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Release,
                CrudAction::Created,
                release.id.to_string(),
            )
            .with_payload(serde_json::json!({"version": &release.version}))
            .with_project_id(release.project_id.to_string()),
        );
        Ok(())
    }

    /// Update a release and emit event
    pub async fn update_release(
        &self,
        id: Uuid,
        status: Option<ReleaseStatus>,
        target_date: Option<chrono::DateTime<chrono::Utc>>,
        released_at: Option<chrono::DateTime<chrono::Utc>>,
        title: Option<String>,
        description: Option<String>,
    ) -> Result<()> {
        self.neo4j()
            .update_release(id, status, target_date, released_at, title, description)
            .await?;
        self.emit(CrudEvent::new(
            EventEntityType::Release,
            CrudAction::Updated,
            id.to_string(),
        ));
        Ok(())
    }

    /// Delete a release and emit event
    pub async fn delete_release(&self, release_id: Uuid) -> Result<()> {
        self.neo4j().delete_release(release_id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Release,
            CrudAction::Deleted,
            release_id.to_string(),
        ));
        Ok(())
    }

    /// Add a task to a release and emit event
    pub async fn add_task_to_release(&self, release_id: Uuid, task_id: Uuid) -> Result<()> {
        self.neo4j()
            .add_task_to_release(release_id, task_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Release,
                CrudAction::Linked,
                release_id.to_string(),
            )
            .with_payload(serde_json::json!({"task_id": task_id.to_string()})),
        );
        Ok(())
    }

    /// Add a commit to a release and emit event
    pub async fn add_commit_to_release(&self, release_id: Uuid, commit_hash: &str) -> Result<()> {
        self.neo4j()
            .add_commit_to_release(release_id, commit_hash)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Release,
                CrudAction::Linked,
                release_id.to_string(),
            )
            .with_payload(serde_json::json!({"commit_hash": commit_hash})),
        );
        Ok(())
    }

    /// Remove a commit from a release and emit event
    pub async fn remove_commit_from_release(
        &self,
        release_id: Uuid,
        commit_hash: &str,
    ) -> Result<()> {
        self.neo4j()
            .remove_commit_from_release(release_id, commit_hash)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Release,
                CrudAction::Unlinked,
                release_id.to_string(),
            )
            .with_payload(serde_json::json!({"commit_hash": commit_hash})),
        );
        Ok(())
    }

    // --- Milestones ---

    /// Create a milestone and emit event
    pub async fn create_milestone(&self, milestone: &MilestoneNode) -> Result<()> {
        self.neo4j().create_milestone(milestone).await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Milestone,
                CrudAction::Created,
                milestone.id.to_string(),
            )
            .with_payload(serde_json::json!({"title": &milestone.title}))
            .with_project_id(milestone.project_id.to_string()),
        );
        Ok(())
    }

    /// Update a milestone and emit event
    pub async fn update_milestone(
        &self,
        id: Uuid,
        status: Option<MilestoneStatus>,
        target_date: Option<chrono::DateTime<chrono::Utc>>,
        closed_at: Option<chrono::DateTime<chrono::Utc>>,
        title: Option<String>,
        description: Option<String>,
    ) -> Result<()> {
        self.neo4j()
            .update_milestone(id, status, target_date, closed_at, title, description)
            .await?;
        self.emit(CrudEvent::new(
            EventEntityType::Milestone,
            CrudAction::Updated,
            id.to_string(),
        ));
        Ok(())
    }

    /// Delete a milestone and emit event
    pub async fn delete_milestone(&self, milestone_id: Uuid) -> Result<()> {
        self.neo4j().delete_milestone(milestone_id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Milestone,
            CrudAction::Deleted,
            milestone_id.to_string(),
        ));
        Ok(())
    }

    /// Add a task to a milestone and emit event
    pub async fn add_task_to_milestone(&self, milestone_id: Uuid, task_id: Uuid) -> Result<()> {
        self.neo4j()
            .add_task_to_milestone(milestone_id, task_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Milestone,
                CrudAction::Linked,
                milestone_id.to_string(),
            )
            .with_payload(serde_json::json!({"task_id": task_id.to_string()})),
        );
        Ok(())
    }

    /// Link a plan to a project milestone and emit event
    pub async fn link_plan_to_milestone(&self, plan_id: Uuid, milestone_id: Uuid) -> Result<()> {
        self.neo4j()
            .link_plan_to_milestone(plan_id, milestone_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Milestone,
                CrudAction::Linked,
                milestone_id.to_string(),
            )
            .with_payload(serde_json::json!({"plan_id": plan_id.to_string()})),
        );
        Ok(())
    }

    /// Unlink a plan from a project milestone and emit event
    pub async fn unlink_plan_from_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .unlink_plan_from_milestone(plan_id, milestone_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Milestone,
                CrudAction::Unlinked,
                milestone_id.to_string(),
            )
            .with_payload(serde_json::json!({"plan_id": plan_id.to_string()})),
        );
        Ok(())
    }

    // --- Workspaces ---

    /// Create a workspace and emit event
    pub async fn create_workspace(&self, workspace: &WorkspaceNode) -> Result<()> {
        self.neo4j().create_workspace(workspace).await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Workspace,
                CrudAction::Created,
                workspace.id.to_string(),
            )
            .with_payload(serde_json::json!({"name": &workspace.name, "slug": &workspace.slug})),
        );
        Ok(())
    }

    /// Update a workspace and emit event
    pub async fn update_workspace(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<String>,
        metadata: Option<serde_json::Value>,
        slug: Option<String>,
    ) -> Result<()> {
        self.neo4j()
            .update_workspace(id, name, description, metadata, slug)
            .await?;
        self.emit(CrudEvent::new(
            EventEntityType::Workspace,
            CrudAction::Updated,
            id.to_string(),
        ));
        Ok(())
    }

    /// Delete a workspace and emit event
    pub async fn delete_workspace(&self, id: Uuid) -> Result<()> {
        self.neo4j().delete_workspace(id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Workspace,
            CrudAction::Deleted,
            id.to_string(),
        ));
        Ok(())
    }

    /// Add a project to a workspace and emit event
    pub async fn add_project_to_workspace(
        &self,
        workspace_id: Uuid,
        project_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .add_project_to_workspace(workspace_id, project_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Workspace,
                CrudAction::Linked,
                workspace_id.to_string(),
            )
            .with_payload(serde_json::json!({"project_id": project_id.to_string()})),
        );
        Ok(())
    }

    /// Remove a project from a workspace and emit event
    pub async fn remove_project_from_workspace(
        &self,
        workspace_id: Uuid,
        project_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .remove_project_from_workspace(workspace_id, project_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Workspace,
                CrudAction::Unlinked,
                workspace_id.to_string(),
            )
            .with_payload(serde_json::json!({"project_id": project_id.to_string()})),
        );
        Ok(())
    }

    // --- Workspace Milestones ---

    /// Create a workspace milestone and emit event
    pub async fn create_workspace_milestone(
        &self,
        milestone: &WorkspaceMilestoneNode,
    ) -> Result<()> {
        self.neo4j().create_workspace_milestone(milestone).await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::WorkspaceMilestone,
                CrudAction::Created,
                milestone.id.to_string(),
            )
            .with_payload(serde_json::json!({"title": &milestone.title})),
        );
        Ok(())
    }

    /// Update a workspace milestone and emit event
    pub async fn update_workspace_milestone(
        &self,
        id: Uuid,
        title: Option<String>,
        description: Option<String>,
        status: Option<MilestoneStatus>,
        target_date: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<bool> {
        let found = self
            .neo4j()
            .update_workspace_milestone(id, title, description, status, target_date)
            .await?;
        // No phantom "Updated" event for an id that matched nothing.
        if found {
            self.emit(CrudEvent::new(
                EventEntityType::WorkspaceMilestone,
                CrudAction::Updated,
                id.to_string(),
            ));
        }
        Ok(found)
    }

    /// Delete a workspace milestone and emit event
    pub async fn delete_workspace_milestone(&self, id: Uuid) -> Result<()> {
        self.neo4j().delete_workspace_milestone(id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::WorkspaceMilestone,
            CrudAction::Deleted,
            id.to_string(),
        ));
        Ok(())
    }

    /// Add a task to a workspace milestone and emit event
    pub async fn add_task_to_workspace_milestone(
        &self,
        milestone_id: Uuid,
        task_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .add_task_to_workspace_milestone(milestone_id, task_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::WorkspaceMilestone,
                CrudAction::Linked,
                milestone_id.to_string(),
            )
            .with_payload(serde_json::json!({"task_id": task_id.to_string()})),
        );
        Ok(())
    }

    /// Link a plan to a workspace milestone and emit event
    pub async fn link_plan_to_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .link_plan_to_workspace_milestone(plan_id, milestone_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::WorkspaceMilestone,
                CrudAction::Linked,
                milestone_id.to_string(),
            )
            .with_payload(serde_json::json!({"plan_id": plan_id.to_string()})),
        );
        Ok(())
    }

    /// Unlink a plan from a workspace milestone and emit event
    pub async fn unlink_plan_from_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .unlink_plan_from_workspace_milestone(plan_id, milestone_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::WorkspaceMilestone,
                CrudAction::Unlinked,
                milestone_id.to_string(),
            )
            .with_payload(serde_json::json!({"plan_id": plan_id.to_string()})),
        );
        Ok(())
    }

    // --- Resources ---

    /// Create a resource and emit event
    pub async fn create_resource(&self, resource: &ResourceNode) -> Result<()> {
        self.neo4j().create_resource(resource).await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Resource,
                CrudAction::Created,
                resource.id.to_string(),
            )
            .with_payload(serde_json::json!({"name": &resource.name})),
        );
        Ok(())
    }

    /// Update a resource and emit event
    pub async fn update_resource(
        &self,
        id: Uuid,
        name: Option<String>,
        file_path: Option<String>,
        url: Option<String>,
        version: Option<String>,
        description: Option<String>,
    ) -> Result<bool> {
        let found = self
            .neo4j()
            .update_resource(id, name, file_path, url, version, description)
            .await?;
        // No phantom "Updated" event for an id that matched nothing.
        if found {
            self.emit(CrudEvent::new(
                EventEntityType::Resource,
                CrudAction::Updated,
                id.to_string(),
            ));
        }
        Ok(found)
    }

    /// Delete a resource and emit event
    pub async fn delete_resource(&self, id: Uuid) -> Result<()> {
        self.neo4j().delete_resource(id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Resource,
            CrudAction::Deleted,
            id.to_string(),
        ));
        Ok(())
    }

    /// Link a project to a resource (implements) and emit event
    pub async fn link_project_implements_resource(
        &self,
        project_id: Uuid,
        resource_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .link_project_implements_resource(project_id, resource_id)
            .await?;
        self.emit(
            CrudEvent::new(EventEntityType::Resource, CrudAction::Linked, resource_id.to_string())
                .with_payload(serde_json::json!({"project_id": project_id.to_string(), "link_type": "implements"})),
        );
        Ok(())
    }

    /// Link a project to a resource (uses) and emit event
    pub async fn link_project_uses_resource(
        &self,
        project_id: Uuid,
        resource_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .link_project_uses_resource(project_id, resource_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Resource,
                CrudAction::Linked,
                resource_id.to_string(),
            )
            .with_payload(
                serde_json::json!({"project_id": project_id.to_string(), "link_type": "uses"}),
            ),
        );
        Ok(())
    }

    // --- Components ---

    /// Create a component and emit event
    pub async fn create_component(&self, component: &ComponentNode) -> Result<()> {
        self.neo4j().create_component(component).await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Component,
                CrudAction::Created,
                component.id.to_string(),
            )
            .with_payload(serde_json::json!({"name": &component.name})),
        );
        Ok(())
    }

    /// Update a component and emit event
    /// Returns `false` when no component has this id.
    pub async fn update_component(&self, id: Uuid, patch: ComponentUpdate) -> Result<bool> {
        let found = self.neo4j().update_component(id, patch).await?;
        // No phantom "Updated" event for an id that matched nothing.
        if found {
            self.emit(CrudEvent::new(
                EventEntityType::Component,
                CrudAction::Updated,
                id.to_string(),
            ));
        }
        Ok(found)
    }

    /// Delete a component and emit event
    pub async fn delete_component(&self, id: Uuid) -> Result<()> {
        self.neo4j().delete_component(id).await?;
        self.emit(CrudEvent::new(
            EventEntityType::Component,
            CrudAction::Deleted,
            id.to_string(),
        ));
        Ok(())
    }

    /// Add a component dependency and emit event
    pub async fn add_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
        protocol: Option<String>,
        required: bool,
    ) -> Result<()> {
        self.neo4j()
            .add_component_dependency(component_id, depends_on_id, protocol, required)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Component,
                CrudAction::Linked,
                component_id.to_string(),
            )
            .with_payload(serde_json::json!({"depends_on": depends_on_id.to_string()})),
        );
        Ok(())
    }

    /// Remove a component dependency and emit event
    pub async fn remove_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .remove_component_dependency(component_id, depends_on_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Component,
                CrudAction::Unlinked,
                component_id.to_string(),
            )
            .with_payload(serde_json::json!({"depends_on": depends_on_id.to_string()})),
        );
        Ok(())
    }

    /// Map a component to a project and emit event
    pub async fn map_component_to_project(
        &self,
        component_id: Uuid,
        project_id: Uuid,
    ) -> Result<()> {
        self.neo4j()
            .map_component_to_project(component_id, project_id)
            .await?;
        self.emit(
            CrudEvent::new(
                EventEntityType::Component,
                CrudAction::Linked,
                component_id.to_string(),
            )
            .with_payload(serde_json::json!({"project_id": project_id.to_string()})),
        );
        Ok(())
    }
}

/// Result of backfilling TOUCHES relations from git history
#[derive(Debug, Clone, serde::Serialize)]
pub struct BackfillResult {
    pub commits_parsed: u64,
    pub commits_backfilled: u64,
    pub touches_created: u64,
    pub elapsed_ms: u64,
}

/// A commit with its touched files (parsed from git log)
#[derive(Debug, Clone)]
pub struct GitCommitFiles {
    pub hash: String,
    pub message: String,
    pub author: String,
    pub timestamp: chrono::DateTime<chrono::Utc>,
    pub files: Vec<GitFileChange>,
}

/// A file changed in a git commit (from --numstat output).
#[derive(Debug, Clone)]
pub struct GitFileChange {
    pub path: String,
    pub additions: Option<i64>,
    pub deletions: Option<i64>,
}

// ── Pipeline functions ──────────────────────────────────────────────
// 3-phase sync pipeline: scan → read → parse

/// Initialize the rayon global thread pool for parallel parsing.
///
/// Limits threads to `min(8, num_cpus - 1)` to leave one core for
/// the OS/tokio and avoid diminishing returns past 8 parser threads.
///
/// This is idempotent — calling it when the pool is already initialized
/// is a no-op (rayon logs a warning but doesn't panic).
pub fn init_rayon_pool() {
    let num_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let max_threads = num_cpus.saturating_sub(1).clamp(1, 8);

    match rayon::ThreadPoolBuilder::new()
        .num_threads(max_threads)
        .thread_name(|idx| format!("po-parse-{}", idx))
        .build_global()
    {
        Ok(()) => {
            tracing::info!(
                "rayon pool initialized: {} threads (cpus: {})",
                max_threads,
                num_cpus
            );
        }
        Err(_) => {
            // Already initialized — that's fine
        }
    }
}

/// Phase 1: Scan a directory and return all eligible files.
///
/// Walks the directory tree, applies gitignore-like filtering via
/// [`super::should_ignore_path`], and detects language from extension.
/// Returns only files whose extension maps to a [`SupportedLanguage`].
///
/// This is a pure I/O-free metadata scan — no file content is loaded.
pub fn scan_files(root: &Path) -> Vec<FileEntry> {
    use crate::parser::SupportedLanguage;

    let start = std::time::Instant::now();
    let mut entries = Vec::new();
    // The real root is resolved ONCE, and asked only about the LINKS the walk
    // meets: a plain entry under a directory already inside the root cannot
    // leave it, so 33 000 files cost 33 000 `realpath` only if each is a link.
    // A link that points outside the repository is pruned with its subtree —
    // the name-based list below cannot see it, and `follow_links(true)` would
    // happily walk through it. Measured rule, not a list of names.
    let real_root = crate::neo4j::file_uid::RealRoot::new(root);

    for entry in WalkDir::new(root)
        .follow_links(true)
        .into_iter()
        .filter_entry(|e| {
            if !e.path_is_symlink() || real_root.contains(e.path()) {
                true
            } else {
                tracing::debug!(path = %e.path().display(), "scan_files: link outside the project's real root");
                false
            }
        })
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
    {
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();

        // Only keep files whose extension maps to a supported language
        let language = match SupportedLanguage::from_extension(ext) {
            Some(lang) => lang,
            None => continue,
        };

        // Skip ignored directories (shared constant with watcher.rs)
        let path_str = path.to_string_lossy();
        if super::should_ignore_path(&path_str) {
            continue;
        }

        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let normalized = normalize_path(&path_str);

        entries.push(FileEntry {
            path: normalized,
            size,
            language,
        });
    }

    let elapsed = start.elapsed();
    tracing::info!(
        "scan_files: found {} eligible files in {:?}",
        entries.len(),
        elapsed
    );

    entries
}

/// Default byte budget per chunk: 20 MB.
///
/// Files are grouped so that each chunk's total size does not exceed this limit.
/// This controls peak memory usage during parsing: only one chunk's ASTs
/// are in memory at a time. Inspired by GitGenius `CHUNK_BYTE_BUDGET`.
/// Model of the feature-graph one-shot call when `FEATURE_GRAPH_MODEL` is unset
/// and the decider names none.
const DEFAULT_FEATURE_GRAPH_MODEL: &str = "claude-sonnet-4-6";

pub const CHUNK_BYTE_BUDGET: u64 = 20 * 1024 * 1024;

/// Group files into chunks that fit within a byte budget.
///
/// Each chunk's total file size is ≤ `budget`. Files larger than the budget
/// are placed in their own single-file chunk.
///
/// Files are consumed in order — no sorting is performed.
pub fn chunk_by_size(files: Vec<FileContent>, budget: u64) -> Vec<Vec<FileContent>> {
    if files.is_empty() {
        return vec![];
    }

    let mut chunks: Vec<Vec<FileContent>> = Vec::new();
    let mut current_chunk: Vec<FileContent> = Vec::new();
    let mut current_size: u64 = 0;

    for file in files {
        let file_size = file.size.max(file.content.len() as u64);

        // Oversized file → always gets its own chunk
        if file_size > budget {
            // Flush current chunk first
            if !current_chunk.is_empty() {
                chunks.push(std::mem::take(&mut current_chunk));
                current_size = 0;
            }
            chunks.push(vec![file]);
            continue;
        }

        // Would exceed budget → start a new chunk
        if current_size + file_size > budget && !current_chunk.is_empty() {
            chunks.push(std::mem::take(&mut current_chunk));
            current_size = 0;
        }

        current_size += file_size;
        current_chunk.push(file);
    }

    // Don't forget the last chunk
    if !current_chunk.is_empty() {
        chunks.push(current_chunk);
    }

    chunks
}

/// Phase 3: Parse files with tree-sitter, using chunked + parallel processing.
///
/// Files are grouped into chunks of [`CHUNK_BYTE_BUDGET`] bytes to limit
/// peak memory usage. Within each chunk, files are parsed in parallel using
/// rayon's thread pool. Each rayon thread gets its own `CodeParser` via
/// `thread_local!` (tree-sitter `Parser` is not `Send`).
///
/// An optional [`AstCache`] is consulted before parsing: cache hits skip
/// the tree-sitter step entirely. Cache misses are parsed via rayon and
/// then inserted into the cache.
///
/// The `_parser` parameter is kept for API compatibility but is NOT used —
/// parallel parsing creates thread-local parsers instead.
///
/// Returns only successfully parsed files.
pub async fn parse_files(
    files: Vec<FileContent>,
    _parser: &Arc<RwLock<CodeParser>>,
) -> Vec<ParsedFile> {
    parse_files_with_cache(files, None).await
}

/// Parse files with optional AST cache.
///
/// See [`parse_files`] for details. When `cache` is provided, files whose
/// `(path, hash)` pair is in the cache are returned immediately without
/// re-parsing.
pub async fn parse_files_with_cache(
    files: Vec<FileContent>,
    mut cache: Option<&mut crate::parser::ast_cache::AstCache>,
) -> Vec<ParsedFile> {
    let start = std::time::Instant::now();
    let total_files = files.len();
    let total_bytes: u64 = files
        .iter()
        .map(|f| f.size.max(f.content.len() as u64))
        .sum();

    // ── Cache lookup (single-threaded, before rayon) ───────────
    let mut cached_results: Vec<ParsedFile> = Vec::new();
    let to_parse: Vec<FileContent> = if let Some(c) = &mut cache {
        let mut needs_parse = Vec::new();
        for file in files {
            if let Some(cached) = c.get(&file.path, &file.hash) {
                cached_results.push(cached.clone());
            } else {
                needs_parse.push(file);
            }
        }
        needs_parse
    } else {
        files
    };

    let cache_hits = cached_results.len();

    // ── Capture original FileContent hashes for cache population ──
    // We use FileContent.hash (from read_files) as the cache key, not
    // ParsedFile.hash (recomputed by parse_file). In production they are
    // identical (both SHA-256 of the same content), but keeping the key
    // source consistent avoids subtle mismatches.
    let file_hashes: std::collections::HashMap<String, String> = to_parse
        .iter()
        .map(|f| (f.path.clone(), f.hash.clone()))
        .collect();

    // ── Chunk + parallel parse for cache misses ────────────────
    let chunks = chunk_by_size(to_parse, CHUNK_BYTE_BUDGET);
    let num_chunks = chunks.len();

    let (newly_parsed, parse_errors) = if chunks.is_empty() {
        (Vec::new(), 0)
    } else {
        tokio::task::spawn_blocking(move || {
            use rayon::prelude::*;
            use std::cell::RefCell;

            thread_local! {
                static TL_PARSER: RefCell<Option<CodeParser>> = const { RefCell::new(None) };
            }

            let mut all_parsed = Vec::new();
            let mut total_errors = 0usize;

            for (chunk_idx, chunk) in chunks.into_iter().enumerate() {
                let chunk_files = chunk.len();
                let chunk_bytes: u64 = chunk
                    .iter()
                    .map(|f| f.size.max(f.content.len() as u64))
                    .sum();

                let chunk_results: Vec<Option<ParsedFile>> = chunk
                    .par_iter()
                    .map(|file| {
                        TL_PARSER.with(|p| {
                            let mut p = p.borrow_mut();
                            if p.is_none() {
                                *p = CodeParser::new().ok();
                            }
                            let parser = p.as_mut()?;
                            let file_path = std::path::Path::new(&file.path);
                            match parser.parse_file(file_path, &file.content) {
                                Ok(pf) => Some(pf),
                                Err(e) => {
                                    tracing::warn!(
                                        "parse_files: failed to parse {}: {}",
                                        file.path,
                                        e
                                    );
                                    None
                                }
                            }
                        })
                    })
                    .collect();

                let chunk_errors = chunk_results.iter().filter(|r| r.is_none()).count();
                total_errors += chunk_errors;
                all_parsed.extend(chunk_results.into_iter().flatten());

                tracing::info!(
                    "parse_files: chunk {}/{}: {} files ({} errors), {:.1} MB",
                    chunk_idx + 1,
                    num_chunks,
                    chunk_files,
                    chunk_errors,
                    chunk_bytes as f64 / (1024.0 * 1024.0),
                );
            }

            (all_parsed, total_errors)
        })
        .await
        .unwrap_or_else(|e| {
            tracing::error!("parse_files: spawn_blocking panicked: {}", e);
            (Vec::new(), total_files)
        })
    };

    // ── Populate cache with newly parsed files ─────────────────
    // Use the original FileContent hash as the cache key so that lookups
    // (which also use FileContent.hash) will match on subsequent calls.
    if let Some(c) = cache {
        for parsed in &newly_parsed {
            let hash = file_hashes.get(&parsed.path).unwrap_or(&parsed.hash);
            c.set(&parsed.path, hash, parsed.clone());
        }
    }

    // ── Merge cached + newly parsed ────────────────────────────
    let mut all_parsed = cached_results;
    all_parsed.extend(newly_parsed);

    let elapsed = start.elapsed();
    tracing::info!(
        "parse_files: {} total ({} cached, {} parsed, {} errors, {:.1} MB, {} chunks) in {:?}",
        all_parsed.len(),
        cache_hits,
        all_parsed.len() - cache_hits,
        parse_errors,
        total_bytes as f64 / (1024.0 * 1024.0),
        num_chunks,
        elapsed
    );

    all_parsed
}

/// Phase 2: Read file contents from disk.
///
/// Loads each file's content and computes a SHA-256 hash.
/// Files that fail to read (permission errors, etc.) are logged and skipped.
///
/// Returns only successfully read files.
pub async fn read_files(entries: Vec<FileEntry>) -> Vec<FileContent> {
    use sha2::{Digest, Sha256};

    let start = std::time::Instant::now();
    let mut files = Vec::with_capacity(entries.len());
    let mut read_errors = 0usize;

    for entry in entries {
        match tokio::fs::read_to_string(&entry.path).await {
            Ok(content) => {
                let mut hasher = Sha256::new();
                hasher.update(content.as_bytes());
                let hash = hex::encode(hasher.finalize());

                files.push(FileContent {
                    path: entry.path,
                    content,
                    size: entry.size,
                    language: entry.language,
                    hash,
                });
            }
            Err(e) => {
                tracing::warn!("read_files: failed to read {}: {}", entry.path, e);
                read_errors += 1;
            }
        }
    }

    let elapsed = start.elapsed();
    tracing::info!(
        "read_files: loaded {} files ({} errors) in {:?}",
        files.len(),
        read_errors,
        elapsed
    );

    files
}

// ── Pipeline types ──────────────────────────────────────────────────
// Used by the 3-phase sync pipeline: scan → read → parse

/// A file discovered during the scan phase.
///
/// Contains only metadata — no content loaded yet.
#[derive(Debug, Clone)]
pub struct FileEntry {
    /// Normalized absolute path
    pub path: String,
    /// File size in bytes
    pub size: u64,
    /// Detected language from extension
    pub language: crate::parser::SupportedLanguage,
}

/// A file whose content has been loaded from disk (read phase).
#[derive(Debug, Clone)]
pub struct FileContent {
    /// Normalized absolute path
    pub path: String,
    /// Raw source content
    pub content: String,
    /// File size in bytes
    pub size: u64,
    /// Detected language
    pub language: crate::parser::SupportedLanguage,
    /// SHA-256 hash of content
    pub hash: String,
}

/// Result of a sync operation
#[derive(Debug, Default)]
pub struct SyncResult {
    pub files_synced: usize,
    pub files_skipped: usize,
    pub files_deleted: usize,
    pub symbols_deleted: usize,
    pub errors: usize,
}

#[cfg(test)]
mod tests {

    /// A stale cleanup refused BY NAME by the backend (obrain: a quarantined path the
    /// project contains blocks the cleanup of the whole project) is logged as an ERROR;
    /// any other failure stays the warning it always was.
    #[cfg(feature = "obrain-backend")]
    #[test]
    fn a_cleanup_refused_by_obrain_is_logged_as_an_error() {
        #[derive(Clone, Default)]
        struct Sink(Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Sink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Sink {
            type Writer = Sink;
            fn make_writer(&'a self) -> Self::Writer {
                self.clone()
            }
        }
        let sink = Sink::default();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(sink.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            tracing::callsite::rebuild_interest_cache();
            let refus = anyhow::Error::new(crate::obrain::NonPorte(
                "CodeStore::delete_stale_files (quarantaine)",
            ))
            .context("un chemin en quarantaine");
            journaliser_echec_du_nettoyage(&refus);
            journaliser_echec_du_nettoyage(&anyhow::anyhow!("panne passagère"));
        });
        let logs = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
        let ligne = |motif: &str| {
            logs.lines()
                .find(|l| l.contains(motif))
                .unwrap_or_else(|| panic!("no log line with {motif}: {logs}"))
                .to_string()
        };
        assert!(
            ligne("delete_stale_files (quarantaine)").contains("ERROR"),
            "{logs}"
        );
        assert!(ligne("panne passagère").contains("WARN"), "{logs}");
    }
    use super::*;
    use crate::events::{CrudAction, EntityType as EventEntityType, EventBus, HybridEmitter};
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::parser::FunctionCall;
    use crate::test_helpers::*;

    /// Helper: create an Orchestrator with HybridEmitter, return (orchestrator, receiver)
    async fn orch_with_bus() -> (Orchestrator, tokio::sync::broadcast::Receiver<CrudEvent>) {
        let state = mock_app_state();
        let bus = Arc::new(EventBus::default());
        let hybrid = Arc::new(HybridEmitter::new(bus));
        let rx = hybrid.subscribe();
        let orch = Orchestrator::with_event_bus(state, hybrid).await.unwrap();
        (orch, rx)
    }

    // ── constructors ─────────────────────────────────────────────────

    #[tokio::test]
    async fn test_new_has_no_event_bus() {
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        assert!(orch.event_bus().is_none());
    }

    #[tokio::test]
    async fn test_with_event_bus_has_bus() {
        let (orch, _rx) = orch_with_bus().await;
        assert!(orch.event_bus().is_some());
    }

    #[tokio::test]
    async fn test_accessors() {
        let (orch, _rx) = orch_with_bus().await;
        let _ = orch.plan_manager();
        let _ = orch.context_builder();
        let _ = orch.neo4j();
        let _ = orch.note_manager();
        let _ = orch.note_lifecycle();
    }

    // ── Projects ─────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_project_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let project = test_project();
        orch.create_project(&project).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Project);
        assert_eq!(ev.action, CrudAction::Created);
        assert_eq!(ev.entity_id, project.id.to_string());
    }

    #[tokio::test]
    async fn test_update_project_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();
        orch.update_project(project.id, Some("new-name".into()), None, None, None)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_delete_project_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();
        orch.delete_project(project.id).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_delete_project_emits_slug_in_payload() {
        let (orch, mut rx) = orch_with_bus().await;
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();
        orch.delete_project(project.id).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
        // Verify slug is included in event payload
        let slug = ev
            .payload
            .get("slug")
            .and_then(|v| v.as_str())
            .expect("event payload should contain slug");
        assert_eq!(slug, project.slug);
    }

    #[tokio::test]
    async fn test_delete_project_cleans_meilisearch() {
        use crate::meilisearch::indexes::CodeDocument;

        let orch = Orchestrator::new(mock_app_state()).await.unwrap();

        // Seed a project + code documents
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();

        // Add some code documents to MeiliSearch for this project
        orch.meili()
            .index_code(&CodeDocument {
                id: "file1".to_string(),
                path: "/tmp/test/main.rs".to_string(),
                language: "rust".to_string(),
                symbols: vec!["main".to_string()],
                docstrings: String::new(),
                signatures: vec!["fn main()".to_string()],
                imports: vec![],
                project_id: project.id.to_string(),
                project_slug: project.slug.clone(),
            })
            .await
            .unwrap();

        let stats = orch.meili().get_code_stats().await.unwrap();
        assert_eq!(stats.total_documents, 1);

        // Delete project
        orch.delete_project(project.id).await.unwrap();

        // Verify MeiliSearch was cleaned up
        let stats = orch.meili().get_code_stats().await.unwrap();
        assert_eq!(
            stats.total_documents, 0,
            "MeiliSearch code documents should be deleted on project removal"
        );
    }

    #[tokio::test]
    async fn test_delete_project_removes_project_from_neo4j() {
        let (orch, _rx) = orch_with_bus().await;
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();

        // Verify project exists
        let found = orch.neo4j().get_project(project.id).await.unwrap();
        assert!(found.is_some());

        orch.delete_project(project.id).await.unwrap();

        // Verify project is gone
        let found = orch.neo4j().get_project(project.id).await.unwrap();
        assert!(found.is_none(), "Project should be deleted from Neo4j");
    }

    #[tokio::test]
    async fn test_delete_project_fails_if_not_found() {
        let (orch, _rx) = orch_with_bus().await;
        let result = orch.delete_project(Uuid::new_v4()).await;
        assert!(
            result.is_err(),
            "delete_project should fail if project doesn't exist"
        );
    }

    #[tokio::test]
    async fn test_delete_project_cascades_plans_tasks_steps() {
        let (orch, _rx) = orch_with_bus().await;
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();

        // Create plan → task → step
        let plan = test_plan_for_project(project.id);
        orch.neo4j().create_plan(&plan).await.unwrap();
        orch.neo4j()
            .link_plan_to_project(plan.id, project.id)
            .await
            .unwrap();

        let task = test_task();
        orch.neo4j().create_task(plan.id, &task).await.unwrap();

        let step = test_step(0, "Do something");
        orch.neo4j().create_step(task.id, &step).await.unwrap();

        // Verify they exist
        let steps = orch.neo4j().get_task_steps(task.id).await.unwrap();
        assert_eq!(steps.len(), 1);

        // Delete project
        orch.delete_project(project.id).await.unwrap();

        // Verify cascade — steps should be gone
        let steps = orch.neo4j().get_task_steps(task.id).await.unwrap();
        assert_eq!(steps.len(), 0, "Steps should be cascade-deleted");
    }

    #[tokio::test]
    async fn test_delete_project_cascades_milestones_releases() {
        let (orch, _rx) = orch_with_bus().await;
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();

        let milestone = test_milestone(project.id, "v1.0 Milestone");
        orch.neo4j().create_milestone(&milestone).await.unwrap();

        let release = test_release(project.id, "1.0.0");
        orch.neo4j().create_release(&release).await.unwrap();

        // Verify they exist
        let milestones = orch
            .neo4j()
            .list_project_milestones(project.id)
            .await
            .unwrap();
        assert_eq!(milestones.len(), 1);
        let releases = orch
            .neo4j()
            .list_project_releases(project.id)
            .await
            .unwrap();
        assert_eq!(releases.len(), 1);

        // Delete project
        orch.delete_project(project.id).await.unwrap();

        // Verify cascade
        let milestones = orch
            .neo4j()
            .list_project_milestones(project.id)
            .await
            .unwrap();
        assert_eq!(milestones.len(), 0, "Milestones should be cascade-deleted");
        let releases = orch
            .neo4j()
            .list_project_releases(project.id)
            .await
            .unwrap();
        assert_eq!(releases.len(), 0, "Releases should be cascade-deleted");
    }

    // ── Plan link/unlink ─────────────────────────────────────────────

    #[tokio::test]
    async fn test_link_plan_to_project_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let plan_id = Uuid::new_v4();
        let project_id = Uuid::new_v4();
        orch.link_plan_to_project(plan_id, project_id)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Plan);
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_unlink_plan_from_project_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.unlink_plan_from_project(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Unlinked);
    }

    // ── Task dependencies ────────────────────────────────────────────

    #[tokio::test]
    async fn test_add_task_dependency_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let t1 = Uuid::new_v4();
        let t2 = Uuid::new_v4();
        orch.add_task_dependency(t1, t2).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Task);
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_remove_task_dependency_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.remove_task_dependency(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Unlinked);
    }

    // ── Steps / Decisions / Constraints ──────────────────────────────

    #[tokio::test]
    async fn test_delete_step_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let id = Uuid::new_v4();
        orch.delete_step(id).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Step);
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_update_decision_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let id = Uuid::new_v4();
        orch.update_decision(id, Some("desc".into()), None, None, None)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Decision);
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_delete_decision_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_decision(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_update_constraint_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.update_constraint(Uuid::new_v4(), Some("desc".into()), None, None)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Constraint);
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_delete_constraint_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_constraint(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    // ── Commits ──────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_commit_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let commit = test_commit("abc123", "feat: test");
        orch.create_commit(&commit).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Commit);
        assert_eq!(ev.action, CrudAction::Created);
        assert_eq!(ev.entity_id, "abc123");
    }

    #[tokio::test]
    async fn test_link_commit_to_task_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.link_commit_to_task("abc", Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_link_commit_to_plan_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.link_commit_to_plan("abc", Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    // ── Releases ─────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_release_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let project = crate::test_helpers::test_project();
        orch.neo4j().create_project(&project).await.unwrap();
        let release = test_release(project.id, "1.0.0");
        orch.create_release(&release).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Release);
        assert_eq!(ev.action, CrudAction::Created);
        assert!(ev.project_id.is_some());
    }

    #[tokio::test]
    async fn test_update_release_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.update_release(Uuid::new_v4(), None, None, None, None, None)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_delete_release_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_release(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_add_task_to_release_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.add_task_to_release(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_add_commit_to_release_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.add_commit_to_release(Uuid::new_v4(), "abc123")
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    // ── Milestones ───────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let project = test_project();
        orch.neo4j().create_project(&project).await.unwrap();
        let ms = test_milestone(project.id, "v1 launch");
        orch.create_milestone(&ms).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Milestone);
        assert_eq!(ev.action, CrudAction::Created);
    }

    #[tokio::test]
    async fn test_update_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.update_milestone(Uuid::new_v4(), None, None, None, None, None)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_delete_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_milestone(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_add_task_to_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.add_task_to_milestone(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_link_plan_to_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.link_plan_to_milestone(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
        assert_eq!(ev.entity_type, EventEntityType::Milestone);
    }

    #[tokio::test]
    async fn test_unlink_plan_from_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.unlink_plan_from_milestone(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Unlinked);
        assert_eq!(ev.entity_type, EventEntityType::Milestone);
    }

    // ── Workspaces ───────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_workspace_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let ws = test_workspace();
        orch.create_workspace(&ws).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Workspace);
        assert_eq!(ev.action, CrudAction::Created);
    }

    #[tokio::test]
    async fn test_update_workspace_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let ws = test_workspace();
        orch.neo4j().create_workspace(&ws).await.unwrap();
        orch.update_workspace(ws.id, Some("new".into()), None, None, None)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_delete_workspace_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_workspace(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_add_project_to_workspace_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.add_project_to_workspace(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_remove_project_from_workspace_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.remove_project_from_workspace(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Unlinked);
    }

    // ── Workspace Milestones ─────────────────────────────────────────

    #[tokio::test]
    async fn test_create_workspace_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let ms = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            title: "Cross-project milestone".into(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: chrono::Utc::now(),
            tags: vec![],
        };
        orch.create_workspace_milestone(&ms).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::WorkspaceMilestone);
        assert_eq!(ev.action, CrudAction::Created);
    }

    #[tokio::test]
    async fn test_update_workspace_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let ms = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            title: "m".into(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: chrono::Utc::now(),
            tags: vec![],
        };
        orch.create_workspace_milestone(&ms).await.unwrap();
        let _created = rx.try_recv().unwrap();
        let found = orch
            .update_workspace_milestone(ms.id, Some("t".into()), None, None, None)
            .await
            .unwrap();
        assert!(found);
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_update_workspace_milestone_unknown_id_no_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let found = orch
            .update_workspace_milestone(Uuid::new_v4(), Some("t".into()), None, None, None)
            .await
            .unwrap();
        assert!(!found, "unknown id must be reported, not silently accepted");
        assert!(rx.try_recv().is_err(), "no phantom Updated event");
    }

    #[tokio::test]
    async fn test_delete_workspace_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_workspace_milestone(Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_add_task_to_workspace_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.add_task_to_workspace_milestone(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_link_plan_to_workspace_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.link_plan_to_workspace_milestone(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
        assert_eq!(ev.entity_type, EventEntityType::WorkspaceMilestone);
    }

    #[tokio::test]
    async fn test_unlink_plan_from_workspace_milestone_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.unlink_plan_from_workspace_milestone(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Unlinked);
        assert_eq!(ev.entity_type, EventEntityType::WorkspaceMilestone);
    }

    // ── Resources ────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_resource_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let res = ResourceNode {
            id: Uuid::new_v4(),
            workspace_id: Some(Uuid::new_v4()),
            project_id: None,
            name: "API spec".into(),
            resource_type: ResourceType::ApiContract,
            file_path: "api.yaml".into(),
            url: None,
            format: Some("openapi".into()),
            version: Some("1.0".into()),
            description: None,
            created_at: chrono::Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({}),
        };
        orch.create_resource(&res).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Resource);
        assert_eq!(ev.action, CrudAction::Created);
    }

    #[tokio::test]
    async fn test_update_resource_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let res = ResourceNode {
            id: Uuid::new_v4(),
            workspace_id: Some(Uuid::new_v4()),
            project_id: None,
            name: "API spec".into(),
            resource_type: ResourceType::ApiContract,
            file_path: "api.yaml".into(),
            url: None,
            format: None,
            version: None,
            description: None,
            created_at: chrono::Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({}),
        };
        orch.create_resource(&res).await.unwrap();
        let _created = rx.try_recv().unwrap();
        let found = orch
            .update_resource(res.id, Some("n".into()), None, None, None, None)
            .await
            .unwrap();
        assert!(found);
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Updated);
    }

    #[tokio::test]
    async fn test_update_resource_unknown_id_no_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let found = orch
            .update_resource(Uuid::new_v4(), Some("n".into()), None, None, None, None)
            .await
            .unwrap();
        assert!(!found, "unknown id must be reported, not silently accepted");
        assert!(rx.try_recv().is_err(), "no phantom Updated event");
    }

    #[tokio::test]
    async fn test_delete_resource_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_resource(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_link_project_implements_resource_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.link_project_implements_resource(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
        assert!(!ev.payload.is_null());
    }

    #[tokio::test]
    async fn test_link_project_uses_resource_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.link_project_uses_resource(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    // ── Components ───────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_component_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let comp = ComponentNode {
            id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            name: "api-gateway".into(),
            component_type: ComponentType::Gateway,
            description: None,
            runtime: None,
            config: serde_json::json!({}),
            created_at: chrono::Utc::now(),
            tags: vec![],
        };
        orch.create_component(&comp).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Component);
        assert_eq!(ev.action, CrudAction::Created);
    }

    #[tokio::test]
    async fn test_update_component_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        // The component must exist: an unknown id emits nothing (see below).
        let comp = ComponentNode {
            id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            name: "c".into(),
            component_type: ComponentType::Service,
            description: None,
            runtime: None,
            config: serde_json::json!({}),
            created_at: chrono::Utc::now(),
            tags: vec![],
        };
        orch.create_component(&comp).await.unwrap();
        while rx.try_recv().is_ok() {} // drain the Created event
        orch.update_component(
            comp.id,
            ComponentUpdate {
                name: Some("n".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Updated);
    }

    /// `component_type` used to be absent from the update path: the request struct
    /// had no such field, so the API answered 204 No Content while changing nothing
    /// and a mistyped component stayed mistyped forever. The event-emission test
    /// above passes either way, so it cannot guard this — assert the write lands.
    #[tokio::test]
    async fn test_update_component_persists_component_type() {
        let (orch, _rx) = orch_with_bus().await;
        let comp = ComponentNode {
            id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            name: "PO Frontend".into(),
            component_type: ComponentType::Service,
            description: None,
            runtime: None,
            config: serde_json::json!({}),
            created_at: chrono::Utc::now(),
            tags: vec![],
        };
        orch.create_component(&comp).await.unwrap();

        orch.update_component(
            comp.id,
            ComponentUpdate {
                component_type: Some(ComponentType::Frontend),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let stored = orch.neo4j().get_component(comp.id).await.unwrap().unwrap();
        assert_eq!(
            stored.component_type,
            ComponentType::Frontend,
            "component_type must be writable — a frontend stuck as Service never reaches tier 0 in the architecture view"
        );
    }

    #[tokio::test]
    async fn test_update_component_unknown_id_no_event() {
        let (orch, mut rx) = orch_with_bus().await;
        let found = orch
            .update_component(
                Uuid::new_v4(),
                ComponentUpdate {
                    name: Some("n".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!found, "unknown id must be reported, not silently accepted");
        assert!(rx.try_recv().is_err(), "no phantom Updated event");
    }

    #[tokio::test]
    async fn test_delete_component_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.delete_component(Uuid::new_v4()).await.unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Deleted);
    }

    #[tokio::test]
    async fn test_add_component_dependency_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.add_component_dependency(Uuid::new_v4(), Uuid::new_v4(), Some("grpc".into()), true)
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    #[tokio::test]
    async fn test_remove_component_dependency_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.remove_component_dependency(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Unlinked);
    }

    #[tokio::test]
    async fn test_map_component_to_project_emits_event() {
        let (orch, mut rx) = orch_with_bus().await;
        orch.map_component_to_project(Uuid::new_v4(), Uuid::new_v4())
            .await
            .unwrap();
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.action, CrudAction::Linked);
    }

    // ── emit without bus (no-op, no panic) ───────────────────────────

    #[tokio::test]
    async fn test_wrapper_without_bus_does_not_panic() {
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let project = test_project();
        // Should succeed silently even without event bus
        orch.create_project(&project).await.unwrap();
        orch.delete_project(project.id).await.unwrap();
    }

    // ── with_event_emitter ──────────────────────────────────────────

    #[tokio::test]
    async fn test_with_event_emitter_has_no_event_bus() {
        // with_event_emitter should NOT set the event_bus field (only event_emitter)
        let state = mock_app_state();
        let bus = Arc::new(EventBus::default());
        let emitter: Arc<dyn EventEmitter> = bus;
        let orch = Orchestrator::with_event_emitter(state, emitter)
            .await
            .unwrap();
        // event_bus is None (only set by with_event_bus for WS subscribe)
        assert!(orch.event_bus().is_none());
    }

    #[tokio::test]
    async fn test_with_event_emitter_emits_events() {
        use std::sync::Mutex;

        struct RecordingEmitter(Mutex<Vec<CrudEvent>>);
        impl EventEmitter for RecordingEmitter {
            fn emit(&self, event: CrudEvent) {
                self.0.lock().unwrap().push(event);
            }
        }

        let emitter = Arc::new(RecordingEmitter(Mutex::new(Vec::new())));
        let state = mock_app_state();
        let orch = Orchestrator::with_event_emitter(state, emitter.clone())
            .await
            .unwrap();

        let project = test_project();
        orch.create_project(&project).await.unwrap();

        let events = emitter.0.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].entity_type, EventEntityType::Project);
        assert_eq!(events[0].action, CrudAction::Created);
    }

    #[tokio::test]
    async fn test_with_event_emitter_managers_emit_too() {
        use std::sync::Mutex;

        struct RecordingEmitter(Mutex<Vec<CrudEvent>>);
        impl EventEmitter for RecordingEmitter {
            fn emit(&self, event: CrudEvent) {
                self.0.lock().unwrap().push(event);
            }
        }

        let emitter = Arc::new(RecordingEmitter(Mutex::new(Vec::new())));
        let state = mock_app_state();
        let orch = Orchestrator::with_event_emitter(state, emitter.clone())
            .await
            .unwrap();

        // Create plan via PlanManager — should also use the emitter
        let plan = orch
            .plan_manager()
            .create_plan(
                crate::plan::models::CreatePlanRequest {
                    title: "Test".into(),
                    description: "Desc".into(),
                    project_id: None,
                    priority: Some(1),
                    constraints: None,
                },
                "agent",
            )
            .await
            .unwrap();

        let events = emitter.0.lock().unwrap();
        // PlanManager should have emitted a Created event
        assert!(
            events.iter().any(|e| e.entity_type == EventEntityType::Plan
                && e.action == CrudAction::Created
                && e.entity_id == plan.id.to_string()),
            "PlanManager should emit via the shared EventEmitter"
        );
    }

    // ========================================================================
    // Feature Graph Proposal Parsing Tests
    // ========================================================================

    #[test]
    fn test_parse_feature_graph_proposals_valid_json() {
        let json = r#"[
            {
                "name": "Code Sync Pipeline",
                "description": "Handles file sync and tree-sitter parsing",
                "entry_function": "sync_directory",
                "depth": 3,
                "include_relations": ["calls", "imports"]
            },
            {
                "name": "MCP Tool Dispatch",
                "description": "Routes MCP tool calls to handlers",
                "entry_function": "handle_tools_call",
                "depth": 2
            }
        ]"#;

        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json).unwrap();
        assert_eq!(proposals.len(), 2);

        assert_eq!(proposals[0].name, "Code Sync Pipeline");
        assert_eq!(
            proposals[0].description.as_deref(),
            Some("Handles file sync and tree-sitter parsing")
        );
        assert_eq!(proposals[0].entry_function, "sync_directory");
        assert_eq!(proposals[0].depth, 3);
        assert_eq!(
            proposals[0].include_relations.as_ref().unwrap(),
            &vec!["calls".to_string(), "imports".to_string()]
        );

        assert_eq!(proposals[1].name, "MCP Tool Dispatch");
        assert_eq!(proposals[1].depth, 2);
        assert!(proposals[1].include_relations.is_none());
    }

    #[test]
    fn test_parse_feature_graph_proposals_defaults() {
        // Minimal JSON — depth defaults to 2, include_relations defaults to None
        let json = r#"[{
            "name": "Auth Flow",
            "entry_function": "authenticate"
        }]"#;

        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json).unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].depth, 2);
        assert!(proposals[0].description.is_none());
        assert!(proposals[0].include_relations.is_none());
    }

    #[test]
    fn test_parse_feature_graph_proposals_invalid_json() {
        let json = "this is not json at all";
        let result = serde_json::from_str::<Vec<FeatureGraphProposal>>(json);
        assert!(result.is_err());
    }

    /// The reply is quoted in the log only: a subscriber must listen for it to be cut.
    #[test]
    fn an_unreadable_proposal_is_quoted_up_to_a_whole_character() {
        let reply = format!("a{}", "é".repeat(300));
        let subscriber = tracing_subscriber::fmt()
            .with_writer(std::io::sink)
            .finish();
        let parsed = tracing::subscriber::with_default(subscriber, || {
            Orchestrator::parse_feature_graph_proposals(&reply)
        });
        assert!(parsed.is_none());
    }

    #[test]
    fn test_parse_feature_graph_proposals_missing_required_field() {
        // Missing entry_function — should fail
        let json = r#"[{"name": "No Entry"}]"#;
        let result = serde_json::from_str::<Vec<FeatureGraphProposal>>(json);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_feature_graph_proposals_strips_markdown_fences() {
        let response = "```json\n[{\"name\": \"Test\", \"entry_function\": \"foo\"}]\n```";
        let json_str = response
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();

        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json_str).unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].name, "Test");
        assert_eq!(proposals[0].entry_function, "foo");
    }

    // ========================================================================
    // gather_codebase_context Tests
    // ========================================================================

    use crate::neo4j::models::{FileNode, FunctionNode, Visibility};
    use chrono::Utc;

    fn test_file(path: &str, project_id: Uuid) -> FileNode {
        FileNode {
            path: path.to_string(),
            language: "rust".to_string(),
            hash: "abc123".to_string(),
            last_parsed: Utc::now(),
            project_id: Some(project_id),
        }
    }

    fn test_function(name: &str, file_path: &str) -> FunctionNode {
        FunctionNode {
            name: name.to_string(),
            visibility: Visibility::Public,
            params: vec![],
            return_type: None,
            generics: vec![],
            is_async: false,
            is_unsafe: false,
            complexity: 1,
            file_path: file_path.to_string(),
            line_start: 1,
            line_end: 10,
            docstring: None,
            owner: None,
        }
    }

    #[tokio::test]
    async fn test_gather_codebase_context_returns_valid_json() {
        let state = mock_app_state();
        let neo4j = state.neo4j.as_ref();
        let project = test_project();
        neo4j.create_project(&project).await.unwrap();

        neo4j
            .upsert_file(&test_file("src/main.rs", project.id))
            .await
            .unwrap();
        neo4j
            .upsert_function(&test_function("main", "src/main.rs"))
            .await
            .unwrap();

        let context = Orchestrator::gather_codebase_context(neo4j, project.id)
            .await
            .unwrap();

        // Should be valid JSON with all expected keys
        let parsed: serde_json::Value = serde_json::from_str(&context).unwrap();
        assert!(parsed.get("top_functions").unwrap().is_array());
        assert!(parsed.get("connected_files").unwrap().is_array());
        assert!(parsed.get("language_stats").unwrap().is_array());
        assert!(parsed.get("existing_feature_graphs").unwrap().is_array());
    }

    #[tokio::test]
    async fn test_gather_codebase_context_empty_project() {
        let state = mock_app_state();
        let neo4j = state.neo4j.as_ref();
        let project = test_project();
        neo4j.create_project(&project).await.unwrap();

        let context = Orchestrator::gather_codebase_context(neo4j, project.id)
            .await
            .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&context).unwrap();
        assert_eq!(parsed["top_functions"].as_array().unwrap().len(), 0);
        assert_eq!(parsed["connected_files"].as_array().unwrap().len(), 0);
        assert_eq!(
            parsed["existing_feature_graphs"].as_array().unwrap().len(),
            0
        );
    }

    #[tokio::test]
    async fn test_gather_codebase_context_includes_existing_feature_graphs() {
        let state = mock_app_state();
        let neo4j = state.neo4j.as_ref();
        let project = test_project();
        neo4j.create_project(&project).await.unwrap();

        neo4j
            .upsert_file(&test_file("src/lib.rs", project.id))
            .await
            .unwrap();
        neo4j
            .upsert_function(&test_function("entry_fn", "src/lib.rs"))
            .await
            .unwrap();

        // Create a feature graph
        neo4j
            .auto_build_feature_graph(
                "Test FG",
                Some("desc"),
                project.id,
                "entry_fn",
                2,
                None,
                None,
            )
            .await
            .unwrap();

        let context = Orchestrator::gather_codebase_context(neo4j, project.id)
            .await
            .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&context).unwrap();
        let fgs = parsed["existing_feature_graphs"].as_array().unwrap();
        assert_eq!(fgs.len(), 1);
        assert_eq!(fgs[0]["name"], "Test FG");
    }

    #[tokio::test]
    async fn test_gather_codebase_context_includes_language_stats() {
        let state = mock_app_state();
        let neo4j = state.neo4j.as_ref();
        let project = test_project();
        neo4j.create_project(&project).await.unwrap();

        neo4j
            .upsert_file(&test_file("src/main.rs", project.id))
            .await
            .unwrap();
        neo4j
            .upsert_file(&test_file("src/lib.rs", project.id))
            .await
            .unwrap();

        let context = Orchestrator::gather_codebase_context(neo4j, project.id)
            .await
            .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&context).unwrap();
        let langs = parsed["language_stats"].as_array().unwrap();
        assert!(
            !langs.is_empty(),
            "Should have language stats for rust files"
        );
        assert_eq!(langs[0]["language"], "rust");
    }

    // ========================================================================
    // build_feature_graph_prompt Tests
    // ========================================================================

    #[test]
    fn test_build_feature_graph_prompt_contains_context() {
        let context = r#"{"top_functions":["foo","bar"]}"#;
        let prompt = Orchestrator::build_feature_graph_prompt(context);

        assert!(prompt.contains("feature graph"));
        assert!(prompt.contains(context));
        assert!(prompt.contains("entry_function"));
        assert!(prompt.contains("JSON array"));
        assert!(prompt.contains("5 to 15"));
    }

    #[test]
    fn test_build_feature_graph_prompt_has_response_format() {
        let prompt = Orchestrator::build_feature_graph_prompt("{}");

        // Should contain the JSON example structure
        assert!(prompt.contains("\"name\": \"Feature Name\""));
        assert!(prompt.contains("\"depth\": 2"));
        assert!(prompt.contains("include_relations"));
    }

    // ========================================================================
    // FeatureGraphProposal edge cases
    // ========================================================================

    #[test]
    fn test_parse_feature_graph_proposal_depth_zero() {
        let json = r#"[{"name": "Test", "entry_function": "foo", "depth": 0}]"#;
        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json).unwrap();
        assert_eq!(proposals[0].depth, 0);
    }

    #[test]
    fn test_parse_feature_graph_proposal_depth_max() {
        let json = r#"[{"name": "Test", "entry_function": "foo", "depth": 5}]"#;
        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json).unwrap();
        assert_eq!(proposals[0].depth, 5);
    }

    #[test]
    fn test_parse_feature_graph_proposal_empty_include_relations() {
        let json = r#"[{"name": "Test", "entry_function": "foo", "include_relations": []}]"#;
        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json).unwrap();
        assert_eq!(proposals[0].include_relations.as_ref().unwrap().len(), 0);
    }

    #[test]
    fn test_parse_feature_graph_proposal_empty_array() {
        let json = "[]";
        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json).unwrap();
        assert!(proposals.is_empty());
    }

    #[test]
    fn test_parse_feature_graph_proposal_unicode_names() {
        let json = r#"[{"name": "Gestion des données 📊", "entry_function": "process_données", "description": "Traitement des entrées utilisateur"}]"#;
        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json).unwrap();
        assert_eq!(proposals[0].name, "Gestion des données 📊");
        assert!(proposals[0].description.is_some());
    }

    #[test]
    fn test_parse_feature_graph_proposals_strips_plain_markdown_fences() {
        // Just ``` without json tag
        let response = "```\n[{\"name\": \"Test\", \"entry_function\": \"bar\"}]\n```";
        let json_str = response
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();

        let proposals: Vec<FeatureGraphProposal> = serde_json::from_str(json_str).unwrap();
        assert_eq!(proposals[0].entry_function, "bar");
    }

    // ── analytics integration ──────────────────────────────────────────

    #[tokio::test]
    async fn test_analyze_project_safe_computes_and_emits() {
        use crate::neo4j::mock::MockGraphStore;

        // Build custom state with a shared MockGraphStore reference
        let mock_store = Arc::new(MockGraphStore::new());
        let state = crate::test_helpers::mock_app_state_with_graph(mock_store.clone());
        let bus = Arc::new(crate::events::EventBus::default());
        let hybrid = Arc::new(HybridEmitter::new(bus));
        let mut rx = hybrid.subscribe();
        let orch = Orchestrator::with_event_bus(state, hybrid).await.unwrap();

        let project = test_project();
        orch.create_project(&project).await.unwrap();
        let _create_ev = rx.recv().await.unwrap(); // drain create event

        // Seed files via the shared MockGraphStore
        let files = ["src/main.rs", "src/lib.rs", "src/api.rs"];
        for path in &files {
            let file = crate::neo4j::models::FileNode {
                path: path.to_string(),
                language: "rust".to_string(),
                hash: "abc".to_string(),
                last_parsed: chrono::Utc::now(),
                project_id: Some(project.id),
            };
            CodeStore::upsert_file(&*mock_store, &file).await.unwrap();
        }
        // Register files as project files and add imports
        {
            let mut pf = mock_store.project_files.write().await;
            pf.entry(project.id)
                .or_default()
                .extend(files.iter().map(|s| s.to_string()));
        }
        {
            let mut imports = mock_store.import_relationships.write().await;
            imports
                .entry("src/main.rs".to_string())
                .or_default()
                .push("src/lib.rs".to_string());
            imports
                .entry("src/main.rs".to_string())
                .or_default()
                .push("src/api.rs".to_string());
            imports
                .entry("src/api.rs".to_string())
                .or_default()
                .push("src/lib.rs".to_string());
        }

        // Run analytics (synchronous, best-effort)
        orch.analyze_project_safe(project.id).await;

        // Verify analytics scores were persisted to MockGraphStore
        {
            let fa = mock_store.file_analytics.read().await;
            assert_eq!(fa.len(), 3, "Should have analytics for 3 files");
            let main_rs = &fa["src/main.rs"];
            assert!(main_rs.pagerank > 0.0, "PageRank should be positive");
            assert!(
                !main_rs.community_label.is_empty(),
                "Community label should be set"
            );
        }

        // Verify CrudEvent was emitted with analytics_computed payload
        let ev = rx.recv().await.unwrap();
        assert_eq!(ev.entity_type, EventEntityType::Project);
        assert_eq!(ev.action, CrudAction::Updated);
        assert_eq!(ev.entity_id, project.id.to_string());
        assert!(!ev.payload.is_null(), "Payload should be set");
        assert_eq!(ev.payload["type"], "analytics_computed");
        assert_eq!(ev.payload["file_nodes"], 3);
    }

    #[tokio::test]
    async fn test_analyze_project_safe_empty_project_no_error() {
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let project = test_project();
        orch.create_project(&project).await.unwrap();

        // Should not panic or error on empty project
        orch.analyze_project_safe(project.id).await;
    }

    // ── Staleness detection ─────────────────────────────────────────

    #[tokio::test]
    async fn test_staleness_never_computed_is_stale() {
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let project = test_project();
        orch.create_project(&project).await.unwrap();

        let report = orch.check_analytics_staleness(project.id).await.unwrap();
        assert!(report.is_stale, "Project with no analytics should be stale");
        assert!(report.analytics_computed_at.is_none());
        assert!(report.analytics_age.is_none());
    }

    #[tokio::test]
    async fn test_staleness_computed_after_sync_is_fresh() {
        use crate::neo4j::mock::MockGraphStore;
        let mock_store = Arc::new(MockGraphStore::new());
        // Simulate that GraIL context cards have been computed
        mock_store
            .mock_has_context_cards
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let state = mock_app_state_with_graph(mock_store);
        let orch = Orchestrator::new(state).await.unwrap();
        let mut project = test_project();
        project.last_synced = Some(chrono::Utc::now() - chrono::Duration::seconds(10));
        orch.create_project(&project).await.unwrap();

        // Simulate analytics computed AFTER the sync
        orch.neo4j()
            .update_project_analytics_timestamp(project.id)
            .await
            .unwrap();

        let report = orch.check_analytics_staleness(project.id).await.unwrap();
        assert!(
            !report.is_stale,
            "Analytics computed after sync should not be stale"
        );
        assert!(report.analytics_computed_at.is_some());
    }

    #[tokio::test]
    async fn test_staleness_synced_after_analytics_is_stale() {
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let mut project = test_project();
        // Set analytics_computed_at in the past
        project.analytics_computed_at = Some(chrono::Utc::now() - chrono::Duration::seconds(60));
        // Set last_synced AFTER analytics
        project.last_synced = Some(chrono::Utc::now());
        orch.create_project(&project).await.unwrap();

        let report = orch.check_analytics_staleness(project.id).await.unwrap();
        assert!(
            report.is_stale,
            "Project synced after analytics should be stale"
        );
        assert!(report.analytics_age.is_some());
    }

    #[tokio::test]
    async fn test_staleness_fresh_timestamps_but_no_context_cards_is_stale() {
        // Simulates a pre-GraIL project: analytics_computed_at is set (from before
        // GraIL was deployed) but no files have cc_version — should be stale.
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let mut project = test_project();
        project.last_synced = Some(chrono::Utc::now() - chrono::Duration::seconds(60));
        project.analytics_computed_at = Some(chrono::Utc::now()); // set AFTER sync → timestamps say fresh
        orch.create_project(&project).await.unwrap();

        // MockGraphStore.has_context_cards() always returns false → should detect as stale
        let report = orch.check_analytics_staleness(project.id).await.unwrap();
        assert!(
            report.is_stale,
            "Fresh timestamps but no context cards (pre-GraIL) should be stale"
        );
    }

    #[tokio::test]
    async fn test_staleness_never_computed_remains_stale() {
        // analytics_computed_at = None → stale regardless of context cards check
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let mut project = test_project();
        project.last_synced = Some(chrono::Utc::now());
        orch.create_project(&project).await.unwrap();

        let report = orch.check_analytics_staleness(project.id).await.unwrap();
        assert!(
            report.is_stale,
            "Never computed should be stale (context cards check not even needed)"
        );
        assert!(report.analytics_computed_at.is_none());
    }

    #[tokio::test]
    async fn test_staleness_nonexistent_project_errors() {
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let result = orch.check_analytics_staleness(Uuid::new_v4()).await;
        assert!(result.is_err(), "Nonexistent project should error");
    }

    #[tokio::test]
    async fn test_get_stale_projects_returns_only_stale() {
        use crate::neo4j::mock::MockGraphStore;
        let mock_store = Arc::new(MockGraphStore::new());
        // The "fresh" project needs context cards to pass the GraIL check
        mock_store
            .mock_has_context_cards
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let state = mock_app_state_with_graph(mock_store);
        let orch = Orchestrator::new(state).await.unwrap();

        // Project 1: never computed → stale
        let p1 = test_project_named("stale-project");
        orch.create_project(&p1).await.unwrap();

        // Project 2: computed after sync → fresh
        let mut p2 = test_project_named("fresh-project");
        p2.last_synced = Some(chrono::Utc::now() - chrono::Duration::seconds(10));
        p2.analytics_computed_at = Some(chrono::Utc::now());
        orch.create_project(&p2).await.unwrap();

        let stale = orch.get_stale_projects().await.unwrap();
        assert_eq!(stale.len(), 1);
        assert_eq!(stale[0].project_id, p1.id);
    }

    // ── store_parsed_file_for_project (batch integration) ─────────

    #[tokio::test]
    async fn test_store_parsed_file_for_project_uses_batch_methods() {
        use crate::neo4j::models::*;
        use crate::parser::{FunctionCall, ParsedFile};

        let mock_store = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let state = mock_app_state_with_graph(mock_store.clone());
        let orch = Orchestrator::new(state).await.unwrap();

        // Use absolute path to avoid normalize_path prepending cwd
        let file_path = "/tmp/test-project/src/lib.rs".to_string();

        let parsed = ParsedFile {
            path: file_path.clone(),
            language: "rust".to_string(),
            hash: "abc123".to_string(),
            functions: vec![
                FunctionNode {
                    name: "foo".to_string(),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: file_path.clone(),
                    line_start: 1,
                    line_end: 10,
                    docstring: None,
                    owner: None,
                },
                FunctionNode {
                    name: "bar".to_string(),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: file_path.clone(),
                    line_start: 20,
                    line_end: 30,
                    docstring: None,
                    owner: None,
                },
            ],
            structs: vec![StructNode {
                name: "MyStruct".to_string(),
                visibility: Visibility::Public,
                generics: vec![],
                file_path: file_path.clone(),
                line_start: 40,
                line_end: 50,
                docstring: None,
                parent_class: None,
                interfaces: vec![],
            }],
            traits: vec![TraitNode {
                name: "MyTrait".to_string(),
                visibility: Visibility::Public,
                generics: vec![],
                file_path: file_path.clone(),
                line_start: 60,
                line_end: 70,
                docstring: None,
                is_external: false,
                source: None,
            }],
            enums: vec![EnumNode {
                name: "MyEnum".to_string(),
                visibility: Visibility::Public,
                variants: vec!["A".to_string(), "B".to_string()],
                file_path: file_path.clone(),
                line_start: 80,
                line_end: 90,
                docstring: None,
            }],
            impl_blocks: vec![ImplNode {
                for_type: "MyStruct".to_string(),
                trait_name: Some("MyTrait".to_string()),
                generics: vec![],
                where_clause: None,
                file_path: file_path.clone(),
                line_start: 100,
                line_end: 110,
            }],
            imports: vec![ImportNode {
                path: "std::fmt".to_string(),
                alias: None,
                items: vec!["Display".to_string()],
                file_path: file_path.clone(),
                line: 1,
                occurrence: 0,
            }],
            function_calls: vec![FunctionCall {
                caller_id: format!("{}:foo:1", file_path),
                callee_name: "bar".to_string(),
                line: 5,
                confidence: 0.50,
                reason: "unscored".to_string(),
            }],
            symbols: vec!["foo".to_string(), "bar".to_string()],
        };

        // Call without project_id to avoid mock's project-scoped call filtering
        orch.store_parsed_file_for_project(&parsed, None)
            .await
            .unwrap();

        // Verify all entity types were stored via batch methods
        assert_eq!(mock_store.functions.read().await.len(), 2, "functions");
        assert_eq!(mock_store.structs_map.read().await.len(), 1, "structs");
        assert_eq!(mock_store.traits_map.read().await.len(), 1, "traits");
        assert_eq!(mock_store.enums_map.read().await.len(), 1, "enums");
        assert_eq!(mock_store.impls_map.read().await.len(), 1, "impls");
        assert_eq!(mock_store.imports.read().await.len(), 1, "imports");
        assert!(
            !mock_store.call_relationships.read().await.is_empty(),
            "call_relationships should not be empty"
        );

        // Verify file was stored (normalize_path keeps absolute paths)
        let files = mock_store.files.read().await;
        assert_eq!(files.len(), 1, "exactly one file stored");
        assert!(
            files.values().next().unwrap().language == "rust",
            "file has correct language"
        );
    }

    #[tokio::test]
    async fn test_store_parsed_file_for_project_empty_parsed_file() {
        use crate::parser::ParsedFile;

        let mock_store = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let state = mock_app_state_with_graph(mock_store.clone());
        let orch = Orchestrator::new(state).await.unwrap();

        let parsed = ParsedFile {
            path: "/tmp/test-project/src/empty.rs".to_string(),
            language: "rust".to_string(),
            hash: "empty".to_string(),
            functions: vec![],
            structs: vec![],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec![],
        };

        orch.store_parsed_file_for_project(&parsed, None)
            .await
            .unwrap();

        // Only the file node should be stored
        let files = mock_store.files.read().await;
        assert_eq!(files.len(), 1, "exactly one file stored");
        assert_eq!(mock_store.functions.read().await.len(), 0);
    }

    // ── code embedding tests ────────────────────────────────────────

    #[test]
    fn test_build_file_embedding_text() {
        use crate::neo4j::models::{FunctionNode, StructNode, Visibility};

        let parsed = ParsedFile {
            path: "src/api/handlers.rs".to_string(),
            language: "rust".to_string(),
            hash: "abc123".to_string(),
            functions: vec![FunctionNode {
                name: "create_plan".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: Some("Result<Plan>".to_string()),
                generics: vec![],
                is_async: true,
                is_unsafe: false,
                complexity: 3,
                file_path: "src/api/handlers.rs".to_string(),
                line_start: 10,
                line_end: 50,
                docstring: None,
                owner: None,
            }],
            structs: vec![StructNode {
                name: "PlanRequest".to_string(),
                file_path: "src/api/handlers.rs".to_string(),
                visibility: Visibility::Public,
                generics: vec![],
                line_start: 1,
                line_end: 5,
                docstring: None,
                parent_class: None,
                interfaces: vec![],
            }],
            traits: vec![],
            enums: vec![],
            imports: vec![],
            impl_blocks: vec![],
            function_calls: vec![],
            symbols: vec![],
        };

        let text = Orchestrator::build_file_embedding_text(&parsed);
        assert!(text.contains("src/api/handlers.rs"));
        assert!(text.contains("(rust)"));
        assert!(text.contains("fn create_plan"));
        assert!(text.contains("struct PlanRequest"));
    }

    #[test]
    fn test_build_function_embedding_text() {
        use crate::neo4j::models::{FunctionNode, Parameter, Visibility};

        let func = FunctionNode {
            name: "plan_implementation".to_string(),
            visibility: Visibility::Public,
            params: vec![Parameter {
                name: "request".to_string(),
                type_name: Some("PlanRequest".to_string()),
            }],
            return_type: Some("Result<ImplementationPlan>".to_string()),
            generics: vec![],
            is_async: true,
            is_unsafe: false,
            complexity: 10,
            file_path: "src/orchestrator/planner.rs".to_string(),
            line_start: 100,
            line_end: 200,
            docstring: Some("Generate implementation phases from code analysis".to_string()),
            owner: None,
        };

        let text = Orchestrator::build_function_embedding_text(&func);
        assert!(text.contains("plan_implementation"));
        assert!(text.contains("request: PlanRequest"));
        assert!(text.contains("-> Result<ImplementationPlan>"));
        assert!(text.contains("Generate implementation phases"));
    }

    #[test]
    fn test_build_function_embedding_text_minimal() {
        use crate::neo4j::models::{FunctionNode, Visibility};

        let func = FunctionNode {
            name: "main".to_string(),
            visibility: Visibility::Private,
            params: vec![],
            return_type: None,
            generics: vec![],
            is_async: false,
            is_unsafe: false,
            complexity: 1,
            file_path: "src/main.rs".to_string(),
            line_start: 1,
            line_end: 3,
            docstring: None,
            owner: None,
        };

        let text = Orchestrator::build_function_embedding_text(&func);
        assert_eq!(text, "main()");
    }

    // ================================================================
    // Knowledge Fabric — git_log_touched_files parser + backfill tests
    // ================================================================

    #[test]
    fn test_git_file_change_struct() {
        let change = GitFileChange {
            path: "src/main.rs".to_string(),
            additions: Some(10),
            deletions: Some(3),
        };
        assert_eq!(change.path, "src/main.rs");
        assert_eq!(change.additions, Some(10));
        assert_eq!(change.deletions, Some(3));
    }

    #[test]
    fn test_git_file_change_binary() {
        // Binary files have None for additions/deletions ("-\t-\tpath")
        let change = GitFileChange {
            path: "assets/logo.png".to_string(),
            additions: None,
            deletions: None,
        };
        assert!(change.additions.is_none());
        assert!(change.deletions.is_none());
    }

    #[test]
    fn test_git_commit_files_struct() {
        let commit = GitCommitFiles {
            hash: "abc123def456".to_string(),
            message: "fix: resolve auth bug".to_string(),
            author: "Test Author".to_string(),
            timestamp: chrono::Utc::now(),
            files: vec![
                GitFileChange {
                    path: "src/auth.rs".to_string(),
                    additions: Some(5),
                    deletions: Some(2),
                },
                GitFileChange {
                    path: "src/tests.rs".to_string(),
                    additions: Some(20),
                    deletions: Some(0),
                },
            ],
        };
        assert_eq!(commit.hash, "abc123def456");
        assert_eq!(commit.files.len(), 2);
        assert_eq!(commit.files[0].additions, Some(5));
        assert_eq!(commit.files[1].path, "src/tests.rs");
    }

    #[test]
    fn test_backfill_result_struct() {
        let result = BackfillResult {
            commits_parsed: 100,
            commits_backfilled: 95,
            touches_created: 450,
            elapsed_ms: 1234,
        };
        assert_eq!(result.commits_parsed, 100);
        assert_eq!(result.commits_backfilled, 95);
        assert_eq!(result.touches_created, 450);
        assert_eq!(result.elapsed_ms, 1234);
    }

    #[test]
    fn test_git_log_touched_files_on_this_repo() {
        // This test runs on the actual project repo — should always work in CI
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let commits = Orchestrator::git_log_touched_files(&root, 5).unwrap();

        // Should have at most 5 commits (max_commits=5)
        assert!(
            commits.len() <= 5,
            "Expected <=5 commits, got {}",
            commits.len()
        );

        // Each commit should have a non-empty hash and author
        for c in &commits {
            assert!(!c.hash.is_empty(), "Commit hash should not be empty");
            assert!(!c.author.is_empty(), "Author should not be empty");
        }
    }

    /// Runs `git args` in `dir` with a fixed identity and no user/system config, so the
    /// test does not depend on the machine's git setup — nor on a repository an inherited
    /// `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE` names (cargo test run from a git hook).
    fn git_in(dir: &std::path::Path, args: &[&str]) {
        let status = std::process::Command::new("git")
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .current_dir(dir)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    }

    /// Self-contained (lot review of #721): it used to read the last 3 commits of THIS
    /// repository, and failed whenever they were merges (no numstat) — as on a promotion
    /// branch, whose head is a merge. Now a repository of its own with known commits.
    #[test]
    fn test_git_log_touched_files_has_file_stats() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_in(root, &["init", "-q"]);
        std::fs::write(root.join("a.txt"), "one\ntwo\n").unwrap();
        git_in(root, &["add", "a.txt"]);
        git_in(root, &["commit", "-q", "-m", "first"]);
        std::fs::create_dir(root.join("src")).unwrap();
        std::fs::write(root.join("src/b.rs"), "fn b() {}\n").unwrap();
        std::fs::write(root.join("a.txt"), "one\n").unwrap();
        git_in(root, &["add", "-A"]);
        git_in(root, &["commit", "-q", "-m", "second"]);

        let commits = Orchestrator::git_log_touched_files(root, 3).unwrap();
        assert_eq!(commits.len(), 2, "{commits:?}");
        // Newest first.
        assert_eq!(commits[0].message, "second");
        assert_eq!(commits[0].author, "Test");
        assert_eq!(commits[1].message, "first");

        let second = &commits[0].files;
        assert_eq!(second.len(), 2, "{second:?}");
        let a = second.iter().find(|f| f.path == "a.txt").unwrap();
        assert_eq!((a.additions, a.deletions), (Some(0), Some(1)));
        let b = second.iter().find(|f| f.path == "src/b.rs").unwrap();
        assert_eq!((b.additions, b.deletions), (Some(1), Some(0)));

        let first = &commits[1].files;
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].path, "a.txt");
        assert_eq!((first[0].additions, first[0].deletions), (Some(2), Some(0)));
        for c in &commits {
            for f in &c.files {
                assert!(!f.path.starts_with('/'), "relative path: {}", f.path);
            }
        }
    }

    #[test]
    fn test_git_log_touched_files_invalid_dir() {
        let result = Orchestrator::git_log_touched_files(
            std::path::Path::new("/tmp/nonexistent_dir_12345"),
            5,
        );
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_backfill_commit_touches_on_mock() {
        let (orch, _rx) = orch_with_bus().await;
        let project = test_project();
        orch.create_project(&project).await.unwrap();

        // Use the actual repo root so git log works
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let result = orch
            .backfill_commit_touches(project.id, &root)
            .await
            .unwrap();

        // Should parse at least a few commits
        assert!(result.commits_parsed > 0, "Should parse some commits");
        assert!(
            result.commits_backfilled > 0,
            "Should backfill some commits"
        );
        assert!(result.elapsed_ms > 0 || result.commits_parsed > 0);
    }

    // =====================================================================
    // SuffixIndex-based resolver tests
    // =====================================================================

    #[test]
    fn test_resolve_rust_import_indexed_crate() {
        let paths = vec![
            "src/neo4j/client.rs".to_string(),
            "src/neo4j/mod.rs".to_string(),
            "src/parser/mod.rs".to_string(),
            "src/parser/helpers.rs".to_string(),
            "src/lib.rs".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // crate::neo4j::client → src/neo4j/client.rs
        let result = Orchestrator::resolve_single_rust_import_indexed(
            "crate::neo4j::client",
            "src/main.rs",
            &index,
        );
        assert_eq!(result, Some("src/neo4j/client.rs".to_string()));

        // crate::parser::helpers → src/parser/helpers.rs
        let result = Orchestrator::resolve_single_rust_import_indexed(
            "crate::parser::helpers",
            "src/main.rs",
            &index,
        );
        assert_eq!(result, Some("src/parser/helpers.rs".to_string()));

        // crate::parser (module) → src/parser/mod.rs
        let result = Orchestrator::resolve_single_rust_import_indexed(
            "crate::parser",
            "src/main.rs",
            &index,
        );
        assert_eq!(result, Some("src/parser/mod.rs".to_string()));
    }

    #[test]
    fn test_resolve_rust_import_indexed_crate_with_type() {
        let paths = vec![
            "src/neo4j/client.rs".to_string(),
            "src/neo4j/models.rs".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // crate::neo4j::models::FunctionNode → src/neo4j/models.rs (strip type name)
        let result = Orchestrator::resolve_single_rust_import_indexed(
            "crate::neo4j::models::FunctionNode",
            "src/main.rs",
            &index,
        );
        assert_eq!(result, Some("src/neo4j/models.rs".to_string()));
    }

    #[test]
    fn test_resolve_rust_import_indexed_external_skip() {
        let paths = vec!["src/main.rs".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // External crate — should return None
        let result = Orchestrator::resolve_single_rust_import_indexed(
            "serde::Serialize",
            "src/main.rs",
            &index,
        );
        assert_eq!(result, None);
    }

    /// A SvelteKit app on disk, as the watcher's single-file path sees it:
    /// a config at the root, `tsconfig.json` for `@/`, a page and its modules.
    fn sveltekit_on_disk() -> (tempfile::TempDir, String, String) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for rel in ["src/lib/components", "src/routes", "src/shared"] {
            std::fs::create_dir_all(root.join(rel)).unwrap();
        }
        std::fs::write(root.join("tsconfig.json"), "{}").unwrap();
        std::fs::write(
            root.join("svelte.config.js"),
            "export default { kit: { alias: { $components: 'src/lib/components' } } };",
        )
        .unwrap();
        for rel in [
            "src/lib/api.ts",
            "src/lib/components/Row.svelte",
            "src/routes/+page.svelte",
            "src/routes/+page.ts",
            "src/shared/x.ts",
        ] {
            std::fs::write(root.join(rel), "").unwrap();
        }
        let root = root.to_string_lossy().replace('\\', "/");
        let page = format!("{root}/src/routes/+page.svelte");
        (dir, root, page)
    }

    /// Filesystem resolution (#1435): the SvelteKit app is DISCOVERED from the
    /// source file, once per file, and `@/x` falls back to the nearest package
    /// root. No project file list is involved.
    #[tokio::test]
    async fn test_resolve_typescript_import_discovers_the_sveltekit_app_on_disk() {
        let (_dir, root, page) = sveltekit_on_disk();
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let mut kit = None;
        {
            let mut resolve =
                |import: &str| orch.resolve_typescript_import(import, &page, &mut kit);

            assert_eq!(resolve("$lib/api"), Some(format!("{root}/src/lib/api.ts")));
            assert_eq!(
                resolve("$components/Row.svelte"),
                Some(format!("{root}/src/lib/components/Row.svelte"))
            );
            assert_eq!(
                resolve("./+page"),
                Some(format!("{root}/src/routes/+page.ts"))
            );
            // No kit alias matches `@/`: the nearest `tsconfig.json` is the root.
            assert_eq!(
                resolve("@/shared/x"),
                Some(format!("{root}/src/shared/x.ts"))
            );
            assert_eq!(
                resolve("$app/navigation"),
                None,
                "a framework module has no file"
            );
            assert_eq!(resolve("svelte"), None, "a package is never resolved");
            assert_eq!(resolve("$lib/missing"), None);
        }
        assert!(
            kit.is_some(),
            "the app is discovered once and kept for the file"
        );
    }

    /// The language switch, both without and with a resolution context.
    #[tokio::test]
    async fn test_resolve_imports_for_language_routes_svelte_python_and_the_rest() {
        let (_dir, root, page) = sveltekit_on_disk();
        let import = |path: &str| crate::neo4j::models::ImportNode {
            path: path.to_string(),
            alias: None,
            items: Vec::new(),
            file_path: page.clone(),
            line: 1,
            occurrence: 0,
        };
        let orch = Orchestrator::new(mock_app_state()).await.unwrap();
        let api = format!("{root}/src/lib/api.ts");

        // Legacy path: the app is discovered on disk.
        let mut kit = None;
        assert_eq!(
            orch.resolve_imports_for_language(&import("$lib/api"), &page, "svelte", &mut kit),
            vec![api.clone()]
        );
        // The same path, reached through the context-less fallback.
        assert_eq!(
            orch.resolve_imports_for_language_with_ctx(&import("$lib/api"), &page, "svelte", None),
            vec![api.clone()]
        );
        // With a context: the SuffixIndex and the apps come from the synced paths.
        let paths = vec![
            format!("{root}/svelte.config.js"),
            api.clone(),
            page.clone(),
        ];
        let mut ctx = crate::resolver::ImportResolutionContext::new(&paths);
        assert_eq!(
            orch.resolve_imports_for_language_with_ctx(
                &import("$lib/api"),
                &page,
                "svelte",
                Some(&mut ctx),
            ),
            vec![api.clone()]
        );
        // Python and an unknown language take their own branches.
        let app_py = format!("{root}/pkg/app.py");
        assert!(orch
            .resolve_imports_for_language(&import(".missing"), &app_py, "python", &mut None)
            .is_empty());
        assert!(orch
            .resolve_imports_for_language(&import("x"), &page, "cobol", &mut None)
            .is_empty());
    }

    #[test]
    fn test_resolve_typescript_import_indexed_relative() {
        let paths = vec![
            "src/components/Button.tsx".to_string(),
            "src/components/index.ts".to_string(),
            "src/utils/helpers.ts".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // ./Button from src/components/App.tsx
        let result = Orchestrator::resolve_typescript_import_indexed(
            "./Button",
            "src/components/App.tsx",
            &index,
            &Default::default(),
        );
        assert_eq!(result, Some("src/components/Button.tsx".to_string()));

        // ../utils/helpers from src/components/App.tsx
        let result = Orchestrator::resolve_typescript_import_indexed(
            "../utils/helpers",
            "src/components/App.tsx",
            &index,
            &Default::default(),
        );
        assert_eq!(result, Some("src/utils/helpers.ts".to_string()));
    }

    #[test]
    fn test_resolve_typescript_import_indexed_alias() {
        let paths = vec![
            "src/components/Button.tsx".to_string(),
            "src/utils/helpers.ts".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // @/components/Button
        let result = Orchestrator::resolve_typescript_import_indexed(
            "@/components/Button",
            "src/pages/Home.tsx",
            &index,
            &Default::default(),
        );
        assert_eq!(result, Some("src/components/Button.tsx".to_string()));
    }

    #[test]
    fn test_resolve_typescript_import_indexed_npm_skip() {
        let paths = vec!["src/main.ts".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // npm package — should return None
        let result = Orchestrator::resolve_typescript_import_indexed(
            "react",
            "src/main.ts",
            &index,
            &Default::default(),
        );
        assert_eq!(result, None);
    }

    /// A SvelteKit app nested in a monorepo, as gonnado is (`frontend/`).
    fn sveltekit_fixture() -> (
        crate::resolver::SuffixIndex,
        crate::resolver::sveltekit::SvelteKitApps,
    ) {
        let paths: Vec<String> = [
            "/repo/frontend/svelte.config.js",
            "/repo/frontend/src/lib/api.ts",
            "/repo/frontend/src/lib/util.ts",
            "/repo/frontend/src/lib/filters/shared.svelte.ts",
            "/repo/frontend/src/lib/components/EventCard.svelte",
            "/repo/frontend/src/lib/components/Row.svelte",
            "/repo/frontend/src/routes/+page.svelte",
            "/repo/frontend/src/routes/+page.ts",
            "/repo/backend/src/lib/api.ts",
        ]
        .iter()
        .map(|p| p.to_string())
        .collect();
        let index = crate::resolver::SuffixIndex::build(&paths);
        // `SvelteKitApps::from_paths` reads the config from disk; give it inline.
        let apps = crate::resolver::sveltekit::SvelteKitApps::from_apps(vec![
            crate::resolver::sveltekit::KitApp::new(
                "/repo/frontend",
                "export default { kit: { alias: { $components: 'src/lib/components' } } };",
            ),
        ]);
        (index, apps)
    }

    #[test]
    fn test_resolve_sveltekit_imports_indexed() {
        let (index, apps) = sveltekit_fixture();
        let page = "/repo/frontend/src/routes/+page.svelte";
        let resolve = |import: &str| {
            Orchestrator::resolve_typescript_import_indexed(import, page, &index, &apps)
        };

        // `$lib` resolves inside THIS app, never to backend/src/lib/api.ts
        assert_eq!(
            resolve("$lib/api").as_deref(),
            Some("/repo/frontend/src/lib/api.ts")
        );
        // a component, imported with its extension
        assert_eq!(
            resolve("$lib/components/EventCard.svelte").as_deref(),
            Some("/repo/frontend/src/lib/components/EventCard.svelte")
        );
        // a runes module imported as `x.svelte`
        assert_eq!(
            resolve("$lib/filters/shared.svelte").as_deref(),
            Some("/repo/frontend/src/lib/filters/shared.svelte.ts")
        );
        // kit.alias
        assert_eq!(
            resolve("$components/Row.svelte").as_deref(),
            Some("/repo/frontend/src/lib/components/Row.svelte")
        );
        // ESM `.js` specifier of a TypeScript file
        assert_eq!(
            resolve("$lib/util.js").as_deref(),
            Some("/repo/frontend/src/lib/util.ts")
        );
        // relative
        assert_eq!(
            resolve("./+page").as_deref(),
            Some("/repo/frontend/src/routes/+page.ts")
        );
        assert_eq!(
            Orchestrator::resolve_typescript_import_indexed(
                "./Row.svelte",
                "/repo/frontend/src/lib/components/EventCard.svelte",
                &index,
                &apps,
            )
            .as_deref(),
            Some("/repo/frontend/src/lib/components/Row.svelte")
        );
    }

    #[test]
    fn test_typescript_import_target_reads_windows_paths() {
        // Review #1435: the Windows binary is shipped; a source path with
        // backslashes must still give the importing file's directory.
        let target = |import: &str, alias: Option<&str>| {
            Orchestrator::typescript_import_target(import, r"C:\proj\src\App.tsx", |_| {
                alias.map(str::to_string)
            })
        };
        assert_eq!(
            target("./Button", None).as_deref(),
            Some("C:/proj/src/Button")
        );
        assert_eq!(
            target("../lib/util", None).as_deref(),
            Some("C:/proj/lib/util")
        );
        assert_eq!(
            target("$lib/api", Some(r"C:\proj\src\lib\api")).as_deref(),
            Some("C:/proj/src/lib/api")
        );
    }

    #[test]
    fn test_sveltekit_framework_modules_stay_unresolved() {
        // `$app/*`, `$env/*` and `./$types` are provided by the framework at
        // build time; no file of the project may be taken for them.
        let (index, apps) = sveltekit_fixture();
        let page = "/repo/frontend/src/routes/+page.ts";
        for import in [
            "$app/navigation",
            "$env/static/public",
            "./$types",
            "$service-worker",
            "svelte",
        ] {
            assert_eq!(
                Orchestrator::resolve_typescript_import_indexed(import, page, &index, &apps),
                None,
                "{import}"
            );
        }
        // Outside any SvelteKit app, `$lib` means nothing.
        assert_eq!(
            Orchestrator::resolve_typescript_import_indexed(
                "$lib/api",
                "/repo/backend/src/main.ts",
                &index,
                &apps
            ),
            None
        );
    }

    #[test]
    fn test_resolve_python_import_indexed_relative() {
        let paths = vec![
            "src/models/user.py".to_string(),
            "src/models/__init__.py".to_string(),
            "src/utils/helpers.py".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // .models from src/app.py (1 dot = same directory)
        let result = Orchestrator::resolve_python_import_indexed(".models", "src/app.py", &index);
        assert_eq!(result, Some("src/models/__init__.py".to_string()));

        // .utils.helpers from src/app.py
        let result =
            Orchestrator::resolve_python_import_indexed(".utils.helpers", "src/app.py", &index);
        assert_eq!(result, Some("src/utils/helpers.py".to_string()));
    }

    #[test]
    fn test_resolve_python_import_indexed_absolute() {
        let paths = vec![
            "mypackage/models/user.py".to_string(),
            "mypackage/__init__.py".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // mypackage.models.user
        let result = Orchestrator::resolve_python_import_indexed(
            "mypackage.models.user",
            "mypackage/app.py",
            &index,
        );
        assert_eq!(result, Some("mypackage/models/user.py".to_string()));
    }

    #[test]
    fn test_resolve_relative_path_helper() {
        assert_eq!(
            super::resolve_relative_path("src/components", "./Button"),
            "src/components/Button"
        );
        assert_eq!(
            super::resolve_relative_path("src/components", "../utils/helpers"),
            "src/utils/helpers"
        );
        assert_eq!(
            super::resolve_relative_path("src/a/b/c", "../../x"),
            "src/a/x"
        );
    }

    #[test]
    fn test_resolve_go_import_indexed_internal_package() {
        let paths = vec![
            "pkg/foo/handler.go".to_string(),
            "pkg/foo/handler_test.go".to_string(),
            "pkg/foo/types.go".to_string(),
            "pkg/bar/service.go".to_string(),
            "cmd/main.go".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Internal import: github.com/user/project/pkg/foo → pkg/foo/*.go (sans _test.go)
        let result = Orchestrator::resolve_go_import_indexed(
            "github.com/user/project/pkg/foo",
            Some("github.com/user/project"),
            &index,
        );
        assert_eq!(result.len(), 2, "should resolve 2 .go files (not _test.go)");
        assert!(result.contains(&"pkg/foo/handler.go".to_string()));
        assert!(result.contains(&"pkg/foo/types.go".to_string()));
        assert!(
            !result.iter().any(|f| f.contains("_test.go")),
            "test files should be excluded"
        );
    }

    #[test]
    fn test_resolve_go_import_indexed_external_package() {
        let paths = vec!["pkg/foo/handler.go".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // External import — should return empty
        let result = Orchestrator::resolve_go_import_indexed(
            "github.com/gin-gonic/gin",
            Some("github.com/user/project"),
            &index,
        );
        assert!(result.is_empty(), "external imports should be skipped");
    }

    #[test]
    fn test_resolve_go_import_indexed_no_module() {
        let paths = vec!["pkg/foo/handler.go".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // No go.mod module path — should return empty
        let result = Orchestrator::resolve_go_import_indexed(
            "github.com/user/project/pkg/foo",
            None,
            &index,
        );
        assert!(result.is_empty(), "no go.mod → no resolution");
    }

    #[test]
    fn test_resolve_go_import_indexed_stdlib() {
        let paths = vec!["internal/handler.go".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Standard library import — doesn't match our module path
        let result =
            Orchestrator::resolve_go_import_indexed("fmt", Some("github.com/user/project"), &index);
        assert!(result.is_empty(), "stdlib imports should be skipped");

        let result = Orchestrator::resolve_go_import_indexed(
            "net/http",
            Some("github.com/user/project"),
            &index,
        );
        assert!(result.is_empty(), "stdlib imports should be skipped");
    }

    #[test]
    fn test_resolve_java_import_indexed_standard() {
        let paths = vec![
            "com/example/models/User.java".to_string(),
            "com/example/models/Order.java".to_string(),
            "com/example/utils/StringHelper.java".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Standard import: com.example.models.User → com/example/models/User.java
        let result = Orchestrator::resolve_java_import_indexed("com.example.models.User", &index);
        assert_eq!(result, vec!["com/example/models/User.java"]);
    }

    #[test]
    fn test_resolve_java_import_indexed_wildcard() {
        let paths = vec![
            "com/example/models/User.java".to_string(),
            "com/example/models/Order.java".to_string(),
            "com/example/utils/StringHelper.java".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Wildcard import: com.example.models.* → all .java in com/example/models/
        let result = Orchestrator::resolve_java_import_indexed("com.example.models.*", &index);
        assert_eq!(result.len(), 2, "should find 2 .java files in models/");
        assert!(result.contains(&"com/example/models/User.java".to_string()));
        assert!(result.contains(&"com/example/models/Order.java".to_string()));
    }

    #[test]
    fn test_resolve_java_import_indexed_static() {
        let paths = vec!["com/example/Utils.java".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Static import: static com.example.Utils.MAX_VALUE → com/example/Utils.java
        let result =
            Orchestrator::resolve_java_import_indexed("static com.example.Utils.MAX_VALUE", &index);
        assert_eq!(result, vec!["com/example/Utils.java"]);
    }

    #[test]
    fn test_resolve_java_import_indexed_nonexistent() {
        let paths = vec!["com/example/Foo.java".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Package that doesn't exist
        let result = Orchestrator::resolve_java_import_indexed("org.missing.Bar", &index);
        assert!(result.is_empty());
    }

    // ── PHP PSR-4 resolver tests ──────────────────────────────────

    #[test]
    fn test_resolve_php_import_psr4_simple() {
        let paths = vec!["src/Models/User.php".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);
        let mut psr4 = std::collections::HashMap::new();
        psr4.insert("App\\".to_string(), "src/".to_string());

        // App\Models\User → src/Models/User.php
        let result = Orchestrator::resolve_php_import_indexed("App\\Models\\User", &psr4, &index);
        assert_eq!(result, vec!["src/Models/User.php"]);
    }

    #[test]
    fn test_resolve_php_import_psr4_multi_mapping() {
        let paths = vec![
            "src/Controllers/HomeController.php".to_string(),
            "lib/domain/Entity/Product.php".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);
        let mut psr4 = std::collections::HashMap::new();
        psr4.insert("App\\".to_string(), "src/".to_string());
        psr4.insert("Domain\\".to_string(), "lib/domain/".to_string());

        let result =
            Orchestrator::resolve_php_import_indexed("Domain\\Entity\\Product", &psr4, &index);
        assert_eq!(result, vec!["lib/domain/Entity/Product.php"]);

        let result = Orchestrator::resolve_php_import_indexed(
            "App\\Controllers\\HomeController",
            &psr4,
            &index,
        );
        assert_eq!(result, vec!["src/Controllers/HomeController.php"]);
    }

    #[test]
    fn test_resolve_php_import_psr4_longest_prefix_wins() {
        let paths = vec!["src/Sub/Deep/Thing.php".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);
        let mut psr4 = std::collections::HashMap::new();
        psr4.insert("App\\".to_string(), "src/".to_string());
        psr4.insert("App\\Sub\\".to_string(), "src/Sub/".to_string());

        // "App\Sub\Deep\Thing" matches both "App\" and "App\Sub\",
        // longest prefix "App\Sub\" wins → src/Sub/ + Deep/Thing.php
        let result =
            Orchestrator::resolve_php_import_indexed("App\\Sub\\Deep\\Thing", &psr4, &index);
        assert_eq!(result, vec!["src/Sub/Deep/Thing.php"]);
    }

    #[test]
    fn test_resolve_php_import_no_composer() {
        let paths = vec!["Models/User.php".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);
        let psr4 = std::collections::HashMap::new(); // empty = no composer.json

        // Fallback: direct namespace→path conversion
        let result = Orchestrator::resolve_php_import_indexed("Models\\User", &psr4, &index);
        assert_eq!(result, vec!["Models/User.php"]);
    }

    #[test]
    fn test_resolve_php_import_fully_qualified() {
        let paths = vec!["src/Models/User.php".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);
        let mut psr4 = std::collections::HashMap::new();
        psr4.insert("App\\".to_string(), "src/".to_string());

        // Leading backslash (fully qualified) should be stripped
        let result = Orchestrator::resolve_php_import_indexed("\\App\\Models\\User", &psr4, &index);
        assert_eq!(result, vec!["src/Models/User.php"]);
    }

    #[test]
    fn test_resolve_php_import_nonexistent() {
        let paths = vec!["src/Models/User.php".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);
        let mut psr4 = std::collections::HashMap::new();
        psr4.insert("App\\".to_string(), "src/".to_string());

        let result = Orchestrator::resolve_php_import_indexed("App\\Missing\\Class", &psr4, &index);
        assert!(result.is_empty());
    }

    // ── C/C++ include resolver tests ──────────────────────────────

    #[test]
    fn test_resolve_c_include_relative() {
        let paths = vec![
            "src/main.c".to_string(),
            "src/utils.h".to_string(),
            "include/config.h".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // #include "utils.h" from src/main.c → relative: src/utils.h
        let result = Orchestrator::resolve_c_include_indexed("utils.h", "src/main.c", &[], &index);
        assert_eq!(result, vec!["src/utils.h"]);
    }

    #[test]
    fn test_resolve_c_include_with_path() {
        let paths = vec!["src/main.c".to_string(), "src/lib/parser.h".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // #include "lib/parser.h" from src/main.c → src/lib/parser.h
        let result =
            Orchestrator::resolve_c_include_indexed("lib/parser.h", "src/main.c", &[], &index);
        assert_eq!(result, vec!["src/lib/parser.h"]);
    }

    #[test]
    fn test_resolve_c_include_via_include_path() {
        let paths = vec!["src/main.c".to_string(), "include/config.h".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);
        let include_paths = vec!["include".to_string()];

        // #include "config.h" from src/main.c — not found relative,
        // found via include path: include/config.h
        let result = Orchestrator::resolve_c_include_indexed(
            "config.h",
            "src/main.c",
            &include_paths,
            &index,
        );
        assert_eq!(result, vec!["include/config.h"]);
    }

    #[test]
    fn test_resolve_c_include_system_header_ignored() {
        let paths = vec!["src/main.c".to_string(), "src/utils.h".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // System header like <stdio.h> — not in project index, returns empty
        let result = Orchestrator::resolve_c_include_indexed("stdio.h", "src/main.c", &[], &index);
        assert!(result.is_empty());
    }

    #[test]
    fn test_resolve_c_include_suffix_fallback() {
        let paths = vec!["vendor/lib/common.h".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Not relative, not in include paths, but found via suffix index
        let result = Orchestrator::resolve_c_include_indexed(
            "vendor/lib/common.h",
            "src/main.c",
            &[],
            &index,
        );
        assert_eq!(result, vec!["vendor/lib/common.h"]);
    }

    // ── C# resolver tests ────────────────────────────────────────

    #[test]
    fn test_resolve_csharp_using_standard() {
        let paths = vec![
            "Models/User.cs".to_string(),
            "Models/Product.cs".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // using Models; → directory lookup
        let result = Orchestrator::resolve_csharp_import_indexed("Models", &index);
        assert_eq!(result.len(), 2);
        assert!(result.contains(&"Models/User.cs".to_string()));
        assert!(result.contains(&"Models/Product.cs".to_string()));
    }

    #[test]
    fn test_resolve_csharp_using_class() {
        let paths = vec!["Services/Auth/TokenService.cs".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // using Services.Auth.TokenService; → direct class file
        let result =
            Orchestrator::resolve_csharp_import_indexed("Services.Auth.TokenService", &index);
        assert_eq!(result, vec!["Services/Auth/TokenService.cs"]);
    }

    #[test]
    fn test_resolve_csharp_using_static() {
        let paths = vec!["Utils/MathHelper.cs".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // using static Utils.MathHelper.PI → strip member, resolve class
        let result =
            Orchestrator::resolve_csharp_import_indexed("static Utils.MathHelper.PI", &index);
        assert_eq!(result, vec!["Utils/MathHelper.cs"]);
    }

    #[test]
    fn test_resolve_csharp_using_alias() {
        let paths = vec!["Data/Repositories/UserRepo.cs".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // using Repo = Data.Repositories.UserRepo; → resolve aliased type
        let result = Orchestrator::resolve_csharp_import_indexed(
            "Repo = Data.Repositories.UserRepo",
            &index,
        );
        assert_eq!(result, vec!["Data/Repositories/UserRepo.cs"]);
    }

    #[test]
    fn test_resolve_csharp_system_namespace_ignored() {
        let paths = vec!["System/Console.cs".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_csharp_import_indexed("System.Collections.Generic", &index);
        assert!(result.is_empty());

        let result = Orchestrator::resolve_csharp_import_indexed(
            "Microsoft.Extensions.DependencyInjection",
            &index,
        );
        assert!(result.is_empty());
    }

    #[test]
    fn test_resolve_csharp_nonexistent() {
        let paths = vec!["Models/User.cs".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_csharp_import_indexed("Missing.Namespace", &index);
        assert!(result.is_empty());
    }

    // ── Ruby resolver tests ──────────────────────────────────────

    #[test]
    fn test_resolve_ruby_require_simple() {
        let paths = vec!["lib/models/user.rb".to_string(), "lib/utils.rb".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // require 'models/user' → lib/models/user.rb (lib/ prefix fallback)
        let result =
            Orchestrator::resolve_ruby_import_indexed("models/user", "app/main.rb", &index);
        assert_eq!(result, vec!["lib/models/user.rb"]);
    }

    #[test]
    fn test_resolve_ruby_require_relative() {
        let paths = vec![
            "app/models/user.rb".to_string(),
            "app/models/helper.rb".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // require_relative './helper' from app/models/user.rb
        let result =
            Orchestrator::resolve_ruby_import_indexed("./helper", "app/models/user.rb", &index);
        assert_eq!(result, vec!["app/models/helper.rb"]);
    }

    #[test]
    fn test_resolve_ruby_require_gem_ignored() {
        let paths = vec!["lib/app.rb".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // System gem — not in project index
        let result = Orchestrator::resolve_ruby_import_indexed("json", "lib/app.rb", &index);
        assert!(result.is_empty());
    }

    #[test]
    fn test_resolve_ruby_require_with_rb_extension() {
        let paths = vec!["lib/config.rb".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // require 'config.rb' (explicit extension)
        let result = Orchestrator::resolve_ruby_import_indexed("config.rb", "app/main.rb", &index);
        assert_eq!(result, vec!["lib/config.rb"]);
    }

    // ── Scala resolver tests ─────────────────────────────────────

    #[test]
    fn test_resolve_scala_import_standard() {
        let paths = vec!["com/example/Foo.scala".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_scala_import_indexed("com.example.Foo", &index);
        assert_eq!(result, vec!["com/example/Foo.scala"]);
    }

    #[test]
    fn test_resolve_scala_import_wildcard() {
        let paths = vec![
            "com/example/Foo.scala".to_string(),
            "com/example/Bar.scala".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_scala_import_indexed("com.example._", &index);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_resolve_scala_import_selective() {
        let paths = vec![
            "com/example/Foo.scala".to_string(),
            "com/example/Bar.scala".to_string(),
            "com/example/Baz.scala".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_scala_import_indexed("com.example.{Foo, Bar}", &index);
        assert_eq!(result.len(), 2);
        assert!(result.contains(&"com/example/Foo.scala".to_string()));
        assert!(result.contains(&"com/example/Bar.scala".to_string()));
    }

    #[test]
    fn test_resolve_scala_import_rename() {
        let paths = vec!["com/example/Foo.scala".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // Rename: Foo => MyFoo — should resolve Foo
        let result =
            Orchestrator::resolve_scala_import_indexed("com.example.{Foo => MyFoo}", &index);
        assert_eq!(result, vec!["com/example/Foo.scala"]);
    }

    #[test]
    fn test_resolve_scala_stdlib_ignored() {
        let paths = vec!["scala/collection/List.scala".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_scala_import_indexed("scala.collection.mutable._", &index);
        assert!(result.is_empty());

        let result = Orchestrator::resolve_scala_import_indexed("java.util.List", &index);
        assert!(result.is_empty());
    }

    // ── Kotlin resolver tests ────────────────────────────────────

    #[test]
    fn test_resolve_kotlin_import_standard() {
        let paths = vec!["com/example/UserService.kt".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_kotlin_import_indexed("com.example.UserService", &index);
        assert_eq!(result, vec!["com/example/UserService.kt"]);
    }

    #[test]
    fn test_resolve_kotlin_import_wildcard() {
        let paths = vec![
            "com/example/Foo.kt".to_string(),
            "com/example/Bar.kt".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_kotlin_import_indexed("com.example.*", &index);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_resolve_kotlin_stdlib_ignored() {
        let paths = vec!["kotlin/collections/List.kt".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_kotlin_import_indexed("kotlin.collections.List", &index);
        assert!(result.is_empty());

        let result =
            Orchestrator::resolve_kotlin_import_indexed("kotlinx.coroutines.launch", &index);
        assert!(result.is_empty());

        let result = Orchestrator::resolve_kotlin_import_indexed("android.os.Bundle", &index);
        assert!(result.is_empty());
    }

    // ── Zig resolver tests ──────────────────────────────────────

    #[test]
    fn test_resolve_zig_import_local() {
        let paths = vec!["src/main.zig".to_string(), "src/utils.zig".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_zig_import_indexed("utils.zig", "src/main.zig", &index);
        assert_eq!(result, vec!["src/utils.zig"]);
    }

    #[test]
    fn test_resolve_zig_import_subdirectory() {
        let paths = vec!["src/main.zig".to_string(), "src/lib/parser.zig".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_zig_import_indexed("lib/parser.zig", "src/main.zig", &index);
        assert_eq!(result, vec!["src/lib/parser.zig"]);
    }

    #[test]
    fn test_resolve_zig_std_ignored() {
        let paths = vec!["src/main.zig".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_zig_import_indexed("std", "src/main.zig", &index);
        assert!(result.is_empty());

        let result = Orchestrator::resolve_zig_import_indexed("builtin", "src/main.zig", &index);
        assert!(result.is_empty());
    }

    #[test]
    fn test_resolve_zig_nonexistent() {
        let paths = vec!["src/main.zig".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_zig_import_indexed("nonexistent.zig", "src/main.zig", &index);
        assert!(result.is_empty());
    }

    // ── Swift resolver tests ────────────────────────────────────

    #[test]
    fn test_resolve_swift_import_local_module() {
        let paths = vec![
            "Sources/MyModule/Foo.swift".to_string(),
            "Sources/MyModule/Bar.swift".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_swift_import_indexed("MyModule", &index);
        assert_eq!(result.len(), 2);
        assert!(result.contains(&"Sources/MyModule/Foo.swift".to_string()));
        assert!(result.contains(&"Sources/MyModule/Bar.swift".to_string()));
    }

    #[test]
    fn test_resolve_swift_import_single_file() {
        let paths = vec!["lib/Networking.swift".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // No Sources/Networking/ dir, falls back to Networking.swift
        let result = Orchestrator::resolve_swift_import_indexed("Networking", &index);
        assert_eq!(result, vec!["lib/Networking.swift"]);
    }

    #[test]
    fn test_resolve_swift_system_framework_ignored() {
        let paths = vec!["Sources/Foundation/fake.swift".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_swift_import_indexed("Foundation", &index);
        assert!(result.is_empty());

        let result = Orchestrator::resolve_swift_import_indexed("UIKit", &index);
        assert!(result.is_empty());

        let result = Orchestrator::resolve_swift_import_indexed("SwiftUI", &index);
        assert!(result.is_empty());
    }

    #[test]
    fn test_resolve_swift_import_submodule() {
        let paths = vec!["Sources/MyLib/Core.swift".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // `import MyLib.Core` → module = "MyLib"
        let result = Orchestrator::resolve_swift_import_indexed("MyLib.Core", &index);
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_resolve_swift_import_kind_prefix() {
        let paths = vec!["Sources/MyModule/Types.swift".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // `import class MyModule.SomeClass` → module = "MyModule"
        let result = Orchestrator::resolve_swift_import_indexed("class MyModule.SomeClass", &index);
        assert_eq!(result.len(), 1);
    }

    // ── Bash resolver tests ─────────────────────────────────────

    #[test]
    fn test_resolve_bash_source_relative() {
        let paths = vec![
            "scripts/main.sh".to_string(),
            "scripts/utils.sh".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_bash_import_indexed("./utils.sh", "scripts/main.sh", &index);
        assert_eq!(result, vec!["scripts/utils.sh"]);
    }

    #[test]
    fn test_resolve_bash_dot_source() {
        let paths = vec!["bin/run.sh".to_string(), "bin/lib/helpers.sh".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // `. lib/helpers.sh` from bin/run.sh
        let result =
            Orchestrator::resolve_bash_import_indexed("lib/helpers.sh", "bin/run.sh", &index);
        assert_eq!(result, vec!["bin/lib/helpers.sh"]);
    }

    #[test]
    fn test_resolve_bash_variable_ignored() {
        let paths = vec!["scripts/lib.sh".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_bash_import_indexed("$HOME/scripts/lib.sh", "main.sh", &index);
        assert!(result.is_empty());

        let result = Orchestrator::resolve_bash_import_indexed("${DIR}/lib.sh", "main.sh", &index);
        assert!(result.is_empty());
    }

    #[test]
    fn test_resolve_bash_nonexistent() {
        let paths = vec!["scripts/main.sh".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_bash_import_indexed("./missing.sh", "scripts/main.sh", &index);
        assert!(result.is_empty());
    }

    // =========================================================================
    // HCL/Terraform Resolver Tests
    // =========================================================================

    #[test]
    fn test_resolve_hcl_module_local() {
        let paths = vec![
            "infra/main.tf".to_string(),
            "infra/modules/vpc/main.tf".to_string(),
            "infra/modules/vpc/variables.tf".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_hcl_module_indexed("./modules/vpc", "infra/main.tf", &index);
        assert_eq!(
            result.len(),
            2,
            "Expected 2 files in modules/vpc, got: {:?}",
            result
        );
        assert!(result.contains(&"infra/modules/vpc/main.tf".to_string()));
        assert!(result.contains(&"infra/modules/vpc/variables.tf".to_string()));
    }

    #[test]
    fn test_resolve_hcl_module_parent() {
        let paths = vec![
            "infra/env/prod/main.tf".to_string(),
            "infra/networking/main.tf".to_string(),
            "infra/networking/outputs.tf".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        // From infra/env/prod, ../../networking → up to infra/env, up to infra, into networking
        let result = Orchestrator::resolve_hcl_module_indexed(
            "../../networking",
            "infra/env/prod/main.tf",
            &index,
        );
        assert_eq!(
            result.len(),
            2,
            "Expected 2 files in networking, got: {:?}",
            result
        );
        assert!(result.contains(&"infra/networking/main.tf".to_string()));
        assert!(result.contains(&"infra/networking/outputs.tf".to_string()));
    }

    #[test]
    fn test_resolve_hcl_module_registry_ignored() {
        let paths = vec!["infra/main.tf".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_hcl_module_indexed(
            "terraform-aws-modules/vpc/aws",
            "infra/main.tf",
            &index,
        );
        assert!(result.is_empty(), "Registry modules should not resolve");
    }

    #[test]
    fn test_resolve_hcl_module_git_ignored() {
        let paths = vec!["infra/main.tf".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result = Orchestrator::resolve_hcl_module_indexed(
            "git::https://example.com/module.git",
            "infra/main.tf",
            &index,
        );
        assert!(result.is_empty(), "Git modules should not resolve");
    }

    #[test]
    fn test_resolve_hcl_same_dir() {
        let paths = vec![
            "infra/main.tf".to_string(),
            "infra/network.tf".to_string(),
            "infra/variables.tf".to_string(),
        ];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_hcl_module_indexed("__same_dir__", "infra/main.tf", &index);
        assert_eq!(
            result.len(),
            2,
            "Expected 2 sibling files, got: {:?}",
            result
        );
        assert!(result.contains(&"infra/network.tf".to_string()));
        assert!(result.contains(&"infra/variables.tf".to_string()));
    }

    #[test]
    fn test_resolve_hcl_same_dir_excludes_self() {
        let paths = vec!["infra/main.tf".to_string(), "infra/network.tf".to_string()];
        let index = crate::resolver::SuffixIndex::build(&paths);

        let result =
            Orchestrator::resolve_hcl_module_indexed("__same_dir__", "infra/main.tf", &index);
        assert!(
            !result.contains(&"infra/main.tf".to_string()),
            "Source file must be excluded from __same_dir__"
        );
        assert_eq!(result, vec!["infra/network.tf"]);
    }

    #[test]
    fn test_import_resolution_context() {
        let paths = vec![
            "src/api/handlers.rs".to_string(),
            "src/neo4j/client.rs".to_string(),
        ];
        let mut ctx = crate::resolver::ImportResolutionContext::new(&paths);

        // Cache miss
        assert!(ctx
            .resolve_cache
            .get("src/main.rs", "crate::api::handlers")
            .is_none());

        // Insert + hit
        ctx.resolve_cache.insert(
            "src/main.rs".to_string(),
            "crate::api::handlers".to_string(),
            vec!["src/api/handlers.rs".to_string()],
        );
        assert!(ctx
            .resolve_cache
            .get("src/main.rs", "crate::api::handlers")
            .is_some());

        // SuffixIndex works
        assert_eq!(
            ctx.suffix_index.get("handlers.rs"),
            Some("src/api/handlers.rs")
        );
    }

    // =========================================================================
    // Confidence scoring tests
    // =========================================================================

    fn make_test_parsed_file(path: &str, func_names: &[&str]) -> ParsedFile {
        ParsedFile {
            path: path.to_string(),
            language: "rust".to_string(),
            hash: "test".to_string(),
            functions: func_names
                .iter()
                .enumerate()
                .map(|(i, name)| FunctionNode {
                    name: name.to_string(),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: path.to_string(),
                    line_start: (i as u32 + 1) * 10,
                    line_end: (i as u32 + 1) * 10 + 5,
                    docstring: None,
                    owner: None,
                })
                .collect(),
            structs: vec![],
            traits: vec![],
            enums: vec![],
            imports: vec![],
            impl_blocks: vec![],
            function_calls: vec![],
            symbols: vec![],
        }
    }

    #[test]
    fn test_score_same_file() {
        // foo calls bar, both in the same file → same-file (0.85)
        let parsed = make_test_parsed_file("src/lib.rs", &["foo", "bar"]);
        let calls = vec![FunctionCall {
            caller_id: "src/lib.rs:foo:10".to_string(),
            callee_name: "bar".to_string(),
            line: 15,
            confidence: 0.50,
            reason: "unscored".to_string(),
        }];
        let import_rels = vec![];

        let scored = Orchestrator::score_function_calls(&calls, &parsed, &import_rels, None);

        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].confidence, 0.85);
        assert_eq!(scored[0].reason, "same-file");
    }

    #[test]
    fn test_score_import_resolved_with_symbol_table() {
        // foo calls helper, helper is in "src/utils.rs" which is imported
        let parsed = make_test_parsed_file("src/lib.rs", &["foo"]);
        let calls = vec![FunctionCall {
            caller_id: "src/lib.rs:foo:10".to_string(),
            callee_name: "helper".to_string(),
            line: 15,
            confidence: 0.50,
            reason: "unscored".to_string(),
        }];
        let import_rels = vec![(
            "src/lib.rs".to_string(),
            "src/utils.rs".to_string(),
            "crate::utils".to_string(),
        )];

        // Build a symbol table with helper in src/utils.rs
        let mut ctx = crate::resolver::ImportResolutionContext::new(&[
            "src/lib.rs".to_string(),
            "src/utils.rs".to_string(),
        ]);
        ctx.symbol_table.add(
            "helper",
            "src/utils.rs:helper:1",
            "src/utils.rs",
            crate::resolver::symbol_table::SymbolType::Function,
            1,
        );

        let scored = Orchestrator::score_function_calls(&calls, &parsed, &import_rels, Some(&ctx));

        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].confidence, 0.90);
        assert_eq!(scored[0].reason, "import-resolved");
    }

    #[test]
    fn test_score_fuzzy_unique() {
        // foo calls helper, helper exists in exactly 1 file but NOT imported
        let parsed = make_test_parsed_file("src/lib.rs", &["foo"]);
        let calls = vec![FunctionCall {
            caller_id: "src/lib.rs:foo:10".to_string(),
            callee_name: "helper".to_string(),
            line: 15,
            confidence: 0.50,
            reason: "unscored".to_string(),
        }];
        let import_rels = vec![]; // No imports

        let mut ctx = crate::resolver::ImportResolutionContext::new(&[
            "src/lib.rs".to_string(),
            "src/other.rs".to_string(),
        ]);
        ctx.symbol_table.add(
            "helper",
            "src/other.rs:helper:1",
            "src/other.rs",
            crate::resolver::symbol_table::SymbolType::Function,
            1,
        );

        let scored = Orchestrator::score_function_calls(&calls, &parsed, &import_rels, Some(&ctx));

        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].confidence, 0.50);
        assert_eq!(scored[0].reason, "fuzzy-unique");
    }

    #[test]
    fn test_score_fuzzy_ambiguous() {
        // foo calls process, process exists in 2 different files, not imported
        let parsed = make_test_parsed_file("src/lib.rs", &["foo"]);
        let calls = vec![FunctionCall {
            caller_id: "src/lib.rs:foo:10".to_string(),
            callee_name: "process".to_string(),
            line: 15,
            confidence: 0.50,
            reason: "unscored".to_string(),
        }];
        let import_rels = vec![];

        let mut ctx = crate::resolver::ImportResolutionContext::new(&[
            "src/lib.rs".to_string(),
            "src/a.rs".to_string(),
            "src/b.rs".to_string(),
        ]);
        ctx.symbol_table.add(
            "process",
            "src/a.rs:process:1",
            "src/a.rs",
            crate::resolver::symbol_table::SymbolType::Function,
            1,
        );
        ctx.symbol_table.add(
            "process",
            "src/b.rs:process:10",
            "src/b.rs",
            crate::resolver::symbol_table::SymbolType::Function,
            10,
        );

        let scored = Orchestrator::score_function_calls(&calls, &parsed, &import_rels, Some(&ctx));

        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].confidence, 0.30);
        assert_eq!(scored[0].reason, "fuzzy-ambiguous");
    }

    #[test]
    fn test_score_unresolved() {
        // foo calls unknown_fn, not in symbol table at all
        let parsed = make_test_parsed_file("src/lib.rs", &["foo"]);
        let calls = vec![FunctionCall {
            caller_id: "src/lib.rs:foo:10".to_string(),
            callee_name: "unknown_fn".to_string(),
            line: 15,
            confidence: 0.50,
            reason: "unscored".to_string(),
        }];
        let import_rels = vec![];

        let ctx = crate::resolver::ImportResolutionContext::new(&["src/lib.rs".to_string()]);

        let scored = Orchestrator::score_function_calls(&calls, &parsed, &import_rels, Some(&ctx));

        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].confidence, 0.30);
        assert_eq!(scored[0].reason, "fuzzy-unresolved");
    }

    #[test]
    fn test_score_no_context_fallback() {
        // Without context, calls that are not same-file get default unscored
        let parsed = make_test_parsed_file("src/lib.rs", &["foo"]);
        let calls = vec![FunctionCall {
            caller_id: "src/lib.rs:foo:10".to_string(),
            callee_name: "external_fn".to_string(),
            line: 15,
            confidence: 0.50,
            reason: "unscored".to_string(),
        }];
        let import_rels = vec![];

        let scored = Orchestrator::score_function_calls(&calls, &parsed, &import_rels, None);

        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].confidence, 0.50);
        assert_eq!(scored[0].reason, "unscored");
    }

    // ── Batch utility validation ─────────────────────────────────

    #[tokio::test]
    async fn test_store_parsed_file_idempotent_resync() {
        // Validates that re-storing a file with MERGE pattern is idempotent:
        // storing the same file twice should NOT duplicate entities.
        //
        // NOTE: This test documents current behavior. When Plans 5/6 add
        // EXTENDS/IMPLEMENTS, a separate DELETE-then-CREATE step must be added
        // (see comment block in store_parsed_file_for_project_with_ctx).
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;

        let mock_store = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let state = mock_app_state_with_graph(mock_store.clone());
        let orch = Orchestrator::new(state).await.unwrap();

        let file_path = "/tmp/test-project/src/resync.rs".to_string();

        let parsed = ParsedFile {
            path: file_path.clone(),
            language: "rust".to_string(),
            hash: "hash1".to_string(),
            functions: vec![FunctionNode {
                name: "my_func".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: None,
                generics: vec![],
                is_async: false,
                is_unsafe: false,
                complexity: 1,
                file_path: file_path.clone(),
                line_start: 1,
                line_end: 10,
                docstring: None,
                owner: None,
            }],
            structs: vec![StructNode {
                name: "MyStruct".to_string(),
                visibility: Visibility::Public,
                generics: vec![],
                file_path: file_path.clone(),
                line_start: 20,
                line_end: 30,
                docstring: None,
                parent_class: None,
                interfaces: vec![],
            }],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec!["my_func".to_string()],
        };

        // Store once
        orch.store_parsed_file_for_project(&parsed, None)
            .await
            .unwrap();
        assert_eq!(mock_store.functions.read().await.len(), 1);
        assert_eq!(mock_store.structs_map.read().await.len(), 1);

        // Store again (re-sync) — MERGE should NOT create duplicates
        orch.store_parsed_file_for_project(&parsed, None)
            .await
            .unwrap();
        assert_eq!(
            mock_store.functions.read().await.len(),
            1,
            "MERGE should be idempotent — no duplicate functions"
        );
        assert_eq!(
            mock_store.structs_map.read().await.len(),
            1,
            "MERGE should be idempotent — no duplicate structs"
        );
    }

    #[tokio::test]
    async fn test_batch_utility_chunking_constants() {
        // Validate that our batch utility constants match the cleanup_sync_data pattern
        use crate::neo4j::batch::BATCH_SIZE;

        assert_eq!(BATCH_SIZE, 10_000, "BATCH_SIZE must be 10K per constraint");

        // Verify chunking produces expected splits
        let large_vec: Vec<u8> = vec![0; 25_001];
        let chunks: Vec<&[u8]> = large_vec.chunks(BATCH_SIZE).collect();
        assert_eq!(chunks.len(), 3, "25001 items should produce 3 chunks");
        assert_eq!(chunks[0].len(), 10_000);
        assert_eq!(chunks[1].len(), 10_000);
        assert_eq!(chunks[2].len(), 5_001);
    }

    #[tokio::test]
    async fn test_cleanup_pattern_comment_exists() {
        // Meta-test: verify that the Plans 5/6 cleanup pattern documentation
        // exists in store_parsed_file_for_project_with_ctx.
        // This ensures no one accidentally removes the guidance comment.
        let source = include_str!("runner.rs");
        assert!(
            source.contains("Plans 5 & 6: Heritage & Process relations"),
            "Cleanup pattern comment for Plans 5/6 must exist in runner.rs"
        );
        assert!(
            source.contains("DELETE stale relations for this file"),
            "DELETE pattern guidance must exist in runner.rs"
        );
        assert!(
            source.contains("run_unwind_in_chunks"),
            "Batch helper reference must exist in runner.rs"
        );
    }

    // ── T4.1: Pipeline phase separation tests ─────────────────────

    #[test]
    fn test_scan_files_finds_supported_extensions() {
        // Create a temp directory with various file types
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        // Supported files
        std::fs::write(root.join("main.rs"), "fn main() {}").unwrap();
        std::fs::write(root.join("app.ts"), "export {}").unwrap();
        std::fs::write(root.join("lib.py"), "pass").unwrap();
        std::fs::write(root.join("main.go"), "package main").unwrap();

        // Unsupported files — should be excluded
        std::fs::write(root.join("readme.md"), "# Hello").unwrap();
        std::fs::write(root.join("data.json"), "{}").unwrap();
        std::fs::write(root.join("style.css"), "body {}").unwrap();

        let entries = scan_files(root);
        assert_eq!(entries.len(), 4, "should find exactly 4 supported files");

        // Verify all entries have a language
        for entry in &entries {
            assert!(!entry.path.is_empty());
            assert!(entry.size > 0);
        }

        // Verify specific languages are detected
        let languages: Vec<String> = entries
            .iter()
            .map(|e| e.language.as_str().to_string())
            .collect();
        assert!(languages.contains(&"rust".to_string()));
        assert!(languages.contains(&"typescript".to_string()));
        assert!(languages.contains(&"python".to_string()));
        assert!(languages.contains(&"go".to_string()));
    }

    #[test]
    fn test_scan_files_respects_ignore_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        // Normal file
        std::fs::write(root.join("src.rs"), "fn f() {}").unwrap();

        // Files in ignored directories
        std::fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
        std::fs::write(
            root.join("node_modules/pkg/index.js"),
            "module.exports = {}",
        )
        .unwrap();

        std::fs::create_dir_all(root.join(".git/objects")).unwrap();
        std::fs::write(root.join(".git/objects/hook.sh"), "#!/bin/bash").unwrap();

        std::fs::create_dir_all(root.join("target/debug")).unwrap();
        std::fs::write(root.join("target/debug/build.rs"), "fn main() {}").unwrap();

        let entries = scan_files(root);
        assert_eq!(entries.len(), 1, "should only find the root src.rs");
        assert!(entries[0].path.ends_with("src.rs"));
    }

    #[test]
    fn test_scan_files_empty_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let entries = scan_files(tmp.path());
        assert!(entries.is_empty());
    }

    #[test]
    fn test_scan_files_paths_are_normalized() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::write(root.join("test.rs"), "fn x() {}").unwrap();

        let entries = scan_files(root);
        assert_eq!(entries.len(), 1);
        // Normalized paths should be absolute
        assert!(
            std::path::Path::new(&entries[0].path).is_absolute(),
            "scan_files should return absolute paths"
        );
    }

    /// T7, sous-tâche 4 — « un rescan ne recrée aucun chemin openclaw ». Le
    /// dépôt réel est atteint par un lien (la racine DÉCLARÉE) ; le chemin
    /// stocké doit être la forme déclarée, que le scan parte du lien ou du
    /// dossier réel (le watcher résout les racines qu'il surveille), et
    /// `file_uid` doit être identique par les deux chemins.
    #[cfg(unix)]
    #[test]
    fn the_stored_path_is_the_declared_form_and_the_uid_does_not_see_the_link() {
        use crate::neo4j::file_uid::{canonical_root, file_uid, relative_to_root, PathPolicy};

        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real-repo");
        std::fs::create_dir_all(real.join("src")).unwrap();
        std::fs::write(real.join("src/main.rs"), "fn main() {}").unwrap();
        let link = tmp.path().join("declared-link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let declared = link.to_string_lossy().to_string();
        let canonical = canonical_root(Some(&declared));
        assert_ne!(canonical, declared, "the fixture must go through a link");

        // Scanning FROM the link: the lexical normalization keeps the declared form.
        let via_link = scan_files(&link);
        assert_eq!(via_link.len(), 1);
        let stored_from_link = PathPolicy::new(&declared, "", true).stored(&via_link[0].path);
        assert_eq!(stored_from_link, format!("{declared}/src/main.rs"));
        assert!(
            !stored_from_link.starts_with(&canonical),
            "the real path must not leak into the stored form"
        );

        // Scanning FROM the real directory (what the watcher hands over): the
        // declared mapping brings it back to the same stored form.
        let via_real = scan_files(&real);
        assert_eq!(via_real.len(), 1);
        let stored_from_real = PathPolicy::new(&declared, "", true).stored(&via_real[0].path);
        assert_eq!(stored_from_real, stored_from_link);

        // And the identity is the same whichever path was walked.
        let project = Uuid::parse_str("00333b5f-2d0a-4467-9c98-155e55d2b7e5").unwrap();
        let rel_declared = relative_to_root(&declared, &stored_from_link).unwrap();
        let rel_real = relative_to_root(&real.to_string_lossy(), &via_real[0].path).unwrap();
        assert_eq!(
            file_uid(Some(project), &rel_declared),
            file_uid(Some(project), &rel_real)
        );
    }

    /// `normalize_path` est l'entonnoir de tout chemin écrit : s'il résolvait
    /// les liens, la forme déclarée appliquée en amont serait défaite par le
    /// premier appel en aval (il y en a huit dans le pipeline).
    #[cfg(unix)]
    #[test]
    fn normalize_path_never_resolves_a_link() {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real");
        std::fs::create_dir_all(&real).unwrap();
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let input = format!("{}/./src/../src/a.rs", link.display());
        assert_eq!(
            normalize_path(&input),
            format!("{}/src/a.rs", link.display()),
            "dots are cleaned, the link is kept"
        );
    }

    /// Le verrou : un projet NON marqué garde son vocabulaire (canonique) même
    /// quand le sync part de la racine déclarée ; marqué, il écrit la forme
    /// déclarée. Sans ce verrou, un sync entre le déploiement et
    /// `migrate file-paths --apply` créait un jumeau sous la racine déclarée
    /// pour chaque symbole touché, puis la passe des fichiers périmés
    /// supprimait les originaux avec leurs 28 833 arêtes de notes.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_unmarked_project_keeps_its_vocabulary_until_migrated() {
        use crate::neo4j::file_uid::PathPolicy;
        use crate::test_helpers::mock_app_state_with_stores;

        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real-repo");
        std::fs::create_dir_all(real.join("src")).unwrap();
        std::fs::write(real.join("src/main.rs"), "fn main() {}").unwrap();
        let link = tmp.path().join("declared-link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let declared = link.to_string_lossy().to_string();
        let canonical = PathPolicy::new(&declared, "", false).canonical_root;
        assert_ne!(canonical, declared, "the fixture must go through a link");

        let (state, neo4j, _meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();
        let mut project = crate::test_helpers::test_project_named("linked");
        project.root_path = declared.clone();
        let pid = project.id;
        // Inserted directly: an EXISTING project, not marked (create_project marks).
        neo4j.projects.write().await.insert(pid, project);

        orch.sync_directory_for_project_with_options(&link, Some(pid), Some("linked"), false)
            .await
            .unwrap();
        let paths: Vec<String> = neo4j.files.read().await.keys().cloned().collect();
        assert!(!paths.is_empty(), "the sync stored the file");
        assert!(
            paths
                .iter()
                .all(|p| p.starts_with(&format!("{canonical}/"))),
            "unmarked: the canonical vocabulary, got {paths:?}"
        );

        // Marked (what `migrate file-paths --apply` does): the declared form.
        // `--apply` runs in another process: the server sees the marker when its
        // cached policy expires (PATH_POLICY_TTL); here the cache is dropped.
        neo4j.paths_declared.write().await.insert(pid, true);
        orch.path_policies.invalidate(pid).await;
        orch.sync_directory_for_project_with_options(&link, Some(pid), Some("linked"), true)
            .await
            .unwrap();
        let paths: Vec<String> = neo4j.files.read().await.keys().cloned().collect();
        assert!(
            paths.iter().any(|p| p.starts_with(&format!("{declared}/"))),
            "marked: the declared vocabulary, got {paths:?}"
        );
    }

    /// `Orchestrator::path_policy` reads the project's vocabulary through the
    /// cache: the declared form once marked, kept as given for an unknown project.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_orchestrator_exposes_the_cached_path_policy() {
        use crate::test_helpers::mock_app_state_with_stores;

        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real-repo");
        std::fs::create_dir_all(real.join("src")).unwrap();
        let link = tmp.path().join("declared-link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let declared = link.to_string_lossy().to_string();

        let (state, neo4j, _meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();
        let mut project = crate::test_helpers::test_project_named("policy");
        project.root_path = declared.clone();
        let pid = project.id;
        neo4j.projects.write().await.insert(pid, project);
        neo4j.paths_declared.write().await.insert(pid, true);

        let policy = orch.path_policy(pid).await.unwrap();
        assert!(policy.declared, "the marker is read");
        let real_file = format!("{}/src/a.rs", real.canonicalize().unwrap().display());
        assert_eq!(policy.stored(&real_file), format!("{declared}/src/a.rs"));

        let unknown = orch.path_policy(Uuid::new_v4()).await.unwrap();
        assert!(!unknown.declared);
        assert_eq!(unknown.stored("/x/y.rs"), "/x/y.rs", "kept as given");
    }

    /// A single-file sync stores the file in the project's form when it has a
    /// project, and in the canonical form when it has none.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_single_file_sync_follows_the_project_vocabulary() {
        use crate::test_helpers::mock_app_state_with_stores;

        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real-repo");
        std::fs::create_dir_all(real.join("src")).unwrap();
        std::fs::write(real.join("src/a.rs"), "fn a() {}").unwrap();
        std::fs::write(real.join("src/b.rs"), "fn b() {}").unwrap();
        let link = tmp.path().join("declared-link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let declared = link.to_string_lossy().to_string();
        let canonical = real.canonicalize().unwrap().to_string_lossy().to_string();

        let (state, neo4j, _meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();
        let mut project = crate::test_helpers::test_project_named("single");
        project.root_path = declared.clone();
        let pid = project.id;
        neo4j.projects.write().await.insert(pid, project);
        neo4j.paths_declared.write().await.insert(pid, true);

        // With the project (marked): the declared form.
        orch.sync_file_for_project(&link.join("src/a.rs"), Some(pid), Some("single"))
            .await
            .unwrap();
        // Without a project: the canonical form, whatever path was handed over.
        orch.sync_file(&link.join("src/b.rs")).await.unwrap();

        let paths: Vec<String> = neo4j.files.read().await.keys().cloned().collect();
        assert!(
            paths.contains(&format!("{declared}/src/a.rs")),
            "project file in the declared form: {paths:?}"
        );
        assert!(
            paths.contains(&format!("{canonical}/src/b.rs")),
            "project-less file in the canonical form: {paths:?}"
        );
        assert_eq!(paths.len(), 2, "one node per file: {paths:?}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unchanged_file_retries_after_its_first_symbol_write_failed() {
        use std::sync::atomic::Ordering;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let file = root.join("reprise.rs");
        std::fs::write(&file, "pub fn temoin_reprise() {}\n").unwrap();
        let path = file.to_str().unwrap();

        let (state, graph, search) = mock_app_state_with_stores();
        let mut project = test_project_named("reprise-symboles");
        project.root_path = root.to_str().unwrap().to_string();
        graph.create_project(&project).await.unwrap();
        let orch = Orchestrator::new(state).await.unwrap();
        graph
            .fail_next_function_upsert
            .store(true, Ordering::SeqCst);

        let error = orch
            .sync_file_for_project(&file, Some(project.id), Some(&project.slug))
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("première écriture de Function interrompue"));
        assert!(graph.functions.read().await.is_empty());
        assert!(
            search.code_documents.read().await.is_empty(),
            "la génération incomplète ne doit pas être publiée dans la recherche"
        );

        // Diagnostic du rouge actuel, sans imposer de garder le File après le refus.
        let hash = graph.files.read().await.get(path).map(|f| f.hash.clone());
        let retried = orch
            .sync_file_for_project(&file, Some(project.id), Some(&project.slug))
            .await
            .unwrap();
        assert!(
            retried,
            "le fichier inchangé doit être reparsé après la panne du symbole (hash resté : {hash:?})"
        );
        let functions = graph.functions.read().await;
        assert_eq!(functions.len(), 1);
        assert!(functions.values().any(|f| f.name == "temoin_reprise"));
        let documents = search.code_documents.read().await;
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].path, path);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn directory_retries_without_indexing_after_call_graph_failure() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(
            root.join("app.rs"),
            "pub fn cible() {}\npub fn appelant() { cible(); }\n",
        )
        .unwrap();
        std::fs::write(root.join("util.rs"), "pub fn autre() {}\n").unwrap();
        let (state, graph, search) = mock_app_state_with_stores();
        let mut project = test_project_named("reprise-appels");
        project.root_path = root.to_str().unwrap().to_string();
        graph.create_project(&project).await.unwrap();
        let orch = Orchestrator::new(state).await.unwrap();
        graph
            .fail_next_call_batch
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let error = orch
            .sync_directory_for_project(&root, Some(project.id), Some(&project.slug))
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("écriture de CALLS interrompue"));
        assert_eq!(graph.functions.read().await.len(), 3);
        assert!(graph.files.read().await.values().all(|f| f.hash.is_empty()));
        assert!(search.code_documents.read().await.is_empty());

        let result = orch
            .sync_directory_for_project(&root, Some(project.id), Some(&project.slug))
            .await
            .unwrap();
        assert_eq!(result.files_synced, 2);
        assert_eq!(result.files_skipped, 0);
        assert_eq!(search.code_documents.read().await.len(), 2);
        assert!(graph
            .files
            .read()
            .await
            .values()
            .all(|f| f.hash.len() == 64));

        let result = orch
            .sync_directory_for_project(&root, Some(project.id), Some(&project.slug))
            .await
            .unwrap();
        assert_eq!(result.files_synced, 0);
        assert_eq!(result.files_skipped, 2);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn same_content_forced_sync_can_retry_failed_search_projection() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let file = root.join("recherche.rs");
        std::fs::write(&file, "pub fn temoin_index() {}\n").unwrap();
        let (state, graph, search) = mock_app_state_with_stores();
        let mut project = test_project_named("reprise-indexation");
        project.root_path = root.to_str().unwrap().to_string();
        graph.create_project(&project).await.unwrap();
        let orch = Orchestrator::new(state).await.unwrap();

        assert!(orch
            .sync_file_for_project(&file, Some(project.id), Some(&project.slug))
            .await
            .unwrap());
        search
            .fail_next_code_index
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let error = orch
            .sync_file_for_project_with_options(&file, Some(project.id), Some(&project.slug), true)
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("indexation du code interrompue"));
        assert!(graph.files.read().await.values().all(|f| f.hash.is_empty()));

        assert!(orch
            .sync_file_for_project(&file, Some(project.id), Some(&project.slug))
            .await
            .unwrap());
        assert_eq!(search.code_documents.read().await.len(), 1);
        assert!(!orch
            .sync_file_for_project(&file, Some(project.id), Some(&project.slug))
            .await
            .unwrap());
    }

    /// A relative path is anchored on the working directory, then cleaned.
    #[test]
    fn normalize_path_anchors_a_relative_path_on_the_working_directory() {
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(
            normalize_path("src/../src/a.rs"),
            cwd.join("src/a.rs").to_string_lossy().to_string()
        );
    }

    /// The scan prunes a link that leaves the project's real root — with its
    /// subtree — and keeps a link that stays inside it.
    #[cfg(unix)]
    #[test]
    fn scan_files_prunes_a_link_that_leaves_the_real_root() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.rs"), "fn secret() {}").unwrap();
        let root = tmp.path().join("repo");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/in.rs"), "fn inside() {}").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
        std::os::unix::fs::symlink(root.join("src"), root.join("alias")).unwrap();

        let names: Vec<String> = scan_files(&root).iter().map(|e| e.path.clone()).collect();
        assert!(
            !names.iter().any(|p| p.contains("secret.rs")),
            "the link to the outside is pruned: {names:?}"
        );
        assert!(
            names.iter().any(|p| p.ends_with("alias/in.rs")),
            "a link inside the root is walked: {names:?}"
        );
    }

    #[test]
    fn test_scan_files_all_language_extensions() {
        // Verify that scan_files uses SupportedLanguage::from_extension
        // which covers more extensions than the old hardcoded list
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        // Extensions that from_extension supports but old list missed
        std::fs::write(root.join("lib.mjs"), "export default {}").unwrap();
        std::fs::write(root.join("types.pyi"), "x: int").unwrap();
        std::fs::write(root.join("Rakefile.rake"), "task :default").unwrap();

        let entries = scan_files(root);
        assert_eq!(
            entries.len(),
            3,
            "from_extension should match mjs, pyi, rake"
        );
    }

    #[tokio::test]
    async fn test_read_files_loads_content_and_hash() {
        use crate::parser::SupportedLanguage;

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let content = "fn hello() {}";
        std::fs::write(root.join("hello.rs"), content).unwrap();

        let entries = vec![FileEntry {
            path: root.join("hello.rs").to_string_lossy().to_string(),
            size: content.len() as u64,
            language: SupportedLanguage::Rust,
        }];

        let files = read_files(entries).await;
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].content, content);
        assert!(!files[0].hash.is_empty());
        assert_eq!(files[0].size, content.len() as u64);

        // Verify hash is deterministic
        let tmp2 = tempfile::tempdir().unwrap();
        std::fs::write(tmp2.path().join("hello.rs"), content).unwrap();
        let entries2 = vec![FileEntry {
            path: tmp2.path().join("hello.rs").to_string_lossy().to_string(),
            size: content.len() as u64,
            language: SupportedLanguage::Rust,
        }];
        let files2 = read_files(entries2).await;
        assert_eq!(files[0].hash, files2[0].hash, "same content = same hash");
    }

    #[tokio::test]
    async fn test_read_files_skips_unreadable() {
        use crate::parser::SupportedLanguage;

        // File that doesn't exist → should be skipped, not error
        let entries = vec![FileEntry {
            path: "/nonexistent/path/ghost.rs".to_string(),
            size: 0,
            language: SupportedLanguage::Rust,
        }];

        let files = read_files(entries).await;
        assert!(files.is_empty(), "unreadable file should be skipped");
    }

    #[tokio::test]
    async fn test_read_files_preserves_language() {
        use crate::parser::SupportedLanguage;

        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("app.py"), "pass").unwrap();

        let entries = vec![FileEntry {
            path: tmp.path().join("app.py").to_string_lossy().to_string(),
            size: 4,
            language: SupportedLanguage::Python,
        }];

        let files = read_files(entries).await;
        assert_eq!(files.len(), 1);
        assert!(matches!(files[0].language, SupportedLanguage::Python));
    }

    #[test]
    fn test_file_entry_has_correct_size() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let content = "fn hello_world() { println!(\"hello\"); }";
        std::fs::write(root.join("sized.rs"), content).unwrap();

        let entries = scan_files(root);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].size, content.len() as u64);
    }

    #[test]
    fn test_chunk_by_size_basic() {
        use crate::parser::SupportedLanguage;

        // 3 files of 5MB each, budget 12MB → 2 chunks: [5+5, 5]
        let mb5 = 5 * 1024 * 1024;
        let files: Vec<FileContent> = (0..3)
            .map(|i| FileContent {
                path: format!("/tmp/file_{}.rs", i),
                content: String::new(),
                size: mb5,
                language: SupportedLanguage::Rust,
                hash: format!("h{}", i),
            })
            .collect();

        let chunks = chunk_by_size(files, 12 * 1024 * 1024);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 2); // 5+5 = 10 < 12
        assert_eq!(chunks[1].len(), 1); // 5 alone
    }

    #[test]
    fn test_chunk_by_size_oversized_file() {
        use crate::parser::SupportedLanguage;

        // One file larger than budget → gets its own chunk
        let budget = 10 * 1024 * 1024; // 10MB
        let files = vec![
            FileContent {
                path: "/tmp/small.rs".to_string(),
                content: String::new(),
                size: 1024 * 1024, // 1MB
                language: SupportedLanguage::Rust,
                hash: "h1".to_string(),
            },
            FileContent {
                path: "/tmp/huge.rs".to_string(),
                content: String::new(),
                size: 25 * 1024 * 1024, // 25MB > budget
                language: SupportedLanguage::Rust,
                hash: "h2".to_string(),
            },
            FileContent {
                path: "/tmp/small2.rs".to_string(),
                content: String::new(),
                size: 2 * 1024 * 1024, // 2MB
                language: SupportedLanguage::Rust,
                hash: "h3".to_string(),
            },
        ];

        let chunks = chunk_by_size(files, budget);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 1); // small.rs flushed before huge
        assert_eq!(chunks[1].len(), 1); // huge.rs alone
        assert_eq!(chunks[1][0].path, "/tmp/huge.rs");
        assert_eq!(chunks[2].len(), 1); // small2.rs
    }

    #[test]
    fn test_chunk_by_size_empty() {
        let chunks = chunk_by_size(vec![], 10 * 1024 * 1024);
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_chunk_by_size_all_fit_in_one() {
        use crate::parser::SupportedLanguage;

        let files: Vec<FileContent> = (0..5)
            .map(|i| FileContent {
                path: format!("/tmp/f{}.rs", i),
                content: String::new(),
                size: 1000, // tiny
                language: SupportedLanguage::Rust,
                hash: format!("h{}", i),
            })
            .collect();

        let chunks = chunk_by_size(files, CHUNK_BYTE_BUDGET);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 5);
    }

    #[test]
    fn test_chunk_by_size_exact_budget_boundary() {
        use crate::parser::SupportedLanguage;

        // 4 files of exactly 5MB, budget exactly 10MB
        // → 2 chunks: [5+5, 5+5]
        let mb5 = 5 * 1024 * 1024;
        let budget = 10 * 1024 * 1024;
        let files: Vec<FileContent> = (0..4)
            .map(|i| FileContent {
                path: format!("/tmp/f{}.rs", i),
                content: String::new(),
                size: mb5,
                language: SupportedLanguage::Rust,
                hash: format!("h{}", i),
            })
            .collect();

        let chunks = chunk_by_size(files, budget);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 2);
        assert_eq!(chunks[1].len(), 2);
    }

    #[test]
    fn test_chunk_by_size_uses_content_len_when_larger() {
        use crate::parser::SupportedLanguage;

        // If content.len() > size, chunk_by_size should use the max
        let files = vec![FileContent {
            path: "/tmp/f.rs".to_string(),
            content: "x".repeat(2 * 1024 * 1024), // 2MB content
            size: 100,                            // but size metadata says 100 bytes
            language: SupportedLanguage::Rust,
            hash: "h".to_string(),
        }];

        // Budget = 1MB → file should get its own chunk (content is 2MB)
        let chunks = chunk_by_size(files, 1024 * 1024);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 1);
    }

    #[tokio::test]
    async fn test_parse_files_extracts_symbols() {
        use crate::parser::SupportedLanguage;

        let parser = Arc::new(RwLock::new(CodeParser::new().unwrap()));
        let files = vec![FileContent {
            path: "/tmp/test_parse.rs".to_string(),
            content: r#"
                pub fn greet(name: &str) -> String {
                    format!("Hello, {}!", name)
                }

                pub struct User {
                    pub name: String,
                }
            "#
            .to_string(),
            size: 100,
            language: SupportedLanguage::Rust,
            hash: "abc123".to_string(),
        }];

        let parsed = parse_files(files, &parser).await;
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].path, "/tmp/test_parse.rs");

        // Should extract function 'greet' and struct 'User'
        assert!(
            parsed[0].functions.iter().any(|f| f.name == "greet"),
            "should find function 'greet'"
        );
        assert!(
            parsed[0].structs.iter().any(|s| s.name == "User"),
            "should find struct 'User'"
        );
    }

    #[tokio::test]
    async fn test_parse_files_handles_multiple_languages() {
        use crate::parser::SupportedLanguage;

        let parser = Arc::new(RwLock::new(CodeParser::new().unwrap()));
        let files = vec![
            FileContent {
                path: "/tmp/lib.rs".to_string(),
                content: "pub fn add(a: i32, b: i32) -> i32 { a + b }".to_string(),
                size: 44,
                language: SupportedLanguage::Rust,
                hash: "h1".to_string(),
            },
            FileContent {
                path: "/tmp/app.py".to_string(),
                content: "def hello():\n    pass\n".to_string(),
                size: 21,
                language: SupportedLanguage::Python,
                hash: "h2".to_string(),
            },
        ];

        let parsed = parse_files(files, &parser).await;
        assert_eq!(parsed.len(), 2);
        assert!(parsed[0].functions.iter().any(|f| f.name == "add"));
        assert!(parsed[1].functions.iter().any(|f| f.name == "hello"));
    }

    #[test]
    fn test_chunk_preserves_all_files() {
        use crate::parser::SupportedLanguage;

        // Ensure total file count across chunks equals input
        let files: Vec<FileContent> = (0..17)
            .map(|i| FileContent {
                path: format!("/tmp/f{}.rs", i),
                content: format!("fn f{}() {{}}", i),
                size: 3 * 1024 * 1024, // 3MB each
                language: SupportedLanguage::Rust,
                hash: format!("h{}", i),
            })
            .collect();

        let chunks = chunk_by_size(files, CHUNK_BYTE_BUDGET);
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        assert_eq!(total, 17, "all files must be present across chunks");

        // Each chunk should be ≤ 20MB
        for (i, chunk) in chunks.iter().enumerate() {
            let chunk_size: u64 = chunk.iter().map(|f| f.size).sum();
            assert!(
                chunk_size <= CHUNK_BYTE_BUDGET || chunk.len() == 1,
                "chunk {} exceeds budget: {} bytes (files: {})",
                i,
                chunk_size,
                chunk.len()
            );
        }
    }

    #[tokio::test]
    async fn test_parse_files_with_chunking_produces_same_results() {
        use crate::parser::SupportedLanguage;

        // Verify that chunked parsing produces the same results
        let parser = Arc::new(RwLock::new(CodeParser::new().unwrap()));

        let files: Vec<FileContent> = vec![
            FileContent {
                path: "/tmp/a.rs".to_string(),
                content: "pub fn alpha() {} pub fn beta() {}".to_string(),
                size: 34,
                language: SupportedLanguage::Rust,
                hash: "h1".to_string(),
            },
            FileContent {
                path: "/tmp/b.py".to_string(),
                content: "def gamma():\n    pass\n".to_string(),
                size: 21,
                language: SupportedLanguage::Python,
                hash: "h2".to_string(),
            },
        ];

        let parsed = parse_files(files, &parser).await;
        assert_eq!(parsed.len(), 2);

        // All functions should be present regardless of chunking
        let all_fns: Vec<&str> = parsed
            .iter()
            .flat_map(|p| p.functions.iter().map(|f| f.name.as_str()))
            .collect();
        assert!(all_fns.contains(&"alpha"));
        assert!(all_fns.contains(&"beta"));
        assert!(all_fns.contains(&"gamma"));
    }

    #[test]
    fn test_import_resolution_context_cross_file() {
        // Verify ImportResolutionContext works across all files
        let all_paths = vec![
            "src/main.rs".to_string(),
            "src/api/handlers.rs".to_string(),
            "src/neo4j/client.rs".to_string(),
        ];

        let mut ctx = crate::resolver::ImportResolutionContext::new(&all_paths);

        // SuffixIndex should find all files
        assert_eq!(
            ctx.suffix_index.get("handlers.rs"),
            Some("src/api/handlers.rs")
        );
        assert_eq!(
            ctx.suffix_index.get("client.rs"),
            Some("src/neo4j/client.rs")
        );

        // SymbolTable starts empty, populated incrementally
        assert_eq!(ctx.symbol_table.stats().total_definitions, 0);

        // Simulate populating from parsed files
        use crate::resolver::symbol_table::SymbolType;
        ctx.symbol_table.add(
            "handle_request",
            "src/api/handlers.rs::handle_request",
            "src/api/handlers.rs",
            SymbolType::Function,
            1,
        );
        ctx.symbol_table.add(
            "query",
            "src/neo4j/client.rs::query",
            "src/neo4j/client.rs",
            SymbolType::Function,
            1,
        );

        // Now lookups work
        let defs = ctx.symbol_table.lookup_fuzzy("handle_request");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].file_path, "src/api/handlers.rs");
    }

    #[tokio::test]
    async fn test_store_parsed_files_batch_accumulates() {
        // Verify that batch store accumulates all entities across files
        let (orch, _rx) = orch_with_bus().await;
        let mock = orch.neo4j();

        let parsed_files = vec![
            ParsedFile {
                path: "/tmp/batch_a.rs".to_string(),
                language: "rust".to_string(),
                hash: "ha".to_string(),
                functions: vec![FunctionNode {
                    name: "fn_a".to_string(),
                    file_path: "/tmp/batch_a.rs".to_string(),
                    line_start: 1,
                    line_end: 3,
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    docstring: None,
                    owner: None,
                }],
                structs: vec![],
                traits: vec![],
                enums: vec![],
                imports: vec![],
                impl_blocks: vec![],
                function_calls: vec![],
                symbols: vec![],
            },
            ParsedFile {
                path: "/tmp/batch_b.rs".to_string(),
                language: "rust".to_string(),
                hash: "hb".to_string(),
                functions: vec![FunctionNode {
                    name: "fn_b".to_string(),
                    file_path: "/tmp/batch_b.rs".to_string(),
                    line_start: 1,
                    line_end: 3,
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    docstring: None,
                    owner: None,
                }],
                structs: vec![],
                traits: vec![],
                enums: vec![],
                imports: vec![],
                impl_blocks: vec![],
                function_calls: vec![],
                symbols: vec![],
            },
        ];

        let all_paths = vec!["/tmp/batch_a.rs".to_string(), "/tmp/batch_b.rs".to_string()];
        let mut ctx = crate::resolver::ImportResolutionContext::new(&all_paths);
        ctx.populate_symbols(&parsed_files);

        let stored = orch
            .stage_parsed_files_batch(&parsed_files, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(stored.len(), 2);

        // Both files should exist
        let file_a: Option<FileNode> = mock.get_file("/tmp/batch_a.rs").await.unwrap();
        let file_b: Option<FileNode> = mock.get_file("/tmp/batch_b.rs").await.unwrap();
        assert!(file_a.is_some(), "file_a should be stored");
        assert!(file_b.is_some(), "file_b should be stored");

        // Both functions should exist (check via get_file_symbol_names)
        let symbols_a = mock.get_file_symbol_names("/tmp/batch_a.rs").await.unwrap();
        assert!(
            symbols_a.functions.contains(&"fn_a".to_string()),
            "fn_a should be stored, got: {:?}",
            symbols_a.functions
        );
        let symbols_b = mock.get_file_symbol_names("/tmp/batch_b.rs").await.unwrap();
        assert!(
            symbols_b.functions.contains(&"fn_b".to_string()),
            "fn_b should be stored, got: {:?}",
            symbols_b.functions
        );
    }

    #[tokio::test]
    async fn test_store_parsed_files_batch_empty() {
        let (orch, _rx) = orch_with_bus().await;
        let all_paths: Vec<String> = vec![];
        let mut ctx = crate::resolver::ImportResolutionContext::new(&all_paths);

        let stored = orch
            .stage_parsed_files_batch(&[], None, &mut ctx)
            .await
            .unwrap();
        assert!(stored.is_empty());
    }

    #[tokio::test]
    async fn test_parse_files_with_cache_hit() {
        use crate::parser::ast_cache::AstCache;
        use crate::parser::SupportedLanguage;

        let mut cache = AstCache::new();

        let files = vec![FileContent {
            path: "/tmp/cached.rs".to_string(),
            content: "pub fn cached_fn() {}".to_string(),
            size: 21,
            language: SupportedLanguage::Rust,
            hash: "hash_v1".to_string(),
        }];

        // First parse — cache miss
        let parsed1 = parse_files_with_cache(files.clone(), Some(&mut cache)).await;
        assert_eq!(parsed1.len(), 1);
        let stats1 = cache.stats();
        assert_eq!(stats1.misses, 1);
        assert_eq!(stats1.hits, 0);
        assert_eq!(stats1.size, 1);

        // Second parse with same content — cache hit
        let parsed2 = parse_files_with_cache(files, Some(&mut cache)).await;
        assert_eq!(parsed2.len(), 1);
        let stats2 = cache.stats();
        assert_eq!(stats2.hits, 1);
        assert_eq!(stats2.misses, 1);

        // Results should be identical
        assert_eq!(parsed1[0].path, parsed2[0].path);
        assert_eq!(parsed1[0].functions.len(), parsed2[0].functions.len());
    }

    #[tokio::test]
    async fn test_parse_files_with_cache_miss_on_changed_content() {
        use crate::parser::ast_cache::AstCache;
        use crate::parser::SupportedLanguage;

        let mut cache = AstCache::new();

        // First version
        let files_v1 = vec![FileContent {
            path: "/tmp/changing.rs".to_string(),
            content: "pub fn version_one() {}".to_string(),
            size: 23,
            language: SupportedLanguage::Rust,
            hash: "hash_v1".to_string(),
        }];
        let p1 = parse_files_with_cache(files_v1, Some(&mut cache)).await;
        assert_eq!(p1.len(), 1);

        // Second version — different hash → cache miss
        let files_v2 = vec![FileContent {
            path: "/tmp/changing.rs".to_string(),
            content: "pub fn version_two() {}".to_string(),
            size: 23,
            language: SupportedLanguage::Rust,
            hash: "hash_v2".to_string(),
        }];
        let p2 = parse_files_with_cache(files_v2, Some(&mut cache)).await;
        assert_eq!(p2.len(), 1);

        let stats = cache.stats();
        assert_eq!(stats.misses, 2); // both were misses (different hashes)
        assert_eq!(stats.hits, 0);
    }

    #[tokio::test]
    async fn test_parse_files_without_cache_still_works() {
        use crate::parser::SupportedLanguage;

        let files = vec![FileContent {
            path: "/tmp/no_cache.rs".to_string(),
            content: "pub fn no_cache() {}".to_string(),
            size: 20,
            language: SupportedLanguage::Rust,
            hash: "h".to_string(),
        }];

        // None cache — should still parse
        let parsed = parse_files_with_cache(files, None).await;
        assert_eq!(parsed.len(), 1);
    }

    /// Test that consecutive syncs with the AST cache only re-parse changed files.
    ///
    /// 1. Create 10 .rs files in a temp dir
    /// 2. First sync (force=true) → all 10 are cache misses (parsed fresh)
    /// 3. Modify 3 of the 10 files
    /// 4. Second sync (force=true) → 7 cache hits + 3 misses
    #[tokio::test]
    async fn test_sync_ast_cache_skips_unchanged_files() {
        use crate::test_helpers::mock_app_state_with_stores;
        use std::fs;

        // ── Setup: temp dir with 10 .rs files ──────────────────────
        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("src");
        fs::create_dir_all(&src_dir).unwrap();

        for i in 0..10 {
            let file_path = src_dir.join(format!("file_{}.rs", i));
            fs::write(&file_path, format!("pub fn func_{}() {{}}", i)).unwrap();
        }

        let (state, _neo4j, _meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();

        // ── First sync: all 10 files are cache misses ──────────────
        let result1 = orch
            .sync_directory_for_project_with_options(tmp.path(), None, None, true)
            .await
            .unwrap();

        assert_eq!(
            result1.files_synced, 10,
            "First sync should parse all 10 files"
        );

        let stats1 = orch.ast_cache_stats().await;
        assert_eq!(stats1.misses, 10, "All 10 files should be cache misses");
        assert_eq!(stats1.hits, 0, "No cache hits on first sync");
        assert_eq!(stats1.size, 10, "Cache should hold all 10 entries");

        // ── Modify 3 files ─────────────────────────────────────────
        for i in 0..3 {
            let file_path = src_dir.join(format!("file_{}.rs", i));
            fs::write(
                &file_path,
                format!("pub fn func_{}_v2() {{ /* updated */ }}", i),
            )
            .unwrap();
        }

        // Reset counters to isolate second sync stats
        orch.reset_ast_cache_stats().await;

        // ── Second sync: 7 cache hits + 3 misses ──────────────────
        let result2 = orch
            .sync_directory_for_project_with_options(tmp.path(), None, None, true)
            .await
            .unwrap();

        assert_eq!(
            result2.files_synced, 10,
            "All 10 files should be stored (force=true)"
        );

        let stats2 = orch.ast_cache_stats().await;
        assert_eq!(stats2.hits, 7, "7 unchanged files should be cache hits");
        assert_eq!(stats2.misses, 3, "3 modified files should be cache misses");
        // Cache has 13 entries: 10 original + 3 new (old entries have different hashes
        // and will be evicted naturally via LRU when capacity is reached)
        assert_eq!(
            stats2.size, 13,
            "Cache should hold 10 + 3 entries (old + new hashes)"
        );
    }

    /// The ingestion stream, end to end through a real sync.
    ///
    /// The contract: a phase is always reported, the run is closed by exactly
    /// one `synced`, and the number of events is bounded by the number of phases
    /// — never by the number of files. That last part is the whole reason the
    /// stream is coalesced, so it is what this test pins.
    #[tokio::test]
    async fn a_sync_emits_one_coalesced_ingestion_stream() {
        use std::fs;

        let tmp = tempfile::tempdir().unwrap();
        for i in 0..8 {
            fs::write(
                tmp.path().join(format!("f{i}.rs")),
                format!("pub fn f{i}() -> u32 {{ {i} }}"),
            )
            .unwrap();
        }

        let (orch, mut rx) = orch_with_bus().await;

        let result = orch
            .sync_directory_for_project_with_options(tmp.path(), None, None, true)
            .await
            .unwrap();

        let mut ingestion = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if event.entity_type == EventEntityType::Ingestion {
                ingestion.push(event);
            }
        }

        assert!(
            !ingestion.is_empty(),
            "a sync must report that it is working"
        );
        assert_eq!(
            ingestion[0].payload["phase"], "scanning",
            "the first thing a client hears is where the sync starts"
        );
        assert_eq!(ingestion[0].action, CrudAction::Progress);

        let last = ingestion.last().unwrap();
        assert_eq!(last.action, CrudAction::Synced, "exactly one terminator");
        assert_eq!(last.payload["phase"], "done");
        // Same counters as Project/Synced, so either event tells the same story.
        assert_eq!(last.payload["files_parsed"], result.files_synced);
        // The point of coalescing: 8 files, a handful of events.
        assert!(
            ingestion.len() <= 10,
            "8 files produced {} ingestion events — the stream depends on file count, \
             which is exactly what coalescing forbids",
            ingestion.len()
        );
        assert_eq!(
            ingestion
                .iter()
                .filter(|e| e.action == CrudAction::Synced)
                .count(),
            1,
            "a sync has one terminator, not one per file"
        );
    }

    #[test]
    fn test_rayon_pool_init_idempotent() {
        // Calling init_rayon_pool multiple times should not panic
        init_rayon_pool();
        init_rayon_pool(); // second call is a no-op
    }

    #[tokio::test]
    async fn test_parse_files_parallel_correctness() {
        use crate::parser::SupportedLanguage;

        // Parse 20 files in parallel and verify all are parsed correctly
        let parser = Arc::new(RwLock::new(CodeParser::new().unwrap()));
        let files: Vec<FileContent> = (0..20)
            .map(|i| FileContent {
                path: format!("/tmp/par_test_{}.rs", i),
                content: format!("pub fn func_{}() -> i32 {{ {} }}", i, i),
                size: 40,
                language: SupportedLanguage::Rust,
                hash: format!("h{}", i),
            })
            .collect();

        let parsed = parse_files(files, &parser).await;
        assert_eq!(parsed.len(), 20, "all 20 files should be parsed");

        // Verify each file has exactly one function with the correct name
        for i in 0..20 {
            let expected_name = format!("func_{}", i);
            let found = parsed.iter().any(|p| {
                p.path == format!("/tmp/par_test_{}.rs", i)
                    && p.functions.iter().any(|f| f.name == expected_name)
            });
            assert!(found, "should find func_{} in parsed results", i);
        }
    }

    #[tokio::test]
    async fn test_parse_files_parallel_multi_language() {
        use crate::parser::SupportedLanguage;

        let parser = Arc::new(RwLock::new(CodeParser::new().unwrap()));
        let files = vec![
            FileContent {
                path: "/tmp/a.rs".to_string(),
                content: "pub fn rust_fn() {}".to_string(),
                size: 19,
                language: SupportedLanguage::Rust,
                hash: "h1".to_string(),
            },
            FileContent {
                path: "/tmp/b.py".to_string(),
                content: "def python_fn():\n    pass\n".to_string(),
                size: 25,
                language: SupportedLanguage::Python,
                hash: "h2".to_string(),
            },
            FileContent {
                path: "/tmp/c.ts".to_string(),
                content: "export function ts_fn() {}".to_string(),
                size: 26,
                language: SupportedLanguage::TypeScript,
                hash: "h3".to_string(),
            },
            FileContent {
                path: "/tmp/d.go".to_string(),
                content: "package main\nfunc go_fn() {}".to_string(),
                size: 28,
                language: SupportedLanguage::Go,
                hash: "h4".to_string(),
            },
        ];

        let parsed = parse_files(files, &parser).await;
        assert_eq!(parsed.len(), 4, "all 4 language files should parse");

        let fn_names: Vec<&str> = parsed
            .iter()
            .flat_map(|p| p.functions.iter().map(|f| f.name.as_str()))
            .collect();
        assert!(fn_names.contains(&"rust_fn"));
        assert!(fn_names.contains(&"python_fn"));
        assert!(fn_names.contains(&"ts_fn"));
        assert!(fn_names.contains(&"go_fn"));
    }

    #[tokio::test]
    async fn test_parse_files_parallel_no_data_race() {
        use crate::parser::SupportedLanguage;

        // Run parsing 5 times to catch any potential data races
        for iteration in 0..5 {
            let parser = Arc::new(RwLock::new(CodeParser::new().unwrap()));
            let files: Vec<FileContent> = (0..50)
                .map(|i| FileContent {
                    path: format!("/tmp/race_test_{}_{}.rs", iteration, i),
                    content: format!(
                        "pub fn check_{}_{i}(x: i32) -> bool {{ x > {i} }}",
                        iteration,
                        i = i
                    ),
                    size: 50,
                    language: SupportedLanguage::Rust,
                    hash: format!("h{}", i),
                })
                .collect();

            let parsed = parse_files(files, &parser).await;
            assert_eq!(
                parsed.len(),
                50,
                "iteration {}: all 50 files should parse without data race",
                iteration
            );
        }
    }

    #[tokio::test]
    async fn test_full_pipeline_scan_read_parse() {
        // End-to-end test: scan → read → parse on real temp files
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        std::fs::write(
            root.join("math.rs"),
            "pub fn multiply(a: i32, b: i32) -> i32 { a * b }",
        )
        .unwrap();
        std::fs::write(root.join("utils.py"), "def square(x):\n    return x * x\n").unwrap();
        std::fs::write(root.join("readme.md"), "# Skip me").unwrap();

        // Phase 1: Scan
        let entries = scan_files(root);
        assert_eq!(entries.len(), 2, "scan should find .rs and .py");

        // Phase 2: Read
        let file_contents = read_files(entries).await;
        assert_eq!(file_contents.len(), 2, "read should load both files");
        for fc in &file_contents {
            assert!(!fc.content.is_empty());
            assert!(!fc.hash.is_empty());
        }

        // Phase 3: Parse
        let parser = Arc::new(RwLock::new(CodeParser::new().unwrap()));
        let parsed = parse_files(file_contents, &parser).await;
        assert_eq!(parsed.len(), 2, "parse should handle both files");

        // Verify Rust file parsed correctly
        let rs = parsed.iter().find(|p| p.path.ends_with("math.rs")).unwrap();
        assert!(rs.functions.iter().any(|f| f.name == "multiply"));

        // Verify Python file parsed correctly
        let py = parsed
            .iter()
            .find(|p| p.path.ends_with("utils.py"))
            .unwrap();
        assert!(py.functions.iter().any(|f| f.name == "square"));
    }

    // ── T8.6: Sync consistency integration tests ──────────────────

    /// Scenario 1: Add a file → verify File + symbols + IMPORTS created in Neo4j AND MeiliSearch
    #[tokio::test]
    async fn test_sync_add_file_creates_all_entities() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();

        let file_path = "/tmp/sync-test/src/lib.rs".to_string();
        let parsed = ParsedFile {
            path: file_path.clone(),
            language: "rust".to_string(),
            hash: "add-test-hash".to_string(),
            functions: vec![FunctionNode {
                name: "handler".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: Some("Response".to_string()),
                generics: vec![],
                is_async: true,
                is_unsafe: false,
                complexity: 3,
                file_path: file_path.clone(),
                line_start: 10,
                line_end: 30,
                docstring: Some("Handle request".to_string()),
                owner: None,
            }],
            structs: vec![StructNode {
                name: "Config".to_string(),
                visibility: Visibility::Public,
                generics: vec![],
                file_path: file_path.clone(),
                line_start: 1,
                line_end: 8,
                docstring: None,
                parent_class: None,
                interfaces: vec![],
            }],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![ImportNode {
                path: "serde::Deserialize".to_string(),
                alias: None,
                items: vec!["Deserialize".to_string()],
                file_path: file_path.clone(),
                line: 1,
                occurrence: 0,
            }],
            function_calls: vec![],
            symbols: vec!["handler".to_string(), "Config".to_string()],
        };

        // Store with project context so MeiliSearch gets indexed
        let project_id = uuid::Uuid::new_v4();
        orch.store_parsed_file_for_project(&parsed, Some(project_id))
            .await
            .unwrap();

        // Also manually index in MeiliSearch (normally done by sync_file_for_project)
        let doc = crate::parser::CodeParser::to_code_document(
            &parsed,
            &project_id.to_string(),
            "test-project",
        );
        orch.meili().index_code(&doc).await.unwrap();

        // ── Verify Neo4j ──
        assert_eq!(neo4j.functions.read().await.len(), 1, "1 function expected");
        assert_eq!(neo4j.structs_map.read().await.len(), 1, "1 struct expected");
        assert_eq!(neo4j.imports.read().await.len(), 1, "1 import expected");
        let file = neo4j.get_file(&file_path).await.unwrap();
        assert!(file.is_some(), "File node should exist in Neo4j");

        // ── Verify MeiliSearch ──
        let code_docs = meili.code_documents.read().await;
        assert_eq!(code_docs.len(), 1, "1 code document in MeiliSearch");
        assert_eq!(code_docs[0].path, file_path);
        assert!(code_docs[0].symbols.contains(&"handler".to_string()));
        assert!(code_docs[0].symbols.contains(&"Config".to_string()));
    }

    /// Scenario 2: Delete a file (< 50 threshold) → verify everything cleaned in Neo4j AND MeiliSearch
    #[tokio::test]
    async fn test_sync_delete_file_cleans_all() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();
        let project_id = uuid::Uuid::new_v4();
        let file_path = "/tmp/sync-test/src/delete_me.rs".to_string();

        // Step 1: Add the file
        let parsed = ParsedFile {
            path: file_path.clone(),
            language: "rust".to_string(),
            hash: "delete-test-hash".to_string(),
            functions: vec![FunctionNode {
                name: "temp_func".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: None,
                generics: vec![],
                is_async: false,
                is_unsafe: false,
                complexity: 1,
                file_path: file_path.clone(),
                line_start: 1,
                line_end: 5,
                docstring: None,
                owner: None,
            }],
            structs: vec![],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec!["temp_func".to_string()],
        };

        orch.store_parsed_file_for_project(&parsed, Some(project_id))
            .await
            .unwrap();
        let doc = crate::parser::CodeParser::to_code_document(
            &parsed,
            &project_id.to_string(),
            "test-project",
        );
        orch.meili().index_code(&doc).await.unwrap();

        // Verify file exists
        assert_eq!(neo4j.functions.read().await.len(), 1);
        assert_eq!(meili.code_documents.read().await.len(), 1);

        // Step 2: Delete the file (simulating what watcher does)
        CodeStore::delete_file(neo4j.as_ref(), &file_path)
            .await
            .unwrap();
        orch.meili().delete_code(&file_path).await.unwrap();

        // ── Verify Neo4j cleaned ──
        let file = neo4j.get_file(&file_path).await.unwrap();
        assert!(file.is_none(), "File node should be deleted from Neo4j");
        // Functions are cleaned via DETACH DELETE in the mock
        assert_eq!(
            neo4j.functions.read().await.len(),
            0,
            "Functions should be deleted"
        );

        // ── Verify MeiliSearch cleaned ──
        assert_eq!(
            meili.code_documents.read().await.len(),
            0,
            "MeiliSearch documents should be deleted"
        );
    }

    /// Scenario 3: Rename a file → old node deleted, new created with correct relations
    #[tokio::test]
    async fn test_sync_rename_file_old_deleted_new_created() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();
        let project_id = uuid::Uuid::new_v4();
        let old_path = "/tmp/sync-test/src/old_name.rs".to_string();
        let new_path = "/tmp/sync-test/src/new_name.rs".to_string();

        // Step 1: Create file with old name
        let old_parsed = ParsedFile {
            path: old_path.clone(),
            language: "rust".to_string(),
            hash: "old-hash".to_string(),
            functions: vec![FunctionNode {
                name: "my_fn".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: None,
                generics: vec![],
                is_async: false,
                is_unsafe: false,
                complexity: 1,
                file_path: old_path.clone(),
                line_start: 1,
                line_end: 5,
                docstring: None,
                owner: None,
            }],
            structs: vec![],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec!["my_fn".to_string()],
        };

        orch.store_parsed_file_for_project(&old_parsed, Some(project_id))
            .await
            .unwrap();
        let doc = crate::parser::CodeParser::to_code_document(
            &old_parsed,
            &project_id.to_string(),
            "test",
        );
        orch.meili().index_code(&doc).await.unwrap();

        // Step 2: Simulate rename = delete old + create new
        CodeStore::delete_file(neo4j.as_ref(), &old_path)
            .await
            .unwrap();
        orch.meili().delete_code(&old_path).await.unwrap();

        let new_parsed = ParsedFile {
            path: new_path.clone(),
            language: "rust".to_string(),
            hash: "new-hash".to_string(),
            functions: vec![FunctionNode {
                name: "my_fn".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: None,
                generics: vec![],
                is_async: false,
                is_unsafe: false,
                complexity: 1,
                file_path: new_path.clone(),
                line_start: 1,
                line_end: 5,
                docstring: None,
                owner: None,
            }],
            structs: vec![],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec!["my_fn".to_string()],
        };

        orch.store_parsed_file_for_project(&new_parsed, Some(project_id))
            .await
            .unwrap();
        let doc = crate::parser::CodeParser::to_code_document(
            &new_parsed,
            &project_id.to_string(),
            "test",
        );
        orch.meili().index_code(&doc).await.unwrap();

        // ── Verify old gone, new exists ──
        let old_file = neo4j.get_file(&old_path).await.unwrap();
        assert!(old_file.is_none(), "Old file should be deleted");

        let new_file = neo4j.get_file(&new_path).await.unwrap();
        assert!(new_file.is_some(), "New file should exist");

        // Function with new file_path should exist
        let funcs = neo4j.functions.read().await;
        assert_eq!(funcs.len(), 1, "Should have exactly 1 function");
        let func = funcs.values().next().unwrap();
        assert_eq!(
            func.file_path, new_path,
            "Function should reference new path"
        );

        // MeiliSearch: only new file
        let code_docs = meili.code_documents.read().await;
        assert_eq!(code_docs.len(), 1);
        assert_eq!(code_docs[0].path, new_path);
    }

    /// Scenario 4: Modify hierarchy (EXTENDS change) — forward-compatible validation
    #[tokio::test]
    async fn test_sync_heritage_change_forward_compatible() {
        // EXTENDS/IMPLEMENTS don't exist yet (Plans 5/6).
        // This test validates that the cleanup_sync_data handles them as no-ops
        // and that the pattern documentation exists for future implementation.
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, _meili) = mock_app_state_with_stores();
        let _orch = Orchestrator::new(state).await.unwrap();

        // cleanup_sync_data should handle EXTENDS/IMPLEMENTS without error
        // (forward-compatible no-ops)
        let deleted = CodeStore::cleanup_sync_data(neo4j.as_ref()).await.unwrap();
        assert_eq!(deleted, 0, "Empty store cleanup should delete 0 entities");

        // Verify the Plans 5/6 cleanup pattern documentation exists
        let source = include_str!("runner.rs");
        assert!(
            source.contains("Plans 5 & 6: Heritage & Process relations"),
            "Heritage cleanup pattern documentation must exist"
        );
    }

    /// Scenario 5: Bulk delete (>= BULK_SYNC_THRESHOLD files) → full sync path
    #[tokio::test]
    async fn test_sync_bulk_delete_triggers_full_sync_path() {
        use crate::meilisearch::traits::SearchStore;
        use crate::neo4j::models::*;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, meili) = mock_app_state_with_stores();
        let _orch = Orchestrator::new(state).await.unwrap();
        let project_id = uuid::Uuid::new_v4();

        // Create 60 files (> BULK_SYNC_THRESHOLD = 50)
        for i in 0..60 {
            let path = format!("/tmp/bulk-test/src/file_{}.rs", i);
            CodeStore::upsert_file(
                neo4j.as_ref(),
                &FileNode {
                    path: path.clone(),
                    language: "rust".to_string(),
                    hash: format!("hash_{}", i),
                    last_parsed: chrono::Utc::now(),
                    project_id: Some(project_id),
                },
            )
            .await
            .unwrap();
            // Link to project (mock uses project_files for delete_stale_files)
            CodeStore::link_file_to_project(neo4j.as_ref(), &path, project_id)
                .await
                .unwrap();
        }

        assert_eq!(neo4j.files.read().await.len(), 60);

        // Simulate keeping only 10 files (50 deletions) via delete_stale_files
        let valid_paths: Vec<String> = (0..10)
            .map(|i| format!("/tmp/bulk-test/src/file_{}.rs", i))
            .collect();

        let (files_deleted, _symbols_deleted, stale_paths) =
            CodeStore::delete_stale_files(neo4j.as_ref(), project_id, &valid_paths)
                .await
                .unwrap();

        assert_eq!(files_deleted, 50, "Should delete 50 stale files");
        assert_eq!(stale_paths.len(), 50, "Should return 50 deleted paths");
        assert_eq!(neo4j.files.read().await.len(), 10, "10 files should remain");

        // Simulate MeiliSearch cleanup for each stale path
        for path in &stale_paths {
            meili.delete_code(path).await.unwrap();
        }
    }

    /// A scan that finds nothing (missing/unmounted/empty root) must not be
    /// treated as "every file was deleted": the project graph must survive.
    #[tokio::test]
    async fn test_sync_empty_scan_does_not_purge_project() {
        use crate::neo4j::models::FileNode;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, _meili) = mock_app_state_with_stores();
        let project_id = Uuid::new_v4();
        for i in 0..3 {
            let path = format!("/tmp/empty-scan-test/src/file_{}.rs", i);
            CodeStore::upsert_file(
                neo4j.as_ref(),
                &FileNode {
                    path: path.clone(),
                    language: "rust".to_string(),
                    hash: format!("hash_{}", i),
                    last_parsed: chrono::Utc::now(),
                    project_id: Some(project_id),
                },
            )
            .await
            .unwrap();
            CodeStore::link_file_to_project(neo4j.as_ref(), &path, project_id)
                .await
                .unwrap();
        }

        let orch = Orchestrator::new(state).await.unwrap();
        let empty = tempfile::tempdir().unwrap();
        let result = orch
            .sync_directory_for_project_with_options(empty.path(), Some(project_id), None, false)
            .await
            .unwrap();

        assert_eq!(result.files_deleted, 0, "empty scan must not purge files");
        assert_eq!(neo4j.files.read().await.len(), 3);
    }

    /// Scenario 6: Add + delete simultaneously in debounce window → consistency
    #[tokio::test]
    async fn test_sync_add_delete_same_window_consistent() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();
        let project_id = uuid::Uuid::new_v4();

        let file_a = "/tmp/simul-test/src/file_a.rs".to_string();
        let file_b = "/tmp/simul-test/src/file_b.rs".to_string();

        // Create file_a and file_b
        for path in [&file_a, &file_b] {
            let parsed = ParsedFile {
                path: path.clone(),
                language: "rust".to_string(),
                hash: "hash".to_string(),
                functions: vec![FunctionNode {
                    name: format!("fn_{}", path.split('/').next_back().unwrap()),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: path.clone(),
                    line_start: 1,
                    line_end: 5,
                    docstring: None,
                    owner: None,
                }],
                structs: vec![],
                traits: vec![],
                enums: vec![],
                impl_blocks: vec![],
                imports: vec![],
                function_calls: vec![],
                symbols: vec![],
            };
            orch.store_parsed_file_for_project(&parsed, Some(project_id))
                .await
                .unwrap();
            let doc = crate::parser::CodeParser::to_code_document(
                &parsed,
                &project_id.to_string(),
                "test",
            );
            orch.meili().index_code(&doc).await.unwrap();
        }

        assert_eq!(neo4j.functions.read().await.len(), 2);
        assert_eq!(meili.code_documents.read().await.len(), 2);

        // Simulate: delete file_a + modify file_b in same window
        CodeStore::delete_file(neo4j.as_ref(), &file_a)
            .await
            .unwrap();
        orch.meili().delete_code(&file_a).await.unwrap();

        let parsed_b_modified = ParsedFile {
            path: file_b.clone(),
            language: "rust".to_string(),
            hash: "new-hash".to_string(),
            functions: vec![
                FunctionNode {
                    name: "fn_file_b.rs".to_string(),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: file_b.clone(),
                    line_start: 1,
                    line_end: 5,
                    docstring: None,
                    owner: None,
                },
                FunctionNode {
                    name: "new_func".to_string(),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: file_b.clone(),
                    line_start: 10,
                    line_end: 15,
                    docstring: None,
                    owner: None,
                },
            ],
            structs: vec![],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec![],
        };
        orch.store_parsed_file_for_project(&parsed_b_modified, Some(project_id))
            .await
            .unwrap();

        // ── Verify consistency ──
        let file_a_node = neo4j.get_file(&file_a).await.unwrap();
        assert!(file_a_node.is_none(), "file_a should be gone");

        let file_b_node = neo4j.get_file(&file_b).await.unwrap();
        assert!(file_b_node.is_some(), "file_b should exist");

        // file_b should have 2 functions now
        let funcs = neo4j.functions.read().await;
        let file_b_funcs: Vec<_> = funcs.values().filter(|f| f.file_path == file_b).collect();
        assert_eq!(file_b_funcs.len(), 2, "file_b should have 2 functions");

        // MeiliSearch: only file_b
        let code_docs = meili.code_documents.read().await;
        assert_eq!(code_docs.len(), 1);
        assert_eq!(code_docs[0].path, file_b);
    }

    /// Scenario 7: Delete file that is source of IMPORTS → IMPORTS relations cleaned
    #[tokio::test]
    async fn test_sync_delete_import_source_cleans_relations() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, _meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();

        let importer = "/tmp/import-test/src/main.rs".to_string();
        let imported = "/tmp/import-test/src/utils.rs".to_string();

        // Create both files with an import relationship
        let parsed_importer = ParsedFile {
            path: importer.clone(),
            language: "rust".to_string(),
            hash: "importer-hash".to_string(),
            functions: vec![FunctionNode {
                name: "main".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: None,
                generics: vec![],
                is_async: false,
                is_unsafe: false,
                complexity: 1,
                file_path: importer.clone(),
                line_start: 1,
                line_end: 10,
                docstring: None,
                owner: None,
            }],
            structs: vec![],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![ImportNode {
                path: "utils".to_string(),
                alias: None,
                items: vec![],
                file_path: importer.clone(),
                line: 1,
                occurrence: 0,
            }],
            function_calls: vec![],
            symbols: vec!["main".to_string()],
        };

        let parsed_imported = ParsedFile {
            path: imported.clone(),
            language: "rust".to_string(),
            hash: "imported-hash".to_string(),
            functions: vec![FunctionNode {
                name: "helper".to_string(),
                visibility: Visibility::Public,
                params: vec![],
                return_type: None,
                generics: vec![],
                is_async: false,
                is_unsafe: false,
                complexity: 1,
                file_path: imported.clone(),
                line_start: 1,
                line_end: 5,
                docstring: None,
                owner: None,
            }],
            structs: vec![],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec!["helper".to_string()],
        };

        orch.store_parsed_file_for_project(&parsed_importer, None)
            .await
            .unwrap();
        orch.store_parsed_file_for_project(&parsed_imported, None)
            .await
            .unwrap();

        assert_eq!(neo4j.functions.read().await.len(), 2);
        assert_eq!(neo4j.imports.read().await.len(), 1);

        // Delete the imported file — DETACH DELETE should clean relations
        CodeStore::delete_file(neo4j.as_ref(), &imported)
            .await
            .unwrap();

        // ── Verify ──
        let imported_node = neo4j.get_file(&imported).await.unwrap();
        assert!(imported_node.is_none(), "Imported file should be deleted");

        // The importer file and its import node should still exist
        // (the import statement in main.rs still references utils)
        let importer_node = neo4j.get_file(&importer).await.unwrap();
        assert!(importer_node.is_some(), "Importer file should still exist");
    }

    /// Scenario 8: MeiliSearch post-deletion → search returns no phantom results
    #[tokio::test]
    async fn test_sync_meilisearch_no_phantom_after_deletion() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;
        use crate::test_helpers::mock_app_state_with_stores;

        let (state, neo4j, meili) = mock_app_state_with_stores();
        let orch = Orchestrator::new(state).await.unwrap();
        let project_id = uuid::Uuid::new_v4();

        // Create 3 files
        for i in 0..3 {
            let path = format!("/tmp/phantom-test/src/file_{}.rs", i);
            let parsed = ParsedFile {
                path: path.clone(),
                language: "rust".to_string(),
                hash: format!("hash_{}", i),
                functions: vec![FunctionNode {
                    name: format!("func_{}", i),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: path.clone(),
                    line_start: 1,
                    line_end: 5,
                    docstring: None,
                    owner: None,
                }],
                structs: vec![],
                traits: vec![],
                enums: vec![],
                impl_blocks: vec![],
                imports: vec![],
                function_calls: vec![],
                symbols: vec![format!("func_{}", i)],
            };
            orch.store_parsed_file_for_project(&parsed, Some(project_id))
                .await
                .unwrap();
            let doc = crate::parser::CodeParser::to_code_document(
                &parsed,
                &project_id.to_string(),
                "test",
            );
            orch.meili().index_code(&doc).await.unwrap();
        }

        assert_eq!(meili.code_documents.read().await.len(), 3);

        // Delete file_1 from both Neo4j and MeiliSearch
        let deleted_path = "/tmp/phantom-test/src/file_1.rs";
        neo4j.delete_file(deleted_path).await.unwrap();
        orch.meili().delete_code(deleted_path).await.unwrap();

        // ── Verify no phantom documents ──
        let code_docs = meili.code_documents.read().await;
        assert_eq!(code_docs.len(), 2, "Should have 2 documents after deletion");

        // Verify deleted file is not in results
        let phantom = code_docs.iter().find(|d| d.path == deleted_path);
        assert!(
            phantom.is_none(),
            "Deleted file should not be in MeiliSearch"
        );

        // Verify remaining files are correct
        let paths: Vec<&str> = code_docs.iter().map(|d| d.path.as_str()).collect();
        assert!(paths.contains(&"/tmp/phantom-test/src/file_0.rs"));
        assert!(paths.contains(&"/tmp/phantom-test/src/file_2.rs"));

        // Search should not find the deleted file
        let results = orch.meili().search_code("func_1", 10, None).await.unwrap();
        assert!(
            results.is_empty(),
            "Search for deleted file's function should return empty"
        );
    }

    // ── Stress tests ─────────────────────────────────────────────

    #[tokio::test]
    async fn test_batch_stress_150k() {
        // Stress test: 150K total items (50K functions + 50K calls + 50K imports)
        // Validates that the mock store handles large volumes without OOM
        // and completes within a reasonable time.
        //
        // This tests the DATA PREPARATION path (Vec allocation, HashMap building,
        // chunking logic). The actual Neo4j UNWIND is tested via integration tests.
        use crate::neo4j::batch::{BoltMap, BATCH_SIZE};
        use crate::neo4j::models::*;
        use crate::parser::FunctionCall;

        let start = std::time::Instant::now();

        let mock_store = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let state = mock_app_state_with_graph(mock_store.clone());
        let _orch = Orchestrator::new(state).await.unwrap();

        let file_base = "/tmp/stress-test/src";

        // ── Phase 1: Generate and store 50K functions across 500 files ──
        // (100 functions per file × 500 files = 50,000 functions)
        for file_idx in 0..500 {
            let file_path = format!("{}/file_{}.rs", file_base, file_idx);
            let functions: Vec<FunctionNode> = (0..100)
                .map(|func_idx| FunctionNode {
                    name: format!("func_{}_{}", file_idx, func_idx),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: file_path.clone(),
                    line_start: func_idx * 10 + 1,
                    line_end: func_idx * 10 + 9,
                    docstring: None,
                    owner: None,
                })
                .collect();

            CodeStore::batch_upsert_functions(mock_store.as_ref(), &functions)
                .await
                .unwrap();
        }

        let func_count = mock_store.functions.read().await.len();
        assert_eq!(func_count, 50_000, "Should have 50K functions");
        let phase1_time = start.elapsed();
        eprintln!(
            "Phase 1 (50K functions): {:?} — {} stored",
            phase1_time, func_count
        );

        // ── Phase 2: Generate and store 50K call relationships ──
        // (100 calls per file × 500 files = 50,000 calls)
        for file_idx in 0..500 {
            let file_path = format!("{}/file_{}.rs", file_base, file_idx);
            let calls: Vec<FunctionCall> = (0..100)
                .map(|func_idx| {
                    let caller_id = format!(
                        "{}:func_{}_{}:{}",
                        file_path,
                        file_idx,
                        func_idx,
                        func_idx * 10 + 1
                    );
                    let callee_name = format!("func_{}_{}", file_idx, (func_idx + 1) % 100);
                    FunctionCall {
                        caller_id,
                        callee_name,
                        line: func_idx * 10 + 5,
                        confidence: 0.8,
                        reason: "same_file".to_string(),
                    }
                })
                .collect();

            CodeStore::batch_create_call_relationships(mock_store.as_ref(), &calls, None)
                .await
                .unwrap();
        }

        let call_count = mock_store.call_relationships.read().await.len();
        assert!(call_count > 0, "Should have call relationships");
        let phase2_time = start.elapsed();
        eprintln!(
            "Phase 2 (50K calls): {:?} — {} stored",
            phase2_time - phase1_time,
            call_count
        );

        // ── Phase 3: Generate and store 50K import relationships ──
        for file_idx in 0..500 {
            let source_path = format!("{}/file_{}.rs", file_base, file_idx);
            let rels: Vec<(String, String, String)> = (0..100)
                .map(|imp_idx| {
                    let target_path =
                        format!("{}/file_{}.rs", file_base, (file_idx + imp_idx + 1) % 500);
                    (
                        source_path.clone(),
                        target_path,
                        format!("import_{}", imp_idx),
                    )
                })
                .collect();

            CodeStore::batch_create_import_relationships(mock_store.as_ref(), &rels)
                .await
                .unwrap();
        }

        let import_count = mock_store.import_relationships.read().await.len();
        assert!(import_count > 0, "Should have import relationships");
        let phase3_time = start.elapsed();
        eprintln!(
            "Phase 3 (50K imports): {:?} — {} stored",
            phase3_time - phase2_time,
            import_count
        );

        // ── Phase 4: Validate BoltMap construction at scale ──
        // Simulate what run_unwind_in_chunks does: build 150K BoltMaps
        let items: Vec<BoltMap> = (0..150_000)
            .map(|i| {
                let mut m = BoltMap::new();
                m.insert("id".into(), format!("item-{}", i).into());
                m.insert("name".into(), format!("name-{}", i).into());
                m.insert("value".into(), (i as i64).into());
                m
            })
            .collect();

        // Verify chunking
        let chunks: Vec<&[BoltMap]> = items.chunks(BATCH_SIZE).collect();
        assert_eq!(chunks.len(), 15, "150K items / 10K = 15 chunks");
        assert_eq!(chunks[0].len(), 10_000);
        assert_eq!(chunks[14].len(), 10_000);

        let total_time = start.elapsed();
        eprintln!("Total stress test time: {:?}", total_time);
        eprintln!(
            "Total items: {} functions + {} calls + {} imports + 150K BoltMaps",
            func_count, call_count, import_count
        );

        // Must complete within 30s (typically < 2s on modern hardware)
        assert!(
            total_time.as_secs() < 30,
            "Stress test took too long: {:?} (limit: 30s)",
            total_time
        );
    }

    #[tokio::test]
    async fn test_batch_stress_cleanup_pattern() {
        // Validates that the cleanup LIMIT loop pattern scales correctly
        // with the mock store's cleanup_sync_data implementation.
        use crate::neo4j::models::*;

        let mock_store = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());

        let file_base = "/tmp/stress-cleanup/src";

        // Create 1000 functions across 10 files
        for file_idx in 0..10 {
            let file_path = format!("{}/file_{}.rs", file_base, file_idx);

            // First create the file node
            CodeStore::upsert_file(
                mock_store.as_ref(),
                &FileNode {
                    path: file_path.clone(),
                    language: "rust".to_string(),
                    hash: format!("hash_{}", file_idx),
                    last_parsed: chrono::Utc::now(),
                    project_id: None,
                },
            )
            .await
            .unwrap();

            let functions: Vec<FunctionNode> = (0..100)
                .map(|func_idx| FunctionNode {
                    name: format!("func_{}_{}", file_idx, func_idx),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: file_path.clone(),
                    line_start: func_idx * 10 + 1,
                    line_end: func_idx * 10 + 9,
                    docstring: None,
                    owner: None,
                })
                .collect();

            CodeStore::batch_upsert_functions(mock_store.as_ref(), &functions)
                .await
                .unwrap();
        }

        assert_eq!(mock_store.functions.read().await.len(), 1000);
        assert_eq!(mock_store.files.read().await.len(), 10);

        // cleanup_sync_data should remove everything
        let deleted = CodeStore::cleanup_sync_data(mock_store.as_ref())
            .await
            .unwrap();
        assert!(deleted > 0, "Should have deleted entities");

        // All code entities should be gone
        assert_eq!(
            mock_store.functions.read().await.len(),
            0,
            "All functions should be deleted"
        );
        assert_eq!(
            mock_store.files.read().await.len(),
            0,
            "All files should be deleted"
        );
    }

    // ── Heritage pipeline integration tests ─────────────────────────

    #[tokio::test]
    async fn test_heritage_extends_implements_wired_in_pipeline() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;

        let mock_store = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let state = mock_app_state_with_graph(mock_store.clone());
        let orch = Orchestrator::new(state).await.unwrap();

        let file_path = "/tmp/test-heritage/src/models.java".to_string();

        let parsed = ParsedFile {
            path: file_path.clone(),
            language: "java".to_string(),
            hash: "heritage123".to_string(),
            functions: vec![],
            structs: vec![
                // Dog extends Animal
                StructNode {
                    name: "Dog".to_string(),
                    visibility: Visibility::Public,
                    generics: vec![],
                    file_path: file_path.clone(),
                    line_start: 1,
                    line_end: 20,
                    docstring: None,
                    parent_class: Some("Animal".to_string()),
                    interfaces: vec!["Serializable".to_string(), "Comparable".to_string()],
                },
                // Cat extends Animal implements Serializable
                StructNode {
                    name: "Cat".to_string(),
                    visibility: Visibility::Public,
                    generics: vec![],
                    file_path: file_path.clone(),
                    line_start: 30,
                    line_end: 50,
                    docstring: None,
                    parent_class: Some("Animal".to_string()),
                    interfaces: vec!["Serializable".to_string()],
                },
                // Animal — no parent, no interfaces
                StructNode {
                    name: "Animal".to_string(),
                    visibility: Visibility::Public,
                    generics: vec![],
                    file_path: file_path.clone(),
                    line_start: 60,
                    line_end: 80,
                    docstring: None,
                    parent_class: None,
                    interfaces: vec![],
                },
            ],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec![],
        };

        orch.store_parsed_file_for_project(&parsed, None)
            .await
            .unwrap();

        // Verify EXTENDS relationships
        let cr = mock_store.call_relationships.read().await;

        let dog_extends = cr
            .get("extends:Dog")
            .expect("Dog should have an extends edge");
        assert_eq!(
            dog_extends,
            &vec!["Animal".to_string()],
            "Dog extends Animal"
        );

        let cat_extends = cr
            .get("extends:Cat")
            .expect("Cat should have an extends edge");
        assert_eq!(
            cat_extends,
            &vec!["Animal".to_string()],
            "Cat extends Animal"
        );

        assert!(
            cr.get("extends:Animal").is_none(),
            "Animal has no parent class"
        );

        // Verify IMPLEMENTS relationships
        let dog_implements = cr
            .get("implements:Dog")
            .expect("Dog should have implements edges");
        assert_eq!(
            dog_implements,
            &vec!["Serializable".to_string(), "Comparable".to_string()],
            "Dog implements Serializable and Comparable"
        );

        let cat_implements = cr
            .get("implements:Cat")
            .expect("Cat should have implements edges");
        assert_eq!(
            cat_implements,
            &vec!["Serializable".to_string()],
            "Cat implements Serializable"
        );

        assert!(
            cr.get("implements:Animal").is_none(),
            "Animal implements nothing"
        );
    }

    #[tokio::test]
    async fn test_heritage_no_edges_when_no_inheritance() {
        use crate::neo4j::models::*;
        use crate::parser::ParsedFile;

        let mock_store = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let state = mock_app_state_with_graph(mock_store.clone());
        let orch = Orchestrator::new(state).await.unwrap();

        let file_path = "/tmp/test-heritage-empty/src/plain.rs".to_string();

        let parsed = ParsedFile {
            path: file_path.clone(),
            language: "rust".to_string(),
            hash: "noinherit".to_string(),
            functions: vec![],
            structs: vec![StructNode {
                name: "PlainStruct".to_string(),
                visibility: Visibility::Public,
                generics: vec![],
                file_path: file_path.clone(),
                line_start: 1,
                line_end: 10,
                docstring: None,
                parent_class: None,
                interfaces: vec![],
            }],
            traits: vec![],
            enums: vec![],
            impl_blocks: vec![],
            imports: vec![],
            function_calls: vec![],
            symbols: vec![],
        };

        orch.store_parsed_file_for_project(&parsed, None)
            .await
            .unwrap();

        // No heritage relationships should exist
        let cr = mock_store.call_relationships.read().await;
        let has_extends = cr.keys().any(|k| k.starts_with("extends:"));
        let has_implements = cr.keys().any(|k| k.starts_with("implements:"));
        assert!(!has_extends, "No extends edges for struct without parent");
        assert!(
            !has_implements,
            "No implements edges for struct without interfaces"
        );
    }
    // ---- Cognitive routing of the feature-graph utility (B-R7) ------------

    #[tokio::test]
    async fn feature_graph_model_from_the_environment_is_explicit_and_wins() {
        use crate::chat::provider::cognitive::candidates::Slot;
        use crate::runner::routing::test_support::FakeDecider;
        let graph = crate::neo4j::mock::MockGraphStore::new();
        let (decider, handle) = FakeDecider::handle(true);

        let ((provider, model), id) = Orchestrator::choose_feature_graph_model(
            &graph,
            Some("demo"),
            Some("my-model".into()),
            "prompt",
            Some(&handle),
        )
        .await;
        assert_eq!(
            model.as_deref(),
            Some("my-model"),
            "the configured model is never substituted"
        );
        assert_eq!(provider, None, "it rides on the instance the rules resolve");
        assert!(id.is_some(), "the call is still recorded");
        let seen = decider.requests();
        assert_eq!(seen[0].slot, Slot::Explicit);
        assert_eq!(seen[0].signature.class.key(), "utility.feature_graph");
    }

    #[tokio::test]
    async fn without_a_configured_model_an_applied_decision_names_the_instance_and_the_model() {
        use crate::chat::provider::cognitive::candidates::Slot;
        use crate::runner::routing::test_support::FakeDecider;
        let graph = crate::neo4j::mock::MockGraphStore::new();

        // Applied: the decider's pick (instance AND model) is what the call asks for.
        let (decider, handle) = FakeDecider::handle(true);
        let ((provider, model), _) = Orchestrator::choose_feature_graph_model(
            &graph,
            Some("demo"),
            None,
            "prompt",
            Some(&handle),
        )
        .await;
        assert_eq!(model.as_deref(), Some("fake-model"));
        assert!(
            provider.is_some(),
            "the pick's instance, not only its model"
        );
        assert_eq!(decider.requests()[0].slot, Slot::Automatic);

        // Not applied (primary / shadow): nothing asked, the rules resolve the instance.
        let (_d, handle) = FakeDecider::handle(false);
        let (requested, id) = Orchestrator::choose_feature_graph_model(
            &graph,
            Some("demo"),
            None,
            "prompt",
            Some(&handle),
        )
        .await;
        assert_eq!(requested, (None, None));
        assert!(id.is_some());

        // No handle: nothing decided.
        let (requested, id) =
            Orchestrator::choose_feature_graph_model(&graph, None, None, "p", None).await;
        assert_eq!(requested, (None, None));
        assert!(id.is_none());
    }

    /// Acceptance 3 (B18): the whole proposal goes through the registry — the resolver
    /// picks the instance (nothing configured: the built-in Claude Code, given here as
    /// the scripted provider), the factory opens ONE session on it in trust for one turn
    /// with the pinned default model, and the answer is parsed. No client is built by
    /// hand: `InteractiveClient` is gone from this module.
    #[tokio::test]
    async fn the_feature_graph_proposal_opens_its_one_shot_through_the_provider_registry() {
        use nexus_claude::agent::{AgentEvent, Cost, CostBasis, PolicyMode, StopReason};
        let graph = crate::neo4j::mock::MockGraphStore::new();
        let project = crate::test_helpers::test_project();
        graph.create_project(&project).await.unwrap();
        let fake = crate::chat::agent_runtime::fake::FakeProvider::new();
        let pusher = fake.clone();
        tokio::spawn(async move {
            while pusher.state.turns_started.lock().unwrap().is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            pusher.state.push(AgentEvent::Done {
                stop_reason: StopReason::Completed,
                subtype: Some("success".into()),
                is_error: false,
                result_text: Some(
                    "```json\n[{\"name\":\"Auth\",\"entry_function\":\"login\",\"depth\":2}]\n```"
                        .into(),
                ),
                usage: Default::default(),
                cost: Cost {
                    usd: Some(0.01),
                    basis: CostBasis::Reported,
                },
                duration_ms: 5,
                duration_api_ms: None,
                num_turns: 1,
                model: Some(DEFAULT_FEATURE_GRAPH_MODEL.into()),
                provider_session_id: Some("p-1".into()),
                structured_output: None,
                error: None,
            });
        });

        let proposals = Orchestrator::propose_feature_graphs_routed(
            &graph, project.id, None, None, &fake, true,
        )
        .await;
        assert_eq!(proposals.len(), 1, "{proposals:?}");
        assert_eq!(proposals[0].name, "Auth");
        assert_eq!(proposals[0].entry_function, "login");
        let before = {
            let specs = fake.state.opened_specs.lock().unwrap();
            assert_eq!(specs.len(), 1, "one session, through the factory");
            assert_eq!(specs[0].model.as_deref(), Some(DEFAULT_FEATURE_GRAPH_MODEL));
            assert_eq!(specs[0].max_turns, Some(1));
            assert_eq!(specs[0].policy.mode, PolicyMode::Trust);
            assert!(specs[0]
                .system_prompt
                .as_ref()
                .is_some_and(|p| p.text.contains("code architecture analyst")));
            specs.len()
        };

        // Claude Code absent and nothing else configured: no candidate, said and typed in
        // the log — an empty proposal, never a session opened by hand.
        let none = Orchestrator::propose_feature_graphs_routed(
            &graph, project.id, None, None, &fake, false,
        )
        .await;
        assert!(none.is_empty());
        assert_eq!(fake.state.opened_specs.lock().unwrap().len(), before);
    }
}
