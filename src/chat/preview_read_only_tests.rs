//! The real manager extraction and HTTP tests share this fixture. No synthetic preview pool:
//! configured records + a cache-only ProviderSource feed ManagerPool just as they do at runtime.
use super::*;
use crate::chat::agent_runtime::ProviderSource;
use crate::chat::provider::cognitive::decider::{CognitiveRouting, ProbeLog, ProbeMark};
use crate::chat::provider::cognitive::store::{DecisionFilter, RoutingArmStore};
use crate::chat::provider::cognitive::{auto_models, ConversationRoutingMode};
use crate::chat::provider::settings::InstanceRecord;
use crate::chat::types::{EffectiveCapabilities, EffectiveCause, RoutingPoolEntry};
use crate::neo4j::mock::MockGraphStore;
use async_trait::async_trait;
use nexus_claude::agent::{
    AgentProvider, AgentSession, Capabilities, ContextWindow, ContextWindowSource, CostBasis,
    ImageSupportSource, ModelInfo, ProviderError, ProviderHealth, ProviderKind, ResumeToken,
    SessionSpec,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Default)]
pub(super) struct PreviewEffects {
    pub(super) preview_calls: AtomicUsize,
    pub(super) build_attempts: AtomicUsize,
    pub(super) reservation_attempts: AtomicUsize,
    pub(super) probe_launches: AtomicUsize,
}

#[derive(Default)]
struct ProviderCalls {
    health: AtomicUsize,
    catalog: AtomicUsize,
    open: AtomicUsize,
    resume: AtomicUsize,
}

#[derive(Clone)]
pub(crate) struct CachedProvider {
    id: String,
    kind: ProviderKind,
    models: HashMap<String, Capabilities>,
    fallback: Option<Capabilities>,
    calls: Arc<ProviderCalls>,
}

pub(crate) fn caps(images: bool, live: bool) -> Capabilities {
    let mut caps = Capabilities::none();
    caps.tools = true;
    caps.images = images;
    caps.images_source = ImageSupportSource::Configured;
    caps.set_model_live = live;
    caps.context_window = Some(ContextWindow {
        value: 200_000,
        source: ContextWindowSource::Configured,
    });
    caps.cost = CostBasis::Free;
    caps
}

impl CachedProvider {
    pub(crate) fn new(id: &str, kind: ProviderKind, models: &[(&str, Capabilities)]) -> Self {
        Self {
            id: id.into(),
            kind,
            models: models
                .iter()
                .map(|(m, c)| ((*m).into(), c.clone()))
                .collect(),
            fallback: None,
            calls: Default::default(),
        }
    }

    fn with_fallback(mut self, caps: Capabilities) -> Self {
        self.fallback = Some(caps);
        self
    }

    fn assert_unused(&self) {
        assert_eq!(
            self.calls.health.load(Ordering::SeqCst),
            0,
            "health: {}",
            self.id
        );
        assert_eq!(
            self.calls.catalog.load(Ordering::SeqCst),
            0,
            "catalog: {}",
            self.id
        );
        assert_eq!(
            self.calls.open.load(Ordering::SeqCst),
            0,
            "open: {}",
            self.id
        );
        assert_eq!(
            self.calls.resume.load(Ordering::SeqCst),
            0,
            "resume: {}",
            self.id
        );
    }
}

#[async_trait]
impl AgentProvider for CachedProvider {
    fn id(&self) -> &str {
        &self.id
    }
    fn kind(&self) -> ProviderKind {
        self.kind
    }
    async fn health(&self) -> ProviderHealth {
        self.calls.health.fetch_add(1, Ordering::SeqCst);
        ProviderHealth::ok(None)
    }
    async fn catalog(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        self.calls.catalog.fetch_add(1, Ordering::SeqCst);
        Ok(Vec::new())
    }
    fn capabilities(&self, model: Option<&str>) -> Capabilities {
        self.models
            .get(model.unwrap_or("text"))
            .or(self.fallback.as_ref())
            .cloned()
            .unwrap_or_else(Capabilities::none)
    }
    async fn open(&self, _spec: SessionSpec) -> Result<Arc<dyn AgentSession>, ProviderError> {
        self.calls.open.fetch_add(1, Ordering::SeqCst);
        Err(ProviderError::unsupported("preview_must_not_open"))
    }
    async fn resume(
        &self,
        _spec: SessionSpec,
        _token: ResumeToken,
    ) -> Result<Arc<dyn AgentSession>, ProviderError> {
        self.calls.resume.fetch_add(1, Ordering::SeqCst);
        Err(ProviderError::unsupported("preview_must_not_resume"))
    }
}

struct CachedProviders(Vec<CachedProvider>);
impl ProviderSource for CachedProviders {
    fn get(&self, id: &str) -> Option<Arc<dyn AgentProvider>> {
        self.0
            .iter()
            .find(|p| p.id == id)
            .map(|p| Arc::new(p.clone()) as Arc<dyn AgentProvider>)
    }
}

pub(crate) fn record(id: &str) -> InstanceRecord {
    InstanceRecord {
        id: id.into(),
        kind: "openai_compatible".into(),
        preset: Some("llama_server".into()),
        label: id.into(),
        base_url: format!("https://preview-{id}.invalid/v1"),
        origin: format!("https://preview-{id}.invalid"),
        default_model: Some("text".into()),
        credential_ref: "none".into(),
        cost_source: "free".into(),
        auto_consent: true,
        ..Default::default()
    }
}

pub(crate) fn entry(provider: &str, model: &str) -> RoutingPoolEntry {
    RoutingPoolEntry {
        provider: provider.into(),
        model: model.into(),
    }
}

pub(crate) struct Fixture {
    pub(crate) manager: Arc<ChatManager>,
    pub(crate) graph: Arc<MockGraphStore>,
    providers: Vec<CachedProvider>,
    catalog: Arc<crate::chat::model_catalog::ModelCatalogCache>,
    ids: Vec<String>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Baseline {
    settings: HashMap<(String, String), String>,
    probes: ProbeLog,
    quota: serde_json::Value,
    health: Vec<(String, Option<bool>)>,
}

impl Fixture {
    pub(crate) async fn new(records: Vec<InstanceRecord>, providers: Vec<CachedProvider>) -> Self {
        Self::new_with_config(
            records,
            providers,
            super::ChatConfig {
                provider_path: crate::chat::config::ProviderPath::Agent,
                ..Default::default()
            },
        )
        .await
    }

    async fn new_with_config(
        records: Vec<InstanceRecord>,
        mut providers: Vec<CachedProvider>,
        config: super::ChatConfig,
    ) -> Self {
        // A warm built-in is part of the production provider source. Make it a known negative
        // for ALL catalogued models, so only the fixture's explicitly cold Q can make the pool
        // incomplete. Otherwise a permanently missing built-in would mask a regression omitting Q.
        if !providers.iter().any(|p| p.id == "claude-code") {
            providers.push(
                CachedProvider::new("claude-code", ProviderKind::ClaudeCode, &[])
                    .with_fallback(caps(false, true)),
            );
        }
        let graph = Arc::new(MockGraphStore::new());
        for record in &records {
            graph
                .put_llm_setting(
                    crate::chat::provider::settings::GLOBAL,
                    &format!(
                        "{}{}",
                        crate::chat::provider::settings::INSTANCE_PREFIX,
                        record.id
                    ),
                    &serde_json::to_string(record).unwrap(),
                )
                .await
                .unwrap();
        }
        // Actual stored settings, not just a synthetic configured decider returning None.
        graph
            .put_llm_setting(
                crate::chat::provider::settings::GLOBAL,
                "routing",
                r#"{"mode":"full","stage":"auto"}"#,
            )
            .await
            .unwrap();
        let catalog = crate::chat::model_catalog::ModelCatalogCache::new(None);
        let store = Arc::new(crate::neo4j::routing::Neo4jRoutingStore::new(graph.clone()));
        let routing = CognitiveRouting::new(store).with_claude_code_catalog(catalog.clone());
        routing.probed.lock().unwrap().insert(
            ("sentinel".into(), "untouched".into()),
            ProbeMark::Concluded,
        );
        let manager = Arc::new(
            ChatManager::new_without_memory(
                graph.clone(),
                crate::test_helpers::mock_app_state().meili,
                config,
            )
            .with_provider_source(Arc::new(CachedProviders(providers.clone())))
            .with_cognitive_routing(routing),
        );
        manager.turn_routing.configure(
            manager.cognitive_routing().unwrap().decider.clone(),
            Arc::new(crate::chat::provider::cognitive::wiring::ManagerPool(
                Arc::downgrade(&manager),
            )),
        );
        let fixture = Self {
            manager,
            graph,
            providers,
            catalog,
            ids: records
                .into_iter()
                .map(|r| r.id)
                .chain(std::iter::once("claude-code".into()))
                .collect(),
        };
        fixture.graph.preview_write_calls.store(0, Ordering::SeqCst);
        fixture
    }

    pub(crate) fn preview_call_count(&self) -> usize {
        self.manager
            .preview_effects
            .preview_calls
            .load(Ordering::SeqCst)
    }

    pub(crate) async fn baseline(&self) -> Baseline {
        // Seeding is outside the preview; counters are reset only here, before the call.
        self.graph.preview_write_calls.store(0, Ordering::SeqCst);
        self.assert_no_calls();
        self.state().await
    }

    async fn state(&self) -> Baseline {
        let routing = self.manager.cognitive_routing().unwrap();
        let generation = crate::chat::process_env::LaunchSnapshot::capture().generation;
        Baseline {
            settings: self.graph.llm_settings.read().await.clone(),
            probes: routing.probed.lock().unwrap().clone(),
            quota: serde_json::to_value(routing.quota.views()).unwrap(),
            health: self
                .ids
                .iter()
                .map(|id| {
                    (
                        id.clone(),
                        routing.health.get(id, generation, Instant::now()),
                    )
                })
                .collect(),
        }
    }

    fn assert_no_calls(&self) {
        for provider in &self.providers {
            provider.assert_unused();
        }
        assert_eq!(
            self.manager
                .preview_effects
                .build_attempts
                .load(Ordering::SeqCst),
            0,
            "cold build attempted"
        );
        assert_eq!(
            self.manager
                .preview_effects
                .reservation_attempts
                .load(Ordering::SeqCst),
            0,
            "probe reservation attempted"
        );
        assert_eq!(
            self.manager
                .preview_effects
                .probe_launches
                .load(Ordering::SeqCst),
            0,
            "probe launched"
        );
        assert_eq!(
            self.catalog.live_snapshot_calls.load(Ordering::SeqCst),
            0,
            "refresh-capable catalogue read"
        );
        assert_eq!(
            self.graph.preview_write_calls.load(Ordering::SeqCst),
            0,
            "settings/session/events/routing write attempted"
        );
    }

    pub(crate) async fn assert_read_only(&self, before: Baseline) {
        self.assert_no_calls();
        assert_eq!(
            self.state().await,
            before,
            "preview changed routing/cache/settings state"
        );
        assert!(self.manager.native_cache.read().await.is_empty());
        assert!(self.manager.native_probers.read().await.is_empty());
        assert!(self.graph.chat_sessions.read().await.is_empty());
        assert!(self.graph.chat_events.read().await.is_empty());
        assert!(self
            .graph
            .routing
            .decisions(&DecisionFilter::default())
            .await
            .unwrap()
            .is_empty());
    }

    pub(crate) async fn preview(
        &self,
        provider: &str,
        model: &str,
        mode: ConversationRoutingMode,
        pool: Option<Vec<RoutingPoolEntry>>,
    ) -> EffectiveCapabilities {
        self.manager
            .preview_effective_capabilities(
                None,
                provider.into(),
                model.into(),
                false,
                false,
                Some(mode),
                pool,
                None,
                None,
            )
            .await
            .expect("a configured, readable router must answer Some; always-None is a regression")
    }
}

#[tokio::test]
async fn a_cold_configured_provider_is_strictly_unknown_without_building_it() {
    let f = Fixture::new(vec![record("p")], vec![]).await;
    let before = f.baseline().await;
    for mode in [
        ConversationRoutingMode::Primary,
        ConversationRoutingMode::Mixed,
        ConversationRoutingMode::Full,
    ] {
        let got = f.preview("p", "text", mode, None).await;
        assert_eq!(got.images.cause, EffectiveCause::PoolUnbuilt);
        assert!(!got.images.value);
    }
    f.assert_read_only(before).await;
}

#[tokio::test]
async fn a_cached_current_non_default_model_is_positive_on_every_harness_without_io() {
    for (id, kind, stored_kind) in [
        ("p", ProviderKind::Native, "openai_compatible"),
        ("codex", ProviderKind::Codex, "codex"),
        ("acp-local", ProviderKind::Acp, "acp"),
        ("claude-code", ProviderKind::ClaudeCode, ""),
    ] {
        let mut r = record(id);
        r.kind = stored_kind.into();
        let records = if id == "claude-code" { vec![] } else { vec![r] };
        let f = Fixture::new(
            records,
            vec![CachedProvider::new(
                id,
                kind,
                &[
                    ("text", caps(false, true)),
                    ("vision-non-default", caps(true, true)),
                ],
            )],
        )
        .await;
        let before = f.baseline().await;
        for mode in [
            ConversationRoutingMode::Primary,
            ConversationRoutingMode::Mixed,
            ConversationRoutingMode::Full,
        ] {
            let got = f.preview(id, "vision-non-default", mode, None).await;
            assert!(got.images.value, "{id}/{mode:?}: {got:?}");
            assert_eq!(got.images.cause, EffectiveCause::ModelHasIt);
        }
        assert_eq!(
            f.manager.cached_set_model_live(id, "text").await,
            Some(true)
        );
        f.assert_read_only(before).await;
    }
}

#[tokio::test]
async fn full_with_a_cold_alternative_is_unknown_with_or_without_pool_and_auto_list() {
    // The warm P only reports a known negative; Q is configured but absent from both caches.
    for selection in ["all", "pool", "auto", "auto-fallback"] {
        let f = Fixture::new(
            vec![record("p"), record("q")],
            vec![CachedProvider::new(
                "p",
                ProviderKind::Native,
                &[("text", caps(false, true))],
            )],
        )
        .await;
        let pairs = vec![entry("p", "text"), entry("q", "vision")];
        let owner = if selection.starts_with("auto") {
            let list = if selection == "auto-fallback" {
                vec![entry("p", "text")]
            } else {
                pairs.clone()
            };
            auto_models::store(f.graph.as_ref(), "person-preview", &list)
                .await
                .unwrap();
            Some("person-preview".into())
        } else {
            None
        };
        let before = f.baseline().await;
        let cached = f.manager.routing_pool_read_only(None, None).await;
        assert_eq!(
            cached.missing_providers,
            vec!["q"],
            "Q alone must be cold: a missing built-in must not mask this regression"
        );
        let got = f
            .manager
            .preview_effective_capabilities(
                None,
                "p".into(),
                "text".into(),
                false,
                false,
                Some(ConversationRoutingMode::Full),
                (selection == "pool").then_some(pairs),
                owner,
                None,
            )
            .await
            .expect("configured preview must answer");
        assert_eq!(
            got.images.cause,
            EffectiveCause::PoolUnbuilt,
            "{selection}: {got:?}"
        );
        assert!(!got.images.value);
        assert_eq!(
            got.images.unavailable_reasons,
            vec!["no_images"],
            "known rejections must survive incompleteness"
        );
        f.assert_read_only(before).await;
    }
}

#[tokio::test]
async fn missing_health_is_unknown_not_unhealthy_and_a_cached_alternative_can_serve() {
    let f = Fixture::new(
        vec![record("p"), record("q")],
        vec![
            CachedProvider::new("p", ProviderKind::Native, &[("text", caps(false, true))]),
            CachedProvider::new("q", ProviderKind::Codex, &[("text", caps(true, false))]),
        ],
    )
    .await;
    let before = f.baseline().await;
    let cached = f.manager.routing_pool_read_only(None, None).await;
    assert!(cached.facts.iter().all(|facts| facts.healthy.is_none()));
    let got = f
        .preview("p", "text", ConversationRoutingMode::Full, None)
        .await;
    assert_eq!(got.images.cause, EffectiveCause::PoolHasIt);
    assert!(got.images.value);
    assert_eq!(got.images.via, vec![entry("q", "text")]);
    assert!(!got
        .images
        .unavailable_reasons
        .iter()
        .any(|r| r == "unhealthy"));
    f.assert_read_only(before).await;
}

#[tokio::test]
async fn tools_do_not_claim_live_model_switching_and_named_choices_remain_pinned() {
    for live in [false, true] {
        let f = Fixture::new(
            vec![record("p")],
            vec![CachedProvider::new(
                "p",
                ProviderKind::Native,
                &[("text", caps(false, live)), ("vision", caps(true, live))],
            )],
        )
        .await;
        let before = f.baseline().await;
        let pool = Some(vec![entry("p", "text"), entry("p", "vision")]);
        let got = f
            .manager
            .preview_effective_capabilities(
                None,
                "p".into(),
                "text".into(),
                false,
                true,
                Some(ConversationRoutingMode::Full),
                pool,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            got.images.value, live,
            "tools=true must not stand in for set_model_live: {got:?}"
        );
        assert_eq!(
            got.images.cause,
            if live {
                EffectiveCause::PoolHasIt
            } else {
                EffectiveCause::NotRouted
            }
        );
        let pinned = f
            .manager
            .preview_effective_capabilities(
                None,
                "p".into(),
                "text".into(),
                true,
                false,
                Some(ConversationRoutingMode::Full),
                None,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(pinned.images.cause, EffectiveCause::NotRouted);
        assert!(!pinned.images.value);
        f.assert_read_only(before).await;
    }
}

#[tokio::test]
async fn cached_quota_context_and_consent_rejections_are_preserved_even_with_a_cold_provider() {
    let mut denied = record("denied");
    denied.auto_consent = false;
    let mut small = caps(true, true);
    small.context_window.as_mut().unwrap().value = 1;
    let f = Fixture::new(
        vec![
            record("p"),
            record("quota"),
            denied,
            record("small"),
            record("cold"),
        ],
        vec![
            CachedProvider::new("p", ProviderKind::Native, &[("text", caps(false, true))]),
            CachedProvider::new("quota", ProviderKind::Native, &[("text", caps(true, true))]),
            CachedProvider::new(
                "denied",
                ProviderKind::Native,
                &[("text", caps(true, true))],
            ),
            CachedProvider::new("small", ProviderKind::Native, &[("text", small)]),
        ],
    )
    .await;
    let routing = f.manager.cognitive_routing().unwrap();
    routing
        .quota
        .mark_rate_limited("quota", Some(routing.quota.now_ms() + 3_600_000), None);
    let before = f.baseline().await;
    let got = f
        .preview(
            "p",
            "text",
            ConversationRoutingMode::Full,
            Some(vec![
                entry("p", "text"),
                entry("quota", "text"),
                entry("denied", "text"),
                entry("small", "text"),
                entry("cold", "text"),
            ]),
        )
        .await;
    assert_eq!(got.images.cause, EffectiveCause::PoolUnavailable);
    assert!(!got.images.value);
    assert_eq!(
        got.images.unavailable_reasons,
        vec![
            "context_too_small",
            "no_images",
            "not_allowed",
            "quota_exhausted"
        ]
    );
    f.assert_read_only(before).await;
}

#[tokio::test]
async fn unknown_and_adapter_image_facts_never_become_a_model_negative() {
    for (source, reason) in [
        (ImageSupportSource::Unknown, "images_unknown"),
        (ImageSupportSource::Adapter, "image_adapter_unavailable"),
    ] {
        let mut unknown = caps(false, true);
        unknown.images_source = source;
        let f = Fixture::new(
            vec![record("p"), record("q")],
            vec![
                CachedProvider::new("p", ProviderKind::Native, &[("text", caps(false, true))]),
                CachedProvider::new("q", ProviderKind::Native, &[("text", unknown)]),
            ],
        )
        .await;
        let before = f.baseline().await;
        let got = f
            .preview(
                "p",
                "text",
                ConversationRoutingMode::Full,
                Some(vec![entry("p", "text"), entry("q", "text")]),
            )
            .await;
        assert_eq!(got.images.cause, EffectiveCause::PoolUnavailable);
        assert_eq!(got.images.unavailable_reasons, vec![reason, "no_images"]);
        f.assert_read_only(before).await;
    }
}

#[tokio::test]
async fn an_explicit_closed_pool_does_not_inherit_unrelated_cold_provider_holes() {
    let f = Fixture::new(
        vec![record("p"), record("q")],
        vec![CachedProvider::new(
            "p",
            ProviderKind::Native,
            &[
                ("text", caps(false, true)),
                ("also-text", caps(false, true)),
            ],
        )],
    )
    .await;
    let before = f.baseline().await;
    // Q is cold, but this explicitly bounded conversation cannot reach it.
    let got = f
        .preview(
            "p",
            "text",
            ConversationRoutingMode::Full,
            Some(vec![entry("p", "text"), entry("p", "also-text")]),
        )
        .await;
    assert_eq!(got.images.cause, EffectiveCause::PoolLacksIt);
    assert!(!got.images.value);
    assert_eq!(got.images.unavailable_reasons, vec!["no_images"]);
    f.assert_read_only(before).await;
}

#[tokio::test]
async fn a_warm_image_alternative_is_reached_when_the_persons_list_cannot_read_images() {
    let f = Fixture::new(
        vec![record("p"), record("q")],
        vec![
            CachedProvider::new("p", ProviderKind::Native, &[("text", caps(false, true))]),
            CachedProvider::new("q", ProviderKind::Codex, &[("text", caps(true, false))]),
        ],
    )
    .await;
    auto_models::store(f.graph.as_ref(), "person-preview", &[entry("p", "text")])
        .await
        .unwrap();
    let before = f.baseline().await;
    let cached = f.manager.routing_pool_read_only(None, None).await;
    assert!(
        cached.missing_providers.is_empty(),
        "a cold hole must not mask fallback"
    );
    let got = f
        .manager
        .preview_effective_capabilities(
            None,
            "p".into(),
            "text".into(),
            false,
            false,
            Some(ConversationRoutingMode::Full),
            None,
            Some("person-preview".into()),
            None,
        )
        .await
        .expect("a configured preview must answer");
    assert!(got.images.value, "{got:?}");
    assert_eq!(got.images.cause, EffectiveCause::PoolHasIt);
    assert_eq!(got.images.via, vec![entry("q", "text")]);
    f.assert_read_only(before).await;
}

#[tokio::test]
async fn preview_settles_empty_singleton_and_duplicate_ticks_like_an_opening() {
    let f = Fixture::new(
        vec![record("p"), record("q")],
        vec![
            CachedProvider::new(
                "p",
                ProviderKind::Native,
                &[("text", caps(false, true)), ("vision", caps(true, false))],
            ),
            CachedProvider::new("q", ProviderKind::Codex, &[("text", caps(true, false))]),
        ],
    )
    .await;
    let before = f.baseline().await;
    let unbounded = f
        .preview("p", "text", ConversationRoutingMode::Full, None)
        .await;
    assert_eq!(unbounded.images.cause, EffectiveCause::PoolHasIt);
    assert_eq!(unbounded.images.via, vec![entry("q", "text")]);
    let empty = f
        .preview("p", "text", ConversationRoutingMode::Full, Some(vec![]))
        .await;
    assert_eq!(
        empty.images, unbounded.images,
        "[] is the same opening choice as None"
    );
    for (provider, model, pool, expected, value) in [
        // A singleton replaces the pilot pair, not just its allowed-model list. The request
        // named BOTH halves after settlement (manager opening flags derive from is_some).
        (
            "p",
            "text",
            vec![entry("p", "vision")],
            EffectiveCause::ModelHasIt,
            true,
        ),
        (
            "q",
            "text",
            vec![entry("p", "text")],
            EffectiveCause::NotRouted,
            false,
        ),
        // Deduplication/trim can itself produce the strict singleton.
        (
            "q",
            "text",
            vec![entry(" p ", " text "), entry("p", "text")],
            EffectiveCause::NotRouted,
            false,
        ),
        (
            "p",
            "text",
            vec![entry("q", "text"), entry(" q ", " text ")],
            EffectiveCause::ModelHasIt,
            true,
        ),
    ] {
        let got = f
            .preview(provider, model, ConversationRoutingMode::Full, Some(pool))
            .await;
        assert_eq!(got.images.cause, expected, "{got:?}");
        assert_eq!(got.images.value, value, "{got:?}");
        assert!(
            got.images.via.is_empty(),
            "a settled singleton is a snapshot, not a route"
        );
    }
    let unique = f
        .preview(
            "p",
            "text",
            ConversationRoutingMode::Mixed,
            Some(vec![entry("p", "text"), entry("q", "text")]),
        )
        .await;
    let duplicated = f
        .preview(
            "p",
            "text",
            ConversationRoutingMode::Mixed,
            Some(vec![
                entry("p", "text"),
                entry(" q ", " text "),
                entry("q", "text"),
            ]),
        )
        .await;
    assert_eq!(unique.images.cause, EffectiveCause::PoolHasIt);
    assert_eq!(duplicated.images, unique.images);
    f.assert_read_only(before).await;
}

/// No socket, credential resolver or CLI exists behind this concrete native prober.
/// If a regression reaches it, every attempted endpoint operation is counted and refused.
#[derive(Default)]
struct ForbiddenProbeEndpoint {
    calls: AtomicUsize,
}

#[async_trait]
impl nexus_claude::model::ModelEndpoint for ForbiddenProbeEndpoint {
    fn id(&self) -> &str {
        "p"
    }
    async fn health(&self) -> ProviderHealth {
        self.calls.fetch_add(1, Ordering::SeqCst);
        ProviderHealth::ok(None)
    }
    async fn models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(ProviderError::unsupported("preview_must_not_list_models"))
    }
    async fn complete(
        &self,
        _: nexus_claude::model::CompletionRequest,
    ) -> Result<nexus_claude::model::CompletionStream, ProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(ProviderError::unsupported("preview_must_not_complete"))
    }
    async fn probe(&self, _: &str) -> Result<nexus_claude::model::EndpointProbe, ProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(ProviderError::unsupported("preview_must_not_probe"))
    }
    async fn probe_images(&self, _: &str) -> Option<(bool, ImageSupportSource)> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        None
    }
}

#[tokio::test]
async fn a_read_only_extraction_never_reserves_even_with_a_warm_native_prober_and_all_scope() {
    use crate::chat::provider::cognitive::decider::ProbeScope;
    use nexus_claude::providers::native::{NativeConfig, NativeProvider};
    let mut unprobed = caps(false, true);
    unprobed.tools = false;
    let f = Fixture::new(
        vec![record("p")],
        vec![CachedProvider::new(
            "p",
            ProviderKind::Native,
            &[("text", unprobed)],
        )],
    )
    .await;
    let endpoint = Arc::new(ForbiddenProbeEndpoint::default());
    let native = Arc::new(NativeProvider::new(
        NativeConfig::new("p"),
        endpoint.clone(),
    ));
    f.manager
        .native_probers
        .write()
        .await
        .insert("p".into(), native.clone());
    let generation = crate::chat::process_env::LaunchSnapshot::capture().generation;
    f.manager
        .cognitive_routing()
        .unwrap()
        .health
        .put("p", generation, true, Instant::now());
    let before = f.baseline().await;
    // Public preview also uses ProbeScope::None. Exercise the SAME extractor with All
    // to prove its read_only guard independently: deleting !read_only must reserve/probe.
    let cached = f
        .manager
        .routing_pool_scoped(None, &ProbeScope::All, true, None)
        .await;
    assert!(cached.facts.iter().any(|facts| facts.provider_id == "p"
        && facts.healthy == Some(true)
        && !facts.supports_tools));
    let got = f
        .preview("p", "text", ConversationRoutingMode::Full, None)
        .await;
    assert_eq!(got.images.cause, EffectiveCause::PoolUnavailable);
    assert!(got
        .images
        .unavailable_reasons
        .iter()
        .any(|reason| reason == "no_tools"));
    assert_eq!(endpoint.calls.load(Ordering::SeqCst), 0);
    f.assert_no_calls();
    // The usual fixture expects no prober. Check identity/cardinality before removing
    // only this test's setup, so a preview insertion/replacement cannot be hidden.
    let mut probers = f.manager.native_probers.write().await;
    assert_eq!(probers.len(), 1);
    assert!(Arc::ptr_eq(probers.get("p").unwrap(), &native));
    probers.remove("p");
    drop(probers);
    f.assert_read_only(before).await;
}

#[tokio::test]
async fn an_untouched_preview_applies_the_servers_auto_default_after_settling_ticks() {
    for default_model in ["auto", "text"] {
        for mode in ["primary", "executors_only", "full"] {
            for stage in ["shadow", "advisory"] {
                let f = Fixture::new_with_config(
                    vec![record("p"), record("q")],
                    vec![
                        CachedProvider::new(
                            "p",
                            ProviderKind::Native,
                            &[("text", caps(false, true))],
                        ),
                        CachedProvider::new(
                            "q",
                            ProviderKind::Codex,
                            &[("text", caps(true, false))],
                        ),
                    ],
                    super::ChatConfig {
                        provider_path: crate::chat::config::ProviderPath::Agent,
                        default_model: default_model.into(),
                        ..Default::default()
                    },
                )
                .await;
                f.graph
                    .put_llm_setting(
                        crate::chat::provider::settings::GLOBAL,
                        "routing",
                        &serde_json::json!({"mode":mode, "stage":stage}).to_string(),
                    )
                    .await
                    .unwrap();
                let before = f.baseline().await;
                assert!(f
                    .manager
                    .routing_pool_read_only(None, None)
                    .await
                    .missing_providers
                    .is_empty());
                // No menu mode, no pin: the current pair is only the resolved default.
                // [] settles to None BEFORE the server-default helper, just as at opening.
                for pool in [None, Some(vec![])] {
                    let got = f
                        .manager
                        .preview_effective_capabilities(
                            None,
                            "p".into(),
                            "text".into(),
                            false,
                            false,
                            None,
                            pool,
                            None,
                            None,
                        )
                        .await
                        .expect("a configured preview must answer");
                    let automatic = default_model == "auto";
                    assert_eq!(
                        got.images.value, automatic,
                        "{default_model}/{mode}/{stage}: {got:?}"
                    );
                    assert_eq!(
                        got.images.cause,
                        if automatic {
                            EffectiveCause::PoolHasIt
                        } else {
                            EffectiveCause::NotRouted
                        },
                        "{default_model}/{mode}/{stage}: {got:?}"
                    );
                    assert_eq!(
                        got.images.via,
                        if automatic {
                            vec![entry("q", "text")]
                        } else {
                            vec![]
                        },
                        "{default_model}/{mode}/{stage}: {got:?}"
                    );
                }
                f.assert_read_only(before).await;
            }
        }
    }
}

#[tokio::test]
async fn the_servers_auto_default_never_overrides_an_explicit_preview_choice() {
    for stage in ["shadow", "advisory"] {
        let f = Fixture::new_with_config(
            vec![record("p"), record("q")],
            vec![
                CachedProvider::new("p", ProviderKind::Native, &[("text", caps(false, true))]),
                CachedProvider::new("q", ProviderKind::Codex, &[("text", caps(true, false))]),
            ],
            super::ChatConfig {
                provider_path: crate::chat::config::ProviderPath::Agent,
                default_model: "auto".into(),
                ..Default::default()
            },
        )
        .await;
        f.graph
            .put_llm_setting(
                crate::chat::provider::settings::GLOBAL,
                "routing",
                &serde_json::json!({"mode":"full", "stage":stage}).to_string(),
            )
            .await
            .unwrap();
        let before = f.baseline().await;
        for (explicit_model, provider_imposed, mode, pool) in [
            (false, false, Some(ConversationRoutingMode::Primary), None),
            (true, true, None, None),
            (true, false, None, None),
            // Settlement itself names BOTH halves and Primary: never standing Auto.
            (false, false, None, Some(vec![entry("p", "text")])),
        ] {
            let got = f
                .manager
                .preview_effective_capabilities(
                    None,
                    "p".into(),
                    "text".into(),
                    explicit_model,
                    provider_imposed,
                    mode,
                    pool,
                    None,
                    None,
                )
                .await
                .expect("a configured preview must answer");
            assert!(!got.images.value, "{stage}: {got:?}");
            assert_eq!(
                got.images.cause,
                EffectiveCause::NotRouted,
                "{stage}: {got:?}"
            );
            assert!(got.images.via.is_empty());
        }
        f.assert_read_only(before).await;
    }
}
