//! IMAGES57ff / RFC8ff94015: real manager/send path, no process or network.
//! Tests only: assertions use the existing event's JSON, not a future Rust field.
//! These fixtures do not pretend to exercise routing modes or a real vision model.

use super::*;
use crate::chat::agent_runtime::{fake::FakeProvider, ProviderSource};
use crate::chat::message_attachments;
use crate::neo4j::mock::MockGraphStore;
use async_trait::async_trait;
use nexus_claude::agent::{
    AgentProvider, AgentSession, CancelOutcome, CancelScope, Capabilities, EventStream,
    ImageSupportSource, InterruptOutcome, InterruptScope, ModelInfo, PermissionDecision,
    PolicyMode, ProviderError, ProviderHealth, ProviderKind, QuestionAnswer, ResumeToken,
    SessionSpec, TurnInput,
};
use serde_json::{json, Value};
use std::sync::Mutex as StdMutex;
use std::time::Duration;

const MODEL: &str = "image-diagnostic-fixture";
const PROVIDER: &str = "claude-code";

#[derive(Clone, Debug)]
struct Attempt {
    provider: String,
    model: Option<String>,
    input: TurnInput,
    evidence: Value,
    calls: Vec<&'static str>,
}

#[derive(Default)]
struct Observed {
    attempts: StdMutex<Vec<Attempt>>,
    calls: StdMutex<Vec<&'static str>>,
}

struct RecordingSession {
    inner: Arc<dyn AgentSession>,
    observed: Arc<Observed>,
    model: StdMutex<Option<String>>,
}

#[async_trait]
impl AgentSession for RecordingSession {
    fn capabilities(&self) -> &Capabilities {
        self.inner.capabilities()
    }
    fn resume_token(&self) -> Option<ResumeToken> {
        self.inner.resume_token()
    }
    async fn send_turn(&self, input: TurnInput) -> Result<EventStream, ProviderError> {
        let caps = self.inner.capabilities();
        self.observed.attempts.lock().unwrap().push(Attempt {
            provider: PROVIDER.into(),
            model: self.model.lock().unwrap().clone(),
            input: input.clone(),
            evidence: json!({"images": caps.images, "images_source": caps.images_source}),
            calls: self.observed.calls.lock().unwrap().clone(),
        });
        self.inner.send_turn(input).await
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
        self.inner.set_model(model).await?;
        *self.model.lock().unwrap() = Some(model.into());
        Ok(())
    }
    async fn set_policy_mode(
        &self,
        mode: PolicyMode,
        native: Option<&str>,
    ) -> Result<(), ProviderError> {
        self.inner.set_policy_mode(mode, native).await
    }
    fn out_of_band(&self) -> Option<EventStream> {
        self.inner.out_of_band()
    }
    async fn close(&self) -> Result<(), ProviderError> {
        self.inner.close().await
    }
}

struct RecordingProvider {
    fake: FakeProvider,
    observed: Arc<Observed>,
}

#[async_trait]
impl AgentProvider for RecordingProvider {
    fn id(&self) -> &str {
        PROVIDER
    }
    fn kind(&self) -> ProviderKind {
        self.fake.kind()
    }
    async fn health(&self) -> ProviderHealth {
        self.observed.calls.lock().unwrap().push("health");
        self.fake.health().await
    }
    async fn catalog(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        self.observed.calls.lock().unwrap().push("catalog");
        self.fake.catalog().await
    }
    fn capabilities(&self, _model: Option<&str>) -> Capabilities {
        self.fake.caps.lock().unwrap().clone()
    }
    async fn open(&self, spec: SessionSpec) -> Result<Arc<dyn AgentSession>, ProviderError> {
        self.observed.calls.lock().unwrap().push("open");
        let model = spec.model.clone();
        Ok(Arc::new(RecordingSession {
            inner: self.fake.open(spec).await?,
            observed: Arc::clone(&self.observed),
            model: StdMutex::new(model),
        }))
    }
    async fn resume(
        &self,
        _spec: SessionSpec,
        _token: ResumeToken,
    ) -> Result<Arc<dyn AgentSession>, ProviderError> {
        self.observed.calls.lock().unwrap().push("resume");
        panic!("this live-session fixture must not resume or reroute")
    }
}

impl ProviderSource for RecordingProvider {
    fn get(&self, id: &str) -> Option<Arc<dyn AgentProvider>> {
        self.observed.calls.lock().unwrap().push("provider_get");
        (id == PROVIDER).then(|| {
            Arc::new(Self {
                fake: self.fake.clone(),
                observed: Arc::clone(&self.observed),
            }) as Arc<dyn AgentProvider>
        })
    }
}

struct Rig {
    manager: ChatManager,
    graph: Arc<MockGraphStore>,
    fake: FakeProvider,
    observed: Arc<Observed>,
    sid: String,
    blobs: tempfile::TempDir,
    documents: crate::documents::store::DocumentStore,
    rx: broadcast::Receiver<ChatEvent>,
}

impl Rig {
    async fn new(
        images: bool,
        source: ImageSupportSource,
        gate: Option<Arc<super::super::provider::limits::Gate>>,
    ) -> Self {
        let graph = Arc::new(MockGraphStore::new());
        let state = crate::test_helpers::mock_app_state();
        let fake = FakeProvider::new();
        {
            let mut caps = fake.caps.lock().unwrap();
            caps.images = images;
            caps.images_source = source;
            caps.per_session_mcp = true;
        }
        let observed = Arc::new(Observed::default());
        let provider = Arc::new(RecordingProvider {
            fake: fake.clone(),
            observed: Arc::clone(&observed),
        });
        let blobs = tempfile::tempdir().unwrap();
        let documents = crate::documents::store::DocumentStore::new(blobs.path().join("blobs"));
        let mut config = tests::test_config();
        config.provider_path = crate::chat::config::ProviderPath::Agent;
        let mut manager = ChatManager::new_without_memory(graph.clone(), state.meili, config)
            .with_provider_source(provider)
            .with_document_store(documents.clone());
        if let Some(gate) = gate {
            manager = manager.with_provider_limits(gate);
        }
        let request = ChatRequest {
            cwd: blobs.path().display().to_string(),
            provider: Some(PROVIDER.into()),
            model: Some(MODEL.into()),
            permission_mode: Some("default".into()),
            ..Default::default()
        };
        let sid = manager
            .create_session(&request)
            .await
            .expect("fake opens without a turn")
            .session_id;
        let rx = manager.subscribe(&sid).await.unwrap();
        assert!(fake.state.turns_started.lock().unwrap().is_empty());
        assert!(observed.attempts.lock().unwrap().is_empty());
        Self {
            manager,
            graph,
            fake,
            observed,
            sid,
            blobs,
            documents,
            rx,
        }
    }

    async fn attachment(&self, mime: &str, readable: bool) -> String {
        use crate::documents::DocumentFormat;
        use crate::neo4j::document::Document;
        let id = Uuid::new_v4();
        // The same 1x1 PNG as agent_e2e_tests::image_tests is loaded by the real
        // ManagerTurnServices, not injected into send_turn.
        let bytes: &[u8] = &[
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
            0xda, 0x63, 0x64, 0x60, 0xf8, 0x5f, 0x0f, 0x00, 0x02, 0x87, 0x01, 0x80, 0xeb, 0x47,
            0xba, 0x92, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ];
        let sha256 = self.documents.put(bytes).unwrap();
        self.graph.documents.write().await.insert(
            id,
            Document {
                id,
                filename: "fixture.png".into(),
                format: DocumentFormat::Binary,
                sha256,
                size_bytes: bytes.len() as u64,
                page_count: 0,
                chunk_count: 0,
                warnings: vec![],
                created_at: chrono::Utc::now(),
                project_id: None,
                session_id: None,
                extracted: false,
                mime_type: Some(mime.into()),
            },
        );
        let graph: Arc<dyn GraphStore> = self.graph.clone();
        let message = message_attachments::compose(&graph, "inspect the attachment", &[id])
            .await
            .unwrap();
        if !readable {
            self.graph.documents.write().await.remove(&id);
        }
        message
    }

    async fn error(&mut self) -> Value {
        let event = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let event = self.rx.recv().await.expect("event channel remains open");
                if matches!(event, ChatEvent::Error { .. }) {
                    break event;
                }
            }
        })
        .await
        .expect("the real send path emits its refusal within 5s");
        serde_json::to_value(event).unwrap()
    }

    async fn finish(&self) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while self
                .manager
                .agent_runtime
                .get(&self.sid)
                .await
                .unwrap()
                .is_streaming
                .load(Ordering::SeqCst)
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("refused turn returns to idle");
        self.manager.close_session(&self.sid).await.unwrap();
        assert!(self.blobs.path().is_dir()); // Keep fixture storage alive through close.
    }

    fn attempted_once(&self) -> Attempt {
        let attempts = self.observed.attempts.lock().unwrap();
        assert_eq!(attempts.len(), 1, "exactly one attempted pair, no replay");
        let attempt = attempts[0].clone();
        assert_eq!(attempt.provider, PROVIDER);
        assert_eq!(attempt.model.as_deref(), Some(MODEL));
        assert!(
            attempt
                .input
                .blocks
                .iter()
                .any(|b| matches!(b, nexus_claude::agent::InputBlock::Image { .. })),
            "the refused attempt really carried an image"
        );
        assert_eq!(
            *self.observed.calls.lock().unwrap(),
            attempt.calls,
            "no second provider lookup/catalog/health/open/resume after the refusal"
        );
        assert!(
            self.fake.state.turns_started.lock().unwrap().is_empty(),
            "the fake accepted no turn"
        );
        assert_eq!(self.fake.state.opened_specs.lock().unwrap().len(), 1);
        attempt
    }
}

async fn refused_evidence(images: bool, source: ImageSupportSource) {
    let mut rig = Rig::new(images, source, None).await;
    let message = rig.attachment("image/png", true).await;
    *rig.fake.state.fail_next_turn.lock().unwrap() = Some(ProviderError::unsupported("images"));
    rig.manager.send_message(&rig.sid, &message).await.unwrap();
    let error = rig.error().await;
    let attempt = rig.attempted_once();
    let handle = rig.manager.agent_runtime.get(&rig.sid).await.unwrap();
    assert_eq!(handle.provider_id, PROVIDER);
    assert_eq!(
        handle.capabilities.images, images,
        "a refused operation must not rewrite vision"
    );
    assert_eq!(handle.capabilities.images_source, source);
    let node = rig
        .graph
        .get_chat_session(Uuid::parse_str(&rig.sid).unwrap())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(node.model, MODEL);
    let snapshot: Value = serde_json::from_str(
        node.capabilities
            .as_deref()
            .expect("persisted capability snapshot"),
    )
    .unwrap();
    assert_eq!(snapshot["images"], images);
    assert_eq!(
        snapshot["images_source"],
        serde_json::to_value(source).unwrap()
    );
    assert_eq!(error["type"], "error");
    assert_eq!(error["code"], "images_refused");
    assert_eq!(error["reason"], "unsupported", "legacy reason is retained");
    assert!(error["message"].as_str().unwrap().contains("not sent"));
    let stored = rig
        .graph
        .get_chat_events(Uuid::parse_str(&rig.sid).unwrap(), 0, 100)
        .await
        .unwrap();
    let persisted_errors: Vec<Value> = stored
        .iter()
        .filter(|e| e.event_type == "error")
        .map(|e| serde_json::from_str(&e.data).unwrap())
        .collect();
    assert_eq!(
        persisted_errors.as_slice(),
        std::slice::from_ref(&error),
        "the live error is the exact persisted/replay event"
    );
    rig.finish().await;
    // Deliberately JSON-only: compiles before the optional Rust field is introduced.
    assert_eq!(
        error["image_diagnostic"]["evidence"], attempt.evidence,
        "IMAGES57ff missing pre-send image evidence for the actually attempted pair"
    );
    if let Some(effective) = error["image_diagnostic"].get("effective") {
        assert_ne!(
            effective["cause"], "pool_lacks_it",
            "no routing pool was built in this fixture"
        );
    }
}

macro_rules! evidence_test {
    ($name:ident, $images:expr, $source:ident) => {
        #[tokio::test]
        async fn $name() {
            refused_evidence($images, ImageSupportSource::$source).await;
        }
    };
}
evidence_test!(
    unknown_refusal_keeps_the_attempted_snapshot_evidence,
    false,
    Unknown
);
evidence_test!(
    adapter_refusal_keeps_the_attempted_snapshot_evidence,
    false,
    Adapter
);
evidence_test!(
    catalog_refusal_keeps_the_attempted_snapshot_evidence,
    false,
    Catalog
);
evidence_test!(
    reported_refusal_keeps_the_attempted_snapshot_evidence,
    false,
    Reported
);
evidence_test!(
    configured_refusal_keeps_the_attempted_snapshot_evidence,
    false,
    Configured
);
evidence_test!(
    probed_refusal_keeps_the_attempted_snapshot_evidence,
    false,
    Probed
);
evidence_test!(
    a_refused_operation_does_not_turn_positive_vision_into_a_negative,
    true,
    Reported
);

#[tokio::test]
async fn unrelated_provider_quota_and_context_errors_keep_their_typed_refusals() {
    for error in [
        ProviderError::RateLimited {
            retry_after_ms: None,
            resets_at_ms: None,
        },
        ProviderError::ContextTooSmall {
            needed: Some(200),
            available: Some(100),
        },
    ] {
        let rig = Rig::new(true, ImageSupportSource::Reported, None).await;
        let message = rig.attachment("image/png", true).await;
        *rig.fake.state.fail_next_turn.lock().unwrap() = Some(error.clone());
        let refused = rig
            .manager
            .send_message(&rig.sid, &message)
            .await
            .unwrap_err();
        let typed = refused
            .chain()
            .find_map(|e| e.downcast_ref::<ProviderError>())
            .expect("typed send refusal");
        assert_eq!(typed, &error, "not transformed into an image error");
        rig.attempted_once();
        let stored = rig
            .graph
            .get_chat_events(Uuid::parse_str(&rig.sid).unwrap(), 0, 100)
            .await
            .unwrap();
        assert!(!stored.iter().any(|e| e.data.contains("images_refused")));
        rig.finish().await;
    }
}

#[tokio::test]
async fn exhausted_admission_rejects_an_image_before_any_provider_attempt() {
    use crate::chat::provider::limits::{Gate, ManualClock, MemoryStore, Policy};
    let clock = Arc::new(ManualClock::at("2026-10-21T10:00:00Z"));
    let quota =
        Arc::new(crate::chat::provider::quota::QuotaRegistry::new().with_clock(clock.clone()));
    let gate = Arc::new(
        Gate::new(clock, Arc::new(MemoryStore::new()), Policy::default()).with_quota(quota.clone()),
    );
    let rig = Rig::new(true, ImageSupportSource::Reported, Some(gate)).await;
    let reset = quota.now_ms() + 3_600_000;
    quota.mark_rate_limited(PROVIDER, Some(reset), None);
    let message = rig.attachment("image/png", true).await;
    let refused = rig
        .manager
        .send_message(&rig.sid, &message)
        .await
        .unwrap_err();
    assert!(
        matches!(refused.downcast_ref::<ProviderError>(), Some(ProviderError::RateLimited { resets_at_ms: Some(at), .. }) if *at == reset)
    );
    assert!(rig.observed.attempts.lock().unwrap().is_empty());
    let stored = rig
        .graph
        .get_chat_events(Uuid::parse_str(&rig.sid).unwrap(), 0, 100)
        .await
        .unwrap();
    assert!(!stored.iter().any(|e| e.data.contains("images_refused")));
    rig.finish().await;
}

#[tokio::test]
async fn invalid_image_and_unreadable_attachment_keep_their_legacy_reasons() {
    for (readable, expected) in [(true, "invalid"), (false, "unreadable")] {
        let mut rig = Rig::new(true, ImageSupportSource::Reported, None).await;
        let message = rig.attachment("image/png", readable).await;
        *rig.fake.state.fail_next_turn.lock().unwrap() = Some(ProviderError::invalid("image media type `image/bmp` is not one of image/png, image/jpeg, image/gif, image/webp"));
        rig.manager.send_message(&rig.sid, &message).await.unwrap();
        let error = rig.error().await;
        assert_eq!(error["code"], "images_refused");
        assert_eq!(error["reason"], expected);
        if readable {
            rig.attempted_once();
        } else {
            assert!(
                rig.observed.attempts.lock().unwrap().is_empty(),
                "unreadable never reaches send_turn"
            );
            assert!(
                rig.fake.state.fail_next_turn.lock().unwrap().is_some(),
                "the provider was not asked"
            );
        }
        rig.finish().await;
    }
}

#[tokio::test]
async fn missing_endpoint_consent_on_an_image_request_is_not_an_image_refusal() {
    use crate::chat::provider::settings::InstanceRecord;
    let mut rig = Rig::new(true, ImageSupportSource::Reported, None).await;
    // Enable the ordinary authenticated third-party guard, without a real credential.
    rig.manager.config.jwt_secret = Some("image-fixture-signing-key-not-a-credential".into());
    let record = InstanceRecord {
        id: "images-consent-fixture".into(),
        kind: "openai_compatible".into(),
        label: "Not consented".into(),
        preset: Some("llama_server".into()),
        base_url: "http://127.0.0.1:9/v1".into(),
        origin: "http://127.0.0.1:9".into(),
        default_model: Some(MODEL.into()),
        credential_ref: "none".into(),
        ..Default::default()
    };
    crate::chat::agent_e2e_tests::store_instance(&rig.graph, &record).await;
    let message = rig.attachment("image/png", true).await;
    let request = ChatRequest {
        message,
        cwd: rig.blobs.path().display().to_string(),
        provider: Some(record.id.clone()),
        model: Some(MODEL.into()),
        user_claims: Some(crate::auth::jwt::Claims::service_account(
            "images-consent-fixture",
        )),
        permission_mode: Some("default".into()),
        ..Default::default()
    };
    let refused = rig.manager.create_session(&request).await.unwrap_err();
    let failure = crate::chat::provider::errors::classify_open_error(&refused, None)
        .expect("ordinary consent refusal");
    assert_eq!(failure.status, 403);
    assert_eq!(failure.code, "endpoint_not_allowed");
    assert_ne!(failure.code, "images_refused");
    assert!(failure.to_json().get("image_diagnostic").is_none());
    assert!(rig.observed.attempts.lock().unwrap().is_empty());
    assert_eq!(
        rig.graph.chat_sessions.read().await.len(),
        1,
        "no second session was opened"
    );
    let calls = rig.observed.calls.lock().unwrap().clone();
    assert_eq!(calls.iter().filter(|c| **c == "open").count(), 1);
    assert!(!calls
        .iter()
        .any(|c| matches!(*c, "health" | "catalog" | "resume")));
    rig.finish().await;
}
