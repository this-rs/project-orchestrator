//! Publication order, not eventual cleanup: out_of_band() runs synchronously
//! after adoption publishes its replacement. It must already observe the old
//! execution cancelled, so an id lookup cannot pair a new handle with old life.

use super::{fake::FakeProvider, AgentRuntime};
use async_trait::async_trait;
use nexus_claude::agent::{
    AgentSession, CancelOutcome, CancelScope, Capabilities, CompactOutcome, EventStream,
    InterruptOutcome, InterruptScope, PermissionDecision, PolicyMode, ProviderError,
    QuestionAnswer, ResumeToken, TurnInput,
};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

struct AdoptionProbe {
    inner: Arc<dyn AgentSession>,
    old_lifetime: CancellationToken,
    observed: Arc<Mutex<Vec<bool>>>,
}

#[async_trait]
impl AgentSession for AdoptionProbe {
    fn capabilities(&self) -> &Capabilities {
        self.inner.capabilities()
    }

    fn resume_token(&self) -> Option<ResumeToken> {
        self.inner.resume_token()
    }

    async fn send_turn(&self, input: TurnInput) -> Result<EventStream, ProviderError> {
        self.inner.send_turn(input).await
    }

    async fn answer_permission(
        &self,
        request_id: &str,
        decision: PermissionDecision,
    ) -> Result<(), ProviderError> {
        self.inner.answer_permission(request_id, decision).await
    }

    async fn answer_question(
        &self,
        question_id: &str,
        answer: QuestionAnswer,
    ) -> Result<(), ProviderError> {
        self.inner.answer_question(question_id, answer).await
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
        // Synchronous probe: no scheduler timing, sleeps or late assertion can
        // hide the previous order (publish -> out_of_band -> old.cancel()).
        self.observed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(self.old_lifetime.is_cancelled());
        self.inner.out_of_band()
    }

    async fn close(&self) -> Result<(), ProviderError> {
        self.inner.close().await
    }
}

fn runtime() -> AgentRuntime {
    AgentRuntime::new(Arc::new(crate::neo4j::mock::MockGraphStore::new()))
}

#[tokio::test]
async fn a_published_replacement_observes_the_old_lifetime_already_cancelled() {
    let runtime = runtime();
    let old_provider = FakeProvider::new();
    let old = runtime
        .adopt(
            "adoption-lifetime",
            "old",
            old_provider.session(),
            1,
            "native",
            serde_json::json!({}),
            None,
        )
        .await;
    assert!(!old.closed.is_cancelled());
    let new_provider = FakeProvider::new();
    let observed = Arc::new(Mutex::new(Vec::new()));
    let replacement = Arc::new(AdoptionProbe {
        inner: new_provider.session(),
        old_lifetime: old.closed.clone(),
        observed: observed.clone(),
    });
    let new = tokio::time::timeout(
        Duration::from_secs(2),
        runtime.adopt(
            "adoption-lifetime",
            "new",
            replacement,
            2,
            "native",
            serde_json::json!({}),
            None,
        ),
    )
    .await
    .expect("an in-memory replacement is bounded");
    let order = observed.lock().unwrap().clone();
    let new_is_live = !new.closed.is_cancelled()
        && Arc::ptr_eq(&runtime.get("adoption-lifetime").await.unwrap(), &new);
    // Cleanup before asserting the probe, including on the deliberately red
    // baseline where eventual old cancellation would otherwise hide the race.
    tokio::time::timeout(Duration::from_secs(2), runtime.close("adoption-lifetime"))
        .await
        .expect("new fake session cleanup is bounded")
        .unwrap();
    assert!(new_is_live);
    assert_eq!(
        order,
        [true],
        "out_of_band on the already-published replacement must see old cancellation"
    );
}

#[tokio::test]
async fn a_refused_replacement_does_not_cancel_the_live_generation_or_start_its_pump() {
    let runtime = runtime();
    let provider = FakeProvider::new();
    let old = runtime
        .adopt(
            "refused-adoption-lifetime",
            "old",
            provider.session(),
            1,
            "native",
            serde_json::json!({}),
            None,
        )
        .await;
    let observed = Arc::new(Mutex::new(Vec::new()));
    let replacement = Arc::new(AdoptionProbe {
        inner: FakeProvider::new().session(),
        old_lifetime: old.closed.clone(),
        observed: observed.clone(),
    });
    let refused = runtime
        .adopt_admitting(
            "refused-adoption-lifetime",
            "new",
            replacement,
            2,
            "native",
            serde_json::json!({}),
            None,
            Vec::new(),
            Vec::new(),
            crate::chat::session_grants::SessionGrants::declaring(Vec::new()),
            || Err("refused by admission"),
        )
        .await;
    let was_refused = matches!(refused, Err("refused by admission"));
    let old_stayed_live = !old.closed.is_cancelled()
        && Arc::ptr_eq(
            &runtime.get("refused-adoption-lifetime").await.unwrap(),
            &old,
        );
    let order = observed.lock().unwrap().clone();
    tokio::time::timeout(
        Duration::from_secs(2),
        runtime.close("refused-adoption-lifetime"),
    )
    .await
    .expect("old fake session cleanup is bounded")
    .unwrap();
    assert!(was_refused);
    assert!(old_stayed_live, "a refused adoption owns no old lifetime");
    assert!(order.is_empty(), "the refused provider pump never starts");
}
