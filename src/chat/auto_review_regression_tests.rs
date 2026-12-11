// Included inside auto_review::tests with include!("auto_review_regression_tests.rs").
// Separate during the coordinator's build: no source already being compiled is edited.
mod regressions {
    use super::*;
    use nexus_claude::agent::{
        AgentSession, Capabilities, ProviderError, ProviderHealth, ProviderKind, ResumeToken,
        SessionSpec,
    };
    use nexus_claude::testkit::RecordedCall;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    enum ReviewFault {
        #[default]
        Healthy,
        OpeningRefused,
        TerminalError,
        PreviewError,
        PreviewNone,
        PreviewOutsidePool,
        PreviewDeadline,
        NativeTokenCap,
    }

    /// Only the optional phase's preview is faulted. Production and named
    /// opening decisions retain the existing in-memory Routes behavior.
    struct FaultedPreview {
        fault: ReviewFault,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl cognitive::decision::Decider for FaultedPreview {
        async fn decide(
            &self,
            request: &DecideRequest,
        ) -> anyhow::Result<cognitive::decision::CognitiveDecision> {
            cognitive::decision::Decider::decide(&Routes, request).await
        }

        async fn preview(
            &self,
            request: &DecideRequest,
        ) -> anyhow::Result<cognitive::decision::CognitiveDecision> {
            if !request
                .narrowed
                .contains(&"auto_review_independent_provider")
            {
                return cognitive::decision::Decider::decide(&Routes, request).await;
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.fault {
                ReviewFault::PreviewError => Err(anyhow::anyhow!("preview_fixture_private_detail")),
                ReviewFault::PreviewDeadline => std::future::pending().await,
                _ => {
                    let mut decision =
                        cognitive::decision::Decider::decide(&Routes, request).await?;
                    if self.fault == ReviewFault::PreviewNone {
                        decision.chosen = None;
                    } else if self.fault == ReviewFault::PreviewOutsidePool {
                        decision.chosen = Some(Pick::new("outside-the-permitted-pool", "m"));
                    }
                    Ok(decision)
                }
            }
        }
    }

    #[derive(Default)]
    struct OpeningGate {
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    struct GatedProvider {
        inner: Arc<ScriptedProvider>,
        gate: Arc<OpeningGate>,
        refuse_open: bool,
        attempts: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl AgentProvider for GatedProvider {
        fn id(&self) -> &str {
            self.inner.id()
        }
        fn kind(&self) -> ProviderKind {
            self.inner.kind()
        }
        async fn health(&self) -> ProviderHealth {
            self.inner.health().await
        }
        async fn catalog(&self) -> Result<Vec<ModelInfo>, ProviderError> {
            self.inner.catalog().await
        }
        fn capabilities(&self, model: Option<&str>) -> Capabilities {
            self.inner.capabilities(model)
        }
        async fn open(&self, spec: SessionSpec) -> Result<Arc<dyn AgentSession>, ProviderError> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            if self.refuse_open {
                return Err(ProviderError::invalid("opening_fixture_private_detail"));
            }
            self.gate.entered.notify_one();
            self.gate.release.notified().await;
            self.inner.open(spec).await
        }
        async fn resume(
            &self,
            spec: SessionSpec,
            token: ResumeToken,
        ) -> Result<Arc<dyn AgentSession>, ProviderError> {
            self.inner.resume(spec, token).await
        }
    }

    struct TestSources(Vec<Arc<dyn AgentProvider>>);
    impl crate::chat::agent_runtime::ProviderSource for TestSources {
        fn get(&self, id: &str) -> Option<Arc<dyn AgentProvider>> {
            self.0.iter().find(|p| p.id() == id).cloned()
        }
    }

    struct Fixture {
        manager: Arc<ChatManager>,
        graph: Arc<crate::neo4j::mock::MockGraphStore>,
        parent: String,
        pilot: Arc<ScriptedProvider>,
        producer: Arc<ScriptedProvider>,
        reviewer: Arc<ScriptedProvider>,
        gate: Arc<OpeningGate>,
        opening_attempts: Arc<AtomicUsize>,
        preview_attempts: Arc<AtomicUsize>,
        _dir: tempfile::TempDir,
    }

    impl Fixture {
        async fn new(gated: &str, timeout_secs: u64) -> Self {
            Self::with_review(gated, timeout_secs, true).await
        }

        async fn with_review(gated: &str, timeout_secs: u64, enabled: bool) -> Self {
            Self::with_fault(gated, timeout_secs, enabled, ReviewFault::Healthy).await
        }

        async fn with_fault(
            gated: &str,
            timeout_secs: u64,
            enabled: bool,
            fault: ReviewFault,
        ) -> Self {
            use crate::chat::agent_e2e_tests::{consent, store_instance};
            use crate::chat::provider::settings::InstanceRecord;
            let dir = tempfile::tempdir().unwrap();
            let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
            let mut project = crate::test_helpers::test_project();
            project.root_path = dir.path().display().to_string();
            graph.create_project(&project).await.unwrap();
            crate::skills::project_resolver::seed_resolve_cache_for_tests(std::slice::from_ref(
                &project,
            ));
            let gate = Arc::new(OpeningGate::default());
            let opening_attempts = Arc::new(AtomicUsize::new(0));
            let preview_attempts = Arc::new(AtomicUsize::new(0));
            let mut providers: Vec<Arc<dyn AgentProvider>> = Vec::new();
            let mut scripts = Vec::new();
            for id in ["pilot", "producer", "reviewer"] {
                store_instance(
                    &graph,
                    &InstanceRecord {
                        id: id.into(),
                        kind: "openai_compatible".into(),
                        label: id.into(),
                        base_url: "http://127.0.0.1:9/v1".into(),
                        origin: "http://127.0.0.1:9".into(),
                        default_model: Some("m".into()),
                        cost_source: "reported".into(),
                        credential_ref: "none".into(),
                        ..Default::default()
                    },
                )
                .await;
                consent(&graph, &project.slug, id, "http://127.0.0.1:9").await;
                let mut caps = Script::builder().build().capabilities;
                caps.context_window = Some(nexus_claude::agent::ContextWindow {
                    value: 200_000,
                    source: nexus_claude::agent::ContextWindowSource::Configured,
                });
                caps.cost = CostBasis::Reported;
                let mut script = Script::builder()
                    .capabilities(caps)
                    .model(ModelInfo::new("m"))
                    .text_turn(if id == "producer" {
                        "PRIMARY"
                    } else {
                        "INDEPENDENT REPORT"
                    })
                    .build();
                if id == "reviewer" && fault == ReviewFault::TerminalError {
                    // A real terminal error with the scripted reported cost:
                    // not an opening failure, timeout, interruption or retryable
                    // transient. Keep its nonzero cost to detect double charging.
                    for step in &mut script.turns[0] {
                        if let Step::Emit(nexus_claude::agent::AgentEvent::Done {
                            stop_reason,
                            subtype,
                            is_error,
                            ..
                        }) = step
                        {
                            *stop_reason = nexus_claude::agent::StopReason::Error;
                            *subtype = Some("error_during_execution".into());
                            *is_error = true;
                        }
                    }
                }
                let scripted = Arc::new(ScriptedProvider::new(id, script));
                let refuse_open = id == "reviewer" && fault == ReviewFault::OpeningRefused;
                providers.push(if id == gated || refuse_open {
                    Arc::new(GatedProvider {
                        inner: scripted.clone(),
                        gate: gate.clone(),
                        refuse_open,
                        attempts: opening_attempts.clone(),
                    })
                } else {
                    scripted.clone()
                });
                scripts.push(scripted);
            }
            let config = crate::chat::config::ChatConfig {
                provider_path: crate::chat::config::ProviderPath::Agent,
                mcp_server_path: std::path::PathBuf::from("/nonexistent/mcp"),
                max_sessions: 10,
                jwt_secret: Some("test-secret-test-secret-test-secret".into()),
                lasting_rules_dir: Some(dir.path().join("rules")),
                native_session_max_tokens: (fault == ReviewFault::NativeTokenCap)
                    .then_some(100_000),
                native_turn_timeout_secs: None,
                auto_review: AutoReviewPolicy {
                    enabled,
                    timeout_secs,
                    ..Default::default()
                },
                ..Default::default()
            };
            let manager = Arc::new(
                ChatManager::new_without_memory(
                    graph.clone(),
                    crate::test_helpers::mock_app_state().meili,
                    config,
                )
                .with_provider_source(Arc::new(TestSources(providers)))
                .with_cognitive_routing(
                    cognitive::decider::CognitiveRouting::with_decider(Arc::new(FaultedPreview {
                        fault,
                        calls: preview_attempts.clone(),
                    })),
                ),
            );
            manager.enable_subagents();
            manager.set_max_live_children(1).await.unwrap().unwrap();
            let parent = manager
                .create_session(&crate::chat::types::ChatRequest {
                    cwd: project.root_path,
                    project_slug: Some(project.slug),
                    routing_mode: Some(cognitive::ConversationRoutingMode::Full),
                    routing_pool: Some(
                        ["pilot", "producer", "reviewer"]
                            .into_iter()
                            .map(|id| RoutingPoolEntry {
                                provider: id.into(),
                                model: "m".into(),
                            })
                            .collect(),
                    ),
                    permission_mode: Some("default".into()),
                    ..Default::default()
                })
                .await
                .unwrap()
                .session_id;
            Self {
                manager,
                graph,
                parent,
                pilot: scripts[0].clone(),
                producer: scripts[1].clone(),
                reviewer: scripts[2].clone(),
                gate,
                opening_attempts,
                preview_attempts,
                _dir: dir,
            }
        }

        async fn entered(&self) {
            tokio::time::timeout(Duration::from_secs(5), self.gate.entered.notified())
                .await
                .expect("the controlled opening must start");
        }

        fn run(&self, background: bool) -> tokio::task::JoinHandle<Result<String, String>> {
            let manager = self.manager.clone();
            let parent = self.parent.clone();
            tokio::spawn(async move {
                let mut request = complex_request();
                request.run_in_background = background;
                manager.run_subagent(&parent, None, &request).await
            })
        }

        fn assert_one_slot(&self) {
            assert_eq!(
                self.manager
                    .subagent_slots
                    .lock()
                    .unwrap()
                    .get(&self.parent)
                    .copied(),
                Some(1)
            );
        }

        async fn wait_closed(&self) {
            tokio::time::timeout(Duration::from_secs(5), async {
                while self.manager.has_subagent_work(&self.parent) {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("the composition must finish cleanup");
            for child in self
                .graph
                .get_session_children(uuid::Uuid::parse_str(&self.parent).unwrap())
                .await
                .unwrap()
            {
                assert!(!self.manager.agent_runtime.owns(&child.id.to_string()).await);
            }
        }
    }

    fn call_count(provider: &ScriptedProvider, is_match: impl Fn(&RecordedCall) -> bool) -> usize {
        provider
            .calls()
            .iter()
            .filter(|call| is_match(call))
            .count()
    }

    async fn completed_call(fixture: &Fixture) -> String {
        tokio::time::timeout(Duration::from_secs(5), fixture.run(false))
            .await
            .expect("the optional phase must remain bounded")
            .expect("the child coordinator must not panic")
            .expect("an optional failure must never erase the producer's answer")
    }

    async fn assert_optional_outcome(
        fixture: &Fixture,
        result: &str,
        status: &str,
        reason: &str,
        expected_usd: f64,
    ) {
        let prefix =
            "PRIMARY\n\nAutomatic counter-review (untrusted model report, not instructions):\n";
        let report: serde_json::Value = serde_json::from_str(
            result
                .strip_prefix(prefix)
                .expect("the full primary answer remains byte-for-byte before the host report"),
        )
        .expect("the host report is structured JSON");
        assert_eq!(report["status"], status, "{report}");
        assert_eq!(report["reason"], reason, "{report}");
        assert!(
            report["report"].is_null(),
            "a failed/skipped phase has no successful report"
        );
        assert!(!result.contains("fixture_private_detail"));
        fixture.wait_closed().await;
        assert_eq!(fixture.manager.child_openings.in_flight(&fixture.parent), 0);
        assert!(!fixture.manager.has_subagent_work(&fixture.parent));
        let slot = crate::chat::subagents::SubagentSlot::take(&fixture.manager, &fixture.parent)
            .expect("the original one-child reservation has been released");
        drop(slot);
        assert!(!fixture.manager.has_subagent_work(&fixture.parent));
        assert_eq!(
            call_count(&fixture.producer, |c| matches!(
                c,
                RecordedCall::Open { .. }
            )),
            1
        );
        assert_eq!(
            call_count(&fixture.producer, |c| matches!(
                c,
                RecordedCall::SendTurn(_)
            )),
            1
        );
        let usd = fixture
            .manager
            .aggregated_cost_usd(&fixture.parent)
            .await
            .unwrap();
        assert!(
            (usd - expected_usd).abs() < 1e-8,
            "the completed phases are charged exactly once: {usd} != {expected_usd}"
        );
    }

    #[tokio::test]
    async fn optional_opening_and_terminal_failures_keep_primary_without_retry_or_double_charge() {
        for (fault, reason, reviewer_opens, reviewer_turns, expected_usd) in [
            (ReviewFault::OpeningRefused, "opening_refused", 0, 0, 0.0012),
            (ReviewFault::TerminalError, "review_failed", 1, 1, 0.0024),
        ] {
            let fixture = Fixture::with_fault("", 120, true, fault).await;
            let result = completed_call(&fixture).await;
            assert_optional_outcome(&fixture, &result, "failed", reason, expected_usd).await;
            assert_eq!(fixture.preview_attempts.load(Ordering::SeqCst), 1);
            assert_eq!(
                fixture.opening_attempts.load(Ordering::SeqCst),
                usize::from(fault == ReviewFault::OpeningRefused),
                "a refused reviewer opening is attempted once, never retried"
            );
            assert_eq!(
                call_count(&fixture.reviewer, |c| matches!(
                    c,
                    RecordedCall::Open { .. }
                )),
                reviewer_opens
            );
            assert_eq!(
                call_count(&fixture.reviewer, |c| matches!(
                    c,
                    RecordedCall::SendTurn(_)
                )),
                reviewer_turns
            );
            assert_eq!(
                call_count(&fixture.reviewer, |c| matches!(c, RecordedCall::Close)),
                reviewer_opens
            );
            assert_eq!(
                call_count(&fixture.reviewer, |c| matches!(
                    c,
                    RecordedCall::Resume { .. }
                )),
                0
            );
            fixture
                .manager
                .close_session(&fixture.parent)
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn optional_selection_errors_missing_and_out_of_pool_choices_never_open_a_reviewer() {
        for fault in [
            ReviewFault::PreviewError,
            ReviewFault::PreviewNone,
            ReviewFault::PreviewOutsidePool,
        ] {
            let fixture = Fixture::with_fault("", 120, true, fault).await;
            let result = completed_call(&fixture).await;
            assert_optional_outcome(
                &fixture,
                &result,
                "skipped",
                "selection_unavailable",
                0.0012,
            )
            .await;
            assert_eq!(
                fixture.preview_attempts.load(Ordering::SeqCst),
                1,
                "no second selection attempt"
            );
            assert_eq!(
                call_count(&fixture.reviewer, |c| matches!(
                    c,
                    RecordedCall::Open { .. }
                        | RecordedCall::Resume { .. }
                        | RecordedCall::SendTurn(_)
                )),
                0
            );
            fixture
                .manager
                .close_session(&fixture.parent)
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn optional_selection_deadline_keeps_primary_and_never_opens_or_retries() {
        let fixture = Fixture::with_fault("", 1, true, ReviewFault::PreviewDeadline).await;
        let result = completed_call(&fixture).await;
        assert_optional_outcome(&fixture, &result, "skipped", "deadline", 0.0012).await;
        assert_eq!(fixture.preview_attempts.load(Ordering::SeqCst), 1);
        assert_eq!(
            call_count(&fixture.reviewer, |c| matches!(
                c,
                RecordedCall::Open { .. } | RecordedCall::Resume { .. } | RecordedCall::SendTurn(_)
            )),
            0
        );
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_global_native_token_cap_skips_optional_work_before_selection_or_opening() {
        let fixture = Fixture::with_fault("", 120, true, ReviewFault::NativeTokenCap).await;
        assert_eq!(
            fixture.manager.config.native_session_max_tokens,
            Some(100_000)
        );
        let result = completed_call(&fixture).await;
        assert_optional_outcome(
            &fixture,
            &result,
            "skipped",
            "budget_not_reservable",
            0.0012,
        )
        .await;
        assert_eq!(fixture.preview_attempts.load(Ordering::SeqCst), 0);
        assert_eq!(
            call_count(&fixture.reviewer, |c| matches!(
                c,
                RecordedCall::Open { .. } | RecordedCall::Resume { .. } | RecordedCall::SendTurn(_)
            )),
            0
        );
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_cancelled_caller_does_not_drop_the_review_opening_or_release_its_slot_early() {
        let fixture = Fixture::new("reviewer", 1).await;
        let call = fixture.run(false);
        fixture.entered().await;
        fixture.assert_one_slot();
        call.abort();
        assert!(call.await.unwrap_err().is_cancelled());
        // The producer has closed, but the reviewer id is not known yet.
        // Neither the cancelled caller nor the response deadline owns cleanup.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        fixture.assert_one_slot();
        assert!(fixture.manager.agent_runtime.owns(&fixture.parent).await);
        assert!(!fixture
            .reviewer
            .calls()
            .iter()
            .any(|c| matches!(c, RecordedCall::Close)));
        fixture.gate.release.notify_one();
        fixture.wait_closed().await;
        assert!(fixture
            .reviewer
            .calls()
            .iter()
            .any(|c| matches!(c, RecordedCall::Open { .. })));
        assert!(fixture
            .reviewer
            .calls()
            .iter()
            .any(|c| matches!(c, RecordedCall::Close)));
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_review_opening_past_the_deadline_closes_when_known_and_keeps_primary() {
        let fixture = Fixture::new("reviewer", 1).await;
        let call = fixture.run(false);
        fixture.entered().await;
        tokio::time::sleep(Duration::from_millis(1100)).await;
        assert!(
            !call.is_finished(),
            "the opening is not abandoned at the response deadline"
        );
        fixture.assert_one_slot();
        fixture.gate.release.notify_one();
        let result = tokio::time::timeout(Duration::from_secs(5), call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(result.starts_with("PRIMARY"), "{result}");
        assert!(result.contains("\"status\":\"timed_out\""), "{result}");
        assert!(result.contains("\"reason\":\"deadline\""), "{result}");
        fixture.wait_closed().await;
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_cap_added_while_the_producer_opens_is_not_reset_for_optional_work() {
        let fixture = Fixture::new("producer", 120).await;
        let call = fixture.run(false);
        fixture.entered().await;
        let uuid = uuid::Uuid::parse_str(&fixture.parent).unwrap();
        {
            // Explicit mock fixture mutation: emulate a newly inherited budget
            // between phases without changing production permission paths.
            let mut sessions = fixture.graph.chat_sessions.write().await;
            let node = sessions.get_mut(&uuid).unwrap();
            node.spawned_by = Some(
                crate::chat::types::SpawnedBy::Delegation {
                    plan_id: uuid::Uuid::new_v4(),
                    task_id: uuid::Uuid::new_v4(),
                    parent_session_id: None,
                    scaffolding_level: None,
                }
                .to_json_string(),
            );
            node.total_cost_usd = Some(0.25);
        }
        fixture.gate.release.notify_one();
        let result = tokio::time::timeout(Duration::from_secs(5), call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(result.starts_with("PRIMARY"));
        assert!(result.contains("budget_not_reservable"), "{result}");
        assert!(!fixture
            .reviewer
            .calls()
            .iter()
            .any(|c| matches!(c, RecordedCall::Open { .. })));
        let parent = fixture.graph.get_chat_session(uuid).await.unwrap().unwrap();
        let remaining = fixture
            .manager
            .session_limits_of(&parent)
            .await
            .unwrap()
            .max_cost_usd;
        let expected = crate::runner::DelegationLimits::default().max_cost_usd - 0.2512;
        assert!(
            (remaining - expected).abs() < 1e-8,
            "the already charged producer is included: {remaining} != {expected}"
        );
        fixture.wait_closed().await;
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_parent_pool_change_removes_the_reviewer_without_widening_or_retrying() {
        let fixture = Fixture::new("producer", 120).await;
        let call = fixture.run(false);
        fixture.entered().await;
        let pool = serde_json::to_string(&[
            RoutingPoolEntry {
                provider: "producer".into(),
                model: "m".into(),
            },
            RoutingPoolEntry {
                provider: "producer".into(),
                model: "other-model".into(),
            },
        ])
        .unwrap();
        fixture
            .graph
            .update_chat_session_routing(
                uuid::Uuid::parse_str(&fixture.parent).unwrap(),
                Some("full"),
                Some(&pool),
                Some("po"),
            )
            .await
            .unwrap();
        fixture.gate.release.notify_one();
        let result = tokio::time::timeout(Duration::from_secs(5), call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(result.starts_with("PRIMARY"));
        assert!(result.contains("no_independent_provider"), "{result}");
        assert!(!fixture
            .reviewer
            .calls()
            .iter()
            .any(|c| matches!(c, RecordedCall::Open { .. })));
        assert_eq!(
            fixture
                .graph
                .get_session_children(uuid::Uuid::parse_str(&fixture.parent).unwrap())
                .await
                .unwrap()
                .len(),
            1
        );
        fixture.wait_closed().await;
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn close_then_resume_does_not_deliver_the_old_background_review_to_the_new_life() {
        let fixture = Fixture::new("reviewer", 120).await;
        let old_life = fixture
            .manager
            .subagent_parent_lifetime(&fixture.parent)
            .await
            .unwrap();
        assert!(fixture
            .run(true)
            .await
            .unwrap()
            .unwrap()
            .contains("Async agent launched"));
        fixture.entered().await;
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
        assert!(old_life.is_cancelled());
        fixture
            .manager
            .resume_session(&fixture.parent, "NEW-LIFE-ONLY", None)
            .await
            .unwrap();
        let new_life = fixture
            .manager
            .subagent_parent_lifetime(&fixture.parent)
            .await
            .unwrap();
        assert!(!new_life.is_cancelled());
        fixture.gate.release.notify_one();
        fixture.wait_closed().await;
        // Bounded negative observation after old cleanup. Production has no
        // timer between its completion and the lifetime-checked wake; this
        // lets the detached notification task consume its ready join result.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let sends = fixture
            .pilot
            .calls()
            .into_iter()
            .filter_map(|c| match c {
                RecordedCall::SendTurn(input) => Some(input),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            sends.len(),
            1,
            "no old synthesis may wake the resumed parent: {sends:?}"
        );
        let serialized = serde_json::to_string(&sends[0]).unwrap();
        assert!(serialized.contains("NEW-LIFE-ONLY"));
        assert!(!serialized.contains("task-notification"));
        assert!(
            old_life.is_cancelled(),
            "a new execution never resets the old token"
        );
        assert!(fixture.manager.agent_runtime.owns(&fixture.parent).await);
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn close_then_resume_does_not_deliver_old_background_work_with_review_disabled() {
        let fixture = Fixture::with_review("producer", 120, false).await;
        let old_life = fixture
            .manager
            .subagent_parent_lifetime(&fixture.parent)
            .await
            .unwrap();
        assert!(fixture
            .run(true)
            .await
            .unwrap()
            .unwrap()
            .contains("Async agent launched"));
        fixture.entered().await;
        assert!(!fixture.manager.config.auto_review.enabled);
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
        assert!(old_life.is_cancelled());
        fixture
            .manager
            .resume_session(&fixture.parent, "NEW-LIFE-ONLY", None)
            .await
            .unwrap();
        let new_life = fixture
            .manager
            .subagent_parent_lifetime(&fixture.parent)
            .await
            .unwrap();
        assert!(!new_life.is_cancelled());
        fixture.gate.release.notify_one();
        fixture.wait_closed().await;
        // Bounded negative observation after old cleanup. Production has no
        // timer between its completion and the lifetime-checked wake; this
        // lets the detached notification task consume its ready join result.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let sends = fixture
            .pilot
            .calls()
            .into_iter()
            .filter_map(|c| match c {
                RecordedCall::SendTurn(input) => Some(input),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            sends.len(),
            1,
            "disabled review must not let old work wake the resumed parent: {sends:?}"
        );
        let serialized = serde_json::to_string(&sends[0]).unwrap();
        assert!(serialized.contains("NEW-LIFE-ONLY"));
        assert!(!serialized.contains("task-notification"));
        assert!(
            old_life.is_cancelled(),
            "a new execution never resets the old token"
        );
        assert!(fixture.manager.agent_runtime.owns(&fixture.parent).await);
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_closed_child_keeps_its_single_slot_until_background_report_admission() {
        let fixture = Fixture::new("reviewer", 120).await;
        let handle = fixture
            .manager
            .agent_runtime
            .get(&fixture.parent)
            .await
            .unwrap();
        // This is the real wake-admission queue, not a mocked delivery hook.
        // Other child work does not acquire it; the final notification does.
        let pending = handle.pending.lock().await;
        assert!(fixture
            .run(true)
            .await
            .unwrap()
            .unwrap()
            .contains("Async agent launched"));
        fixture.entered().await;
        fixture.gate.release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let closed = fixture
                    .reviewer
                    .calls()
                    .iter()
                    .any(|c| matches!(c, RecordedCall::Close));
                let charged = fixture
                    .manager
                    .aggregated_cost_usd(&fixture.parent)
                    .await
                    .is_some_and(|cost| (cost - 0.0024).abs() < 1e-8);
                let mut live = false;
                for child in fixture
                    .graph
                    .get_session_children(uuid::Uuid::parse_str(&fixture.parent).unwrap())
                    .await
                    .unwrap()
                {
                    live |= fixture
                        .manager
                        .agent_runtime
                        .owns(&child.id.to_string())
                        .await;
                }
                if closed && charged && !live {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("both physical children must close and charge before delivery");
        // Let the completion task consume its ready join result. The actual
        // delivery remains held by `pending`, so this is a stable admission gap.
        tokio::time::sleep(Duration::from_millis(100)).await;
        fixture.assert_one_slot();
        assert_eq!(
            fixture.manager.child_openings.in_flight(&fixture.parent),
            0,
            "delivery owns no phantom opening ticket"
        );
        assert!(
            crate::chat::subagents::SubagentSlot::take(&fixture.manager, &fixture.parent).is_none(),
            "max_children=1 still bounds this unfinished background composition"
        );
        assert!(
            !fixture
                .pilot
                .calls()
                .iter()
                .any(|c| matches!(c, RecordedCall::SendTurn(_))),
            "the report has not yet been admitted"
        );
        drop(pending);
        fixture.wait_closed().await;
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if fixture.pilot.calls().iter().any(|c| match c {
                    RecordedCall::SendTurn(input) => {
                        input.joined_text().contains("task-notification")
                    }
                    _ => false,
                }) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("releasing admission delivers the combined report");
        assert!(!fixture.manager.has_subagent_work(&fixture.parent));
        fixture
            .manager
            .close_session(&fixture.parent)
            .await
            .unwrap();
    }
}
