//! How a conversation is routed: the settings, the log and its report, the preview of a draft, and who changes what.

use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::routes::create_router;
use crate::auth::jwt::Claims;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::test_helpers::{
    mock_app_state, server_state_with, test_auth_config, test_bearer_token, test_project_named,
};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::{extract::State, Extension, Json};
use serde_json::{json, Value};
use std::sync::Arc;
use tower::ServiceExt;
use uuid::Uuid;

async fn state() -> OrchestratorState {
    state_with(None, test_auth_config()).await
}

/// A server that knows the project p.
async fn state_with(
    chat_manager: Option<Arc<crate::chat::ChatManager>>,
    auth_config: crate::AuthConfig,
) -> OrchestratorState {
    let app_state = mock_app_state();
    let project = test_project_named("p");
    app_state.neo4j.create_project(&project).await.unwrap();
    server_state_with(app_state, chat_manager, Some(auth_config)).await
}

async fn app() -> axum::Router {
    create_router(state().await)
}

fn req(token: &str, method: &str, uri: &str, body: Option<Value>) -> Request<Body> {
    let b = Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", token);
    match body {
        Some(v) => b
            .header("content-type", "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => b.body(Body::empty()).unwrap(),
    }
}

fn human(method: &str, uri: &str, body: Option<Value>) -> Request<Body> {
    req(&test_bearer_token(), method, uri, body)
}

/// A bound, live agent token (restricted profile, like a third party's).
fn agent_bearer() -> String {
    let session = Uuid::new_v4();
    let claims = crate::auth::jwt::Claims::service_account("agent");
    let binding = crate::auth::jwt::AgentSessionBinding {
        session_id: session.to_string(),
        ceiling: Some("default".into()),
        tool_profile: Some("restricted".into()),
        third_party: false,
    };
    let (token, jti) = crate::auth::jwt::generate_session_token(
        &claims,
        Some(&binding),
        &crate::test_helpers::test_auth_config().jwt_secret,
        3600,
    )
    .unwrap();
    crate::auth::agent_tokens::register(&jti, Some(&session.to_string()));
    format!("Bearer {token}")
}

async fn call(app: &axum::Router, request: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(request).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, body)
}

fn assert_default(body: &Value, scope: &str) {
    assert_eq!(body["mode"], "primary");
    assert_eq!(body["stage"], "shadow");
    assert_eq!(body["exploration_epsilon"], 0.05);
    assert_eq!(body["cost_weight"], 0.3);
    assert_eq!(body["latency_weight"], 0.1);
    assert_eq!(body["demote_after"], 20);
    assert!(body.get("primary").is_none(), "{body}");
    assert_eq!(body["scope"], scope);
}

#[tokio::test]
async fn routing_get_without_a_setting_is_the_default() {
    let app = app().await;
    let (status, body) = call(&app, human("GET", "/api/chat/routing", None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_default(&body, "default");
    let (status, body) = call(&app, human("GET", "/api/projects/p/routing", None)).await;
    assert_eq!(status, StatusCode::OK);
    assert_default(&body, "default");
}

#[tokio::test]
async fn routing_put_valid_is_stored_and_read_back() {
    let app = app().await;
    let want = json!({"mode": "executors_only", "stage": "advisory", "exploration_epsilon": 0.1,
                      "primary": {"provider": "claude-code", "alias": "deep"}});
    let (status, body) = call(&app, human("PUT", "/api/chat/routing", Some(want))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["mode"], "executors_only");
    assert_eq!(body["stage"], "advisory");
    assert_eq!(body["exploration_epsilon"], 0.1);
    assert_eq!(body["cost_weight"], 0.3, "absent knob = default");
    assert_eq!(body["primary"]["alias"], "deep");
    assert_eq!(body["scope"], "global");
    let (_, got) = call(&app, human("GET", "/api/chat/routing", None)).await;
    assert_eq!(got, body, "GET returns exactly what PUT stored");
    // A PUT replaces the document: a knob left out goes back to its default.
    let (status, body) = call(
        &app,
        human("PUT", "/api/chat/routing", Some(json!({"mode": "full"}))),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["mode"], "full");
    assert_eq!(body["stage"], "shadow");
    assert_eq!(body["exploration_epsilon"], 0.05);
    assert!(body.get("primary").is_none());
}

#[tokio::test]
async fn routing_put_invalid_is_a_typed_400_and_stores_nothing() {
    let app = app().await;
    for (body, code) in [
        (json!({"mode": "turbo"}), "invalid_routing_mode"),
        (json!({"mode": "Primary"}), "invalid_routing_mode"),
        (json!({"stage": "yolo"}), "invalid_learning_stage"),
        (
            json!({"exploration_epsilon": 0.5}),
            "invalid_routing_weight",
        ),
        (json!({"cost_weight": 1.5}), "invalid_routing_weight"),
        (json!({"latency_weight": -0.1}), "invalid_routing_weight"),
        (json!({"demote_after": 1}), "invalid_routing_weight"),
        (
            json!({"primary": {"provider": "x", "model": "m", "alias": "a"}}),
            "invalid_routing_primary",
        ),
        (json!({"cost_weight": "a lot"}), "invalid_routing_settings"),
        (json!([]), "invalid_routing_settings"),
    ] {
        for uri in ["/api/chat/routing", "/api/projects/p/routing"] {
            let (status, got) = call(&app, human("PUT", uri, Some(body.clone()))).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body} -> {got}");
            assert_eq!(got["code"], code, "{uri} {body} -> {got}");
            assert!(got["error"].is_string());
            assert!(
                !got.to_string().contains("turbo") && !got.to_string().contains("yolo"),
                "a refused value is never echoed: {got}"
            );
        }
    }
    let (_, body) = call(&app, human("GET", "/api/projects/p/routing", None)).await;
    assert_default(&body, "default");
}

#[tokio::test]
async fn routing_mutations_are_refused_to_an_agent_token() {
    let app = app().await;
    let agent = agent_bearer();
    let body = json!({"mode": "full", "stage": "auto"});
    for (method, uri) in [
        ("PUT", "/api/chat/routing"),
        ("PUT", "/api/projects/p/routing"),
        ("DELETE", "/api/projects/p/routing"),
    ] {
        let payload = (method == "PUT").then(|| body.clone());
        let (status, got) = call(&app, req(&agent, method, uri, payload)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri} -> {got}");
    }
    // Nothing was stored: a person still sees the default.
    let (_, body) = call(&app, human("GET", "/api/projects/p/routing", None)).await;
    assert_default(&body, "default");
}

#[tokio::test]
async fn routing_project_override_wins_and_delete_returns_to_global() {
    let app = app().await;
    let (status, _) = call(
        &app,
        human(
            "PUT",
            "/api/chat/routing",
            // A client not updated yet still says `mixed`: stored and read back as `executors_only`.
            Some(json!({"mode": "mixed", "stage": "advisory"})),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // Without an override the project inherits the global document.
    let (_, body) = call(&app, human("GET", "/api/projects/p/routing", None)).await;
    assert_eq!(body["mode"], "executors_only");
    assert_eq!(body["scope"], "global");
    // The override wins for that project only.
    let (status, body) = call(
        &app,
        human(
            "PUT",
            "/api/projects/p/routing",
            Some(json!({"mode": "full", "stage": "shadow", "cost_weight": 0.6})),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["scope"], "project");
    let (_, body) = call(&app, human("GET", "/api/projects/p/routing", None)).await;
    assert_eq!(body["mode"], "full");
    assert_eq!(body["cost_weight"], 0.6);
    assert_eq!(body["scope"], "project");
    let (_, other) = call(&app, human("GET", "/api/projects/q/routing", None)).await;
    assert_eq!(other["mode"], "executors_only");
    assert_eq!(other["scope"], "global");
    let (_, global) = call(&app, human("GET", "/api/chat/routing", None)).await;
    assert_eq!(global["mode"], "executors_only");
    assert_eq!(global["scope"], "global");
    // DELETE returns the project to the global document.
    let (status, _) = call(&app, human("DELETE", "/api/projects/p/routing", None)).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (_, body) = call(&app, human("GET", "/api/projects/p/routing", None)).await;
    assert_eq!(body["mode"], "executors_only");
    assert_eq!(body["scope"], "global");
    let (status, _) = call(&app, human("DELETE", "/api/projects/p/routing", None)).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "nothing left to remove");
}

#[tokio::test]
async fn routing_listing_carries_the_effective_mode_stage_and_scope() {
    let app = app().await;
    let (status, body) = call(&app, human("GET", "/api/chat/providers", None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["routing"],
        json!({"mode": "primary", "stage": "shadow", "scope": "default"})
    );
    call(
        &app,
        human(
            "PUT",
            "/api/projects/p/routing",
            Some(json!({"mode": "full", "stage": "advisory"})),
        ),
    )
    .await;
    let (_, body) = call(
        &app,
        human("GET", "/api/chat/providers?project_slug=p", None),
    )
    .await;
    assert_eq!(
        body["routing"],
        json!({"mode": "full", "stage": "advisory", "scope": "project"})
    );
    let (_, body) = call(&app, human("GET", "/api/chat/providers", None)).await;
    assert_eq!(body["routing"]["scope"], "default", "no project asked");
}

#[tokio::test]
async fn the_log_and_the_report_are_empty_at_first_and_human_only() {
    let app = app().await;
    let (status, body) = call(&app, human("GET", "/api/chat/routing/decisions", None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["items"], json!([]));
    assert_eq!(body["has_more"], false);
    let (status, body) = call(&app, human("GET", "/api/chat/routing/report", None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["decisions"], 0);
    assert!(body["agreement_rate"].is_null());
    assert!(body["estimated_cost_delta_usd"].is_null());
    assert_eq!(body["by_class"], json!([]));
    let (status, _) = call(
        &app,
        human(
            "GET",
            "/api/chat/routing/report?from=2026-10-01T00:00:00Z&to=2026-10-07T00:00:00Z",
            None,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        &app,
        human("GET", "/api/chat/routing/report?from=nope", None),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let agent = agent_bearer();
    for uri in ["/api/chat/routing/decisions", "/api/chat/routing/report"] {
        let (status, _) = call(&app, req(&agent, "GET", uri, None)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
    }
}

#[tokio::test]
async fn decisions_come_newest_first_in_pages_filtered_by_project() {
    use crate::chat::provider::cognitive::decision::{CognitiveDecision, Pick};
    use crate::chat::provider::cognitive::mode::{LearningStage, ProviderRoutingMode};
    use crate::chat::provider::cognitive::signature::{TaskClass, TaskSignature};
    use crate::chat::provider::cognitive::store::{InMemoryRoutingStore, RoutingArmStore};

    let store = InMemoryRoutingStore::new();
    for (i, project) in ["p", "p", "p", "q"].into_iter().enumerate() {
        let d = CognitiveDecision {
            snapshot: None,
            arms_snapshot: Vec::new(),
            id: Uuid::new_v4(),
            at: chrono::Utc::now() - chrono::Duration::seconds(100 - i as i64),
            signature: TaskSignature::utility(TaskClass::Simple, 9_000, Some(project)),
            chosen: Some(Pick::new("prov", "model")),
            score: Some(0.5),
            explored: false,
            exploration_epsilon: 0.0,
            confidence: None,
            reason: format!("d{i}"),
            alternatives: vec![],
            applied: false,
            mode: ProviderRoutingMode::ExecutorsOnly,
            stage: LearningStage::Shadow,
            session_id: None,
            task_id: None,
            run_id: None,
            turn_index: None,
            outcome: None,
            used: None,
        };
        store.put_decision(&d).await.unwrap();
    }
    let query = |project: &str, limit, offset| super::Asked {
        project_slug: Some(project.into()),
        limit: Some(limit),
        offset: Some(offset),
        since: None,
    };
    let page = super::page(&store, query("p", 2, 0)).await.unwrap();
    assert_eq!(page["items"][0]["reason"], "d2", "newest first");
    assert_eq!(page["items"][1]["reason"], "d1");
    assert_eq!(page["has_more"], true);
    let page = super::page(&store, query("p", 2, 2)).await.unwrap();
    assert_eq!(page["items"].as_array().unwrap().len(), 1);
    assert_eq!(page["items"][0]["reason"], "d0");
    assert_eq!(page["has_more"], false);
    let page = super::page(&store, query("p", 10_000, 0)).await.unwrap();
    assert_eq!(page["limit"], 200, "the page size is bounded");
}

/// The decision log carries the cause of a `window_unknown` rejection (B-R3), so
/// the frontend can say "catalog offline"; other alternatives have no `why` key.
#[tokio::test]
async fn the_decision_log_says_why_a_window_is_unknown() {
    use crate::chat::provider::cognitive::candidates::{RejectReason, UnknownWindow};
    use crate::chat::provider::cognitive::decision::{
        CognitiveDecision, DecisionAlternative, Pick,
    };
    use crate::chat::provider::cognitive::mode::{LearningStage, ProviderRoutingMode};
    use crate::chat::provider::cognitive::signature::{TaskClass, TaskSignature};
    use crate::chat::provider::cognitive::store::{InMemoryRoutingStore, RoutingArmStore};

    let alternative = |model: &str, score, rejected| DecisionAlternative {
        pick: Pick::new("claude-code", model),
        score,
        rejected,
        p_top1: None,
        propensity: None,
    };
    let store = InMemoryRoutingStore::new();
    store
        .put_decision(&CognitiveDecision {
            snapshot: None,
            arms_snapshot: Vec::new(),
            id: Uuid::new_v4(),
            at: chrono::Utc::now(),
            signature: TaskSignature::utility(TaskClass::Simple, 9_000, Some("p")),
            chosen: None,
            score: None,
            explored: false,
            exploration_epsilon: 0.0,
            confidence: None,
            reason: "no_candidate".into(),
            alternatives: vec![
                alternative("claude-opus-5-5", Some(0.4), None),
                alternative(
                    "claude-sonnet-4-6",
                    None,
                    Some(RejectReason::WindowUnknown {
                        need: 9_000,
                        why: UnknownWindow::CatalogOffline,
                    }),
                ),
                alternative(
                    "claude-zeta-9-9",
                    None,
                    Some(RejectReason::WindowUnknown {
                        need: 9_000,
                        why: UnknownWindow::NotInCatalog,
                    }),
                ),
                alternative(
                    "claude-haiku-4-5",
                    None,
                    Some(RejectReason::ContextTooSmall {
                        need: 9_000,
                        have: Some(4_000),
                    }),
                ),
            ],
            applied: false,
            mode: ProviderRoutingMode::Full,
            stage: LearningStage::Shadow,
            session_id: None,
            task_id: None,
            run_id: None,
            turn_index: None,
            outcome: None,
            used: None,
        })
        .await
        .unwrap();
    let query = super::Asked {
        project_slug: Some("p".into()),
        limit: None,
        offset: None,
        since: None,
    };
    let page = super::page(&store, query).await.unwrap();
    assert_eq!(
        page["items"][0]["alternatives"],
        json!([
            {"provider_id": "claude-code", "model": "claude-opus-5-5", "score": 0.4, "rejected": null},
            {"provider_id": "claude-code", "model": "claude-sonnet-4-6", "score": null,
             "rejected": "window_unknown", "why": "catalog_offline"},
            {"provider_id": "claude-code", "model": "claude-zeta-9-9", "score": null,
             "rejected": "window_unknown", "why": "not_in_catalog"},
            {"provider_id": "claude-code", "model": "claude-haiku-4-5", "score": null,
             "rejected": "context_too_small"},
        ])
    );
}

/// A chat manager with no cognitive router wired: its pool is empty.
fn bare_manager() -> Arc<crate::chat::ChatManager> {
    let state = mock_app_state();
    Arc::new(crate::chat::ChatManager::new_without_memory(
        state.neo4j,
        state.meili,
        crate::chat::config::ChatConfig::default(),
    ))
}

async fn stored_decision(
    store: &crate::chat::provider::cognitive::store::InMemoryRoutingStore,
    project: &str,
) {
    use crate::chat::provider::cognitive::decision::{CognitiveDecision, Pick};
    use crate::chat::provider::cognitive::mode::{LearningStage, ProviderRoutingMode};
    use crate::chat::provider::cognitive::signature::{TaskClass, TaskSignature};
    use crate::chat::provider::cognitive::store::RoutingArmStore;

    store
        .put_decision(&CognitiveDecision {
            snapshot: None,
            arms_snapshot: Vec::new(),
            id: Uuid::new_v4(),
            at: chrono::Utc::now(),
            signature: TaskSignature::utility(TaskClass::Simple, 9_000, Some(project)),
            chosen: Some(Pick::new("prov", "model")),
            score: Some(0.5),
            explored: false,
            exploration_epsilon: 0.0,
            confidence: None,
            reason: "r".into(),
            alternatives: vec![],
            applied: false,
            mode: ProviderRoutingMode::ExecutorsOnly,
            stage: LearningStage::Shadow,
            session_id: None,
            task_id: None,
            run_id: None,
            turn_index: None,
            outcome: None,
            used: None,
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn the_report_reads_the_store_it_is_given_and_prices_from_the_manager_pool() {
    use crate::chat::provider::cognitive::store::{InMemoryRoutingStore, RoutingArmStore};

    let store = Arc::new(InMemoryRoutingStore::new());
    stored_decision(&store, "p").await;
    stored_decision(&store, "q").await;
    let shared: Arc<dyn RoutingArmStore> = store;
    let query = |project: Option<&str>| super::Between {
        project_slug: project.map(str::to_owned),
        from: None,
        to: None,
    };

    // With a manager: the pool prices the report. No router is wired, so the pool
    // is empty and nothing is priced: the estimate stays absent, never zero.
    let manager = bare_manager();
    let all = super::sum_up(shared.as_ref(), Some(&manager), query(None))
        .await
        .unwrap();
    assert_eq!(all.decisions, 2);
    assert!(
        all.estimated_cost_delta_usd.is_none(),
        "no price, no estimate"
    );
    let one = super::sum_up(shared.as_ref(), Some(&manager), query(Some("p")))
        .await
        .unwrap();
    assert_eq!(one.decisions, 1, "the project filter reaches the store");

    // Without a manager the report is the same: the prices are just empty.
    let bare = super::sum_up(shared.as_ref(), None, query(None))
        .await
        .unwrap();
    assert_eq!(bare.decisions, 2);
}

#[test]
fn the_report_prices_a_pick_from_the_pool_or_not_at_all() {
    use crate::chat::provider::cognitive::candidates::ModelFacts;
    use crate::chat::provider::cognitive::decision::Pick;
    use crate::chat::provider::cognitive::report::PriceLookup;
    use nexus_claude::agent::{CostBasis, ModelPrice};

    let fact = |provider: &str, model: &str, price: Option<ModelPrice>| ModelFacts {
        provider_id: provider.into(),
        model: model.into(),
        supports_tools: true,
        supports_images: false,
        images_source: nexus_claude::agent::ImageSupportSource::Configured,
        context_window: Some(100_000),
        window_unknown: None,
        price,
        cost_basis: CostBasis::Priced,
        healthy: Some(true),
        allowed_for_project: true,
        sandboxed: false,
        quota_exhausted: None,
        quota_utilization: None,
    };
    let priced = ModelPrice {
        input_per_mtok: 3.0,
        output_per_mtok: 15.0,
        cache_read_per_mtok: None,
        cache_write_per_mtok: None,
    };
    let lookup = super::Prices(vec![
        fact("cloud", "big", Some(priced)),
        fact("cloud", "unknown", None),
    ]);

    let known = lookup
        .price(&Pick::new("cloud", "big"))
        .expect("a priced model is priced");
    assert_eq!(known.input_per_mtok, 3.0);
    assert_eq!(known.output_per_mtok, 15.0);
    assert_eq!(known.basis, CostBasis::Priced);
    // Unknown price stays unknown; a model the pool does not list is unknown too.
    assert!(lookup.price(&Pick::new("cloud", "unknown")).is_none());
    assert!(lookup.price(&Pick::new("cloud", "absent")).is_none());
    assert!(lookup.price(&Pick::new("other", "big")).is_none());
}

// ── AUTO-L: the models a person lets their Auto choose among ─────────────

/// A signed-in person with a fixed identity (`test_bearer_token` draws a new one per call).
fn person_bearer(sub: Uuid) -> String {
    let token = crate::auth::jwt::encode_jwt(
        sub,
        "person@ffs.holdings",
        "A Person",
        &crate::test_helpers::test_auth_config().jwt_secret,
        3600,
    )
    .unwrap();
    format!("Bearer {token}")
}

#[tokio::test]
async fn auto_models_are_the_persons_own_and_unset_means_every_model() {
    let app = app().await;
    let (a, b) = (person_bearer(Uuid::new_v4()), person_bearer(Uuid::new_v4()));
    let uri = "/api/chat/auto-models";
    // Unset: every available model.
    let (status, body) = call(&app, req(&a, "GET", uri, None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({"models": [], "all_available": true}));
    // A sets a list (blanks trimmed, duplicates dropped).
    let list = json!({"models": [
        {"provider": "claude-code", "model": "opus"},
        {"provider": " deepseek ", "model": "flash"},
        {"provider": "claude-code", "model": "opus"},
    ]});
    let (status, body) = call(&app, req(&a, "PUT", uri, Some(list))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let expected = json!({"models": [
        {"provider": "claude-code", "model": "opus"},
        {"provider": "deepseek", "model": "flash"},
    ], "all_available": false});
    assert_eq!(body, expected);
    let (_, body) = call(&app, req(&a, "GET", uri, None)).await;
    assert_eq!(body, expected);
    // B's Auto is untouched by A's list.
    let (_, body) = call(&app, req(&b, "GET", uri, None)).await;
    assert_eq!(body, json!({"models": [], "all_available": true}));
    // An empty list returns A to every model.
    let (status, body) = call(&app, req(&a, "PUT", uri, Some(json!({"models": []})))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["all_available"], true);
    let (_, body) = call(&app, req(&a, "GET", uri, None)).await;
    assert_eq!(body, json!({"models": [], "all_available": true}));
}

#[tokio::test]
async fn auto_models_are_never_read_nor_written_by_an_agent_token() {
    let app = app().await;
    let person = person_bearer(Uuid::new_v4());
    let agent = agent_bearer();
    let uri = "/api/chat/auto-models";
    let list = json!({"models": [{"provider": "local", "model": "m"}]});
    let (status, got) = call(&app, req(&agent, "PUT", uri, Some(list))).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{got}");
    let (status, got) = call(&app, req(&agent, "GET", uri, None)).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{got}");
    // Nothing was stored anywhere a person reads.
    let (_, body) = call(&app, req(&person, "GET", uri, None)).await;
    assert_eq!(body["all_available"], true);
}

#[tokio::test]
async fn a_blank_auto_models_entry_is_refused_with_a_typed_code() {
    let app = app().await;
    let person = person_bearer(Uuid::new_v4());
    let uri = "/api/chat/auto-models";
    for body in [
        json!({"models": [{"provider": "local", "model": " "}]}),
        json!({"models": [], "scope": "global"}),
    ] {
        let (status, got) = call(&app, req(&person, "PUT", uri, Some(body.clone()))).await;
        assert!(
            status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY,
            "{body} -> {status} {got}"
        );
    }
    let (status, got) = call(
        &app,
        req(
            &person,
            "PUT",
            uri,
            Some(json!({"models": [{"provider": "", "model": "m"}]})),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(got["code"], "invalid_auto_models");
}

const ROOT_EMAIL: &str = "root@ffs.holdings";

/// A server with a chat manager and a configured root account; returns the router, the
/// manager and the root account's bearer token.
async fn app_with_root() -> (axum::Router, Arc<crate::chat::ChatManager>, String) {
    let mut auth = crate::test_helpers::test_auth_config();
    auth.root_account = Some(crate::RootAccountConfig {
        email: ROOT_EMAIL.to_string(),
        name: "Root".to_string(),
        password_hash: String::new(),
    });
    let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let dyn_graph: Arc<dyn crate::neo4j::GraphStore> = graph;
    let manager = Arc::new(crate::chat::ChatManager::new_without_memory(
        dyn_graph,
        mock_app_state().meili,
        Default::default(),
    ));
    let root = Uuid::new_v5(&Uuid::NAMESPACE_URL, ROOT_EMAIL.as_bytes());
    let app = create_router(state_with(Some(manager.clone()), auth).await);
    (app, manager, person_bearer(root))
}

#[tokio::test]
async fn the_root_account_changes_the_live_children_cap_without_a_restart() {
    let (app, manager, root) = app_with_root().await;
    let uri = "/api/chat/delegation-limits";
    let (status, body) = call(&app, req(&root, "GET", uri, None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["max_live_children"], 4);
    assert_eq!(body["default_max_live_children"], 4);
    assert_eq!(manager.max_live_children(), 4);
    let (status, body) = call(
        &app,
        req(&root, "PUT", uri, Some(json!({"max_live_children": 12}))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["max_live_children"], 12);
    // The running manager answers with the new cap at once: the next delegation uses it.
    assert_eq!(manager.max_live_children(), 12);
    // Lowering is allowed too (it never closes a live child, it refuses the next opening).
    let (status, _) = call(
        &app,
        req(&root, "PUT", uri, Some(json!({"max_live_children": 2}))),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(manager.max_live_children(), 2);
    // DELETE returns to the default.
    let (status, body) = call(&app, req(&root, "DELETE", uri, None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["max_live_children"], 4);
    assert_eq!(manager.max_live_children(), 4);
}

#[tokio::test]
async fn the_stored_cap_is_read_again_after_a_restart() {
    let (app, manager, root) = app_with_root().await;
    let uri = "/api/chat/delegation-limits";
    let (status, _) = call(
        &app,
        req(&root, "PUT", uri, Some(json!({"max_live_children": 9}))),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // A new manager over the same graph, as after a restart: it starts at the default
    // and reads the stored document.
    let restarted = crate::chat::ChatManager::new_without_memory(
        manager.graph.clone(),
        mock_app_state().meili,
        Default::default(),
    );
    assert_eq!(restarted.max_live_children(), 4);
    restarted.load_delegation_limits().await;
    assert_eq!(restarted.max_live_children(), 9);
}

// ── CTX2: the deferred tools ────────────────────────────────────────────

#[tokio::test]
async fn the_root_account_changes_the_deferred_tools_without_a_restart() {
    let (app, manager, root) = app_with_root().await;
    let uri = "/api/chat/deferred-tools";
    let default = crate::chat::deferred_tools::default_deferred_tools();
    let (status, body) = call(&app, req(&root, "GET", uri, None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["is_default"], true);
    assert_eq!(body["tools"], json!(default));
    assert_eq!(body["default_tools"], json!(default));
    assert_eq!(*manager.deferred_tools(), default);

    // An explicit list: in force at once for the providers built next.
    let (status, body) = call(
        &app,
        req(
            &root,
            "PUT",
            uri,
            Some(json!({"tools": ["mcp__project-orchestrator__admin", " mcp__nexus__Web* "]})),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["tools"],
        json!(["mcp__project-orchestrator__admin", "mcp__nexus__Web*"])
    );
    assert_eq!(body["is_default"], false);
    assert_eq!(
        *manager.deferred_tools(),
        vec![
            "mcp__project-orchestrator__admin".to_string(),
            "mcp__nexus__Web*".to_string()
        ]
    );
    // An EMPTY list is the switch off: nothing deferred, every definition sent.
    let (status, body) = call(&app, req(&root, "PUT", uri, Some(json!({"tools": []})))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["tools"], json!([]));
    assert!(manager.deferred_tools().is_empty());
    // DELETE returns to the default.
    let (status, body) = call(&app, req(&root, "DELETE", uri, None)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["is_default"], true);
    assert_eq!(*manager.deferred_tools(), default);
}

#[tokio::test]
async fn the_stored_deferred_tools_are_read_again_after_a_restart() {
    let (app, manager, root) = app_with_root().await;
    let uri = "/api/chat/deferred-tools";
    let (status, _) = call(
        &app,
        req(
            &root,
            "PUT",
            uri,
            Some(json!({"tools": ["mcp__project-orchestrator__vault"]})),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let restarted = crate::chat::ChatManager::new_without_memory(
        manager.graph.clone(),
        mock_app_state().meili,
        Default::default(),
    );
    assert_eq!(
        *restarted.deferred_tools(),
        crate::chat::deferred_tools::default_deferred_tools()
    );
    restarted.load_deferred_tools().await;
    assert_eq!(
        *restarted.deferred_tools(),
        vec!["mcp__project-orchestrator__vault".to_string()]
    );
}

#[tokio::test]
async fn an_invalid_deferred_list_is_refused_with_a_typed_code_and_changes_nothing() {
    let (app, manager, root) = app_with_root().await;
    let uri = "/api/chat/deferred-tools";
    let default = crate::chat::deferred_tools::default_deferred_tools();
    for bad in [json!(["*"]), json!(["a b"]), json!([""]), json!(["x/y"])] {
        let (status, got) = call(&app, req(&root, "PUT", uri, Some(json!({"tools": bad})))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {got}");
        assert_eq!(got["code"], "invalid_deferred_tools");
    }
    // An unknown field is refused by the body itself.
    let (status, _) = call(
        &app,
        req(
            &root,
            "PUT",
            uri,
            Some(json!({"tools": [], "strict": true})),
        ),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    assert_eq!(*manager.deferred_tools(), default, "nothing changed");
}

/// What a model is offered is a server-wide decision: an agent token neither writes
/// nor resets the list (it may read it: the error of a deferred call tells it as much).
#[tokio::test]
async fn an_agent_token_cannot_change_the_deferred_tools() {
    let (app, manager, _root) = app_with_root().await;
    let uri = "/api/chat/deferred-tools";
    let agent = agent_bearer();
    for (method, payload) in [("PUT", Some(json!({"tools": []}))), ("DELETE", None)] {
        let (status, got) = call(&app, req(&agent, method, uri, payload)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} -> {got}");
    }
    assert_eq!(
        *manager.deferred_tools(),
        crate::chat::deferred_tools::default_deferred_tools()
    );
}

#[tokio::test]
async fn a_cap_out_of_bounds_is_refused_with_a_typed_code_and_changes_nothing() {
    let (app, manager, root) = app_with_root().await;
    let uri = "/api/chat/delegation-limits";
    for bad in [0, 33, 500] {
        let (status, got) = call(
            &app,
            req(&root, "PUT", uri, Some(json!({"max_live_children": bad}))),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {got}");
        assert_eq!(got["code"], "invalid_delegation_limits");
    }
    let (status, _) = call(
        &app,
        req(
            &root,
            "PUT",
            uri,
            Some(json!({"max_live_children": 4, "scope": "x"})),
        ),
    )
    .await;
    assert!(status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(manager.max_live_children(), 4);
}

#[tokio::test]
async fn neither_an_agent_nor_another_person_can_change_the_cap() {
    let (app, manager, root) = app_with_root().await;
    let uri = "/api/chat/delegation-limits";
    let body = json!({"max_live_children": 30});
    let agent = agent_bearer();
    let other = person_bearer(Uuid::new_v4());
    for token in [&agent, &other] {
        for method in ["PUT", "DELETE"] {
            let sent = if method == "PUT" {
                Some(body.clone())
            } else {
                None
            };
            let (status, got) = call(&app, req(token, method, uri, sent)).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{method}: {got}");
        }
    }
    assert_eq!(
        manager.max_live_children(),
        4,
        "no refused call changed the cap"
    );
    // Reading stays open to anyone signed in, and the root account still writes.
    let (status, got) = call(&app, req(&agent, "GET", uri, None)).await;
    assert_eq!(status, StatusCode::OK, "{got}");
    let (status, _) = call(&app, req(&root, "PUT", uri, Some(body))).await;
    assert_eq!(status, StatusCode::OK);
}

// --- IMAGES-PROVENANCE: the capability preview requires a signed-in human (RFC ea6c6fac) ---

#[tokio::test]
async fn the_preview_refuses_a_non_human_token() {
    let app = app().await;
    let body = json!({"provider_id": "deepseek", "model": "flash"});
    // An agent (service account) and a service/MCP token are not human: refused before any
    // routing. The same guard refuses an anonymous request when auth is disabled.
    let (status, got) = call(
        &app,
        req(
            &agent_bearer(),
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(body),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{got}");
}

#[tokio::test]
async fn a_human_preview_without_a_router_answers_no_router() {
    let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let manager = Arc::new(crate::chat::ChatManager::new_without_memory(
        graph,
        crate::test_helpers::mock_app_state().meili,
        Default::default(),
    ));
    let state = state_with(Some(manager), crate::test_helpers::test_auth_config()).await;
    let app = create_router(state);
    let body = json!({"provider_id": "deepseek", "model": "flash"});
    let (status, got) = call(
        &app,
        human(
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(body),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{got}");
    assert_eq!(got["images"]["cause"], "no_router");
}

#[tokio::test]
async fn a_human_http_preview_answers_strict_unknown_for_a_configured_cold_provider() {
    use crate::chat::manager::preview_read_only_tests::{record, Fixture};
    let fixture = Fixture::new(vec![record("p")], vec![]).await;
    let before = fixture.baseline().await;
    let app = create_router(
        state_with(
            Some(fixture.manager.clone()),
            crate::test_helpers::test_auth_config(),
        )
        .await,
    );
    let (status, got) = call(
        &app,
        human(
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(json!({
                "provider_id":"p", "model":"text", "routing_mode":"full"
            })),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{got}");
    assert_eq!(got["images"]["value"], false);
    assert_eq!(
        got["images"]["cause"], "pool_unbuilt",
        "always-None/no_router is not an acceptable cold preview: {got}"
    );
    assert_eq!(fixture.preview_call_count(), 1);
    fixture.assert_read_only(before).await;
}

#[tokio::test]
async fn a_human_http_preview_uses_the_cached_current_non_default_model() {
    use crate::chat::manager::preview_read_only_tests::{caps, record, CachedProvider, Fixture};
    use nexus_claude::agent::ProviderKind;
    for (provider, kind, stored_kind) in [
        ("p", ProviderKind::Native, "openai_compatible"),
        ("codex", ProviderKind::Codex, "codex"),
        ("acp-local", ProviderKind::Acp, "acp"),
        ("claude-code", ProviderKind::ClaudeCode, ""),
    ] {
        let mut r = record(provider);
        r.kind = stored_kind.into();
        let records = if provider == "claude-code" {
            vec![]
        } else {
            vec![r]
        };
        let fixture = Fixture::new(
            records,
            vec![CachedProvider::new(
                provider,
                kind,
                &[
                    ("text", caps(false, true)),
                    ("vision-non-default", caps(true, true)),
                ],
            )],
        )
        .await;
        let before = fixture.baseline().await;
        let app = create_router(
            state_with(
                Some(fixture.manager.clone()),
                crate::test_helpers::test_auth_config(),
            )
            .await,
        );
        for mode in ["primary", "mixed", "full"] {
            let (status, got) = call(
                &app,
                human(
                    "POST",
                    "/api/chat/effective-capabilities/preview",
                    Some(json!({
                        "provider_id":provider, "model":"vision-non-default", "routing_mode":mode
                    })),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{provider}/{mode}: {got}");
            assert_eq!(got["images"]["value"], true, "{provider}/{mode}: {got}");
            assert_eq!(got["images"]["cause"], "model_has_it");
        }
        assert_eq!(fixture.preview_call_count(), 3);
        fixture.assert_read_only(before).await;
    }
}

#[tokio::test]
async fn a_human_http_preview_uses_the_authenticated_owners_auto_list_not_body_identity() {
    use crate::chat::manager::preview_read_only_tests::{
        caps, entry, record, CachedProvider, Fixture,
    };
    use nexus_claude::agent::ProviderKind;
    let fixture = Fixture::new(
        vec![record("p"), record("q")],
        vec![
            CachedProvider::new("p", ProviderKind::Native, &[("text", caps(false, true))]),
            CachedProvider::new(
                "q",
                ProviderKind::Codex,
                &[
                    ("text", caps(false, false)),
                    ("vision-non-default", caps(true, false)),
                ],
            ),
        ],
    )
    .await;
    let person = Uuid::new_v4();
    crate::chat::provider::cognitive::auto_models::store(
        fixture.graph.as_ref(),
        &person.to_string(),
        &[entry("q", "vision-non-default")],
    )
    .await
    .unwrap();
    let before = fixture.baseline().await;
    let app = create_router(
        state_with(
            Some(fixture.manager.clone()),
            crate::test_helpers::test_auth_config(),
        )
        .await,
    );
    let (status, got) = call(
        &app,
        req(
            &person_bearer(person),
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(json!({
                "provider_id":"p", "model":"text", "routing_mode":"full",
                "owner":"not-the-person", "permission_mode":"trust"
            })),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{got}");
    assert_eq!(got["images"]["value"], true, "{got}");
    assert_eq!(got["images"]["cause"], "pool_has_it");
    assert_eq!(
        got["images"]["via"],
        json!([{"provider":"q", "model":"vision-non-default"}])
    );
    fixture.assert_read_only(before).await;
}

#[tokio::test]
async fn the_http_preview_refuses_an_active_mcp_token_before_calling_the_manager() {
    use crate::chat::manager::preview_read_only_tests::{record, Fixture};
    let fixture = Fixture::new(vec![record("p")], vec![]).await;
    let before = fixture.baseline().await;
    let state = state_with(
        Some(fixture.manager.clone()),
        crate::test_helpers::test_auth_config(),
    )
    .await;
    let user = Uuid::new_v4();
    let (token, jti) = crate::auth::jwt::encode_mcp_token(
        user,
        "person@ffs.holdings",
        "Person",
        "mcp:read",
        &crate::test_helpers::test_auth_config().jwt_secret,
        3600,
    )
    .unwrap();
    state
        .orchestrator
        .neo4j_arc()
        .create_mcp_token(
            user,
            &jti,
            "preview-test",
            "mcp:read",
            chrono::Utc::now() + chrono::Duration::hours(1),
        )
        .await
        .unwrap();
    let app = create_router(state);
    let (status, got) = call(
        &app,
        req(
            &format!("Bearer {token}"),
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(json!({"provider_id":"p", "model":"text"})),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "must reach the human guard, not fail token liveness: {got}"
    );
    assert_eq!(fixture.preview_call_count(), 0);
    fixture.assert_read_only(before).await;
}

#[tokio::test]
async fn the_http_preview_refuses_auth_off_even_with_an_authorization_header() {
    use crate::chat::manager::preview_read_only_tests::{record, Fixture};
    let fixture = Fixture::new(vec![record("p")], vec![]).await;
    let before = fixture.baseline().await;
    let mut state = state_with(
        Some(fixture.manager.clone()),
        crate::test_helpers::test_auth_config(),
    )
    .await;
    Arc::get_mut(&mut state).unwrap().auth_config = None;
    let app = create_router(state);
    let (status, got) = call(
        &app,
        human(
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(json!({"provider_id":"p", "model":"text"})),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{got}");
    assert_eq!(fixture.preview_call_count(), 0);
    fixture.assert_read_only(before).await;
}

#[tokio::test]
async fn the_preview_handler_checks_human_auth_by_itself_before_the_manager() {
    use crate::chat::manager::preview_read_only_tests::{record, Fixture};
    let fixture = Fixture::new(vec![record("p")], vec![]).await;
    let before = fixture.baseline().await;
    let state = state_with(
        Some(fixture.manager.clone()),
        crate::test_helpers::test_auth_config(),
    )
    .await;
    let person = Claims::person(&Uuid::new_v4().to_string(), "person@ffs.holdings", "Person");
    for claims in [
        Claims {
            token_type: Some(crate::auth::jwt::TOKEN_TYPE_AGENT_SESSION.into()),
            ..person.clone()
        },
        Claims {
            token_type: Some(crate::auth::jwt::TOKEN_TYPE_MCP.into()),
            ..person.clone()
        },
        Claims::anonymous(),
    ] {
        let err = super::preview(
            State(state.clone()),
            Extension(claims),
            Json(serde_json::from_value(json!({"provider_id":"p", "model":"text"})).unwrap()),
        )
        .await
        .expect_err("a non-human must fail even without the middleware");
        assert!(matches!(err, AppError::Forbidden(_)), "{err:?}");
    }
    // A forged human extension cannot make auth-off an authenticated preview either.
    let mut off = state_with(
        Some(fixture.manager.clone()),
        crate::test_helpers::test_auth_config(),
    )
    .await;
    Arc::get_mut(&mut off).unwrap().auth_config = None;
    let err = super::preview(
        State(off),
        Extension(person),
        Json(serde_json::from_value(json!({"provider_id":"p", "model":"text"})).unwrap()),
    )
    .await
    .expect_err("auth off must not enter the manager");
    assert!(matches!(err, AppError::Forbidden(_)), "{err:?}");
    assert_eq!(fixture.preview_call_count(), 0);
    fixture.assert_read_only(before).await;
}

#[tokio::test]
async fn a_human_http_preview_settles_ticks_and_uses_the_warm_auto_image_fallback() {
    use crate::chat::manager::preview_read_only_tests::{
        caps, entry, record, CachedProvider, Fixture,
    };
    use nexus_claude::agent::ProviderKind;
    let fixture = Fixture::new(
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
    let person = Uuid::new_v4();
    crate::chat::provider::cognitive::auto_models::store(
        fixture.graph.as_ref(),
        &person.to_string(),
        &[entry("p", "text")],
    )
    .await
    .unwrap();
    let before = fixture.baseline().await;
    let app = create_router(
        state_with(
            Some(fixture.manager.clone()),
            crate::test_helpers::test_auth_config(),
        )
        .await,
    );
    let bearer = person_bearer(person);
    let (status, unbounded) = call(
        &app,
        req(
            &bearer,
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(json!({
                "provider_id":"p", "model":"text", "routing_mode":"full"
            })),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{unbounded}");
    assert_eq!(
        unbounded["images"]["value"], true,
        "the listed blind P must fall back to warm Q"
    );
    assert_eq!(unbounded["images"]["cause"], "pool_has_it");
    assert_eq!(
        unbounded["images"]["via"],
        json!([{"provider":"q", "model":"text"}])
    );
    let (status, empty) = call(
        &app,
        req(
            &bearer,
            "POST",
            "/api/chat/effective-capabilities/preview",
            Some(json!({
                "provider_id":"p", "model":"text", "routing_mode":"full", "routing_pool":[]
            })),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{empty}");
    assert_eq!(empty, unbounded, "[] settles to no conversation pool");
    for (provider, model, pool, cause, value) in [
        (
            "p",
            "text",
            vec![entry("p", "vision")],
            "model_has_it",
            true,
        ),
        ("q", "text", vec![entry("p", "text")], "not_routed", false),
        (
            "q",
            "text",
            vec![entry(" p ", " text "), entry("p", "text")],
            "not_routed",
            false,
        ),
        (
            "p",
            "text",
            vec![entry("q", "text"), entry(" q ", " text ")],
            "model_has_it",
            true,
        ),
    ] {
        let (status, got) = call(
            &app,
            req(
                &bearer,
                "POST",
                "/api/chat/effective-capabilities/preview",
                Some(json!({
                    "provider_id":provider, "model":model, "routing_mode":"full",
                    "routing_pool":pool
                })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{got}");
        assert_eq!(got["images"]["cause"], cause, "{got}");
        assert_eq!(got["images"]["value"], value, "{got}");
    }
    assert_eq!(fixture.preview_call_count(), 6);
    fixture.assert_read_only(before).await;
}

/// Form entries 74 and 75. A new process opens the same store for every
/// phase. GET and the raw documents must independently agree about scope.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn routing_forms_obrain_process_restart() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::router_over;
    use std::{fs, path::PathBuf, process::Command};

    const ALL: &str = "/api/chat/routing";
    const LOCAL: &str = "/api/projects/route-a/routing";
    const OTHER: &str = "/api/projects/route-b/routing";
    const PHASES: [&str; 4] = ["create", "edit", "remove", "read"];

    async fn stored(graph: &ObrainGraphStore, scope: &str) -> Option<Value> {
        graph
            .get_llm_setting(scope, "routing")
            .await
            .unwrap()
            .map(|s| serde_json::from_str(&s).unwrap())
    }

    async fn check(app: &axum::Router, uri: &str, body: &Value, scope: &str) {
        let (status, found) = call(app, human("GET", uri, None)).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {found}");
        let mut expected = body.clone();
        expected["scope"] = json!(scope);
        assert_eq!(found, expected, "{uri}");
    }

    async fn put(app: &axum::Router, uri: &str, body: &Value, scope: &str) {
        let (status, found) = call(app, human("PUT", uri, Some(body.clone()))).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {found}");
        let mut expected = body.clone();
        expected["scope"] = json!(scope);
        assert_eq!(found, expected, "{uri}");
        check(app, uri, body, scope).await;
    }

    let Ok(phase) = std::env::var("PO_ROUTING_FORM_PHASE") else {
        let module = module_path!().split_once("::").unwrap().1;
        let name = format!("{module}::routing_forms_obrain_process_restart");
        for mode in ["close", "abrupt"] {
            let tmp = tempfile::tempdir().unwrap();
            for step in PHASES {
                let child = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", &name, "--nocapture"])
                    .env("PO_ROUTING_FORM_PHASE", step)
                    .env("PO_ROUTING_FORM_DIR", tmp.path())
                    .env("PO_ROUTING_FORM_STOP", mode)
                    .output()
                    .unwrap();
                assert!(
                    child.status.success(),
                    "{mode}/{step}: {}\n{}",
                    String::from_utf8_lossy(&child.stdout),
                    String::from_utf8_lossy(&child.stderr)
                );
                assert!(
                    tmp.path().join(step).is_file(),
                    "{mode}/{step} not executed"
                );
            }
        }
        return;
    };
    assert!(PHASES.contains(&phase.as_str()));
    let dir = PathBuf::from(std::env::var_os("PO_ROUTING_FORM_DIR").unwrap());
    let first = phase == "create";
    let creation = if first {
        Creation::Permise
    } else {
        Creation::Interdite
    };
    let graph = Arc::new(ObrainGraphStore::open(dir.join("base"), creation).unwrap());
    assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
    if first {
        for slug in ["route-a", "route-b"] {
            let mut project = test_project_named(slug);
            project.watch_enabled = false;
            project.root_path = dir.join(slug).to_string_lossy().into_owned();
            graph.create_project(&project).await.unwrap();
        }
    }

    let global = json!({
        "mode": "primary", "stage": "shadow", "primary": {"provider": "fixture", "alias": "m"},
        "exploration_epsilon": 0.05, "cost_weight": 0.3, "latency_weight": 0.1,
        "quota_weight": 0.37, "demote_after": 20
    });
    let local = json!({
        "mode": "executors_only", "stage": "advisory",
        "primary": {"provider": "fixture", "model": "small"},
        "exploration_epsilon": 0.25, "cost_weight": 0.0, "latency_weight": 1.0,
        "quota_weight": 0.0, "demote_after": 5
    });
    let mut newer = global.clone();
    newer["mode"] = json!("full");
    newer["exploration_epsilon"] = json!(0.1);

    // Check the persisted documents before starting the HTTP router.
    let all = match phase.as_str() {
        "create" => None,
        "edit" => Some(global.clone()),
        _ => Some(newer.clone()),
    };
    let own = matches!(phase.as_str(), "edit" | "remove").then(|| local.clone());
    assert_eq!(stored(&graph, "global").await, all);
    assert_eq!(stored(&graph, "project:route-a").await, own);
    assert_eq!(stored(&graph, "project:route-b").await, None);

    let mut state = mock_app_state();
    state.neo4j = graph.clone();
    let app = router_over(state).await.0;
    if let Some(in_force) = &all {
        check(&app, ALL, in_force, "global").await;
        check(&app, OTHER, in_force, "global").await;
        if let Some(override_) = &own {
            check(&app, LOCAL, override_, "project").await;
        } else {
            check(&app, LOCAL, in_force, "global").await;
        }
    }
    match phase.as_str() {
        "create" => {
            for uri in [ALL, LOCAL, OTHER] {
                let (status, seen) = call(&app, human("GET", uri, None)).await;
                assert_eq!(status, StatusCode::OK);
                assert_default(&seen, "default");
                assert_eq!(seen["quota_weight"], 0.2);
            }
            put(&app, ALL, &global, "global").await;
            check(&app, LOCAL, &global, "global").await;
            put(&app, LOCAL, &local, "project").await;
            check(&app, OTHER, &global, "global").await;
        }
        "edit" => {
            put(&app, ALL, &newer, "global").await;
            for uri in [LOCAL, ALL] {
                for invalid in [
                    json!({"quota_weight": 1.1}),
                    json!({"demote_after": 4}),
                    json!({"primary":{"provider":"fixture","model":"small","alias":"m"}}),
                ] {
                    let (status, _) = call(&app, human("PUT", uri, Some(invalid))).await;
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                }
            }
            check(&app, ALL, &newer, "global").await;
            check(&app, LOCAL, &local, "project").await;
            check(&app, OTHER, &newer, "global").await;
        }
        "remove" => {
            let (status, _) = call(&app, human("DELETE", LOCAL, None)).await;
            assert_eq!(status, StatusCode::NO_CONTENT);
            assert_eq!(stored(&graph, "project:route-a").await, None);
            check(&app, LOCAL, &newer, "global").await;
        }
        "read" => {
            let (status, _) = call(&app, human("DELETE", LOCAL, None)).await;
            assert_eq!(status, StatusCode::NOT_FOUND);
            check(&app, LOCAL, &newer, "global").await;
        }
        _ => unreachable!(),
    }
    let abrupt = std::env::var("PO_ROUTING_FORM_STOP").unwrap() == "abrupt" && phase != "read";
    if !abrupt {
        drop(app);
        graph.close().await.unwrap();
    }
    fs::write(dir.join(&phase), b"checked").unwrap();
    if abrupt {
        // No Rust destructors or explicit graph close on a writing process.
        std::process::exit(0);
    }
}
