//! REST surface of the epistemic layer: read how far a claim can be relied
//! on, retract or restore it, open or resolve a contradiction, record a
//! deduction and read the journal of every change.
//!
//! A deduction is always a supposition and always names its premises, so
//! what is concluded stays demonstrable from what was assimilated.

#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::handlers::{AppError, OrchestratorState};
use crate::epistemic::{Deduction, Standing};
use axum::{
    extract::{Path, State},
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

/// Body of retract / restore.
#[derive(Debug, Deserialize)]
pub struct CauseRequest {
    /// Why the claim is withdrawn or restored. Required: a change without a
    /// cause cannot be audited.
    pub cause: String,
}

/// Body of contradict / resolve.
#[derive(Debug, Deserialize)]
pub struct ContradictionRequest {
    pub a: Uuid,
    pub b: Uuid,
    pub cause: String,
}

/// Body of a deduction.
#[derive(Debug, Deserialize)]
pub struct DeductionRequest {
    pub statement: String,
    pub rule: String,
    #[serde(default = "first_version")]
    pub rule_version: u32,
    pub premises: Vec<Uuid>,
}

fn first_version() -> u32 {
    1
}

fn standing_name(standing: Standing) -> &'static str {
    match standing {
        Standing::Valid => "valid",
        Standing::ToRevalidate => "to_revalidate",
        Standing::Retracted => "retracted",
    }
}

fn need_cause(cause: &str) -> Result<(), AppError> {
    if cause.trim().is_empty() {
        return Err(AppError::BadRequest(
            "a cause is required: a change nobody can explain cannot be audited".into(),
        ));
    }
    Ok(())
}

/// An unknown node or a refused change is the caller's to fix, not a crash.
fn revision_error(e: anyhow::Error) -> AppError {
    AppError::BadRequest(e.to_string())
}

/// GET /api/epistemic/{id}/standing
pub async fn get_standing(
    State(state): State<OrchestratorState>,
    Path(id): Path<Uuid>,
) -> Result<Json<Value>, AppError> {
    let standing = state
        .orchestrator
        .neo4j()
        .epistemic_standing(id)
        .await
        .map_err(revision_error)?;
    Ok(Json(
        json!({ "id": id, "standing": standing_name(standing) }),
    ))
}

/// GET /api/epistemic/{id}/journal
pub async fn get_journal(
    State(state): State<OrchestratorState>,
    Path(id): Path<Uuid>,
) -> Result<Json<Value>, AppError> {
    let records = state
        .orchestrator
        .neo4j()
        .revision_journal(id)
        .await
        .map_err(AppError::Internal)?;
    let entries: Vec<Value> = records
        .iter()
        .map(|r| {
            json!({
                "node": r.node,
                "change": r.change.name(),
                "with": r.change.other(),
                "cause": r.cause,
                "at": r.at,
            })
        })
        .collect();
    Ok(Json(json!({ "id": id, "journal": entries })))
}

async fn withdraw(
    state: &OrchestratorState,
    id: Uuid,
    retracted: bool,
    cause: &str,
) -> Result<Json<Value>, AppError> {
    need_cause(cause)?;
    let dependents = state
        .orchestrator
        .neo4j()
        .set_retracted(id, retracted, cause)
        .await
        .map_err(revision_error)?;
    Ok(Json(
        json!({ "id": id, "retracted": retracted, "to_revalidate": dependents }),
    ))
}

/// POST /api/epistemic/{id}/retract: the deductions resting on it must be checked again.
pub async fn retract(
    State(state): State<OrchestratorState>,
    Path(id): Path<Uuid>,
    Json(body): Json<CauseRequest>,
) -> Result<Json<Value>, AppError> {
    withdraw(&state, id, true, &body.cause).await
}

/// POST /api/epistemic/{id}/restore
pub async fn restore(
    State(state): State<OrchestratorState>,
    Path(id): Path<Uuid>,
    Json(body): Json<CauseRequest>,
) -> Result<Json<Value>, AppError> {
    withdraw(&state, id, false, &body.cause).await
}

async fn contest(
    state: &OrchestratorState,
    body: &ContradictionRequest,
    open: bool,
) -> Result<Json<Value>, AppError> {
    need_cause(&body.cause)?;
    if body.a == body.b {
        return Err(AppError::BadRequest(
            "a claim cannot contradict itself".into(),
        ));
    }
    let dependents = state
        .orchestrator
        .neo4j()
        .set_contradiction(body.a, body.b, open, &body.cause)
        .await
        .map_err(revision_error)?;
    Ok(Json(json!({
        "a": body.a, "b": body.b, "open": open, "to_revalidate": dependents
    })))
}

/// POST /api/epistemic/contradictions: two claims that cannot both hold.
pub async fn contradict(
    State(state): State<OrchestratorState>,
    Json(body): Json<ContradictionRequest>,
) -> Result<Json<Value>, AppError> {
    contest(&state, &body, true).await
}

/// POST /api/epistemic/contradictions/resolve
pub async fn resolve_contradiction(
    State(state): State<OrchestratorState>,
    Json(body): Json<ContradictionRequest>,
) -> Result<Json<Value>, AppError> {
    contest(&state, &body, false).await
}

/// POST /api/epistemic/deductions: conclude from named premises by a named rule.
pub async fn add_deduction(
    State(state): State<OrchestratorState>,
    Json(body): Json<DeductionRequest>,
) -> Result<Json<Value>, AppError> {
    let deduction = Deduction::new(body.statement, body.rule, body.rule_version, body.premises)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    state
        .orchestrator
        .neo4j()
        .create_deduction(&deduction)
        .await
        .map_err(revision_error)?;
    let standing = state
        .orchestrator
        .neo4j()
        .epistemic_standing(deduction.id)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(json!({
        "id": deduction.id,
        "status": "suppose",
        "premises": deduction.premises,
        "standing": standing_name(standing),
    })))
}

#[cfg(test)]
mod tests {
    use crate::api::handlers::ServerState;
    use crate::api::routes::create_router;
    use crate::epistemic::{
        EpistemicStatus, Ingestion, Observation, Source, SourceKind, TemporalFrame,
    };
    use crate::events::EventBus;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::{mock_app_state, test_bearer_token};
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use chrono::Utc;
    use serde_json::{json, Value};
    use std::sync::Arc;
    use tower::ServiceExt;
    use uuid::Uuid;

    async fn app_with_two_observations() -> (axum::Router, Uuid, Uuid) {
        let app_state = mock_app_state();
        let now = Utc::now();
        let source = Source {
            id: Uuid::new_v4(),
            kind: SourceKind::Page,
            url: Some("https://example.org/a".into()),
            sha256: "ab".repeat(32),
            retrieved_at: now,
            motivated_by: None,
        };
        app_state
            .neo4j
            .create_epistemic_source(&source)
            .await
            .unwrap();
        let ingestion = Ingestion::new(&source, "test", now);
        app_state.neo4j.create_ingestion(&ingestion).await.unwrap();
        let frame = TemporalFrame {
            event_time: None,
            published_at: None,
            ingested_at: now,
            requested_at: None,
        };
        let mut ids = Vec::new();
        for text in ["the limit is 10", "the limit is 20"] {
            let o =
                Observation::new(&ingestion, text, EpistemicStatus::Relu, frame.clone()).unwrap();
            app_state.neo4j.create_observation(&o).await.unwrap();
            ids.push(o.id);
        }
        let orchestrator = Arc::new(Orchestrator::new(app_state).await.unwrap());
        let watcher = Arc::new(tokio::sync::RwLock::new(FileWatcher::new(
            orchestrator.clone(),
        )));
        let state = Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: Arc::new(crate::events::HybridEmitter::new(Arc::new(
                EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: Some(crate::test_helpers::test_auth_config()),
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: Arc::new(crate::api::ws_auth::WsTicketStore::new()),
            registry_remote_url: None,
            oidc_client: None,
            neural_router: crate::test_helpers::mock_neural_router(),
            trajectory_collector: std::sync::RwLock::new(None),
            trajectory_store: None,
            identity: None,
            reactor_counters: std::sync::OnceLock::new(),
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        });
        (create_router(state), ids[0], ids[1])
    }

    async fn call(
        app: &axum::Router,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut req = Request::builder()
            .method(method)
            .uri(uri)
            .header("authorization", test_bearer_token());
        let body = match body {
            Some(b) => {
                req = req.header("content-type", "application/json");
                Body::from(b.to_string())
            }
            None => Body::empty(),
        };
        let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    #[tokio::test]
    async fn a_conclusion_is_revised_when_what_it_rests_on_is_retracted_or_contested() {
        let (app, a, b) = app_with_two_observations().await;

        let (status, d) = call(
            &app,
            "POST",
            "/api/epistemic/deductions",
            Some(json!({"statement": "the limit changed", "rule": "compare", "premises": [a, b]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{d}");
        assert_eq!(d["status"], "suppose");
        assert_eq!(d["standing"], "valid");
        let ded = d["id"].as_str().unwrap().to_string();

        // Retracting a premise sends the conclusion back to be checked.
        let (status, r) = call(
            &app,
            "POST",
            &format!("/api/epistemic/{a}/retract"),
            Some(json!({"cause": "the page was a draft"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{r}");
        assert!(r["to_revalidate"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == &ded));
        let (_, s) = call(&app, "GET", &format!("/api/epistemic/{ded}/standing"), None).await;
        assert_eq!(s["standing"], "to_revalidate");
        let (_, s) = call(&app, "GET", &format!("/api/epistemic/{a}/standing"), None).await;
        assert_eq!(s["standing"], "retracted");

        // Restoring brings it back, reversibly.
        call(
            &app,
            "POST",
            &format!("/api/epistemic/{a}/restore"),
            Some(json!({"cause": "confirmed"})),
        )
        .await;
        let (_, s) = call(&app, "GET", &format!("/api/epistemic/{ded}/standing"), None).await;
        assert_eq!(s["standing"], "valid");

        // A contradiction between the premises contests the conclusion too.
        let (status, c) = call(
            &app,
            "POST",
            "/api/epistemic/contradictions",
            Some(json!({"a": a, "b": b, "cause": "two values for one limit"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{c}");
        let (_, s) = call(&app, "GET", &format!("/api/epistemic/{ded}/standing"), None).await;
        assert_eq!(s["standing"], "to_revalidate");
        call(
            &app,
            "POST",
            "/api/epistemic/contradictions/resolve",
            Some(json!({"a": a, "b": b, "cause": "the second is newer"})),
        )
        .await;
        let (_, s) = call(&app, "GET", &format!("/api/epistemic/{ded}/standing"), None).await;
        assert_eq!(s["standing"], "valid");

        // Every change is in the journal with its cause.
        let (_, j) = call(&app, "GET", &format!("/api/epistemic/{a}/journal"), None).await;
        let causes: Vec<&str> = j["journal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["cause"].as_str().unwrap())
            .collect();
        assert!(causes.contains(&"the page was a draft"), "{causes:?}");
        assert!(causes.contains(&"two values for one limit"), "{causes:?}");
    }

    #[tokio::test]
    async fn a_change_without_a_cause_or_a_deduction_without_a_premise_is_refused() {
        let (app, a, _) = app_with_two_observations().await;
        let (status, _) = call(
            &app,
            "POST",
            &format!("/api/epistemic/{a}/retract"),
            Some(json!({"cause": "  "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = call(
            &app,
            "POST",
            "/api/epistemic/deductions",
            Some(json!({"statement": "x", "rule": "r", "premises": []})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = call(
            &app,
            "POST",
            "/api/epistemic/deductions",
            Some(json!({"statement": "x", "rule": "r", "premises": [Uuid::new_v4()]})),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "an unknown premise is not a premise"
        );
        let (status, _) = call(
            &app,
            "POST",
            "/api/epistemic/contradictions",
            Some(json!({"a": a, "b": a, "cause": "itself"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
}
