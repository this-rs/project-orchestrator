//! What the `#` of the composer proposes: the kinds that this server knows how to find, and what answers a few letters.
//!
//! - `GET   /api/refs/kinds`, `/api/refs/search`
//!
//! What is found, and by whom, is in [`crate::refs`].

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Extension, Json, Router};

use super::code::Server;
use super::{Domain, Entity};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::refs::access::{AccessPolicy, Principal};
use crate::refs::search::{self, RefSearchParams};
use crate::refs::wire::{KindsResponse, RefSearchResponse, RefsErrorBody};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "refs",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let refs = Router::new()
        .route("/api/refs/kinds", get(kinds))
        .route("/api/refs/search", get(found))
        .with_state(state.clone());
    vec![Entity::new("ref", "refs", refs)]
}

/// A search that is refused says why in a shape of its own: `tests/fixtures/refs/errors.json`.
enum Refused {
    Asked(RefsErrorBody),
    Other(AppError),
}

impl IntoResponse for Refused {
    fn into_response(self) -> Response {
        match self {
            Self::Asked(why) => (StatusCode::BAD_REQUEST, Json(why)).into_response(),
            Self::Other(error) => error.into_response(),
        }
    }
}

async fn kinds() -> Json<KindsResponse> {
    Json(KindsResponse::active())
}

/// `q`, `kinds`, `project_id`, `workspace_slug`, `limit`.
async fn found(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Query(asked): Query<RefSearchParams>,
) -> Result<Json<RefSearchResponse>, Refused> {
    let query = asked
        .into_query()
        .map_err(|why| Refused::Asked(why.into()))?;
    let store = state.orchestrator.neo4j_arc();
    let (policy, who) = (
        AccessPolicy::open_instance(),
        Principal::from_subject(&claims.sub),
    );
    let found = search::search(store, &policy, &who, &query).await;
    found
        .map(Json)
        .map_err(|error| Refused::Other(error.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::refs::test_support::world;
    use crate::test_helpers::{mock_app_state_with_graph, router_over, test_bearer_token};
    use axum::{body::Body, http::Request};
    use std::sync::Arc;
    use tower::ServiceExt;

    async fn app(graph: Arc<MockGraphStore>) -> Router {
        router_over(mock_app_state_with_graph(graph)).await.0
    }

    async fn get(router: Router, uri: &str, authed: bool) -> (StatusCode, serde_json::Value) {
        let mut req = Request::builder().uri(uri);
        if authed {
            req = req.header("authorization", test_bearer_token());
        }
        let resp = router
            .oneshot(req.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
        (status, json)
    }

    #[tokio::test]
    async fn the_route_is_not_public() {
        let w = world().await;
        let (status, _) = get(app(w.graph.clone()).await, "/api/refs/search", false).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn the_kinds_route_is_not_public_and_tells_what_the_server_resolves() {
        let w = world().await;
        let (status, _) = get(app(w.graph.clone()).await, "/api/refs/kinds", false).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, body) = get(app(w.graph.clone()).await, "/api/refs/kinds", true).await;
        assert_eq!(status, StatusCode::OK);
        let raw = include_str!("../../tests/fixtures/refs/kinds_response.json");
        let fixture: serde_json::Value = serde_json::from_str(raw).unwrap();
        assert_eq!(body, fixture["response"]);
    }

    #[tokio::test]
    async fn a_signed_in_caller_gets_the_items_body() {
        let w = world().await;
        let (status, body) = get(
            app(w.graph.clone()).await,
            "/api/refs/search?q=refs&kinds=plan,rfc&limit=5",
            true,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let keys: Vec<_> = body.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["items"]);
        // ranked by relevance, then recency: both match "refs" as a word, so
        // the order between the two kinds is not what this test is about.
        let mut kinds: Vec<_> = body["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["kind"].as_str().unwrap())
            .collect();
        kinds.sort();
        assert_eq!(kinds, ["plan", "rfc"]);
    }

    #[tokio::test]
    async fn the_scope_filters_travel_in_the_query_string() {
        let w = world().await;
        let uri = format!("/api/refs/search?kinds=plan&project_id={}", w.b);
        let (status, body) = get(app(w.graph.clone()).await, &uri, true).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["items"].as_array().unwrap().len(), 1);
        assert_eq!(body["items"][0]["id"], w.plan_b.id.to_string());
        let (_, body) = get(
            app(w.graph.clone()).await,
            "/api/refs/search?kinds=plan&workspace_slug=po",
            true,
        )
        .await;
        assert_eq!(body["items"].as_array().unwrap().len(), 1);
        assert_eq!(body["items"][0]["id"], w.plan_a.id.to_string());
    }

    #[tokio::test]
    async fn a_refused_query_is_the_400_body_of_the_error_fixture() {
        let raw = include_str!("../../tests/fixtures/refs/errors.json");
        let fixture: serde_json::Value = serde_json::from_str(raw).unwrap();
        let case = |name: &str| {
            fixture["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["name"] == name)
                .unwrap()["body"]
                .clone()
        };
        let w = world().await;
        let long = format!("/api/refs/search?q={}", "x".repeat(201));
        let cases = [
            (long.as_str(), "search text too long"),
            ("/api/refs/search?limit=51", "search limit out of range"),
            ("/api/refs/search?limit=zero", "search limit out of range"),
        ];
        for (uri, name) in cases {
            let (status, body) = get(app(w.graph.clone()).await, uri, true).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
            assert_eq!(body, case(name), "{uri}");
        }
        let (status, body) = get(
            app(w.graph.clone()).await,
            "/api/refs/search?kinds=plan,task,step",
            true,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body, case("unknown kind at index 2"));
    }

    #[tokio::test]
    async fn a_store_failure_is_a_generic_500_that_leaks_nothing() {
        let w = world().await;
        w.graph
            .fail_reads
            .lock()
            .unwrap()
            .insert("list_plans_filtered");
        let (status, body) = get(
            app(w.graph.clone()).await,
            "/api/refs/search?kinds=plan",
            true,
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!body.to_string().contains("injected"));
    }
}
