//! In-process transport: dispatch MCP tool calls to the axum router via
//! `tower::ServiceExt::oneshot` on a synthetic `http::Request`.
//!
//! No TCP listener is ever bound. The router is the SAME `create_router`
//! instance the HTTP server would serve, so every handler and middleware
//! (`require_auth` → `AuthUser`, tool profile, audit, quotas, timeouts) runs
//! identically. This is the transport of the desktop native mode (no listener).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::transport::ToolTransport;
use crate::auth::tool_profile::ToolProfile;
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use axum::body::Body;
use axum::http::{header, Method, StatusCode};
use serde_json::Value;
use tower::ServiceExt;

/// Dispatch tool calls to an axum router in-process.
#[derive(Clone)]
pub struct RouterClient {
    router: axum::Router,
    /// Raw session JWT (`PO_AUTH_TOKEN`), injected as `Authorization: Bearer`.
    /// SHARED so a renewal can replace it on a live connection (#1398, lot 3):
    /// rebuilding the MCP server to change one string would lose the protocol's
    /// initialisation state.
    auth_token: std::sync::Arc<std::sync::RwLock<Option<String>>>,
    /// Session id (`PO_SESSION_ID`), injected as `X-Session-Id`.
    session_id: Option<String>,
    /// Vault token (`PO_VAULT_TOKEN`), used only by [`ToolTransport::vault_call`].
    vault_token: Option<String>,
    /// Tool profile of THIS session, injected at construction. Never read from
    /// the engine's global environment: a multi-session engine serves sessions
    /// with different profiles (notably `ReadOnly` when auth is OFF), so the
    /// profile is a per-session fact, not a process-wide one.
    tool_profile: ToolProfile,
}

impl RouterClient {
    /// A client that dispatches to `router` with the given raw session token.
    ///
    /// The default profile is derived from the signed token ONLY (never the
    /// engine's global env). A session whose profile differs (e.g. `ReadOnly`
    /// while auth is OFF, where there is no token to read from) must call
    /// [`with_profile`](Self::with_profile).
    pub fn new(router: axum::Router, auth_token: Option<String>) -> Self {
        let tool_profile = match auth_token.as_deref() {
            Some(token) => ToolProfile::from_unverified_token(token),
            None => ToolProfile::Full,
        };
        Self {
            router,
            auth_token: std::sync::Arc::new(std::sync::RwLock::new(auth_token)),
            session_id: None,
            vault_token: None,
            tool_profile,
        }
    }

    /// A handle on the session token, so a live connection can REPLACE it
    /// without being rebuilt (#1398, lot 3).
    pub fn token_handle(&self) -> std::sync::Arc<std::sync::RwLock<Option<String>>> {
        std::sync::Arc::clone(&self.auth_token)
    }

    /// Inject the session's tool profile explicitly (the per-session gate).
    pub fn with_profile(mut self, tool_profile: ToolProfile) -> Self {
        self.tool_profile = tool_profile;
        self
    }

    /// Bind the `X-Session-Id` header (server-side session auto-linking).
    pub fn with_session_id(mut self, session_id: Option<String>) -> Self {
        self.session_id = session_id;
        self
    }

    /// Bind the vault token used by [`ToolTransport::vault_call`].
    pub fn with_vault_token(mut self, vault_token: Option<String>) -> Self {
        self.vault_token = vault_token;
        self
    }

    async fn dispatch(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
        if_match: Option<u64>,
        vault: bool,
    ) -> Result<Value> {
        let mut builder = axum::http::Request::builder()
            .method(method.clone())
            .uri(path);

        // The session token is behind a lock: take a copy before borrowing.
        let owned_token = self
            .auth_token
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let token: Option<&str> = if vault {
            Some(self.vault_token.as_deref().ok_or_else(|| {
                anyhow!(
                    "No vault access here: PO_VAULT_TOKEN is set only for Project \
                     Orchestrator chat sessions (with auth enabled)."
                )
            })?)
        } else {
            owned_token.as_deref()
        };
        if let Some(t) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {t}"));
        }
        builder = builder.header(crate::chat::envelope::THROUGH_TOOLS_HEADER, "true");
        if let Some(sid) = self.session_id.as_deref() {
            builder = builder.header("X-Session-Id", sid);
        }
        if let Some(v) = if_match {
            builder = builder.header(header::IF_MATCH, format!("\"{v}\""));
        }
        let body = match body {
            Some(v) => {
                builder = builder.header(header::CONTENT_TYPE, "application/json");
                Body::from(serde_json::to_vec(&v).context("serialize request body")?)
            }
            None => Body::empty(),
        };
        let req = builder.body(body).context("build request")?;

        let resp = self
            .router
            .clone()
            .oneshot(req)
            .await
            .map_err(|e| anyhow!("in-process dispatch failed: {e}"))?;

        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .context("read response body")?;

        if status.is_success() {
            if status == StatusCode::NO_CONTENT {
                return Ok(Value::Null);
            }
            if bytes.is_empty() {
                return Ok(serde_json::json!({ "success": true }));
            }
            return serde_json::from_slice(&bytes).context("parse JSON response");
        }

        let text = String::from_utf8_lossy(&bytes);
        let excerpt: String = text.chars().take(500).collect();
        Err(anyhow!(
            "{} {} returned {} — {}",
            method.as_str(),
            path,
            status.as_u16(),
            excerpt
        ))
    }
}

fn reqwest_to_http(m: &reqwest::Method) -> Method {
    Method::from_bytes(m.as_str().as_bytes()).expect("valid HTTP method")
}

#[async_trait]
impl ToolTransport for RouterClient {
    async fn get(&self, path: &str) -> Result<Value> {
        self.dispatch(Method::GET, path, None, None, false).await
    }
    async fn get_with_query(&self, path: &str, query: &[(String, String)]) -> Result<Value> {
        let qs = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(query.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .finish();
        let uri = if qs.is_empty() {
            path.to_string()
        } else {
            format!("{path}?{qs}")
        };
        self.dispatch(Method::GET, &uri, None, None, false).await
    }
    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::POST, path, Some(body.clone()), None, false)
            .await
    }
    async fn put(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::PUT, path, Some(body.clone()), None, false)
            .await
    }
    async fn patch(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::PATCH, path, Some(body.clone()), None, false)
            .await
    }
    async fn delete(&self, path: &str) -> Result<Value> {
        self.dispatch(Method::DELETE, path, None, None, false).await
    }
    async fn delete_with_body(&self, path: &str, body: &Value) -> Result<Value> {
        self.dispatch(Method::DELETE, path, Some(body.clone()), None, false)
            .await
    }
    async fn send_if_match(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        if_match: Option<u64>,
    ) -> Result<Value> {
        self.dispatch(
            reqwest_to_http(&method),
            path,
            body.cloned(),
            if_match,
            false,
        )
        .await
    }
    async fn vault_call(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value> {
        self.dispatch(reqwest_to_http(&method), path, body.cloned(), None, true)
            .await
    }
    fn tool_profile(&self) -> ToolProfile {
        self.tool_profile
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::test_helpers::{router_with_auth, test_bearer_token};
    use axum::{extract::Request, routing::any, routing::get, Json, Router};
    use serde_json::json;
    use std::sync::Arc;

    fn raw_token() -> String {
        test_bearer_token()
            .strip_prefix("Bearer ")
            .expect("test_bearer_token returns 'Bearer <jwt>'")
            .to_string()
    }

    /// First validated trajectory of the native (no-listener) mode: a PO
    /// tool-equivalent request reaches the engine through the in-process router,
    /// authenticated, and scope is still enforced (no token → 401).
    #[tokio::test]
    async fn router_client_dispatches_authenticated_without_a_listener() {
        let graph = Arc::new(MockGraphStore::new());
        let router = router_with_auth(graph).await;

        // Authenticated: `list_projects` → `GET /api/projects` resolves through
        // `create_router` with NO TcpListener ever bound.
        let authed = RouterClient::new(router.clone(), Some(raw_token()));
        let value = authed
            .get("/api/projects")
            .await
            .expect("authed GET /api/projects");
        assert_eq!(value["total"], 0);
        assert_eq!(value["items"].as_array().unwrap().len(), 0);

        // Scope protection preserved: the same router without a token is refused.
        let anon = RouterClient::new(router, None);
        let err = anon.get("/api/projects").await.unwrap_err();
        assert!(err.to_string().contains("401"), "expected 401, got: {err}");
    }

    async fn echo_request(req: Request) -> Json<Value> {
        let (parts, body) = req.into_parts();
        let body = axum::body::to_bytes(body, 4096).await.unwrap();
        let body = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap()
        };
        let get = |name: &str| parts.headers.get(name).map(|v| v.to_str().unwrap());
        Json(json!({
            "method": parts.method.as_str(),
            "query": parts.uri.query(),
            "authorization": get("authorization"),
            "session": get("x-session-id"),
            "if_match": get("if-match"),
            "content_type": get("content-type"),
            "body": body,
        }))
    }

    #[tokio::test]
    async fn in_process_dispatch_preserves_method_query_headers_and_body() {
        let router = Router::new().route("/echo", any(echo_request));
        let client = RouterClient::new(router, Some("session-token".to_owned()))
            .with_session_id(Some("canonical-session".to_owned()));
        let path = "/echo";
        let query = [
            ("q".into(), "a+b & café".into()),
            ("q".into(), "next".into()),
        ];
        let got = client.get_with_query(path, &query).await.unwrap();
        assert_eq!(got["query"], "q=a%2Bb+%26+caf%C3%A9&q=next");
        assert_eq!(got["method"], "GET");
        assert!(client.get_with_query(path, &[]).await.unwrap()["query"].is_null());

        let body = json!({"name": "sample"});
        for (method, response) in [
            ("POST", client.post(path, &body).await),
            ("PUT", client.put(path, &body).await),
            ("PATCH", client.patch(path, &body).await),
            ("DELETE", client.delete_with_body(path, &body).await),
        ] {
            let got = response.unwrap();
            assert_eq!(got["method"], method);
            assert_eq!(got["body"], body);
            assert_eq!(got["content_type"], "application/json");
            assert_eq!(got["session"], "canonical-session");
            assert_eq!(got["authorization"], "Bearer session-token");
        }
        let delete = client.delete(path).await.unwrap();
        assert_eq!(delete["method"], "DELETE");
        assert!(delete["body"].is_null());
        assert!(delete["content_type"].is_null());

        let got = client
            .send_if_match(reqwest::Method::PATCH, path, Some(&body), Some(41))
            .await
            .unwrap();
        assert_eq!(got["if_match"], "\"41\"");
        assert_eq!(got["method"], "PATCH");
        assert_eq!(got["body"], body);
    }

    #[tokio::test]
    async fn vault_requests_require_and_use_the_distinct_vault_credential() {
        let router = Router::new().route("/vault", any(echo_request));
        let client = RouterClient::new(router, Some("session-token".to_owned()));
        let err = client
            .vault_call(reqwest::Method::GET, "/vault", None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("No vault access here"));

        let client = client.with_vault_token(Some("vault-token".to_owned()));
        let body = json!({"name": "sample"});
        let got = client
            .vault_call(reqwest::Method::POST, "/vault", Some(&body))
            .await
            .unwrap();
        assert_eq!(got["authorization"], "Bearer vault-token");
        assert_eq!(got["method"], "POST");
        assert_eq!(got["body"], body);
        let got = client.get("/vault").await.unwrap();
        assert_eq!(got["authorization"], "Bearer session-token");
    }

    #[tokio::test]
    async fn in_process_dispatch_handles_empty_success_and_unreadable_json() {
        let router = Router::new()
            .route("/empty", get(|| async { StatusCode::OK }))
            .route("/no-content", get(|| async { StatusCode::NO_CONTENT }))
            .route("/plain-text", get(|| async { "not json" }));
        let client = RouterClient::new(router, None);
        assert_eq!(client.get("/no-content").await.unwrap(), Value::Null);
        assert_eq!(
            client.get("/empty").await.unwrap(),
            json!({"success": true})
        );
        let error = client.get("/plain-text").await.unwrap_err();
        assert_eq!(error.to_string(), "parse JSON response");
    }
}
