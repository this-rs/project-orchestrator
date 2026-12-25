//! The tools, over the "Streamable HTTP" of MCP: one JSON-RPC message in a `POST`, its answer in JSON.
//!
//! `initialize` opens a session, whose id comes in `Mcp-Session-Id` and goes with everything that follows. A session that
//! this server does not know is a 404: the client opens another. Nothing is sent that was not asked, so that there is no
//! stream to `GET`.
//!
//! A tool asks the routes of this server for whoever holds the token, in the same process: what the token cannot do, no
//! tool does for it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::{FromRef, State};
use axum::http::header::{ALLOW, AUTHORIZATION, ORIGIN, RETRY_AFTER};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json, Router};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::api::handlers::OrchestratorState;
use crate::auth::jwt::Claims;
use crate::mcp::formatter::json_to_compact;
use crate::mcp::handlers::ToolHandler;
use crate::mcp::protocol::*;
use crate::mcp::tools::all_tools;
use crate::mcp::RouterClient;
use crate::RemoteMcpRateLimit;

/// The newest first: it is the one proposed to a client that asks for another.
const VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
const SESSION: &str = "Mcp-Session-Id";

/// What the calls share.
#[derive(Clone)]
pub(super) struct Remote {
    state: OrchestratorState,
    /// The routes of this server, for the tools. Made at the first call: these are among them.
    routes: Arc<OnceLock<Router>>,
    open: Arc<Mutex<Open>>,
}

impl FromRef<Remote> for OrchestratorState {
    fn from_ref(remote: &Remote) -> Self {
        remote.state.clone()
    }
}

#[derive(Default)]
struct Open {
    sessions: HashMap<String, Session>,
    /// What each token can still ask.
    budgets: HashMap<String, Budget>,
}

struct Session {
    /// Who opened it: nobody else goes on with it.
    who: String,
    since: Instant,
}

/// Fills up again as time goes.
struct Budget {
    left: f64,
    at: Instant,
}

impl Budget {
    fn full(limit: &RemoteMcpRateLimit) -> Self {
        Self {
            left: f64::from(limit.max_requests),
            at: Instant::now(),
        }
    }

    /// `Err` says when to come back.
    fn spend(&mut self, limit: &RemoteMcpRateLimit) -> Result<(), Duration> {
        let most = f64::from(limit.max_requests);
        let each = limit.window_secs as f64 / most;
        self.left = most.min(self.left + self.at.elapsed().as_secs_f64() / each);
        self.at = Instant::now();
        if self.left < 1.0 {
            return Err(Duration::from_secs_f64((1.0 - self.left) * each));
        }
        self.left -= 1.0;
        Ok(())
    }
}

impl Remote {
    pub(super) fn new(state: &OrchestratorState) -> Self {
        Self {
            state: state.clone(),
            routes: Arc::default(),
            open: Arc::default(),
        }
    }

    fn open(&self) -> std::sync::MutexGuard<'_, Open> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lasts(&self) -> Duration {
        Duration::from_secs(self.state.remote_mcp.session_ttl_secs)
    }

    fn opens(&self, who: &str) -> String {
        let (id, lasts) = (Uuid::new_v4().to_string(), self.lasts());
        let mut open = self.open();
        open.sessions
            .retain(|_, session| session.since.elapsed() < lasts);
        let session = Session {
            who: who.to_string(),
            since: Instant::now(),
        };
        open.sessions.insert(id.clone(), session);
        id
    }

    /// 404 for one that is over, or that was never there: the client opens another.
    fn goes_on(&self, id: &str, who: &str) -> Result<(), StatusCode> {
        let mut open = self.open();
        let known = open.sessions.get_mut(id);
        let known = known.filter(|session| session.since.elapsed() < self.lasts());
        let session = known.ok_or(StatusCode::NOT_FOUND)?;
        if session.who != who {
            tracing::warn!("the session {id} of somebody else was asked for");
            return Err(StatusCode::FORBIDDEN);
        }
        session.since = Instant::now();
        Ok(())
    }

    /// A program that goes round in circles does not take the server from the others. `Err` says when to come back.
    fn spends(&self, token: &str) -> Result<(), Duration> {
        let limit = &self.state.remote_mcp.rate_limit;
        let mut open = self.open();
        let window = Duration::from_secs(limit.window_secs);
        open.budgets
            .retain(|_, budget| budget.at.elapsed() < window);
        let budget = open.budgets.entry(token.to_string());
        let budget = budget.or_insert_with(|| Budget::full(limit));
        budget.spend(limit)
    }

    /// A page of another site can send requests from the browser of somebody who runs this server on their machine. A
    /// program that is no browser says nothing of where it comes from.
    fn comes_from_elsewhere(&self, headers: &HeaderMap) -> bool {
        let Some(origin) = headers.get(ORIGIN).and_then(|it| it.to_str().ok()) else {
            return false;
        };
        let bare = |it: &str| it.trim_end_matches('/').to_string();
        let ours = self.state.allowed_origins();
        !ours.iter().any(|it| bare(it) == bare(origin))
    }
}

/// The token of a tool, or whoever signed in.
fn who_calls(claims: &Claims) -> &str {
    claims.jti.as_deref().unwrap_or(&claims.sub)
}

fn session_of(headers: &HeaderMap) -> Option<&str> {
    let id = headers.get(SESSION)?.to_str().ok()?;
    (!id.is_empty()).then_some(id)
}

fn later(wait: Duration) -> Response {
    let wait = HeaderValue::from(wait.as_secs().max(1));
    (StatusCode::TOO_MANY_REQUESTS, [(RETRY_AFTER, wait)]).into_response()
}

/// What is wrong with a message is said in JSON-RPC, under a 200.
fn wrong(id: Value, error: JsonRpcError) -> Response {
    Json(JsonRpcResponse::error(id, error)).into_response()
}

fn said(session: &str, answer: JsonRpcResponse) -> Response {
    let mut answer = Json(answer).into_response();
    if let Ok(session) = session.parse() {
        answer.headers_mut().insert(SESSION, session);
    }
    answer
}

pub(super) async fn call(
    State(remote): State<Remote>,
    Extension(claims): Extension<Claims>,
    headers: HeaderMap,
    body: String,
) -> Response {
    if remote.comes_from_elsewhere(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let who = who_calls(&claims);
    if let Err(wait) = remote.spends(who) {
        return later(wait);
    }
    let message: Value = match serde_json::from_str(&body) {
        Ok(message) => message,
        Err(e) => return wrong(Value::Null, JsonRpcError::parse_error(e.to_string())),
    };
    if message.is_array() {
        let why = "batch requests are not supported";
        return wrong(Value::Null, JsonRpcError::invalid_request(why));
    }
    let request: JsonRpcRequest = match serde_json::from_value(message) {
        Ok(request) => request,
        Err(e) => return wrong(Value::Null, JsonRpcError::parse_error(e.to_string())),
    };
    // What is told, and expects nothing.
    let Some(id) = request.id.clone() else {
        return StatusCode::ACCEPTED.into_response();
    };
    if request.method == "initialize" {
        return match hello(&request) {
            Ok(hello) => said(&remote.opens(who), JsonRpcResponse::success(id, hello)),
            Err(e) => wrong(id, e),
        };
    }
    let Some(session) = session_of(&headers) else {
        let why = JsonRpcError::invalid_request("missing Mcp-Session-Id header");
        return (StatusCode::BAD_REQUEST, wrong(id, why)).into_response();
    };
    if let Err(no) = remote.goes_on(session, who) {
        return no.into_response();
    }
    let answer = match request.method.as_str() {
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": all_tools()})),
        "tools/call" => use_tool(&remote, &headers, &request).await,
        other => Err(JsonRpcError::method_not_found(other)),
    };
    said(
        session,
        match answer {
            Ok(answer) => JsonRpcResponse::success(id, answer),
            Err(e) => JsonRpcResponse::error(id, e),
        },
    )
}

/// The version that the client asks for, or the newest one, that it takes or leaves.
fn hello(request: &JsonRpcRequest) -> Result<Value, JsonRpcError> {
    let params = request.params.clone().unwrap_or_default();
    let asked = params["protocolVersion"].as_str();
    let ours = |asked: &&str| VERSIONS.contains(asked);
    let version = asked.filter(ours).unwrap_or(VERSIONS[0]);
    Ok(json!({
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": false}},
        "serverInfo": {"name": "project-orchestrator", "version": env!("CARGO_PKG_VERSION")},
    }))
}

async fn use_tool(
    remote: &Remote,
    headers: &HeaderMap,
    request: &JsonRpcRequest,
) -> Result<Value, JsonRpcError> {
    let params = request.params.clone();
    let params = params.ok_or_else(|| JsonRpcError::invalid_params("params required"))?;
    let asked: ToolCallParams =
        serde_json::from_value(params).map_err(|e| JsonRpcError::invalid_params(e.to_string()))?;
    let sent = headers.get(AUTHORIZATION).and_then(|it| it.to_str().ok());
    let token = sent.and_then(|it| it.strip_prefix("Bearer "));
    let routes = || crate::api::routes::create_router(remote.state.clone());
    let routes = remote.routes.get_or_init(routes).clone();
    let tools = ToolHandler::new(RouterClient::new(routes, token.map(str::to_string)));
    let done = match tools.handle(&asked.name, asked.arguments).await {
        Ok(says) => ToolCallResult::success(json_to_compact(&says)),
        Err(e) => {
            tracing::warn!(tool = %asked.name, "a remote tool failed: {e}");
            ToolCallResult::error(e.to_string())
        }
    };
    serde_json::to_value(done).map_err(|e| JsonRpcError::internal_error(e.to_string()))
}

/// Nothing is sent that was not asked.
pub(super) async fn nothing_to_say() -> Response {
    let these = [(ALLOW, "POST, DELETE")];
    (StatusCode::METHOD_NOT_ALLOWED, these).into_response()
}

pub(super) async fn end(
    State(remote): State<Remote>,
    Extension(claims): Extension<Claims>,
    headers: HeaderMap,
) -> StatusCode {
    if remote.comes_from_elsewhere(&headers) {
        return StatusCode::FORBIDDEN;
    }
    let Some(session) = session_of(&headers) else {
        return StatusCode::BAD_REQUEST;
    };
    match remote.goes_on(session, who_calls(&claims)) {
        Ok(()) => {
            remote.open().sessions.remove(session);
            StatusCode::NO_CONTENT
        }
        Err(no) => no,
    }
}
