//! In-process WebSocket: the window speaks WebSocket, the engine opens no socket.
//!
//! [`crate::modules::live`] serves `axum` WebSocket handlers:
//! they answer an HTTP request with `101 Switching Protocols` and then take the
//! connection over through `hyper`'s upgrade mechanism. A request/response
//! exchange (`tower::ServiceExt::oneshot`) can therefore never serve them — it
//! would get the `101` and hold a socket it cannot read.
//!
//! So the bridge does the two halves a browser and a listener would do, both in
//! memory:
//!
//! * **the server half** — `hyper`'s HTTP/1 codec, `.with_upgrades()`, serving
//!   the very router the listener would have served, over one end of a
//!   [`tokio::io::duplex`] pair. Same state, same middlewares, same handlers.
//! * **the client half** — a real `tokio-tungstenite` client doing a real
//!   handshake on the other end of the same pair.
//!
//! Nothing binds, nothing listens, and no port has to be free. What crosses the
//! pair is the genuine protocol: the handshake, the framing, `Ping`/`Pong`
//! liveness, `Close` with its code and reason.
//!
//! # The channel contract
//!
//! [`WsEvent`] **is** the wire: one JSON object per frame, `{"event": …}`, and
//! it is the exact union the frontend declares in
//! `frontend/src/services/nativeTransport.ts`:
//!
//! ```text
//! {"event":"open"}
//! {"event":"text","data":"…"}
//! {"event":"binary","dataBase64":"…"}
//! {"event":"close","code":1000,"reason":"…"}
//! {"event":"error","message":"…"}
//! ```
//!
//! Two guarantees a client may lean on, and one it may not:
//!
//! * **One `open`, and the connection exists when it is emitted.** The id is
//!   registered before `open` is queued, so a `send`/`close` naming that id is
//!   already valid, and no `open` is ever emitted twice.
//! * **One terminal `close`, always last.** A broken connection emits `error`
//!   *then* `close` (`1006`), never `error` alone: a client that only resumes on
//!   `close` would otherwise wait forever.
//! * **Not guaranteed:** that `open` reaches JavaScript after the `po_ws_open`
//!   promise resolves. Tauri delivers channel messages with `webview.eval`,
//!   independently of the command's answer, so either order is possible. The
//!   id is already valid when `open` is sent, which is what makes a premature
//!   `open` harmless — but a client that sends from its `onopen` handler must
//!   use the id from the channel event's connection, not one it is still
//!   awaiting.
//!
//! # Three things a browser does, done here instead
//!
//! * **Credentials.** The `Cookie` header is supplied by the *host* — the
//!   native side, holding the jar — and never by the page, which cannot set it
//!   ([`CALLER_FORBIDDEN_HEADERS`]). The ticket fallback (`?ticket=…`) simply
//!   travels in the path. No ticket and no cookie stays refused with the
//!   engine's own `401`, before any upgrade.
//! * **Peer address.** Handlers reading the TCP peer (`ConnectInfo`, used by
//!   the rate limiters) see loopback: the caller is this process.
//! * **The paths.** [`check_engine_ws_path`] keeps this channel to the engine's
//!   live sockets; it is not a general in-process request pipe.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{header, HeaderName, HeaderValue, Request};
use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use tokio::io::DuplexStream;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::frame::CloseFrame;
use tokio_tungstenite::tungstenite::Message;
use tower::ServiceExt;

/// Buffer of the in-memory pair, per direction. It is backpressure, not a frame
/// limit: a larger frame simply waits for the reader.
pub const DUPLEX_BUFFER_BYTES: usize = 64 * 1024;

/// Connections one bridge keeps open at once. Beyond it, [`WsBridge::open`]
/// refuses with a typed error — before the handshake, so a full bridge costs
/// the engine nothing.
pub const MAX_CONNECTIONS: usize = 64;

/// How long the upgrade may take before it is abandoned. In-process, a slow
/// handshake means the engine's own authentication is slow (a database call);
/// it must not hang the window indefinitely.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Frames queued towards one connection before its sender is made to wait.
const OUTGOING_QUEUE: usize = 32;

/// How long a close waits for the peer's `Close` frame before dropping the
/// connection. The engine's handler may be mid-write; it must not hold the
/// close hostage.
const CLOSE_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// The engine's exact WebSocket routes (`/ws/{id}` ones are prefixes below).
const ENGINE_WS_ROUTES: [&str; 2] = ["/ws/events", "/ws/activity"];

/// The engine's WebSocket routes that carry a path parameter.
const ENGINE_WS_PREFIXES: [&str; 2] = ["/ws/chat/", "/ws/run/"];

/// Headers the page may not set: they describe the connection, the credentials
/// or the peer, none of which the page controls. Same list as the REST
/// in-process transport, plus the WebSocket handshake ones — which
/// `tokio-tungstenite` generates, and whose forgery would break the framing.
const CALLER_FORBIDDEN_HEADERS: &[&str] = &[
    "cookie",
    "host",
    "connection",
    "content-length",
    "transfer-encoding",
    "upgrade",
    "sec-websocket-key",
    "sec-websocket-version",
    "sec-websocket-accept",
    "sec-websocket-extensions",
    "sec-websocket-protocol",
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
];

/// One WebSocket the window asks for.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WsOpenRequest {
    /// Origin-relative path with its query string, e.g.
    /// `/ws/events?sessions=<uuid>` or `/ws/chat/<uuid>?ticket=<ticket>`.
    pub path: String,
    /// Request headers from the page. Credentials, peer and handshake headers
    /// are refused ([`CALLER_FORBIDDEN_HEADERS`]).
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    /// The `Cookie` header, supplied by the host from its jar — never by the
    /// page. A host with no jar leaves it `None` and goes through the `?ticket=`
    /// fallback, which is what a WKWebView client already does today.
    #[serde(default)]
    pub cookie: Option<String>,
}

/// What the window receives on its channel — the wire, verbatim.
///
/// This is `WsEvent` of `frontend/src/services/nativeTransport.ts`, field for
/// field: renaming anything here breaks the desktop silently, which is why
/// [`tests::the_channel_contract_is_the_documented_json`] pins the JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "lowercase")]
pub enum WsEvent {
    /// The upgrade succeeded and the id exists: frames may be sent.
    Open,
    /// One text frame.
    Text { data: String },
    /// One binary frame, base64 (standard alphabet) — the channel is JSON.
    Binary {
        #[serde(rename = "dataBase64")]
        data_base64: String,
    },
    /// The connection ended; always the last event of an id. `1005` means "no
    /// code given", `1006` "no close frame at all" — the codes a browser
    /// reports in the same situations.
    Close { code: u16, reason: String },
    /// The connection broke. Informational: a [`WsEvent::Close`] always
    /// follows, so a client that resumes on `close` never waits forever.
    Error { message: String },
}

/// Why a connection could not be opened, or could not be used.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum WsError {
    /// The request itself is malformed (path, header, cookie).
    #[error("invalid upgrade request: {0}")]
    InvalidRequest(String),
    /// The engine refused the upgrade before it happened — a `401` from its
    /// own authentication, a `404` from its own routing. Nothing was opened.
    #[error("the engine refused the upgrade: HTTP {status}")]
    Refused {
        status: u16,
        /// The engine's own body, when it wrote one.
        detail: Option<String>,
    },
    /// The handshake started and failed (protocol, transport, timeout).
    #[error("handshake failed: {0}")]
    Handshake(String),
    /// [`MAX_CONNECTIONS`] is reached.
    #[error("too many open connections (max {max})")]
    TooMany { max: usize },
    /// No connection carries this id: it was closed, or never opened.
    #[error("no such connection: {id}")]
    Unknown { id: u64 },
    /// The connection is gone: the engine closed it, or its task ended.
    #[error("connection {id} is gone")]
    Gone { id: u64 },
}

/// Refuse a path that is not one of the engine's live sockets.
///
/// The desktop channel exists for `/ws/events`, `/ws/activity`, `/ws/chat/{id}`
/// and `/ws/run/{id}` — not as a general in-process request pipe for whatever
/// path a page names.
pub fn check_engine_ws_path(path: &str) -> Result<(), WsError> {
    let route = path.split('?').next().unwrap_or(path);
    let known = ENGINE_WS_ROUTES.contains(&route)
        || ENGINE_WS_PREFIXES
            .iter()
            .any(|prefix| route.starts_with(prefix) && route.len() > prefix.len());
    if known {
        Ok(())
    } else {
        Err(WsError::InvalidRequest(format!(
            "path '{path}' is not one of the engine's WebSocket routes"
        )))
    }
}

/// What the host asks one connection to do.
#[derive(Debug)]
enum Outgoing {
    Text(String),
    Binary(Vec<u8>),
    Close { code: Option<u16>, reason: String },
}

/// How a connection ended, decided once, delivered once.
#[derive(Debug)]
enum Ending {
    /// The host asked for the close, or let go of the connection.
    Closed { code: u16, reason: String },
    /// The peer closed: its own code and reason are reported unchanged.
    Peer { code: u16, reason: String },
    /// The transport or the protocol broke.
    Failed(String),
}

/// The connections of one bridge, shared with the tasks that run them.
struct Inner {
    next_id: AtomicU64,
    handshake_timeout: Duration,
    open: Mutex<HashMap<u64, Option<mpsc::Sender<Outgoing>>>>,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            next_id: AtomicU64::new(0),
            handshake_timeout: HANDSHAKE_TIMEOUT,
            open: Mutex::new(HashMap::new()),
        }
    }
}

/// The bridge: the host's side of every WebSocket it opened.
///
/// One per desktop state. Cloning is cheap; a connection lives as long as the
/// engine keeps it, and as long as its channel is held.
#[derive(Default, Clone)]
pub struct WsBridge {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for WsBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WsBridge")
            .field("open", &self.open_count())
            .finish()
    }
}

impl WsBridge {
    pub fn new() -> Self {
        Self::default()
    }

    /// The same bridge with another upgrade deadline — for a test that must
    /// not wait [`HANDSHAKE_TIMEOUT`], or a deployment that knows its engine is
    /// slower. The slot limit is unaffected.
    pub fn with_handshake_timeout(self, timeout: Duration) -> Self {
        Self {
            inner: Arc::new(Inner {
                next_id: AtomicU64::new(0),
                handshake_timeout: timeout,
                open: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// How many connections are open right now.
    pub fn open_count(&self) -> usize {
        self.lock().len()
    }

    /// Open one WebSocket to `path` on `router`, without a socket.
    ///
    /// Resolves once the engine has answered the upgrade: `Ok(id)` means a real
    /// WebSocket is established and exactly one [`WsEvent::Open`] is already
    /// queued; `Err` carries the engine's own status — `Refused { status: 401 }`
    /// for a missing or stale credential, `404` for an unknown path — and
    /// nothing was opened.
    ///
    /// `events` receives every frame of that connection and its end. A caller
    /// that drops it closes the connection, even when the engine stays silent.
    pub async fn open(
        &self,
        router: axum::Router,
        request: WsOpenRequest,
        events: mpsc::Sender<WsEvent>,
    ) -> Result<u64, WsError> {
        // Cheap refusals first: a malformed request costs no work at all.
        let handshake = build_upgrade_request(&request)?;

        // Take the slot BEFORE the handshake: a full bridge refuses without
        // spawning a server task or touching the engine. The placeholder has no
        // sender, so nobody can push a frame on a connection that is still
        // being opened — the id is not handed out until it is real.
        let id = {
            let mut open = self.lock();
            if open.len() >= MAX_CONNECTIONS {
                return Err(WsError::TooMany {
                    max: MAX_CONNECTIONS,
                });
            }
            let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed) + 1;
            open.insert(id, None);
            id
        };

        // One in-memory pair: the engine's listener on one end, a real
        // WebSocket client on the other. Nothing leaves the process.
        let (client_io, server_io) = tokio::io::duplex(DUPLEX_BUFFER_BYTES);
        tokio::spawn(serve_router(router, server_io));

        let handshake = tokio::time::timeout(
            self.inner.handshake_timeout,
            tokio_tungstenite::client_async(handshake, client_io),
        )
        .await
        .map_err(|_| {
            WsError::Handshake(format!(
                "no answer within {:?}",
                self.inner.handshake_timeout
            ))
        })
        .and_then(|answer| answer.map_err(refusal));

        let (socket, _response) = match handshake {
            Ok(established) => established,
            Err(error) => {
                // The slot goes back: a refusal must leave the bridge exactly
                // as it found it.
                self.lock().remove(&id);
                return Err(error);
            }
        };

        let (outgoing, queue) = mpsc::channel(OUTGOING_QUEUE);
        self.lock().insert(id, Some(outgoing));
        // `open` is queued here, after the id exists and before the pump reads
        // the socket: one `open`, and never one for a connection a client
        // cannot use yet.
        let _ = events.send(WsEvent::Open).await;
        tokio::spawn(pump(Arc::clone(&self.inner), id, socket, queue, events));
        Ok(id)
    }

    /// Send one text frame. Awaits when the connection's queue is full: a slow
    /// engine slows its caller instead of losing frames.
    pub async fn send_text(&self, id: u64, data: impl Into<String>) -> Result<(), WsError> {
        self.push(id, Outgoing::Text(data.into())).await
    }

    /// Send one binary frame.
    pub async fn send_binary(&self, id: u64, data: Vec<u8>) -> Result<(), WsError> {
        self.push(id, Outgoing::Binary(data)).await
    }

    /// Send one binary frame given as base64 (the desktop command's `dataBase64`).
    pub async fn send_binary_base64(&self, id: u64, data: &str) -> Result<(), WsError> {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data.as_bytes())
            .map_err(|e| WsError::InvalidRequest(format!("dataBase64: {e}")))?;
        self.push(id, Outgoing::Binary(bytes)).await
    }

    /// Close one connection with an optional code and reason, as a browser's
    /// `close(code, reason)` does. [`WsEvent::Close`] follows on the channel
    /// once the close handshake is done (bounded by
    /// [`CLOSE_HANDSHAKE_TIMEOUT`]).
    pub async fn close(&self, id: u64, code: Option<u16>, reason: String) -> Result<(), WsError> {
        self.push(id, Outgoing::Close { code, reason }).await
    }

    /// Whether this id still names an open connection.
    pub fn is_open(&self, id: u64) -> bool {
        self.lock().contains_key(&id)
    }

    async fn push(&self, id: u64, command: Outgoing) -> Result<(), WsError> {
        let sender = {
            let open = self.lock();
            match open.get(&id) {
                None => return Err(WsError::Unknown { id }),
                // Still opening: the id exists but the socket is not ready.
                Some(None) => return Err(WsError::Gone { id }),
                Some(Some(sender)) => sender.clone(),
            }
        };
        sender.send(command).await.map_err(|_| WsError::Gone { id })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Option<mpsc::Sender<Outgoing>>>> {
        self.inner
            .open
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Forward one connection's events to a sink, until the connection ends.
///
/// This is the shape the native channel has: `sink` is the desktop's
/// `Channel::send`, returning `false` once the window that owns it is gone. It
/// returns on the connection's own ending event ([`WsEvent::Close`]), or as
/// soon as the sink cannot take more — in both cases the receiver is dropped,
/// which is what tells the pump to close the socket. No reader is left behind
/// to leak one.
pub async fn forward(mut events: mpsc::Receiver<WsEvent>, mut sink: impl FnMut(WsEvent) -> bool) {
    while let Some(event) = events.recv().await {
        let ending = matches!(event, WsEvent::Close { .. });
        let delivered = sink(event);
        if !delivered || ending {
            return;
        }
    }
}

/// Build the client's upgrade request from what the page may say.
fn build_upgrade_request(
    request: &WsOpenRequest,
) -> Result<tokio_tungstenite::tungstenite::handshake::client::Request, WsError> {
    // Origin-relative only: an absolute URL or a scheme-relative `//host` would
    // name another origin than the engine.
    if !request.path.starts_with('/') || request.path.starts_with("//") {
        return Err(WsError::InvalidRequest(format!(
            "path '{}' must be origin-relative (start with a single '/')",
            request.path
        )));
    }
    // `Host` names the engine the listener would have named: loopback.
    let mut upgrade = format!("ws://localhost{}", request.path)
        .as_str()
        .into_client_request()
        .map_err(|e| WsError::InvalidRequest(format!("path '{}': {e}", request.path)))?;
    {
        let headers = upgrade.headers_mut();
        for (name, value) in &request.headers {
            let lower = name.trim().to_ascii_lowercase();
            if CALLER_FORBIDDEN_HEADERS.contains(&lower.as_str()) {
                return Err(WsError::InvalidRequest(format!(
                    "header '{name}' is set by the transport, not by the caller"
                )));
            }
            let name = HeaderName::from_bytes(lower.as_bytes())
                .map_err(|_| WsError::InvalidRequest(format!("header name '{name}'")))?;
            let value = HeaderValue::from_str(value)
                .map_err(|_| WsError::InvalidRequest(format!("header value of '{name}'")))?;
            headers.insert(name, value);
        }
        if let Some(cookie) = &request.cookie {
            let value = HeaderValue::from_str(cookie)
                .map_err(|_| WsError::InvalidRequest("host cookie".into()))?;
            headers.insert(header::COOKIE, value);
        }
    }
    Ok(upgrade)
}

/// Turn a failed handshake into the error the host must see: the engine's own
/// refusal (with its status) when it answered, a typed failure otherwise.
fn refusal(error: tokio_tungstenite::tungstenite::Error) -> WsError {
    use tokio_tungstenite::tungstenite::Error;
    match error {
        Error::Http(response) => WsError::Refused {
            status: response.status().as_u16(),
            detail: response
                .body()
                .as_ref()
                .map(|body| String::from_utf8_lossy(body).trim().to_string())
                .filter(|body| !body.is_empty()),
        },
        other => WsError::Handshake(other.to_string()),
    }
}

/// Serve the engine's router over one end of the in-memory pair, upgrades
/// enabled: the server half of a listener, minus the listener.
async fn serve_router(router: axum::Router, io: DuplexStream) {
    // The caller is this process; handlers reading the peer see loopback, as
    // they would behind the real listener on 127.0.0.1.
    let peer = SocketAddr::from(([127, 0, 0, 1], 0));
    let service = hyper::service::service_fn(move |request: Request<hyper::body::Incoming>| {
        let router = router.clone();
        async move {
            let (mut parts, body) = request.into_parts();
            parts.extensions.insert(ConnectInfo(peer));
            let request = Request::from_parts(parts, Body::new(body));
            let response = router
                .oneshot(request)
                .await
                .unwrap_or_else(|never| match never {});
            Ok::<_, std::convert::Infallible>(response)
        }
    });
    let connection = hyper::server::conn::http1::Builder::new()
        .serve_connection(TokioIo::new(io), service)
        .with_upgrades();
    if let Err(e) = connection.await {
        // The other end dropping mid-handshake is the normal way a refused or
        // abandoned open ends; it says nothing the host does not already know.
        tracing::debug!(error = %e, "in-process WebSocket: server side ended");
    }
}

/// Run one established connection: frames in one direction, commands in the
/// other, and exactly one ending — an optional `error`, then always a `close`.
async fn pump(
    inner: Arc<Inner>,
    id: u64,
    socket: tokio_tungstenite::WebSocketStream<DuplexStream>,
    mut outgoing: mpsc::Receiver<Outgoing>,
    events: mpsc::Sender<WsEvent>,
) {
    let (mut sink, mut incoming) = socket.split();

    // Resolves when the window — or anything else holding the receiver — lets
    // go. Without it, a silent engine would keep a dead connection alive.
    let host_gone = events.closed();
    tokio::pin!(host_gone);

    let ending = loop {
        tokio::select! {
            _ = &mut host_gone => break Ending::Closed {
                code: 1000,
                reason: "channel released".into(),
            },
            command = outgoing.recv() => match command {
                // The host dropped the bridge's sender: no one owns this socket.
                None => break Ending::Closed { code: 1000, reason: "bridge released".into() },
                Some(Outgoing::Text(text)) => {
                    if let Err(e) = sink.send(Message::Text(text.into())).await {
                        break Ending::Failed(format!("text frame not sent: {e}"));
                    }
                }
                Some(Outgoing::Binary(bytes)) => {
                    if let Err(e) = sink.send(Message::Binary(bytes.into())).await {
                        break Ending::Failed(format!("binary frame not sent: {e}"));
                    }
                }
                Some(Outgoing::Close { code, reason }) => {
                    let code = code.unwrap_or(1000);
                    let frame = CloseFrame { code: code.into(), reason: reason.clone().into() };
                    let _ = sink.send(Message::Close(Some(frame))).await;
                    // Give the peer the chance to answer, but not forever: an
                    // engine that is mid-write must not hold the close hostage.
                    let _ = tokio::time::timeout(CLOSE_HANDSHAKE_TIMEOUT, async {
                        while let Some(Ok(message)) = incoming.next().await {
                            if matches!(message, Message::Close(_)) {
                                return;
                            }
                        }
                    })
                    .await;
                    break Ending::Closed { code, reason };
                }
            },
            message = incoming.next() => match message {
                Some(Ok(Message::Text(text))) => {
                    if events
                        .send(WsEvent::Text { data: text.as_str().to_string() })
                        .await
                        .is_err()
                    {
                        break Ending::Closed { code: 1000, reason: "channel released".into() };
                    }
                }
                Some(Ok(Message::Binary(bytes))) => {
                    let event = WsEvent::Binary {
                        data_base64: base64::engine::general_purpose::STANDARD.encode(&bytes),
                    };
                    if events.send(event).await.is_err() {
                        break Ending::Closed { code: 1000, reason: "channel released".into() };
                    }
                }
                Some(Ok(Message::Close(frame))) => {
                    let (code, reason) = frame
                        .map(|frame| (u16::from(frame.code), frame.reason.as_str().to_string()))
                        .unwrap_or((1005, String::new()));
                    break Ending::Peer { code, reason };
                }
                // `Ping`/`Pong` are answered by the protocol layer; a raw
                // `Frame` never leaves `read()` as a message.
                Some(Ok(_)) => {}
                Some(Err(e)) => break Ending::Failed(e.to_string()),
                None => break Ending::Failed(
                    "the engine closed the transport without a close frame".into(),
                ),
            },
        }
    };

    // Unregister before the ending events leave, so a caller that reacts to the
    // close by opening another connection cannot see a stale count.
    inner
        .open
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&id);
    // Bounded: a wedged pair must not keep the task alive.
    let _ = tokio::time::timeout(CLOSE_HANDSHAKE_TIMEOUT, sink.close()).await;

    // One `error` at most, then always one `close`: a client that resumes only
    // on `close` never waits for an event that will not come.
    let (error, close) = match ending {
        Ending::Closed { code, reason } | Ending::Peer { code, reason } => {
            (None, WsEvent::Close { code, reason })
        }
        Ending::Failed(message) => (
            Some(WsEvent::Error {
                message: message.clone(),
            }),
            WsEvent::Close {
                code: 1006,
                reason: message,
            },
        ),
    };
    if let Some(error) = error {
        let _ = events.send(error).await;
    }
    let _ = events.send(close).await;
}

// ============================================================================
// Fixtures: a real handler, a real session, and not one listening socket
//
// Nothing here calls `TcpListener::bind`: the bridge has no address to bind,
// and the router it serves is the engine's own, authentication included.
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::refresh::hash_token;
    use crate::events::EventEmitter;
    use crate::events::{CrudAction, CrudEvent, EntityType, HybridEmitter};
    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::models::{AuthProvider, UserNode};
    use crate::neo4j::traits::AuthStore;
    use axum::extract::ws::{Message as AxumMessage, WebSocket, WebSocketUpgrade};
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;
    use std::sync::Arc;
    use tokio_tungstenite::tungstenite::protocol::Role;
    use tokio_tungstenite::WebSocketStream;

    const WAIT: Duration = Duration::from_secs(10);

    /// The engine's real router, authentication ON, plus one session whose
    /// cookie we hold — what a signed-in browser's upgrade looks like.
    async fn engine_with_a_session() -> (
        axum::Router,
        Arc<HybridEmitter>,
        Arc<MockGraphStore>,
        String,
    ) {
        let graph = Arc::new(MockGraphStore::new());
        let user = UserNode {
            id: uuid::Uuid::new_v4(),
            email: "bridge@ffs.holdings".into(),
            name: "In-process".into(),
            picture_url: None,
            auth_provider: AuthProvider::Password,
            external_id: None,
            password_hash: None,
            created_at: chrono::Utc::now(),
            last_login_at: chrono::Utc::now(),
        };
        graph.upsert_user(&user).await.unwrap();
        let raw = "in-process-bridge-session-token";
        graph
            .create_refresh_token(
                user.id,
                &hash_token(raw),
                chrono::Utc::now() + chrono::Duration::hours(1),
            )
            .await
            .unwrap();
        let (router, bus) = crate::test_helpers::router_with_auth_and_events(graph.clone()).await;
        (router, bus, graph, format!("refresh_token={raw}; Path=/"))
    }

    fn request(path: &str) -> WsOpenRequest {
        WsOpenRequest {
            path: path.into(),
            ..Default::default()
        }
    }

    /// The next event, or a panic that says what was waited for.
    async fn next_event(events: &mut mpsc::Receiver<WsEvent>) -> WsEvent {
        tokio::time::timeout(WAIT, events.recv())
            .await
            .expect("an event within the timeout")
            .expect("the channel is still held")
    }

    /// The next text frame containing `needle`, skipping the others.
    async fn text_with(events: &mut mpsc::Receiver<WsEvent>, needle: &str) -> String {
        loop {
            match next_event(events).await {
                WsEvent::Text { data } if data.contains(needle) => return data,
                WsEvent::Text { .. } => continue,
                other => panic!("waited for a text frame containing {needle:?}, got {other:?}"),
            }
        }
    }

    // ── The whole journey: upgrade, traffic, close — all in memory ────────

    #[tokio::test]
    async fn the_engines_own_handler_serves_a_real_websocket_with_no_socket() {
        let (router, bus, _graph, cookie) = engine_with_a_session().await;
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(64);

        let id = bridge
            .open(
                router,
                WsOpenRequest {
                    cookie: Some(cookie),
                    ..request("/ws/events")
                },
                events,
            )
            .await
            .expect("the engine accepts a signed-in upgrade");

        // `open` is queued before `open` returns, and the id is already valid:
        // one `open`, for a connection a client can immediately use.
        assert_eq!(channel.try_recv().unwrap(), WsEvent::Open);
        assert!(bridge.is_open(id));
        assert_eq!(bridge.open_count(), 1);

        // The handler waits for the client's own `ready` before `auth_ok`: a
        // frame sent from this side MUST reach the real `/ws/events` handler.
        bridge.send_text(id, "ready").await.unwrap();
        let auth_ok = text_with(&mut channel, "auth_ok").await;
        assert!(
            auth_ok.contains("bridge@ffs.holdings"),
            "the identity of the cookie is the one the handler authenticated: {auth_ok}"
        );

        // And the traffic the other way: an event on the engine's own bus
        // reaches the same handler and comes back as one text frame.
        bus.local_bus().emit(CrudEvent::new(
            EntityType::Task,
            CrudAction::Created,
            "task-1",
        ));
        let frame = text_with(&mut channel, "task-1").await;
        assert!(frame.contains("\"entity_type\":\"task\""), "{frame}");

        // A clean close: the code and the reason are the ones asked for, and
        // the id is gone by the time the ending event is delivered.
        bridge
            .close(id, Some(1000), "work done".into())
            .await
            .unwrap();
        assert_eq!(
            next_event(&mut channel).await,
            WsEvent::Close {
                code: 1000,
                reason: "work done".into()
            }
        );
        assert!(!bridge.is_open(id), "a closed connection is unregistered");
        assert_eq!(bridge.open_count(), 0);
        assert_eq!(
            bridge.send_text(id, "late").await.unwrap_err(),
            WsError::Unknown { id },
            "a frame after the close is a typed error, not a silent drop"
        );
        assert!(
            channel.recv().await.is_none(),
            "close is the last event: the channel then closes, nothing follows"
        );
    }

    // ── Identity: the engine's own refusal, before any upgrade ────────────

    #[tokio::test]
    async fn without_a_credential_the_engines_401_is_the_answer_and_no_socket_opens() {
        let (router, _bus, _graph, _cookie) = engine_with_a_session().await;
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(8);

        let error = bridge
            .open(router.clone(), request("/ws/events"), events)
            .await
            .expect_err("no cookie and no ticket is a refusal");
        let why = r#"{"error":"No session cookie, and no ticket"}"#;
        assert_eq!(
            error,
            WsError::Refused {
                status: 401,
                detail: Some(why.into())
            }
        );
        assert_eq!(bridge.open_count(), 0, "a refusal frees its slot");
        assert!(
            channel.try_recv().is_err(),
            "a refused upgrade produces no event: nothing was opened"
        );

        // A stale cookie is refused the same way — the bridge never invents a
        // session the engine would not accept.
        let (events, _channel) = mpsc::channel(8);
        let error = bridge
            .open(
                router,
                WsOpenRequest {
                    cookie: Some("refresh_token=not-a-token; Path=/".into()),
                    ..request("/ws/events")
                },
                events,
            )
            .await
            .expect_err("an unknown token is a refusal");
        assert!(
            matches!(error, WsError::Refused { status: 401, .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn an_unknown_path_is_the_engines_refusal_not_a_hang() {
        let (router, _bus, _graph, cookie) = engine_with_a_session().await;
        let bridge = WsBridge::new();
        let (events, _channel) = mpsc::channel(8);
        let error = bridge
            .open(
                router,
                WsOpenRequest {
                    cookie: Some(cookie),
                    ..request("/ws/not-a-socket")
                },
                events,
            )
            .await
            .expect_err("the router knows no such socket");
        // The real router guards before it 404s: an unknown path under a
        // credential is refused (401), not made public. What this test must
        // hold is that the bridge reports the engine's own refusal — and never
        // hangs — and that no connection leaked.
        assert!(
            matches!(
                error,
                WsError::Refused {
                    status: 401 | 404,
                    ..
                }
            ),
            "{error}"
        );
        assert_eq!(bridge.open_count(), 0);
    }

    // ── What the page may not say, and what the host alone says ───────────

    #[tokio::test]
    async fn the_page_cannot_forge_credentials_the_peer_or_the_handshake() {
        let (router, _bus, _graph, cookie) = engine_with_a_session().await;
        let bridge = WsBridge::new();

        for forbidden in [
            "Cookie",
            "Host",
            "Upgrade",
            "Sec-WebSocket-Key",
            "Sec-WebSocket-Version",
            "X-Forwarded-For",
        ] {
            let (events, _channel) = mpsc::channel(8);
            let error = bridge
                .open(
                    router.clone(),
                    WsOpenRequest {
                        cookie: Some(cookie.clone()),
                        headers: vec![(forbidden.into(), "x".into())],
                        ..request("/ws/events")
                    },
                    events,
                )
                .await
                .expect_err("a transport header from the page is refused");
            assert!(
                matches!(error, WsError::InvalidRequest(_)),
                "{forbidden}: {error}"
            );
        }

        for path in [
            "http://evil.example/ws/events",
            "//evil.example/ws/events",
            "ws/events",
        ] {
            let (events, _channel) = mpsc::channel(8);
            let error = bridge
                .open(
                    router.clone(),
                    WsOpenRequest {
                        cookie: Some(cookie.clone()),
                        ..request(path)
                    },
                    events,
                )
                .await
                .expect_err("only an origin-relative path names the engine");
            assert!(
                matches!(error, WsError::InvalidRequest(_)),
                "{path}: {error}"
            );
        }
        assert_eq!(bridge.open_count(), 0, "nothing was opened by a refusal");
    }

    #[test]
    fn only_the_engines_own_sockets_are_reachable_from_the_window() {
        for path in [
            "/ws/events",
            "/ws/events?sessions=abc,def",
            "/ws/activity",
            "/ws/chat/0b6f0c3e-1d2a-4c1a-9a41-0f7a1c8b2d31?last_event=42",
            "/ws/run/0b6f0c3e-1d2a-4c1a-9a41-0f7a1c8b2d31",
        ] {
            assert_eq!(check_engine_ws_path(path), Ok(()), "{path}");
        }
        for path in [
            "/api/projects",
            "/ws",
            "/ws/",
            "/ws/chat/",
            "/ws/run/",
            "/ws/events/../api/projects",
            "http://localhost/ws/events",
            "",
        ] {
            assert!(
                matches!(check_engine_ws_path(path), Err(WsError::InvalidRequest(_))),
                "{path}"
            );
        }
    }

    #[test]
    fn custom_upgrade_headers_are_normalized_and_validated() {
        let mut open = request("/ws/echo");
        open.headers = vec![(" X-Client-Version ".into(), "1.0".into())];
        let upgrade = build_upgrade_request(&open).unwrap();
        assert_eq!(upgrade.headers()["x-client-version"], "1.0");

        for (name, value, detail) in [
            ("x client", "1.0", "header name 'x client'"),
            (
                "x-client-version",
                "1.0\n",
                "header value of 'x-client-version'",
            ),
        ] {
            open.headers = vec![(name.into(), value.into())];
            assert_eq!(
                build_upgrade_request(&open).unwrap_err(),
                WsError::InvalidRequest(detail.into())
            );
        }

        open.headers.clear();
        open.cookie = Some("session=abc\n".into());
        assert_eq!(
            build_upgrade_request(&open).unwrap_err(),
            WsError::InvalidRequest("host cookie".into())
        );
    }

    // ── Frames: binary travels base64, the ticket travels in the path ─────

    /// An echo socket that also answers with the `?ticket=` it was given.
    fn echo_router() -> axum::Router {
        async fn echo(
            ws: WebSocketUpgrade,
            axum::extract::Query(query): axum::extract::Query<
                std::collections::HashMap<String, String>,
            >,
        ) -> Response {
            ws.on_upgrade(move |mut socket: WebSocket| async move {
                if let Some(ticket) = query.get("ticket") {
                    let _ = socket
                        .send(AxumMessage::Text(format!("ticket={ticket}").into()))
                        .await;
                }
                while let Some(Ok(message)) = socket.recv().await {
                    match message {
                        AxumMessage::Text(text) => {
                            let _ = socket.send(AxumMessage::Text(text)).await;
                        }
                        AxumMessage::Binary(bytes) => {
                            let _ = socket.send(AxumMessage::Binary(bytes)).await;
                        }
                        AxumMessage::Close(_) => {
                            let _ = socket.flush().await;
                            break;
                        }
                        _ => {}
                    }
                }
            })
            .into_response()
        }
        axum::Router::new().route("/ws/echo", get(echo))
    }

    #[tokio::test]
    async fn binary_frames_and_the_ticket_query_cross_the_pair_unchanged() {
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(32);
        let id = bridge
            .open(echo_router(), request("/ws/echo?ticket=t-123"), events)
            .await
            .unwrap();
        assert_eq!(next_event(&mut channel).await, WsEvent::Open);

        // The ticket fallback is not rewritten: the handler reads it.
        assert_eq!(text_with(&mut channel, "ticket=").await, "ticket=t-123");

        // Binary is carried as base64 on a JSON channel, byte for byte.
        let payload = vec![0xffu8, 0x00, 0x7f, 0x80];
        bridge.send_binary(id, payload.clone()).await.unwrap();
        match next_event(&mut channel).await {
            WsEvent::Binary { data_base64 } => {
                assert_eq!(
                    base64::engine::general_purpose::STANDARD
                        .decode(&data_base64)
                        .unwrap(),
                    payload
                );
            }
            other => panic!("waited for the echoed binary frame, got {other:?}"),
        }

        // The same frame, sent the way the desktop command receives it.
        bridge.send_binary_base64(id, "aGVsbG8=").await.unwrap();
        match next_event(&mut channel).await {
            WsEvent::Binary { data_base64 } => assert_eq!(data_base64, "aGVsbG8="),
            other => panic!("waited for the echoed binary frame, got {other:?}"),
        }
        assert!(
            matches!(
                bridge.send_binary_base64(id, "not base64 ***").await,
                Err(WsError::InvalidRequest(_))
            ),
            "a malformed dataBase64 never reaches the socket"
        );
    }

    #[tokio::test]
    async fn text_is_echoed_and_the_close_handshake_retires_the_connection() {
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(8);
        let id = bridge
            .open(echo_router(), request("/ws/echo"), events)
            .await
            .unwrap();
        assert_eq!(next_event(&mut channel).await, WsEvent::Open);
        bridge.send_text(id, "hello").await.unwrap();
        assert_eq!(
            next_event(&mut channel).await,
            WsEvent::Text {
                data: "hello".into()
            }
        );

        bridge.close(id, None, "done".into()).await.unwrap();
        assert_eq!(
            next_event(&mut channel).await,
            WsEvent::Close {
                code: 1000,
                reason: "done".into(),
            }
        );
        assert!(!bridge.is_open(id));
        assert_eq!(
            tokio::time::timeout(WAIT, channel.recv()).await.unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn peer_control_frames_stay_off_the_host_channel() {
        async fn peer(ws: WebSocketUpgrade) -> Response {
            ws.on_upgrade(|mut socket| async move {
                socket
                    .send(AxumMessage::Ping(vec![1].into()))
                    .await
                    .unwrap();
                let reply = tokio::time::timeout(WAIT, socket.recv()).await.unwrap();
                assert_eq!(reply.unwrap().unwrap(), AxumMessage::Pong(vec![1].into()));
                socket.send(AxumMessage::Close(None)).await.unwrap();
            })
            .into_response()
        }
        let bridge = WsBridge::new();
        let router = axum::Router::new().route("/ws/peer", get(peer));
        let (events, mut channel) = mpsc::channel(8);
        let id = bridge
            .open(router, request("/ws/peer"), events)
            .await
            .unwrap();

        assert_eq!(next_event(&mut channel).await, WsEvent::Open);
        assert_eq!(
            next_event(&mut channel).await,
            WsEvent::Close {
                code: 1005,
                reason: String::new(),
            }
        );
        assert!(!bridge.is_open(id));
    }

    #[tokio::test]
    async fn an_incomplete_upgrade_response_returns_a_handshake_error_and_releases_its_slot() {
        let router = axum::Router::new().route(
            "/ws/incomplete",
            get(|| async { axum::http::StatusCode::SWITCHING_PROTOCOLS }),
        );
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(8);
        let result = bridge.open(router, request("/ws/incomplete"), events).await;
        assert!(matches!(result, Err(WsError::Handshake(_))), "{result:?}");
        assert_eq!(bridge.open_count(), 0);
        assert_eq!(
            tokio::time::timeout(WAIT, channel.recv()).await.unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn a_window_can_release_its_channel_while_a_frame_is_waiting() {
        for frame in [
            Message::Text("waiting".into()),
            Message::Binary(vec![1].into()),
        ] {
            let (client, server) = tokio::io::duplex(64);
            let client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
            let mut server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
            let bridge = WsBridge::new();
            let (commands, queue) = mpsc::channel(1);
            let (events, channel) = mpsc::channel(1);
            bridge.lock().insert(1, Some(commands));
            events.try_send(WsEvent::Open).unwrap();
            server.send(frame).await.unwrap();

            let connection = pump(Arc::clone(&bridge.inner), 1, client, queue, events);
            tokio::pin!(connection);
            // The frame is ready, so the pump waits for space on the host channel.
            assert!(futures::poll!(&mut connection).is_pending());
            drop(channel);

            tokio::time::timeout(WAIT, connection).await.unwrap();
            assert!(!bridge.is_open(1));
        }
    }

    #[tokio::test]
    async fn a_peer_lost_mid_write_reports_error_and_then_close() {
        for (command, description) in [
            (Outgoing::Text("x".repeat(256)), "text frame not sent"),
            (Outgoing::Binary(vec![1; 256]), "binary frame not sent"),
        ] {
            let (client, server) = tokio::io::duplex(64);
            let client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
            let bridge = WsBridge::new();
            let (commands, queue) = mpsc::channel(1);
            let (events, mut channel) = mpsc::channel(2);
            bridge.lock().insert(1, Some(commands));
            bridge.push(1, command).await.unwrap();

            let connection = pump(Arc::clone(&bridge.inner), 1, client, queue, events);
            tokio::pin!(connection);
            // The peer has not read, so these frames cannot fit in the pipe.
            assert!(futures::poll!(&mut connection).is_pending());
            drop(server);

            tokio::time::timeout(WAIT, connection).await.unwrap();
            let error = next_event(&mut channel).await;
            assert!(matches!(&error, WsEvent::Error { message } if message.contains(description)));
            let close = next_event(&mut channel).await;
            assert!(
                matches!(&close, WsEvent::Close { code: 1006, reason } if reason.contains(description))
            );
            assert!(!bridge.is_open(1));
            assert_eq!(
                channel.try_recv(),
                Err(mpsc::error::TryRecvError::Disconnected)
            );
        }
    }

    // ── The synthetic peer: loopback, as the listener would have said ─────

    #[tokio::test]
    async fn handlers_reading_the_peer_see_this_machine() {
        let seen: Arc<Mutex<Option<SocketAddr>>> = Arc::new(Mutex::new(None));
        let router = {
            let seen = Arc::clone(&seen);
            axum::Router::new().route(
                "/ws/peer",
                get(
                    move |ws: WebSocketUpgrade, ConnectInfo(peer): ConnectInfo<SocketAddr>| {
                        let seen = Arc::clone(&seen);
                        async move {
                            *seen.lock().unwrap() = Some(peer);
                            ws.on_upgrade(|mut socket: WebSocket| async move {
                                let _ = socket.send(AxumMessage::Text("peer".into())).await;
                            })
                            .into_response()
                        }
                    },
                ),
            )
        };
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(8);
        let _id = bridge
            .open(router, request("/ws/peer"), events)
            .await
            .unwrap();
        assert_eq!(next_event(&mut channel).await, WsEvent::Open);
        assert_eq!(text_with(&mut channel, "peer").await, "peer");
        assert_eq!(
            seen.lock().unwrap().map(|peer| peer.ip().to_string()),
            Some("127.0.0.1".to_string())
        );
    }

    // ── The ending: always a `close`, even when the engine breaks ─────────

    /// A socket that says one thing and then vanishes without a close frame.
    #[tokio::test]
    async fn a_connection_that_disappears_still_ends_with_a_close() {
        async fn abrupt(ws: WebSocketUpgrade) -> Response {
            ws.on_upgrade(|mut socket: WebSocket| async move {
                let _ = socket.send(AxumMessage::Text("hello".into())).await;
                // Dropped: no close frame, no goodbye.
            })
            .into_response()
        }
        let router = axum::Router::new().route("/ws/abrupt", get(abrupt));
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(16);
        let id = bridge
            .open(router, request("/ws/abrupt"), events)
            .await
            .unwrap();
        assert_eq!(next_event(&mut channel).await, WsEvent::Open);
        assert_eq!(text_with(&mut channel, "hello").await, "hello");

        // Whatever happens, the last event of this id is a `close` — an
        // `error` on its own would leave a client waiting forever.
        // The first event is read by the loop condition, not assigned then
        // thrown away: the previous form tripped `unused_assignments` under
        // `-D warnings`.
        let mut last = next_event(&mut channel).await;
        while !matches!(last, WsEvent::Close { .. }) {
            last = next_event(&mut channel).await;
        }
        match last {
            WsEvent::Close { code, .. } => assert!(
                matches!(code, 1000 | 1005 | 1006),
                "a transport end reports an abnormal close, got {code}"
            ),
            other => panic!("the last event must be a close, got {other:?}"),
        }
        assert!(!bridge.is_open(id));
    }

    /// A silent engine and a window that leaves: the socket must not survive its
    /// reader. Nothing arrives, so only `Sender::closed` can notice.
    #[tokio::test]
    async fn a_silent_socket_is_closed_when_its_channel_is_dropped() {
        async fn silent(ws: WebSocketUpgrade) -> Response {
            ws.on_upgrade(|socket: WebSocket| async move {
                let _held = socket;
                std::future::pending::<()>().await;
            })
            .into_response()
        }
        let router = axum::Router::new().route("/ws/silent", get(silent));
        let bridge = WsBridge::new();
        let (events, channel) = mpsc::channel(8);
        let id = bridge
            .open(router, request("/ws/silent"), events)
            .await
            .unwrap();
        assert!(bridge.is_open(id));

        // The window goes away. Nothing is ever received on this connection, so
        // the pump can only learn it from the closed channel.
        drop(channel);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while bridge.is_open(id) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "a silent socket must not outlive its channel"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            bridge.send_text(id, "late").await.unwrap_err(),
            WsError::Unknown { id }
        );
    }

    /// An engine that never answers the upgrade costs one timeout, not a hang —
    /// and gives its slot back.
    #[tokio::test]
    async fn a_handshake_that_never_answers_is_abandoned() {
        async fn hung(_ws: WebSocketUpgrade) -> Response {
            std::future::pending::<()>().await;
            unreachable!("never answers")
        }
        let router = axum::Router::new().route("/ws/hung", get(hung));
        let bridge = WsBridge::new().with_handshake_timeout(Duration::from_millis(150));
        let (events, _channel) = mpsc::channel(8);
        let opening = bridge.open(router, request("/ws/hung"), events);
        tokio::pin!(opening);
        assert!(futures::poll!(&mut opening).is_pending());
        assert_eq!(bridge.open_count(), 1);
        assert_eq!(
            bridge.send_text(1, "too early").await,
            Err(WsError::Gone { id: 1 })
        );
        let error = opening
            .await
            .expect_err("no answer is not an open connection");
        assert!(matches!(error, WsError::Handshake(_)), "{error}");
        assert_eq!(bridge.open_count(), 0, "the reserved slot is given back");
    }

    #[tokio::test]
    async fn the_bridge_starts_empty_and_numbers_its_connections() {
        let bridge = WsBridge::new();
        assert_eq!(bridge.open_count(), 0);
        assert!(!bridge.is_open(1));
        assert_eq!(
            bridge.send_text(1, "x").await.unwrap_err(),
            WsError::Unknown { id: 1 }
        );
    }

    #[tokio::test]
    async fn a_full_bridge_refuses_new_connections_and_can_reuse_a_slot() {
        let router = echo_router();
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(MAX_CONNECTIONS + 1);
        let mut ids = Vec::new();
        for _ in 0..MAX_CONNECTIONS {
            let id = bridge
                .open(router.clone(), request("/ws/echo"), events.clone())
                .await
                .unwrap();
            ids.push(id);
            assert_eq!(next_event(&mut channel).await, WsEvent::Open);
        }
        assert_eq!(bridge.open_count(), MAX_CONNECTIONS);
        assert!(format!("{bridge:?}").contains(&format!("open: {MAX_CONNECTIONS}")));
        assert_eq!(
            bridge
                .open(router.clone(), request("/ws/echo"), events.clone())
                .await,
            Err(WsError::TooMany {
                max: MAX_CONNECTIONS
            })
        );
        assert_eq!(channel.try_recv(), Err(mpsc::error::TryRecvError::Empty));

        bridge.close(ids[0], None, String::new()).await.unwrap();
        assert_eq!(
            next_event(&mut channel).await,
            WsEvent::Close {
                code: 1000,
                reason: String::new(),
            }
        );
        let next = bridge
            .open(router, request("/ws/echo"), events)
            .await
            .unwrap();
        assert_eq!(next, ids[MAX_CONNECTIONS - 1] + 1);
        assert_eq!(next_event(&mut channel).await, WsEvent::Open);
    }

    #[tokio::test]
    async fn forward_stops_on_the_close_and_on_a_dead_sink() {
        let (sender, receiver) = mpsc::channel(8);
        sender.send(WsEvent::Open).await.unwrap();
        sender
            .send(WsEvent::Text { data: "a".into() })
            .await
            .unwrap();
        sender
            .send(WsEvent::Close {
                code: 1000,
                reason: "done".into(),
            })
            .await
            .unwrap();
        drop(sender);
        let mut seen = Vec::new();
        forward(receiver, |event| {
            seen.push(event);
            true
        })
        .await;
        assert_eq!(seen.len(), 3, "it stops after the close: {seen:?}");

        let (sender, receiver) = mpsc::channel(8);
        sender.send(WsEvent::Open).await.unwrap();
        sender
            .send(WsEvent::Text { data: "a".into() })
            .await
            .unwrap();
        drop(sender);
        let mut count = 0;
        forward(receiver, |_| {
            count += 1;
            count == 1
        })
        .await;
        assert_eq!(
            count, 2,
            "a sink that refuses stops the forwarder at the first refusal"
        );
    }

    /// The contract the desktop client is written against, checked as JSON:
    /// a field renamed here breaks the frontend silently otherwise.
    #[test]
    fn the_channel_contract_is_the_documented_json() {
        let json = |event: WsEvent| serde_json::to_string(&event).unwrap();
        assert_eq!(json(WsEvent::Open), r#"{"event":"open"}"#);
        assert_eq!(
            json(WsEvent::Text { data: "hi".into() }),
            r#"{"event":"text","data":"hi"}"#
        );
        assert_eq!(
            json(WsEvent::Binary {
                data_base64: "AAE=".into()
            }),
            r#"{"event":"binary","dataBase64":"AAE="}"#
        );
        assert_eq!(
            json(WsEvent::Close {
                code: 1000,
                reason: "bye".into()
            }),
            r#"{"event":"close","code":1000,"reason":"bye"}"#
        );
        assert_eq!(
            json(WsEvent::Error {
                message: "boom".into()
            }),
            r#"{"event":"error","message":"boom"}"#
        );

        // What the document owner sends: the same request shape the commands take.
        let open: WsOpenRequest = serde_json::from_str(
            r#"{"path":"/ws/chat/abc?ticket=t","headers":[["x-trace","1"]],"cookie":"a=b"}"#,
        )
        .unwrap();
        assert_eq!(open.path, "/ws/chat/abc?ticket=t");
        assert_eq!(open.headers, vec![("x-trace".to_string(), "1".to_string())]);
        assert_eq!(open.cookie.as_deref(), Some("a=b"));
    }

    /// No listener anywhere in this module: the transport is a pair of pipes.
    /// If someone later "fixes" the bridge with a real `TcpListener`, a new
    /// listening port appears in this process and this test says so.
    #[tokio::test]
    async fn the_fixture_binds_nothing() {
        const CHILD: &str = "PO_TEST_WS_LISTENER_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // Other tests open local ports in the shared test process.
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", "inprocess_ws::tests::the_fixture_binds_nothing"])
                .env(CHILD, "1")
                .kill_on_drop(true);
            let output = tokio::time::timeout(WAIT, child.output())
                .await
                .expect("listener probe finished")
                .expect("listener probe started");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}"
            );
            return;
        }

        let Some(before) = listening_ports() else {
            eprintln!("lsof is not available: the port check cannot run here");
            return;
        };
        let (router, _bus, _graph, cookie) = engine_with_a_session().await;
        let bridge = WsBridge::new();
        let (events, mut channel) = mpsc::channel(8);
        let id = bridge
            .open(
                router,
                WsOpenRequest {
                    cookie: Some(cookie),
                    ..request("/ws/events")
                },
                events,
            )
            .await
            .unwrap();
        assert_eq!(next_event(&mut channel).await, WsEvent::Open);
        assert_eq!(
            listening_ports(),
            Some(before),
            "opening a WebSocket must not add a listening port"
        );
        bridge.close(id, Some(1000), "done".into()).await.unwrap();
    }

    /// The TCP ports this process listens on, or `None` when `lsof` is absent.
    fn listening_ports() -> Option<Vec<String>> {
        let output = std::process::Command::new("lsof")
            .args([
                "-nP",
                "-a",
                "-p",
                &std::process::id().to_string(),
                "-iTCP",
                "-sTCP:LISTEN",
            ])
            .output()
            .ok()?;
        let mut lines: Vec<String> = String::from_utf8_lossy(&output.stdout)
            .lines()
            .skip(1)
            .map(|line| line.to_string())
            .collect();
        lines.sort();
        Some(lines)
    }
}
