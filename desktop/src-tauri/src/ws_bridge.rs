//! `po_ws_*` — the window's WebSocket, carried natively, with no socket to dial.
//!
//! When the engine serves no HTTP listener, the window cannot reach `/ws/chat`,
//! `/ws/activity`, `/ws/events` or `/ws/run/{id}` the way a browser does, and
//! `tauri-plugin-websocket` always dials a real URL. This module is the other
//! side of that: the frontend keeps its `po_ws_open / po_ws_send / po_ws_close`
//! client (`frontend/src/services/nativeTransport.ts`), and these commands hand
//! every frame to the engine's own handlers through
//! [`project_orchestrator::inprocess_ws`] — same protocol, same authentication,
//! same close, over an in-memory pair.
//!
//! # Wiring (for whoever owns `main.rs` — deliberately not done here)
//!
//! 1. `app.manage(ws_bridge::WsBridgeState::new());`
//! 2. when the engine publishes its router (`EngineOptions::publish`):
//!    `ws_bridge::install(&app, engine);`
//! 3. add `ws_bridge::{po_ws_open, po_ws_send, po_ws_close}` to the existing
//!    `tauri::generate_handler![…]`.
//!
//! # What the page may say, and what only the host says
//!
//! `po_ws_open` takes **a path and a channel**, nothing else — exactly the
//! frontend's `po_ws_open({ path, onEvent })`. Two consequences, both intended:
//!
//! * **No caller headers, no caller cookie.** The page cannot present a
//!   credential, a `Host` or an `Origin` of its choosing: there is no origin to
//!   check because there is no origin header at all — the upgrade is made by
//!   this process, as the native client always did.
//! * **Only the engine's own sockets.** [`check_engine_ws_path`] refuses
//!   anything that is not `/ws/events`, `/ws/activity`, `/ws/chat/{id}` or
//!   `/ws/run/{id}`: this channel is not a general in-process request pipe.
//!
//! # Credentials
//!
//! The upgrade carries what the page puts in `path` — `?ticket=<ticket>`, the
//! single-use ticket the frontend already fetches through the (in-process) REST
//! transport. That is the WKWebView workaround this application has always
//! used, unchanged.
//!
//! A host that also holds the engine's cookie jar can hand it in with
//! [`WsBridgeState::set_cookie_source`]; the bridge then sends the `Cookie`
//! header itself, and the page still cannot. The closure is a seam, not a
//! second jar: whoever owns the jar owns the truth, and this module never
//! stores a secret.

use std::sync::{Arc, Mutex};

use project_orchestrator::inprocess_ws::{
    check_engine_ws_path, forward, WsBridge, WsEvent, WsOpenRequest,
};
use project_orchestrator::EngineRouter;
use tauri::ipc::Channel;

/// How many frames are buffered between the connection and the window.
/// Backpressure, not a limit: a busier window slows the reader, it loses
/// nothing.
const CHANNEL_QUEUE: usize = 64;

/// What the host knows about the signed-in session, without this module ever
/// holding it.
type CookieSource = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// The engine's router — once the bootstrap publishes it — the connections
/// opened on it, and where the host's cookie comes from.
///
/// The router arrives late (the engine boots behind the window) and can be
/// replaced (a restart), so it is stored behind a lock rather than captured.
#[derive(Default)]
pub struct WsBridgeState {
    engine: Mutex<Option<EngineRouter>>,
    bridge: WsBridge,
    cookie: Mutex<Option<CookieSource>>,
}

impl WsBridgeState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the router the engine published. Calling it again replaces it:
    /// the existing connections keep the router they were opened on, as a
    /// browser's open sockets keep the server they connected to.
    pub fn install(&self, engine: EngineRouter) {
        *self
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(engine);
    }

    /// Where the upgrade's `Cookie` header comes from — the host's own jar. The
    /// closure runs on every open, so a rotated token is picked up without
    /// reopening the application.
    pub fn set_cookie_source(&self, source: CookieSource) {
        *self
            .cookie
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(source);
    }

    /// The router, or `None` while the engine is still booting.
    fn engine(&self) -> Option<EngineRouter> {
        self.engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn cookie(&self) -> Option<String> {
        self.cookie
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .and_then(|source| source())
    }

    fn bridge(&self) -> WsBridge {
        self.bridge.clone()
    }
}

/// Hand the engine's router to the WebSocket bridge. Called by the bootstrap
/// when the engine publishes it.
pub fn install<R: tauri::Runtime>(app: &tauri::AppHandle<R>, engine: EngineRouter) {
    app.state::<WsBridgeState>().install(engine);
}

/// Open one WebSocket on the engine, without a socket.
///
/// `po_ws_open({path, onEvent}) → id`, where `onEvent` receives `open`, `text`,
/// `binary`, `close` and `error` — the union the frontend declares.
///
/// Resolves once the engine has answered the upgrade. A refusal is the
/// engine's own — a `401` when there is no usable credential, a `404` for an
/// unknown path — and no connection exists in that case.
#[tauri::command]
pub async fn po_ws_open(
    state: tauri::State<'_, WsBridgeState>,
    path: String,
    on_event: Channel<WsEvent>,
) -> Result<u64, String> {
    check_engine_ws_path(&path).map_err(|error| error.to_string())?;
    let engine = state
        .engine()
        .ok_or_else(|| "the engine is not ready: no router published yet".to_string())?;
    // The one credential the host may add, and the page never sees.
    let cookie = state.cookie();
    let (sender, receiver) = tokio::sync::mpsc::channel(CHANNEL_QUEUE);
    let id = state
        .bridge()
        .open(
            engine.router,
            WsOpenRequest {
                path,
                // Nothing from the page: see the module docs.
                headers: Vec::new(),
                cookie,
            },
            sender,
        )
        .await
        .map_err(|error| error.to_string())?;
    tauri::async_runtime::spawn(async move {
        forward(receiver, move |event| on_event.send(event).is_ok()).await;
    });
    Ok(id)
}

/// Send one frame on connection `id`: text (`data`) or binary (`dataBase64`).
///
/// The two are exclusive, as in the browser's `send(string)` / `send(ArrayBuffer)`.
/// The frontend only sends text. A send after the close is an error, never a
/// silent drop.
#[tauri::command]
pub async fn po_ws_send(
    state: tauri::State<'_, WsBridgeState>,
    id: u64,
    data: Option<String>,
    data_base64: Option<String>,
) -> Result<(), String> {
    let bridge = state.bridge();
    match (data, data_base64) {
        (Some(_), Some(_)) => Err("data and dataBase64 are exclusive".to_string()),
        (Some(text), None) => bridge
            .send_text(id, text)
            .await
            .map_err(|error| error.to_string()),
        (None, Some(bytes)) => bridge
            .send_binary_base64(id, &bytes)
            .await
            .map_err(|error| error.to_string()),
        (None, None) => Err("one of data or dataBase64 is required".to_string()),
    }
}

/// Close connection `id`, as a browser's `close(code?, reason?)` does.
///
/// The `close` event follows on the channel once the close handshake is done
/// (bounded: an engine that is mid-write cannot hold the close hostage).
#[tauri::command]
pub async fn po_ws_close(
    state: tauri::State<'_, WsBridgeState>,
    id: u64,
    code: Option<u16>,
    reason: Option<String>,
) -> Result<(), String> {
    state
        .bridge()
        .close(id, code, reason.unwrap_or_default())
        .await
        .map_err(|error| error.to_string())
}
