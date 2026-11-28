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
//! 1. `.manage(ws_bridge::WsBridge::new())` next to `.manage(ipc::EngineLink::new())`
//! 2. `ws_bridge::{po_ws_open, po_ws_send, po_ws_close}` in the existing
//!    `tauri::generate_handler![…]`
//!
//! Nothing else: the router and the cookie come from the `EngineLink` the REST
//! transport already uses, so there is one publication, one jar, and no second
//! truth about who is signed in or whether the engine is up.
//!
//! # What the page may say, and what only the host says
//!
//! `po_ws_open` takes **a path and a channel**, nothing else — exactly the
//! frontend's `po_ws_open({ path, onEvent })`. Consequences, all intended:
//!
//! * **The page is checked first.** [`crate::ipc::check_origin`] refuses any
//!   webview that is not the application's own page, before the engine is even
//!   asked — the same check `po_request` does.
//! * **No caller headers, no caller cookie.** The page cannot present a
//!   credential, a `Host` or an `Origin` of its choosing: the upgrade carries
//!   the host's cookie (from the jar) or the `?ticket=` the page put in the
//!   path, and nothing else.
//! * **Only the engine's own sockets.** [`check_engine_ws_path`] refuses
//!   anything that is not `/ws/events`, `/ws/activity`, `/ws/chat/{id}` or
//!   `/ws/run/{id}`: this channel is not a general in-process request pipe.

use std::time::Duration;

use project_orchestrator::inprocess_ws::{
    check_engine_ws_path, forward, WsBridge, WsError, WsEvent, WsOpenRequest,
};
use tauri::ipc::Channel;

use crate::ipc::{check_origin, EngineLink, IpcError};

/// How long an open waits for the engine to be published. The same budget a
/// request gets: a socket and a request see the same engine come up.
const ENGINE_READY_TIMEOUT: Duration = Duration::from_secs(60);

/// How many frames are buffered between the connection and the window.
/// Backpressure, not a limit: a busier window slows the reader, it loses
/// nothing.
const CHANNEL_QUEUE: usize = 64;

/// The bridge's connections, in the window's Tauri state.
///
/// A newtype rather than managing [`WsBridge`] directly so the managed type has
/// a name of its own here (the lib's type is generic on purpose).
#[derive(Default)]
pub struct WsBridgeState {
    bridge: WsBridge,
}

impl WsBridgeState {
    pub fn new() -> Self {
        Self::default()
    }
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
    webview: tauri::Webview,
    link: tauri::State<'_, EngineLink>,
    state: tauri::State<'_, WsBridgeState>,
    path: String,
    on_event: Channel<WsEvent>,
) -> Result<u64, IpcError> {
    // The page, before anything else — and before the engine is asked.
    check_origin(&webview)?;
    check_engine_ws_path(&path).map_err(ipc_error)?;
    let engine = link.ws_router(ENGINE_READY_TIMEOUT).await?;
    // The one credential the host adds: the jar's cookie, the same one a
    // request carries. Never the page's.
    let cookie = link.cookie_header();
    let (sender, receiver) = tokio::sync::mpsc::channel(CHANNEL_QUEUE);
    let id = state
        .bridge
        .open(
            engine.router,
            WsOpenRequest {
                path,
                headers: Vec::new(),
                cookie,
            },
            sender,
        )
        .await
        .map_err(ipc_error)?;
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
    webview: tauri::Webview,
    state: tauri::State<'_, WsBridgeState>,
    id: u64,
    data: Option<String>,
    data_base64: Option<String>,
) -> Result<(), IpcError> {
    check_origin(&webview)?;
    match (data, data_base64) {
        (Some(_), Some(_)) => Err(IpcError::InvalidRequest(
            "data and dataBase64 are exclusive".into(),
        )),
        (Some(text), None) => state.bridge.send_text(id, text).await.map_err(ipc_error),
        (None, Some(bytes)) => state
            .bridge
            .send_binary_base64(id, &bytes)
            .await
            .map_err(ipc_error),
        (None, None) => Err(IpcError::InvalidRequest(
            "one of data or dataBase64 is required".into(),
        )),
    }
}

/// Close connection `id`, as a browser's `close(code?, reason?)` does.
///
/// The `close` event follows on the channel once the close handshake is done
/// (bounded: an engine that is mid-write cannot hold the close hostage).
#[tauri::command]
pub async fn po_ws_close(
    webview: tauri::Webview,
    state: tauri::State<'_, WsBridgeState>,
    id: u64,
    code: Option<u16>,
    reason: Option<String>,
) -> Result<(), IpcError> {
    check_origin(&webview)?;
    state
        .bridge
        .close(id, code, reason.unwrap_or_default())
        .await
        .map_err(ipc_error)
}

/// Why a socket could not be opened or used, in the vocabulary the frontend
/// already reads for requests (`{kind, detail}`).
fn ipc_error(error: WsError) -> IpcError {
    match error {
        WsError::InvalidRequest(detail) | WsError::Handshake(detail) => {
            IpcError::InvalidRequest(detail)
        }
        WsError::Refused { status, detail } => IpcError::InvalidRequest(match detail {
            Some(detail) => format!("the engine refused the upgrade (HTTP {status}): {detail}"),
            None => format!("the engine refused the upgrade (HTTP {status})"),
        }),
        WsError::TooMany { max } => {
            IpcError::InvalidRequest(format!("too many open connections (max {max})"))
        }
        WsError::Unknown { id } | WsError::Gone { id } => {
            IpcError::InvalidRequest(format!("connection {id} is gone"))
        }
    }
}
