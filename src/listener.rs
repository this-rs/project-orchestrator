//! Runtime control of the engine's HTTP listener.
//!
//! The desktop app runs its engine with no listener at all
//! (`EngineOptions::listen == None`): the window reaches the engine in-process
//! (`crate::inprocess`). HTTP exposure is then a *separate resource*, which the
//! person turns on and off from the settings screen.
//!
//! Three properties drive this module, and each one comes from a diagnosis:
//!
//! * **A listener that cannot bind never takes the engine down.** Before this,
//!   the desktop bound at startup; an occupied port made `start_engine` return
//!   `Err`, the app recorded that as an engine failure, and the window — which
//!   needs no socket at all — lost its IPC transport too. Here the failure is
//!   reported in [`ExposureState::error`] and nothing else.
//! * **One transition at a time.** Two concurrent `apply` calls interleaved
//!   their stop and serve steps and could leave a serve task no one owned, with
//!   the persisted setting disagreeing with what was listening. The whole
//!   transition — stop, bind, spawn, record — holds one lock.
//! * **"Off" closes the connections, long ones included.** Axum 0.8 serves every
//!   connection and every WebSocket upgrade in a task of its own
//!   (`serve::serve`, `extract::ws::on_upgrade`), so aborting the serve future
//!   closes the listener but *not* the streams already open. Each listener
//!   generation therefore carries a [`StopSignal`] in the request extensions,
//!   and the streaming handlers end on it; the abort is only the backstop.

use std::future::{Future, IntoFuture};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::connect_info::Connected;
use axum::serve::{IncomingStream, Listener};
use tokio::sync::{watch, Mutex};
use tokio::task::JoinHandle;

/// Default bound on a graceful stop.
///
/// Past it, connections still open are dropped. Long-lived streams end on
/// [`StopSignal`]; this is the backstop for anything that ignores it.
pub const GRACE: Duration = Duration::from_secs(5);

/// What the person asked for, and what the listener actually does.
///
/// `enabled` is the request, `listening` the fact: `enabled: true, listening:
/// false` with an `error` is exactly the state of "asked for it, could not get
/// it", and the desktop must show it rather than pretend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExposureState {
    /// The exposure the person asked for.
    pub enabled: bool,
    /// The interface as configured (trimmed, exactly as given).
    pub bind_addr: String,
    /// The port the listener uses (the engine's `server.port`).
    pub port: u16,
    /// True only while a socket is actually bound.
    pub listening: bool,
    /// Why `listening` is false although `enabled` is true.
    pub error: Option<String>,
}

impl ExposureState {
    /// The state of an exposure that is off.
    pub fn off(bind_addr: impl Into<String>, port: u16) -> Self {
        Self {
            enabled: false,
            bind_addr: bind_addr.into(),
            port,
            listening: false,
            error: None,
        }
    }
}

/// Ends the connections of one listener generation.
///
/// Placed in the request extensions of every request that generation serves, so
/// a handler that holds a connection open (the four `/ws/*` routes, which axum
/// runs in a task of their own) can observe the closure instead of surviving it.
///
/// A generation is a listener: turning the exposure off cancels one, turning it
/// back on creates a fresh one whose token is not cancelled.
#[derive(Clone, Debug)]
pub struct StopSignal(watch::Receiver<bool>);

impl StopSignal {
    /// Resolves once the listener that owns this connection closes.
    ///
    /// Also resolves if the listener is dropped without a graceful stop: a
    /// signal whose sender is gone can only mean "gone".
    pub async fn wait(&self) {
        let mut receiver = self.0.clone();
        let _ = receiver.wait_for(|stop| *stop).await;
    }
}

/// The stop signal of the listener serving this request, if there is one.
///
/// An explicit extractor rather than `Option<Extension<..>>`: it can never
/// reject, so a route stays callable without a listener (the in-process client).
pub struct MaybeStop(pub Option<StopSignal>);

impl<S> axum::extract::FromRequestParts<S> for MaybeStop
where
    S: Send + Sync,
{
    type Rejection = std::convert::Infallible;

    fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        _state: &S,
    ) -> impl std::future::Future<Output = Result<Self, Self::Rejection>> + Send {
        let found = parts.extensions.get::<StopSignal>().cloned();
        async move { Ok(MaybeStop(found)) }
    }
}

/// Resolves when the listener that owns the calling connection closes.
///
/// The shape the streaming handlers use in a `select!` arm:
/// `_ = crate::listener::stop_requested(stop.as_ref().map(|e| &e.0)) => break`.
/// `None` — a call that came through no listener — never resolves.
pub async fn stop_requested(signal: Option<&StopSignal>) {
    match signal {
        Some(signal) => signal.wait().await,
        None => std::future::pending().await,
    }
}

/// Serves until `asked` resolves, then lets what is under way end, for [`GRACE`] at most: who is being answered is, and each
/// socket says that this server closes.
pub async fn serve_until<L>(
    listener: L,
    app: axum::Router,
    asked: impl Future<Output = ()>,
) -> std::io::Result<()>
where
    L: Listener,
    L::Addr: std::fmt::Debug,
    SocketAddr: for<'a> Connected<IncomingStream<'a, L>>,
{
    let (stop, stopped) = watch::channel(false);
    let stopped = StopSignal(stopped);
    let app = app.layer(axum::Extension(stopped.clone()));
    let app = app.into_make_service_with_connect_info::<SocketAddr>();
    let serving =
        axum::serve(listener, app).with_graceful_shutdown(async move { stopped.wait().await });
    let mut serving = Box::pin(serving.into_future());
    tokio::select! {
        ended = &mut serving => return ended,
        () = asked => {}
    }
    stop.send_replace(true);
    let all = async {
        let ended = serving.await;
        // An open socket is a task of its own, and holds the signal until it has said goodbye.
        stop.closed().await;
        ended
    };
    let ended = tokio::time::timeout(GRACE, all).await;
    ended.unwrap_or_else(|_| {
        tracing::info!("Some connections did not end in {GRACE:?}: they are dropped");
        Ok(())
    })
}

struct Running {
    addr: SocketAddr,
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

/// Owner of the engine's optional HTTP listener.
///
/// Holds the router the engine published, so the listener serves exactly what
/// the in-process client serves: same handlers, same state, same middlewares —
/// plus the [`StopSignal`] of its generation.
///
/// What it does *not* install: the inbound connection cap and the per-peer
/// quota (`fd_guard`) that the standalone listener puts in front of every
/// connection. Those belong to the process that owns a public socket from its
/// first second; here the listener is an opt-in side door of a single-user
/// desktop app whose primary path is in-process. Say it rather than imply
/// parity.
pub struct ListenerControl {
    app: axum::Router,
    port: u16,
    grace: Duration,
    /// Whether an `auth` section is configured, for the anonymous-mode warning
    /// at bind time. The startup listener warns from `start_engine`; this one
    /// binds later, so it must warn from here or not at all.
    auth_configured: std::sync::atomic::AtomicBool,
    state: std::sync::RwLock<ExposureState>,
    /// The running listener, and the transition lock: held for the whole of
    /// `apply` and `stop`, so two of them can never interleave.
    running: Mutex<Option<Running>>,
}

impl ListenerControl {
    /// A control over `app`'s listener on `port`, initially off.
    pub fn new(app: axum::Router, port: u16) -> Arc<Self> {
        Self::with_grace(app, port, GRACE)
    }

    /// Same, with an explicit graceful-stop bound.
    ///
    /// Exposed for tests, which cannot wait five seconds per case.
    pub fn with_grace(app: axum::Router, port: u16, grace: Duration) -> Arc<Self> {
        Arc::new(Self {
            app,
            port,
            grace,
            auth_configured: std::sync::atomic::AtomicBool::new(false),
            state: std::sync::RwLock::new(ExposureState::off(String::new(), port)),
            running: Mutex::new(None),
        })
    }

    /// Record whether an `auth` section is configured.
    ///
    /// A listener that binds later must carry the same warning the startup
    /// listener emits: turning exposure on with no auth is the moment the
    /// anonymous mode becomes reachable, and nothing said so before.
    pub fn with_auth_state(&self, auth_configured: bool) {
        self.auth_configured
            .store(auth_configured, std::sync::atomic::Ordering::Relaxed);
    }

    /// The current state. Safe to call from a synchronous command.
    pub fn state(&self) -> ExposureState {
        self.state.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Turn the listener on or off on `bind_addr`, and report what happened.
    ///
    /// Always stops first: switching from one interface to another is a move,
    /// and a retry after a failed bind starts from a clean slot. Never returns
    /// an error: a bind failure belongs to the exposure, not to the engine, and
    /// it is reported in the returned state.
    pub async fn apply(&self, enabled: bool, bind_addr: &str) -> ExposureState {
        let bind_addr = bind_addr.trim().to_string();
        // One transition at a time, from the stop to the recorded state.
        let mut slot = self.running.lock().await;
        self.stop_running(&mut slot).await;
        if !enabled {
            return self.set(ExposureState::off(bind_addr, self.port));
        }
        // An interface the person picked is never silently replaced by another
        // one: an unparsable value is an error, not a fallback.
        let ip = match crate::parse_ip_setting("desktop.http_bind_addr", &bind_addr) {
            Ok(ip) => ip,
            Err(e) => return self.set(self.failed(bind_addr, e.to_string())),
        };
        match self.serve(ip, &mut slot).await {
            Ok(()) => self.set(ExposureState {
                enabled: true,
                bind_addr,
                port: self.port,
                listening: true,
                error: None,
            }),
            Err(error) => self.set(self.failed(bind_addr, error)),
        }
    }

    /// Stop the listener if one runs. Idempotent, and serialized with `apply`.
    pub async fn stop(&self) {
        let mut slot = self.running.lock().await;
        self.stop_running(&mut slot).await;
    }

    async fn stop_running(&self, slot: &mut Option<Running>) {
        let Some(running) = slot.take() else {
            return;
        };
        let Running {
            addr,
            stop,
            mut task,
        } = running;
        // The streams first: they are the reason a graceful stop cannot finish
        // on its own (a chat WebSocket waits on its events, not on the socket).
        let _ = stop.send(true);
        if tokio::time::timeout(self.grace, &mut task).await.is_err() {
            tracing::info!(
                "HTTP exposure on {addr}: dropping the connections still open after {:?}",
                self.grace
            );
            task.abort();
            let _ = task.await;
        }
        tracing::info!("HTTP exposure on {addr} closed");
    }

    async fn serve(&self, ip: IpAddr, slot: &mut Option<Running>) -> Result<(), String> {
        let addr = SocketAddr::new(ip, self.port);
        let listener = tokio::net::TcpListener::bind(addr).await.map_err(|e| {
            format!(
                "cannot bind {addr}: {e} — another process is probably listening on that port \
                 (check `lsof -nP -iTCP:{} -sTCP:LISTEN`)",
                self.port
            )
        })?;
        let auth_configured = self
            .auth_configured
            .load(std::sync::atomic::Ordering::Relaxed);
        if let Some(warning) = crate::anonymous_mode_warning(auth_configured, &addr) {
            tracing::warn!("{warning}");
        }
        let (stop, stopped) = watch::channel(false);
        // Every request of this generation can end itself when the listener
        // closes; without this the upgraded connections outlive the server.
        let app = self
            .app
            .clone()
            .layer(axum::Extension(StopSignal(stopped.clone())));
        let task = tokio::spawn(async move {
            let served = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .with_graceful_shutdown(async move {
                let mut receiver = stopped;
                let _ = receiver.wait_for(|stop| *stop).await;
            })
            .await;
            if let Err(e) = served {
                tracing::error!("HTTP listener on {addr} stopped: {e}");
            }
        });
        tracing::info!("HTTP exposure listening on {addr}");
        *slot = Some(Running { addr, stop, task });
        Ok(())
    }

    fn failed(&self, bind_addr: String, error: String) -> ExposureState {
        ExposureState {
            enabled: true,
            bind_addr,
            port: self.port,
            listening: false,
            error: Some(error),
        }
    }

    fn set(&self, state: ExposureState) -> ExposureState {
        *self.state.write().unwrap_or_else(|p| p.into_inner()) = state.clone();
        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn who_is_being_answered_is_when_the_server_is_asked_to_stop() {
        let (begun, mut begins) = tokio::sync::mpsc::channel(1);
        let slow = move || async move {
            begun.send(()).await.unwrap();
            tokio::time::sleep(Duration::from_millis(200)).await;
            "answered"
        };
        let app = axum::Router::new().route("/slow", axum::routing::get(slow));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/slow", listener.local_addr().unwrap());
        let (stop, asked) = tokio::sync::oneshot::channel::<()>();
        let asked = async move { asked.await.unwrap() };
        let serving = tokio::spawn(serve_until(listener, app, asked));
        let answer = tokio::spawn(reqwest::get(url.clone()));
        begins.recv().await.unwrap();
        stop.send(()).unwrap();
        let answer = answer.await.unwrap().unwrap();
        assert_eq!(answer.text().await.unwrap(), "answered");
        // Nothing holds it any more, not even the connection that this client keeps for later.
        let ended = tokio::time::timeout(GRACE / 2, serving).await;
        ended.expect("it stops").unwrap().unwrap();
        assert!(reqwest::get(url).await.is_err());
    }

    #[tokio::test]
    async fn stopping_aborts_a_serve_task_that_does_not_finish_after_the_signal() {
        let control = ListenerControl::with_grace(axum::Router::new(), 0, Duration::ZERO);
        let (stop, mut stopped) = watch::channel(false);
        let task = tokio::spawn(std::future::pending::<()>());
        let abort_handle = task.abort_handle();
        *control.running.lock().await = Some(Running {
            addr: "127.0.0.1:0".parse().unwrap(),
            stop,
            task,
        });

        control.stop().await;

        assert!(*stopped.borrow_and_update());
        assert!(abort_handle.is_finished());
        assert!(control.running.lock().await.is_none());
        control.stop().await;
    }
}
