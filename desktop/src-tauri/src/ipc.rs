//! Native transport between the main window and its engine.
//!
//! The desktop app opens no HTTP listener unless the person turns HTTP
//! exposure on. The window reaches the engine through these commands, which
//! hand each request to the engine's own router in-process
//! (`project_orchestrator::inprocess`): same state, same handlers, no socket.
//! The window keeps this transport when HTTP exposure is on, so the listener
//! may sit on any interface the person picks.
//!
//! Surface given to the web app (contract, stable from this change):
//!
//! * `po_transport()` → `{ transport: "ipc", engine: "starting"|"setup"|"ready"|"failed",
//!   engineError?: string, http: { enabled, bindAddr, port, listening, error? } }`
//! * `po_request({ request: { method, path, headers?, body?, bodyBase64? } })` →
//!   `{ status, headers, body?, bodyBase64? }`, or an error
//!   `{ kind: "origin_refused"|"engine_not_ready"|"engine_failed"|"invalid_request"|
//!   "not_an_exchange"|"body", detail }`. Session cookies stay native: the page
//!   never sees `Set-Cookie` and must not send `Cookie`.
//! * `set_http_exposure({ enabled, bindAddr })` → the `http` block **as it
//!   actually is**: on/off (and a change of interface) applies immediately, no
//!   restart. A listener that cannot bind reports `listening: false` plus the
//!   `error`, and the engine keeps serving this window: the local transport
//!   never depends on the socket.
//!
//! These commands are granted to the main window on the app's own origin only
//! (`capabilities/app-main.json`), never to the remote-origin capability: a page
//! served over HTTP, which anyone on the chosen interface may reach when exposure
//! is on, must not reach the native transport. Each command checks the origin
//! again, in case a capability is widened by mistake.

use std::sync::{Mutex, RwLock};
use std::time::Duration;

use project_orchestrator::inprocess::{self, CookieJar, InProcessRequest, InProcessResponse};
use project_orchestrator::listener::{ExposureState, ListenerControl};
use project_orchestrator::{DesktopYamlConfig, EngineRouter};
use serde::Serialize;
use tokio::sync::watch;

/// How long a request waits for an engine that is still starting.
const ENGINE_READY_TIMEOUT: Duration = Duration::from_secs(60);
/// Bound the first frontend probe when the splash has proceeded before startup.
const TRANSPORT_READY_TIMEOUT: Duration = Duration::from_secs(2);

/// The HTTP exposure of the desktop app, as configured and as applied.
#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HttpExposure {
    pub enabled: bool,
    pub bind_addr: String,
    pub port: u16,
    /// True once the listener is actually bound (never in OFF).
    pub listening: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl From<ExposureState> for HttpExposure {
    fn from(state: ExposureState) -> Self {
        Self {
            enabled: state.enabled,
            bind_addr: state.bind_addr,
            port: state.port,
            listening: state.listening,
            error: state.error,
        }
    }
}

#[derive(Clone)]
enum EngineState {
    Starting,
    Ready(EngineRouter),
    Failed(String),
}

/// State shared by the startup thread and the commands.
pub struct EngineLink {
    engine: watch::Sender<EngineState>,
    jar: Mutex<CookieJar>,
    http: RwLock<HttpExposure>,
    /// Held across the whole of an exposure change: the write of `config.yaml`
    /// and the transition of the listener are one transaction. Without it two
    /// commands can write the file in one order and take the listener in the
    /// other, leaving `config.yaml` describing an exposure nobody applied.
    exposure: tokio::sync::Mutex<()>,
}

impl Default for EngineLink {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineLink {
    pub fn new() -> Self {
        Self {
            engine: watch::channel(EngineState::Starting).0,
            jar: Mutex::default(),
            http: RwLock::default(),
            exposure: tokio::sync::Mutex::new(()),
        }
    }

    pub fn set_http(&self, http: HttpExposure) {
        *self.http.write().unwrap_or_else(|p| p.into_inner()) = http;
    }

    /// The engine stopped (or never started): requests now fail with this.
    pub fn fail(&self, error: String) {
        self.engine.send_replace(EngineState::Failed(error));
    }

    pub fn is_published(&self) -> bool {
        matches!(&*self.engine.borrow(), EngineState::Ready(_))
    }

    /// The host's own session cookie, for a native WebSocket upgrade.
    ///
    /// The page never sees it: the bridge asks the jar at each open, so a
    /// rotated token is picked up without reopening the application.
    pub fn cookie_header(&self) -> Option<String> {
        self.jar.lock().unwrap_or_else(|p| p.into_inner()).header()
    }

    fn http_state(&self) -> HttpExposure {
        self.http.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Persist an exposure setting and apply it, as one transaction.
    ///
    /// The lock spans the write and the listener transition. Written first, on
    /// purpose: what survives a restart must be the last thing the person asked
    /// for, even when the bind fails right now.
    pub async fn set_exposure(
        &self,
        section: &DesktopYamlConfig,
        yaml_path: &std::path::Path,
    ) -> Result<HttpExposure, IpcError> {
        let _transaction = self.exposure.lock().await;
        section
            .persist(yaml_path)
            .map_err(|e| IpcError::Config(e.to_string()))?;
        let control = match &*self.engine.borrow() {
            EngineState::Ready(router) => router.control.clone(),
            _ => None,
        };
        Ok(self.apply_locked(control.as_deref(), section).await)
    }

    /// Apply the persisted exposure, then publish the engine to the window.
    ///
    /// Reread under the same lock as settings writes, so an early change wins
    /// and the first ready snapshot reflects the listener's actual state.
    pub async fn publish_engine(
        &self,
        router: EngineRouter,
        yaml_path: &std::path::Path,
    ) -> HttpExposure {
        let _transaction = self.exposure.lock().await;
        let section = read_desktop_section(yaml_path);
        let exposure = self.apply_locked(router.control.as_deref(), &section).await;
        self.engine.send_replace(EngineState::Ready(router));
        exposure
    }

    /// Apply one exposure setting. Callers hold the transaction lock.
    ///
    /// Never fails the caller: a setting that cannot be applied is an exposure
    /// error and it is carried by the returned state. The engine keeps serving
    /// this window either way.
    async fn apply_locked(
        &self,
        control: Option<&ListenerControl>,
        section: &DesktopYamlConfig,
    ) -> HttpExposure {
        let Some(control) = control else {
            let mut pending = self.http_state();
            pending.enabled = section.http_enabled;
            pending.bind_addr = section.http_bind_addr.trim().to_string();
            pending.listening = false;
            pending.error = Some(
                "the engine is not serving yet: the setting is saved and applies once it is"
                    .to_string(),
            );
            self.set_http(pending.clone());
            return pending;
        };
        let exposure = HttpExposure::from(
            control
                .apply(section.http_enabled, &section.http_bind_addr)
                .await,
        );
        self.set_http(exposure.clone());
        exposure
    }

    async fn transport(&self, timeout: Duration) -> TransportInfo {
        let (engine, engine_error) = match self.await_engine(timeout).await {
            EngineState::Starting => ("starting", None),
            EngineState::Ready(router) if router.setup_only => ("setup", None),
            EngineState::Ready(_) => ("ready", None),
            EngineState::Failed(error) => ("failed", Some(error)),
        };
        TransportInfo {
            transport: "ipc",
            engine,
            engine_error,
            http: self.http_state(),
        }
    }

    async fn await_engine(&self, timeout: Duration) -> EngineState {
        let mut rx = self.engine.subscribe();
        let _ = tokio::time::timeout(
            timeout,
            rx.wait_for(|state| !matches!(state, EngineState::Starting)),
        )
        .await;
        let state = rx.borrow().clone();
        state
    }

    /// Exchange one request with the engine (no origin check: the commands do it).
    pub async fn request(
        &self,
        request: InProcessRequest,
        timeout: Duration,
    ) -> Result<InProcessResponse, IpcError> {
        let engine = match self.await_engine(timeout).await {
            EngineState::Ready(router) => router,
            EngineState::Starting => return Err(IpcError::EngineNotReady),
            EngineState::Failed(error) => return Err(IpcError::EngineFailed(error)),
        };
        inprocess::dispatch(engine.router, &self.jar, request)
            .await
            .map_err(IpcError::from)
    }
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TransportInfo {
    pub transport: &'static str,
    pub engine: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_error: Option<String>,
    pub http: HttpExposure,
}

/// Why a native request failed.
///
/// Serialized as `{ kind, detail }` for the web app.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum IpcError {
    /// The calling page is not the application's own page.
    OriginRefused,
    /// The engine is still starting.
    EngineNotReady,
    /// The engine stopped, or never started.
    EngineFailed(String),
    InvalidRequest(String),
    /// A stream or an upgrade: use the stream channel.
    NotAnExchange(String),
    Body(String),
    /// The HTTP exposure setting could not be validated or written.
    Config(String),
}

impl From<inprocess::InProcessError> for IpcError {
    fn from(e: inprocess::InProcessError) -> Self {
        match e {
            inprocess::InProcessError::InvalidRequest(d) => IpcError::InvalidRequest(d),
            inprocess::InProcessError::NotAnExchange(d) => IpcError::NotAnExchange(d),
            inprocess::InProcessError::Body(d) => IpcError::Body(d),
        }
    }
}

/// The `desktop` section of `config.yaml` as it is on disk right now.
///
/// A file that cannot be read yields the default, which is OFF: an unreadable
/// setting must never be interpreted as "expose this machine".
fn read_desktop_section(yaml_path: &std::path::Path) -> DesktopYamlConfig {
    std::fs::read_to_string(yaml_path)
        .ok()
        .and_then(|text| {
            project_orchestrator::yaml::from_str::<project_orchestrator::YamlConfig>(&text).ok()
        })
        .map(|config| config.desktop)
        .unwrap_or_default()
}

/// The application's own origin: the embedded bundle, never an HTTP page.
///
/// `tauri://localhost` on macOS and Linux, `http(s)://tauri.localhost` on Windows.
pub fn is_local_app_origin(url: &url::Url) -> bool {
    url.port().is_none()
        && match url.scheme() {
            "tauri" => url.host_str() == Some("localhost"),
            "http" | "https" => url.host_str() == Some("tauri.localhost"),
            _ => false,
        }
}

pub(crate) fn check_origin(webview: &tauri::Webview) -> Result<(), IpcError> {
    match webview.url() {
        Ok(url) if webview.label() == "main" && is_local_app_origin(&url) => Ok(()),
        Ok(url) => {
            tracing::warn!(label = webview.label(), %url, "native transport refused to this page");
            Err(IpcError::OriginRefused)
        }
        Err(_) => Err(IpcError::OriginRefused),
    }
}

/// Tauri command: the transport the window must use, and the HTTP exposure.
#[tauri::command]
pub async fn po_transport(
    webview: tauri::Webview,
    link: tauri::State<'_, EngineLink>,
) -> Result<TransportInfo, IpcError> {
    check_origin(&webview)?;
    Ok(link.transport(TRANSPORT_READY_TIMEOUT).await)
}

/// Tauri command: one request to the engine, without a socket.
#[tauri::command]
pub async fn po_request(
    webview: tauri::Webview,
    link: tauri::State<'_, EngineLink>,
    request: InProcessRequest,
) -> Result<InProcessResponse, IpcError> {
    check_origin(&webview)?;
    link.request(request, ENGINE_READY_TIMEOUT).await
}

/// Tauri command: turn HTTP exposure on or off, choose its interface, and
/// apply it now.
///
/// Persisted first (only the `desktop` section of `config.yaml` is rewritten),
/// then applied to the running engine: switching off closes the listener and
/// the connections it holds; switching on binds the chosen interface. The
/// answer is the `http` block as it actually is — `listening` and `error` say
/// what happened, and a failure here never reaches the local transport.
#[tauri::command]
pub async fn set_http_exposure(
    webview: tauri::Webview,
    link: tauri::State<'_, EngineLink>,
    enabled: bool,
    bind_addr: String,
) -> Result<HttpExposure, IpcError> {
    check_origin(&webview)?;
    let section = DesktopYamlConfig {
        http_enabled: enabled,
        http_bind_addr: bind_addr,
    };
    link.set_exposure(&section, &crate::setup::config_path())
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_embedded_bundle_is_the_local_origin() {
        for ok in [
            "tauri://localhost/index.html",
            "https://tauri.localhost/",
            "http://tauri.localhost/x",
        ] {
            assert!(is_local_app_origin(&ok.parse().unwrap()), "{ok}");
        }
        for refused in [
            "http://localhost:6600/",
            "http://127.0.0.1:6600/",
            "http://[::1]:6600/",
            "https://accounts.google.com/o/oauth2",
            "tauri://evil.example/",
            "http://tauri.localhost.evil.example/",
            "https://tauri.localhost:6600/",
        ] {
            assert!(!is_local_app_origin(&refused.parse().unwrap()), "{refused}");
        }
    }

    #[tokio::test]
    async fn a_request_waits_for_the_engine_then_reaches_its_router() {
        let link = EngineLink::new();
        assert_eq!(link.transport(Duration::ZERO).await.engine, "starting");
        let publisher = link.engine.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            publisher.send_replace(EngineState::Ready(EngineRouter::setup_only()));
        });
        let resp = link
            .request(
                InProcessRequest {
                    method: "GET".into(),
                    path: "/health".into(),
                    ..Default::default()
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(link.transport(Duration::ZERO).await.engine, "setup");
    }

    #[tokio::test]
    async fn a_failed_or_absent_engine_answers_with_a_typed_error() {
        let link = EngineLink::new();
        let req = InProcessRequest {
            method: "GET".into(),
            path: "/health".into(),
            ..Default::default()
        };
        assert_eq!(
            link.request(req.clone(), Duration::from_millis(30))
                .await
                .unwrap_err(),
            IpcError::EngineNotReady
        );
        let probe = link.transport(Duration::from_secs(60));
        tokio::pin!(probe);
        assert!(futures_util::poll!(&mut probe).is_pending());
        link.fail("locked".into());
        assert_eq!(
            link.request(req, Duration::from_millis(30))
                .await
                .unwrap_err(),
            IpcError::EngineFailed("locked".into())
        );
        let result = tokio::time::timeout(Duration::from_secs(1), probe)
            .await
            .expect("the pending probe wakes on failure");
        assert_eq!(result.engine, "failed");
        assert_eq!(result.engine_error.as_deref(), Some("locked"));
        let json = serde_json::to_value(IpcError::EngineFailed("x".into())).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"kind": "engine_failed", "detail": "x"})
        );
    }

    fn free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    fn temp_config(name: &str, body: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "po-ipc-{}-{}-{name}.yaml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, body).unwrap();
        path
    }

    fn engine_with_control(port: u16) -> EngineRouter {
        let mut engine = EngineRouter::setup_only();
        engine.setup_only = false;
        engine.control = Some(ListenerControl::with_grace(
            engine.router.clone(),
            port,
            Duration::from_millis(200),
        ));
        engine
    }

    fn on_disk(path: &std::path::Path) -> DesktopYamlConfig {
        project_orchestrator::yaml::from_str::<project_orchestrator::YamlConfig>(
            &std::fs::read_to_string(path).unwrap(),
        )
        .unwrap()
        .desktop
    }

    #[tokio::test]
    async fn the_first_ready_probe_includes_the_persisted_listener() {
        let path = temp_config(
            "first-probe",
            "desktop:\n  http_enabled: true\n  http_bind_addr: 127.0.0.1\n",
        );
        let link = EngineLink::new();
        let port = free_port();
        let router = engine_with_control(port);
        let control = router.control.clone().unwrap();

        let transaction = link.exposure.lock().await;
        let startup = link.publish_engine(router, &path);
        tokio::pin!(startup);
        assert!(futures_util::poll!(&mut startup).is_pending());
        let probe = link.transport(Duration::from_secs(5));
        tokio::pin!(probe);
        assert!(futures_util::poll!(&mut probe).is_pending());
        assert_eq!(link.transport(Duration::ZERO).await.engine, "starting");
        drop(transaction);

        let (applied, info) = tokio::join!(startup, probe);
        assert_eq!(info.engine, "ready");
        assert_eq!(info.http, applied);
        assert_eq!(info.http.port, port);
        assert!(
            info.http.enabled && info.http.listening,
            "{:?}",
            info.http.error
        );
        tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();

        control.stop().await;
        let _ = std::fs::remove_file(&path);
    }

    /// The review's point, made executable: what `config.yaml` says, what the
    /// link reports and what the socket does are the same thing.
    #[tokio::test]
    async fn the_persisted_setting_and_the_effective_address_agree() {
        let path = temp_config("agree", "setup_completed: true\nserver:\n  port: 6600\n");
        let link = EngineLink::new();
        let port = free_port();
        let router = engine_with_control(port);
        let control = router.control.clone().unwrap();
        link.publish_engine(router, &path).await;

        let applied = link
            .set_exposure(
                &DesktopYamlConfig {
                    http_enabled: true,
                    http_bind_addr: "127.0.0.1".into(),
                },
                &path,
            )
            .await
            .expect("a valid setting");
        assert!(applied.listening, "{:?}", applied.error);

        let disk = on_disk(&path);
        assert!(disk.http_enabled);
        assert_eq!(disk.http_bind_addr, "127.0.0.1");
        assert_eq!(link.http_state().bind_addr, "127.0.0.1");
        assert!(link.http_state().listening);
        assert_eq!(
            control.state(),
            ExposureState {
                enabled: true,
                bind_addr: "127.0.0.1".into(),
                port,
                listening: true,
                error: None,
            }
        );

        // OFF: the file and the socket follow together.
        let off = link
            .set_exposure(
                &DesktopYamlConfig {
                    http_enabled: false,
                    http_bind_addr: "127.0.0.1".into(),
                },
                &path,
            )
            .await
            .unwrap();
        assert!(!off.listening);
        assert!(!on_disk(&path).http_enabled);
        assert!(!control.state().listening);
        let _ = std::fs::remove_file(&path);
    }

    /// A setting persisted before the engine publishes must win over the copy
    /// the startup thread read earlier — otherwise the app undoes it on boot.
    #[tokio::test]
    async fn a_command_persisted_before_the_engine_never_loses_to_the_startup_copy() {
        let path = temp_config(
            "startup",
            "desktop:\n  http_enabled: false\n  http_bind_addr: 127.0.0.1\n",
        );
        let link = EngineLink::new();

        let early = link
            .set_exposure(
                &DesktopYamlConfig {
                    http_enabled: true,
                    http_bind_addr: "127.0.0.1".into(),
                },
                &path,
            )
            .await
            .unwrap();
        assert!(
            early.error.is_some(),
            "no engine yet: say so instead of pretending"
        );
        assert!(!early.listening);

        // The engine publishes now and applies what the FILE says.
        let port = free_port();
        let router = engine_with_control(port);
        let control = router.control.clone().unwrap();
        let applied = link.publish_engine(router, &path).await;
        assert!(applied.enabled && applied.listening, "{:?}", applied.error);
        assert!(
            control.state().listening,
            "the command's choice must win over the stale startup copy"
        );
        let _ = control.apply(false, "127.0.0.1").await;
        let _ = std::fs::remove_file(&path);
    }
}
