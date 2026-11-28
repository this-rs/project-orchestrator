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

use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use project_orchestrator::inprocess::{self, CookieJar, InProcessRequest, InProcessResponse};
use project_orchestrator::listener::{ExposureState, ListenerControl};
use project_orchestrator::{DesktopYamlConfig, EngineRouter};
use serde::Serialize;
use tokio::sync::watch;

/// How long a request waits for an engine that is still starting.
const ENGINE_READY_TIMEOUT: Duration = Duration::from_secs(60);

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

/// State shared by the startup thread and the commands.
pub struct EngineLink {
    publish: watch::Sender<Option<EngineRouter>>,
    jar: Mutex<CookieJar>,
    http: RwLock<HttpExposure>,
    failure: RwLock<Option<String>>,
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
            publish: watch::channel(None).0,
            jar: Mutex::default(),
            http: RwLock::default(),
            failure: RwLock::default(),
            exposure: tokio::sync::Mutex::new(()),
        }
    }

    /// The sender the engine publishes its router on.
    pub fn publisher(&self) -> watch::Sender<Option<EngineRouter>> {
        self.publish.clone()
    }

    pub fn set_http(&self, http: HttpExposure) {
        *self.http.write().unwrap_or_else(|p| p.into_inner()) = http;
    }

    /// The engine stopped (or never started): requests now fail with this.
    pub fn fail(&self, error: String) {
        *self.failure.write().unwrap_or_else(|p| p.into_inner()) = Some(error);
    }

    pub fn is_published(&self) -> bool {
        self.publish.borrow().is_some()
    }

    /// Tells when the engine publishes its router.
    ///
    /// Publication is independent of the splash screen: the splash may proceed
    /// or time out before the engine is up, so nothing that matters may live in
    /// that loop.
    pub fn subscribe_published(&self) -> watch::Receiver<Option<EngineRouter>> {
        self.publish.subscribe()
    }

    /// The router, once the engine published it.
    pub fn published_router(&self) -> Option<EngineRouter> {
        self.publish.borrow().as_ref().cloned()
    }

    /// The host's own session cookie, for a native WebSocket upgrade.
    ///
    /// The page never sees it: the bridge asks the jar at each open, so a
    /// rotated token is picked up without reopening the application.
    pub fn cookie_header(&self) -> Option<String> {
        self.jar.lock().unwrap_or_else(|p| p.into_inner()).header()
    }

    fn failure(&self) -> Option<String> {
        self.failure
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// The engine's control of its HTTP listener, once the engine published.
    fn control(&self) -> Option<Arc<ListenerControl>> {
        self.publish
            .borrow()
            .as_ref()
            .and_then(|router| router.control.clone())
    }

    /// The HTTP exposure as it actually is.
    ///
    /// The engine owns the listener, so its control is the source of truth as
    /// soon as the engine is published; the mirror kept in this link covers the
    /// window before that, where nothing can listen anyway.
    pub fn http_state(&self) -> HttpExposure {
        match self.control() {
            Some(control) => HttpExposure::from(control.state()),
            None => self.http.read().unwrap_or_else(|p| p.into_inner()).clone(),
        }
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
        Ok(self.apply_locked(section).await)
    }

    /// Apply whatever `config.yaml` says right now.
    ///
    /// The file is re-read on purpose. The copy the startup thread loaded exists
    /// only until the engine publishes; once a command has persisted a new
    /// setting, applying the startup copy would undo the person's last choice.
    pub async fn apply_persisted_exposure(&self, yaml_path: &std::path::Path) -> HttpExposure {
        let _transaction = self.exposure.lock().await;
        let section = read_desktop_section(yaml_path);
        self.apply_locked(&section).await
    }

    /// Apply one exposure setting. Callers hold the transaction lock.
    ///
    /// Never fails the caller: a setting that cannot be applied is an exposure
    /// error and it is carried by the returned state. The engine keeps serving
    /// this window either way.
    async fn apply_locked(&self, section: &DesktopYamlConfig) -> HttpExposure {
        let Some(control) = self.control() else {
            let mut pending = self.http.read().unwrap_or_else(|p| p.into_inner()).clone();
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

    fn transport(&self) -> TransportInfo {
        let engine = match (self.failure(), self.publish.borrow().as_ref()) {
            (Some(_), _) => "failed",
            (None, Some(r)) if r.setup_only => "setup",
            (None, Some(_)) => "ready",
            (None, None) => "starting",
        };
        TransportInfo {
            transport: "ipc",
            engine,
            engine_error: self.failure(),
            http: self.http_state(),
        }
    }

    async fn router(&self, timeout: Duration) -> Result<EngineRouter, IpcError> {
        if let Some(error) = self.failure() {
            return Err(IpcError::EngineFailed(error));
        }
        let mut rx = self.publish.subscribe();
        let outcome = tokio::time::timeout(timeout, rx.wait_for(Option::is_some)).await;
        match outcome {
            Ok(Ok(router)) => Ok(router.as_ref().expect("waited for Some").clone()),
            _ => Err(match self.failure() {
                Some(error) => IpcError::EngineFailed(error),
                None => IpcError::EngineNotReady,
            }),
        }
    }

    /// Exchange one request with the engine (no origin check: the commands do it).
    pub async fn request(
        &self,
        request: InProcessRequest,
        timeout: Duration,
    ) -> Result<InProcessResponse, IpcError> {
        let engine = self.router(timeout).await?;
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
    match url.scheme() {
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
pub fn po_transport(
    webview: tauri::Webview,
    link: tauri::State<'_, EngineLink>,
) -> Result<TransportInfo, IpcError> {
    check_origin(&webview)?;
    Ok(link.transport())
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
        ] {
            assert!(!is_local_app_origin(&refused.parse().unwrap()), "{refused}");
        }
    }

    #[tokio::test]
    async fn a_request_waits_for_the_engine_then_reaches_its_router() {
        let link = EngineLink::new();
        assert_eq!(link.transport().engine, "starting");
        let publisher = link.publisher();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            publisher.send_replace(Some(EngineRouter::setup_only()));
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
        assert_eq!(link.transport().engine, "setup");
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
        link.fail("locked".into());
        assert_eq!(
            link.request(req, Duration::from_millis(30))
                .await
                .unwrap_err(),
            IpcError::EngineFailed("locked".into())
        );
        assert_eq!(link.transport().engine, "failed");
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

    /// Publish a real control over a real router, as the engine does.
    fn publish_control(link: &EngineLink, port: u16) -> Arc<ListenerControl> {
        let control = ListenerControl::with_grace(
            EngineRouter::setup_only().router,
            port,
            Duration::from_millis(200),
        );
        link.publisher().send_replace(Some(EngineRouter {
            router: EngineRouter::setup_only().router,
            setup_only: false,
            control: Some(control.clone()),
        }));
        control
    }

    fn on_disk(path: &std::path::Path) -> DesktopYamlConfig {
        project_orchestrator::yaml::from_str::<project_orchestrator::YamlConfig>(
            &std::fs::read_to_string(path).unwrap(),
        )
        .unwrap()
        .desktop
    }

    /// The review's point, made executable: what `config.yaml` says, what the
    /// link reports and what the socket does are the same thing.
    #[tokio::test]
    async fn the_persisted_setting_and_the_effective_address_agree() {
        let path = temp_config("agree", "setup_completed: true\nserver:\n  port: 6600\n");
        let link = EngineLink::new();
        let port = free_port();
        let control = publish_control(&link, port);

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
        let control = publish_control(&link, port);
        let applied = link.apply_persisted_exposure(&path).await;
        assert!(applied.enabled && applied.listening, "{:?}", applied.error);
        assert!(
            control.state().listening,
            "the command's choice must win over the stale startup copy"
        );
        let _ = control.apply(false, "127.0.0.1").await;
        let _ = std::fs::remove_file(&path);
    }
}
