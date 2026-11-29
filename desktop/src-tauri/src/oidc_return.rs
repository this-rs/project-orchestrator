//! Return path of the native OIDC sign-in.
//!
//! The system browser ends the provider flow on the app's registered custom scheme.
//! The OS hands that URL to the desktop; this module forwards it, unchanged, to the
//! main window, which gives it back to the engine (`POST /auth/oidc/native/complete`
//! through the native transport). No HTTP listener is involved at any point.
//!
//! This module decides nothing about the sign-in: it keeps only URLs on the registered
//! scheme. The engine checks the path, the state, the expiry and the single use.
//!
//! Platform limits (see `plugins > deep-link` in tauri.conf.json):
//! - macOS: events arrive while the app runs and on launch (`RunEvent::Opened`).
//! - Windows and Linux: the OS starts a NEW process with the URL as argument. A cold
//!   start is forwarded from `get_current()` below. When the app is already running,
//!   the new process cannot hand the URL over: this needs `tauri-plugin-single-instance`
//!   (not in this change), so the sign-in expires after 5 minutes instead.
//! - Scheme registration: packaged installs register it (macOS Info.plist, Windows
//!   registry at install, Linux desktop entry). A `tauri dev` run is not registered.

use project_orchestrator::auth::native_login::is_return_candidate;
use tauri::{AppHandle, Emitter, Url};
use tauri_plugin_deep_link::DeepLinkExt;

/// The custom scheme of the desktop app: its bundle identifier (tauri.conf.json).
pub const RETURN_SCHEME: &str = "holdings.ffs.project-orchestrator";

/// Event the main window listens to. Payload: `{ "url": "<callback URL>" }`.
/// The URL carries the authorization code: it is never logged.
pub const EVENT: &str = "po://oidc-callback";

/// The schemes this build receives on a sign-in return. The web app compares a
/// provider's `native_scheme` to this list before it takes the system-browser path:
/// a scheme that is not announced here would never come back, so it must not be used.
/// Announcing a scheme does not prove the OS registered it (see the platform limits).
#[tauri::command]
pub fn oidc_return_schemes() -> Vec<&'static str> {
    vec![RETURN_SCHEME]
}

/// Route the deep links of this process to the main window.
pub fn install(app: &AppHandle) {
    let handle = app.clone();
    app.deep_link()
        .on_open_url(move |event| forward(&handle, &event.urls()));

    // A cold start can carry the return in its command line. The plugin stored it
    // before this listener existed, so read it now.
    match app.deep_link().get_current() {
        Ok(Some(urls)) => forward(app, &urls),
        Ok(None) => {}
        Err(e) => tracing::warn!("deep link: cannot read the launch URL: {e}"),
    }
}

fn forward(app: &AppHandle, urls: &[Url]) {
    for url in urls {
        if !is_return_candidate(url.as_str(), RETURN_SCHEME) {
            tracing::debug!("deep link ignored: not the sign-in return scheme");
            continue;
        }
        if let Err(e) = app.emit_to("main", EVENT, serde_json::json!({ "url": url.as_str() })) {
            tracing::warn!("sign-in return: main window not reachable: {e}");
        }
    }
}
