//! Optional qualification host compiled only by build.py in its private workspace.
//! The existing Tauri transport and native cookie jar are used without an HTTP listener.
mod ipc;
#[cfg(all(target_os = "macos", feature = "qualification-probe"))]
mod macos_probe;
mod ws_bridge;

use project_orchestrator::{runtime, Config, EngineOptions};
use tauri::Manager;

mod setup {
    pub fn config_path() -> std::path::PathBuf {
        std::env::var_os("PO_LEPTOS_DESKTOP_CONFIG")
            .map(std::path::PathBuf::from)
            .unwrap_or_default()
    }
}

// Only values from the explicitly selected qualification profile cross IPC.
// In particular, do not serialize the wizard's ReadConfigResponse: it contains
// local paths, deployment details and account information.
#[derive(Clone, Copy, serde::Serialize)]
struct SavedPreferences {
    port: u16,
    http_enabled: bool,
    auto_update_app: bool,
    auto_update_cli: bool,
    custom_cli: bool,
    custom_path: bool,
}

impl From<&project_orchestrator::YamlConfig> for SavedPreferences {
    fn from(file: &project_orchestrator::YamlConfig) -> Self {
        let configured =
            |value: &Option<String>| value.as_deref().is_some_and(|s| !s.trim().is_empty());
        Self {
            port: file.server.port,
            http_enabled: file.desktop.http_enabled,
            // Same defaults as the existing desktop setup::read_config.
            auto_update_app: file.chat.auto_update_app.unwrap_or(true),
            auto_update_cli: file.chat.auto_update_cli.unwrap_or(false),
            custom_cli: configured(&file.chat.claude_cli_path),
            custom_path: configured(&file.chat.process_path),
        }
    }
}

#[derive(serde::Serialize)]
struct Transport {
    #[serde(flatten)]
    current: ipc::TransportInfo,
    preferences: SavedPreferences,
}

// Keep the existing five commands, their ACL and the host's origin check.
#[tauri::command(rename = "po_transport")]
async fn desktop_transport(
    webview: tauri::Webview,
    link: tauri::State<'_, ipc::EngineLink>,
    saved: tauri::State<'_, SavedPreferences>,
) -> Result<Transport, ipc::IpcError> {
    Ok(Transport {
        current: ipc::po_transport(webview, link).await?,
        preferences: *saved,
    })
}

fn main() -> anyhow::Result<()> {
    let context = tauri::generate_context!();
    // The executable has a second copy, independent of bundle.resources.
    // Query that copy without opening a WebView or touching any profile.
    if std::env::args().nth(1).as_deref() == Some("--list-bundled-assets") {
        let mut names: Vec<_> = context
            .assets()
            .iter()
            .map(|(name, _)| name.trim_start_matches('/').to_owned())
            .collect();
        names.sort();
        println!("{}", serde_json::to_string(&names)?);
        return Ok(());
    }
    let path = setup::config_path();
    anyhow::ensure!(
        path.is_absolute() && path.is_file(),
        "Set PO_LEPTOS_DESKTOP_CONFIG to the absolute path of the test profile's config.yaml"
    );
    let path = path.canonicalize()?;
    let profile: project_orchestrator::YamlConfig =
        project_orchestrator::yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let mut config = Config::from_yaml_and_env(Some(&path))?;
    anyhow::ensure!(
        config.setup_completed
            && config.storage_backend == "obrain"
            && config.storage_migration.from.is_none()
            && !config.storage_migration.rollback
            && !config.storage_migration.disposable
            && profile.storage.obrain_path == config.storage_obrain_path
            && config
                .storage_obrain_path
                .as_deref()
                .is_some_and(|db| std::path::Path::new(db).is_absolute())
            && !profile.desktop.http_enabled
            && config
                .auth_config
                .as_ref()
                .is_some_and(|auth| auth.has_password_auth() && !auth.has_oidc()),
        "Use an absolute Obrain path and password authentication. Disable HTTP exposure, OIDC and migration."
    );
    let preferences = SavedPreferences::from(&profile);
    // Historical choices are informational. Never launch either updater in a
    // qualification build, including when a previous profile opted into one.
    config.chat_auto_update_app = Some(false);
    config.chat_auto_update_cli = Some(false);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let (started, worker) = std::sync::mpsc::channel();
    let app = tauri::Builder::default()
        .manage(preferences)
        .manage(ipc::EngineLink::new())
        .manage(ws_bridge::WsBridgeState::new())
        .invoke_handler(tauri::generate_handler![
            desktop_transport,
            ipc::po_request,
            ws_bridge::po_ws_open,
            ws_bridge::po_ws_send,
            ws_bridge::po_ws_close,
        ])
        .on_page_load(|view, load| {
            #[cfg(all(target_os = "macos", feature = "qualification-probe"))]
            if load.event() == tauri::webview::PageLoadEvent::Finished {
                macos_probe::start(view.app_handle());
            }
            if load.event() == tauri::webview::PageLoadEvent::Started {
                let app = view.app_handle().clone();
                tauri::async_runtime::spawn(async move {
                    app.state::<ws_bridge::WsBridgeState>().close_all().await;
                });
            }
        })
        .setup(move |app| {
            let resources = app.path().resource_dir()?;
            config.frontend_path = resources.join("dist").to_string_lossy().into_owned();
            config.serve_frontend = true;
            std::env::set_var("MCP_SERVER_PATH", resources.join("mcp_server"));
            let (publish, mut published) = tokio::sync::watch::channel(None);
            let options = EngineOptions {
                listen: None,
                leptos_only: true,
                instance_lock: Some(path.with_file_name("engine.lock")),
                publish: Some(publish),
                stop: Some(Box::pin(async move {
                    let _ = stopped.await;
                })),
            };
            let host = app.handle().clone();
            let engine = runtime::spawn_with_runtime_stack("po-leptos", move || {
                let result = runtime::build_runtime()
                    .map_err(anyhow::Error::from)
                    .and_then(|rt| {
                        rt.block_on(project_orchestrator::start_engine(config, options))
                    });
                if let Err(error) = result {
                    eprintln!("PO engine failed: {error}");
                    host.state::<ipc::EngineLink>().fail(error.to_string());
                }
            })?;
            let _ = started.send(engine);
            let host = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let mut router = match published.wait_for(Option::is_some).await {
                    Ok(value) => value.as_ref().expect("waited for a router").clone(),
                    Err(_) => return,
                };
                // This host never enables exposure, even if the profile was
                // edited while the engine was starting.
                router.control = None;
                ws_bridge::install(&host, router.clone());
                let cookies = host.clone();
                host.state::<ws_bridge::WsBridgeState>()
                    .set_cookie_source(std::sync::Arc::new(move || {
                        cookies.state::<ipc::EngineLink>().cookie_header()
                    }));
                host.state::<ipc::EngineLink>()
                    .publish_engine(router, &path)
                    .await;
            });
            Ok(())
        })
        .build(context)?;
    let mut stop = Some(stop);
    app.run(move |_, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(stop) = stop.take() {
                let _ = stop.send(());
                if let Ok(engine) = worker.try_recv() {
                    let _ = engine.join();
                }
            }
        }
    });
    Ok(())
}
