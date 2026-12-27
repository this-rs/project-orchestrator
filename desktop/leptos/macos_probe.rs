//! Compiled only in the disposable macOS qualification bundle. No new IPC commands.
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
use tauri::Manager;

pub fn start(app: &tauri::AppHandle) {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = app.clone();
    std::thread::spawn(move || match exercise(&app) {
        Ok(()) => {
            println!("WKWebView: migration verified via IPC");
            app.exit(0);
        }
        Err(error) => {
            eprintln!("WKWebView: {error}");
            app.exit(1);
        }
    });
}

fn exercise(app: &tauri::AppHandle) -> anyhow::Result<()> {
    let window = app
        .get_webview_window("main")
        .ok_or_else(|| anyhow::anyhow!("no main window"))?;
    anyhow::ensure!(window.is_visible()?, "main window not visible");
    anyhow::ensure!(crate::ipc::is_local_app_origin(&window.url()?), "origin");
    let fixture: serde_json::Value = serde_json::from_str(&std::env::var("PO_MACOS_FIXTURE")?)?;
    window.eval(format!("{}({fixture})", include_str!("macos_probe.js")))?;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(150) {
        let (send, receive) = mpsc::channel();
        window.eval_with_callback("window.__PO_MAC_PROBE__ || 'waiting'", move |value| {
            let _ = send.send(value);
        })?;
        let reply = receive.recv_timeout(Duration::from_secs(15))?;
        let state = serde_json::from_str::<String>(&reply).unwrap_or(reply);
        match state.as_str() {
            "passed" => return Ok(()),
            "waiting" => std::thread::sleep(Duration::from_millis(250)),
            _ => anyhow::bail!("probe failed at {state}"),
        }
    }
    anyhow::bail!("probe timed out")
}
