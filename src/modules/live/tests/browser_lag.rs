//! Exercise the real /ws/events receiver without injecting or intercepting a frame.
//! The same router serves a UI and a writer on separate loopback ports. Suspending
//! the UI executor leaves the TCP connections open while the writer commits.
use std::collections::BTreeSet;
use std::net::TcpListener;
use std::process::Stdio;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::oneshot;
use tokio::time::timeout;
use uuid::Uuid;

use crate::events::{EntityType, EventEmitter};
use crate::obrain::{Creation, ObrainGraphStore};
use crate::test_helpers::{mock_app_state, server_state_with, test_auth_config_with_root};

const WAIT: Duration = Duration::from_secs(90);
const BURST: usize = 1_500;

struct Pause {
    held: oneshot::Sender<()>,
    resume: mpsc::Receiver<()>,
}

fn ui_thread(
    ui: TcpListener,
    app: axum::Router,
    mut requests: tokio::sync::mpsc::UnboundedReceiver<Pause>,
) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async move {
            let ui = tokio::net::TcpListener::from_std(ui).unwrap();
            let (stop, closed) = oneshot::channel::<()>();
            let serve = crate::listener::serve_until(ui, app, async {
                let _ = closed.await;
            });
            tokio::pin!(serve);
            loop {
                tokio::select! {
                    result = &mut serve => panic!("UI listener ended early: {result:?}"),
                    pause = requests.recv() => {
                        let Some(pause) = pause else { break };
                        // This thread owns every browser socket. Deliberately keep
                        // its runtime out of poll, even if a socket is writable.
                        if pause.held.send(()).is_err() || pause.resume.recv_timeout(WAIT).is_err() {
                            break;
                        }
                    }
                }
            }
            let _ = stop.send(());
            serve.await.unwrap();
        });
}

#[tokio::test]
#[ignore = "requires the Leptos distribution, Playwright and Chromium (upgrade.yml)"]
async fn chromium_recovers_after_real_receiver_lag() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("obrain");
    let store = Arc::new(ObrainGraphStore::open(&path, Creation::Permise).unwrap());
    assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
    let mut services = mock_app_state();
    services.neo4j = store.clone();
    services.meili = Arc::new(store.recherche());

    let ui = TcpListener::bind("127.0.0.1:0").unwrap();
    ui.set_nonblocking(true).unwrap();
    let port = ui.local_addr().unwrap().port();
    let origin = format!("http://127.0.0.1:{port}");
    let writer = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api = format!("http://{}", writer.local_addr().unwrap());
    let password = Uuid::new_v4().to_string();
    let mut auth = test_auth_config_with_root();
    auth.jwt_secret = Uuid::new_v4().to_string();
    auth.frontend_url = Some(origin.clone());
    auth.additional_origins.push(api.clone());
    let account = auth.root_account.as_mut().unwrap();
    let email = "lag-fixture@example.invalid";
    account.email = email.to_owned();
    account.password_hash.clone_from(&password);
    auth.ensure_root_password_hashed().unwrap();
    let mut state = server_state_with(services, None, Some(auth)).await;
    let dist = std::env::var("PO_LAG_DIST").unwrap();
    assert!(std::path::Path::new(&dist)
        .join("next/index.html")
        .is_file());
    let server = Arc::get_mut(&mut state).unwrap();
    server.server_port = port;
    server.serve_frontend = true;
    server.frontend_path = dist;
    let app = crate::api::routes::create_router(state.clone());
    let (freeze, requests) = tokio::sync::mpsc::unbounded_channel::<Pause>();
    let gui = app.clone();
    let browser = std::thread::spawn(move || ui_thread(ui, gui, requests));
    let (stop, closed) = oneshot::channel::<()>();
    let writing = tokio::spawn(crate::listener::serve_until(writer, app, async {
        let _ = closed.await;
    }));

    let mut child = tokio::process::Command::new("node")
        .arg("e2e/server-lag.cjs")
        .env("PO_ISOLATED_OBRAIN", "1")
        .env("PO_LEPTOS_ONLY", "1")
        .env("PO_TEST_URL", origin)
        .env("PO_TEST_WRITER", api)
        .env("PO_TEST_EMAIL", email)
        .env("PO_TEST_PASSWORD", password)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut send = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut counts = Vec::new();
    for wave in 1..=3 {
        // The first acknowledgement also covers Chromium startup and fixture creation.
        let wait = if wave == 1 {
            Duration::from_secs(180)
        } else {
            WAIT
        };
        let request = timeout(wait, lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(request, format!("pause {wave}"));
        let (ack, held) = oneshot::channel();
        let (resume, permit) = mpsc::channel();
        freeze
            .send(Pause {
                held: ack,
                resume: permit,
            })
            .unwrap();
        timeout(WAIT, held).await.unwrap().unwrap();
        let mut witness = state.event_bus.subscribe();
        send.write_all(format!("paused {wave}\n").as_bytes())
            .await
            .unwrap();

        let ready = timeout(WAIT, lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let ids = ready.strip_prefix(&format!("resume {wave} ")).unwrap();
        let expected: BTreeSet<String> = serde_json::from_str(ids).unwrap();
        assert_eq!(expected.len(), 6);
        let mut actual = BTreeSet::new();
        while let Ok(event) = witness.try_recv() {
            if event.entity_type == EntityType::Note {
                actual.insert(event.entity_id);
            }
        }
        assert_eq!(
            actual, expected,
            "the native bus must carry the committed IDs"
        );
        drop(witness);
        // Every remaining notification is unrelated to the two views. There
        // is no later note event from which the clients could infer a change.
        for id in 0..BURST {
            state.event_bus.emit_updated(
                EntityType::Plan,
                &format!("other-{wave}-{id}"),
                json!({}),
                None,
            );
        }
        counts.push(actual.len());
        resume.send(()).unwrap();
        send.write_all(format!("resumed {wave}\n").as_bytes())
            .await
            .unwrap();
    }
    drop(send);
    let last = timeout(WAIT, lines.next_line())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let result: Value = serde_json::from_str(last.strip_prefix("result ").unwrap()).unwrap();
    assert_eq!(result["rounds"].as_array().unwrap().len(), 3);
    assert!(timeout(WAIT, child.wait())
        .await
        .unwrap()
        .unwrap()
        .success());
    drop(freeze);
    stop.send(()).unwrap();
    writing.await.unwrap().unwrap();
    tokio::task::spawn_blocking(move || browser.join().unwrap())
        .await
        .unwrap();
    drop(state);
    store.close().await.unwrap();
    let proof = json!({"burst_per_round": BURST, "note_events": counts, "browser": result});
    if let Some(output) = std::env::var_os("PO_LAG_REPORT") {
        std::fs::write(output, serde_json::to_vec_pretty(&proof).unwrap()).unwrap();
    }
    println!("receiver lag: {proof}");
}
