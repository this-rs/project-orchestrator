//! Real-binary proof of the desktop native mode (no HTTP listener).
//!
//! The packaged `mcp_server` binary is spawned for real and driven over its
//! stdin/stdout (MCP JSON-RPC). In native mode it is a RELAY: the engine, here
//! an in-process [`ChannelServer`] running the real `McpServer`/`ToolHandler`
//! over the private socket, interprets the tools and reaches its router.
//!
//! Covered end to end: identity (a read tool reaches an authenticated handler as
//! the session), ReadOnly (a write is refused before dispatch), revocation (a
//! revoked capability is refused at handshake), and no HTTP listener (the call
//! succeeds with `PO_SERVER_URL` unset, so only the channel path ran).
#![cfg(unix)]

use axum::extract::Request;
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use project_orchestrator::auth::tool_profile::ToolProfile;
use project_orchestrator::mcp::channel::{bind, prepare_endpoint, ChannelCaps, ChannelServer};
use serde_json::Value;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

/// A public router fixture: `GET /api/projects` behind a bearer check. This is
/// the identity gate the real `RouterClient` dispatch hits (the production
/// `require_auth` plays the same role; this keeps the fixture free of cfg(test)
/// internals the pilot owns).
fn build_router(expected_token: String) -> Router {
    let check = move |req: Request, next: Next| {
        let expected = expected_token.clone();
        async move {
            let ok = req
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "))
                .map(|t| t == expected)
                .unwrap_or(false);
            if ok {
                next.run(req).await
            } else {
                StatusCode::UNAUTHORIZED.into_response()
            }
        }
    };
    Router::new()
        .route(
            "/api/projects",
            get(|| async { Json(serde_json::json!({ "total": 0, "items": [] })) }),
        )
        .layer(middleware::from_fn(check))
}

/// Start an in-process engine serving `profile` for `capability`, with a shared
/// revocation switch.
async fn spawn_engine(profile: ToolProfile) -> (PathBuf, String, Arc<AtomicBool>) {
    let dir = tempfile::tempdir().unwrap();
    let keep = dir.path().to_path_buf();
    std::mem::forget(dir); // keep the 0700 dir alive for the test
    let sock = prepare_endpoint(&keep).unwrap();
    let listener = bind(&sock).unwrap();
    let capability = format!("cap-{}", uuid::Uuid::new_v4());
    let revoked = Arc::new(AtomicBool::new(false));

    let tok = capability.clone();
    let rev = revoked.clone();
    let carrier = capability.clone();
    let validator = move |t: &str| {
        if rev.load(Ordering::SeqCst) {
            None
        } else if t == tok {
            Some(ChannelCaps {
                tool_profile: profile,
                session_id: Some(carrier.clone()),
                auth_token: Some(carrier.clone()),
                vault_token: None,
            })
        } else {
            None
        }
    };
    let server = ChannelServer::new(build_router(capability.clone()), validator);
    tokio::spawn(async move {
        let _ = server.serve(listener).await;
    });
    (sock, capability, revoked)
}

fn spawn_binary(sock: &std::path::Path, token: &str) -> tokio::process::Child {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_mcp_server"))
        .env("PO_MCP_CHANNEL", sock)
        .env("PO_AUTH_TOKEN", token)
        .env_remove("PO_SERVER_URL")
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mcp_server")
}

async fn mcp<R, W>(r: &mut R, w: &mut W, msg: &str) -> Value
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    w.write_all(msg.as_bytes()).await.unwrap();
    w.write_all(b"\n").await.unwrap();
    w.flush().await.unwrap();
    let mut line = String::new();
    tokio::time::timeout(std::time::Duration::from_secs(10), r.read_line(&mut line))
        .await
        .expect("mcp response within 10s")
        .expect("read line");
    serde_json::from_str(&line).expect("json-rpc response")
}

const INIT: &str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#;

async fn require_successful_exit(child: &mut tokio::process::Child) {
    let status = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
        .await
        .expect("the MCP server must exit when stdin closes")
        .expect("wait for MCP server");
    assert!(status.success(), "MCP server exited with {status:?}");
}

#[tokio::test]
async fn identity_read_tool_reaches_the_engine_over_the_channel() {
    let (sock, cap, _rev) = spawn_engine(ToolProfile::Full).await;
    let mut child = spawn_binary(&sock, &cap);
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut inp = child.stdin.take().unwrap();

    let init = mcp(&mut out, &mut inp, INIT).await;
    assert_eq!(init["result"]["serverInfo"]["name"], "project-orchestrator");

    // A real read tool call goes stdout -> relay -> socket -> engine McpServer ->
    // ToolHandler -> RouterClient -> the authenticated router fixture. No HTTP.
    let got = mcp(&mut out, &mut inp, r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project","arguments":{"action":"list"}}}"#).await;
    let text = got["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.contains("\"total\"") || text.contains("items"),
        "read reached the authenticated engine handler: {text}"
    );
    drop(inp);
    require_successful_exit(&mut child).await;
}

#[tokio::test]
async fn standalone_stdio_answers_and_closes_cleanly_without_a_backend_call() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_mcp_server"))
        .current_dir(dir.path())
        .env_remove("PO_MCP_CHANNEL")
        .env_remove("PO_MCP_TRANSPORT")
        .env_remove("PO_TOOL_PROFILE")
        .env_remove("PO_VAULT_TOKEN")
        .env_remove("PO_AUTH_TOKEN")
        .env_remove("PO_JWT_SECRET")
        .env("PO_SERVER_URL", "http://127.0.0.1:1")
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn standalone MCP server");
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    input.write_all(b"\n").await.unwrap();
    let init = mcp(&mut output, &mut input, INIT).await;
    assert_eq!(init["result"]["serverInfo"]["name"], "project-orchestrator");
    input
        .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
        .await
        .unwrap();
    let ping = mcp(
        &mut output,
        &mut input,
        r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
    )
    .await;
    assert_eq!(ping["id"], 2);
    assert_eq!(ping["result"], serde_json::json!({}));
    let unavailable = mcp(&mut output, &mut input, r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"vault","arguments":{"action":"list_available"}}}"#).await;
    assert_eq!(unavailable["result"]["isError"], true);
    let text = unavailable["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(text.contains("No vault access here"));
    drop(input);
    require_successful_exit(&mut child).await;
}

#[tokio::test]
async fn readonly_capability_refuses_a_write() {
    let (sock, cap, _rev) = spawn_engine(ToolProfile::ReadOnly).await;
    let mut child = spawn_binary(&sock, &cap);
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut inp = child.stdin.take().unwrap();

    let _ = mcp(&mut out, &mut inp, INIT).await;
    let refused = mcp(&mut out, &mut inp, r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project","arguments":{"action":"create","name":"x"}}}"#).await;
    let text = refused["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(
        text.contains("tool_not_in_profile"),
        "read-only must refuse a write: {text}"
    );
}

#[tokio::test]
async fn revoked_capability_is_refused_at_handshake() {
    let (sock, cap, revoked) = spawn_engine(ToolProfile::Full).await;
    // Revoke BEFORE the binary connects: the engine refuses the handshake, closes.
    revoked.store(true, Ordering::SeqCst);
    let mut child = spawn_binary(&sock, &cap);
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let _stdin = child.stdin.take().unwrap();
    let mut line = String::new();
    let n = tokio::time::timeout(std::time::Duration::from_secs(10), out.read_line(&mut line))
        .await
        .expect("revocation must close stdout even with stdin open")
        .expect("read sidecar stdout");
    tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
        .await
        .expect("sidecar must exit even with stdin open")
        .expect("wait for sidecar to exit");
    assert_eq!(
        n, 0,
        "a revoked capability must close the channel, got {line:?}"
    );
}

#[tokio::test]
async fn native_mode_binds_no_http_listener() {
    let (sock, cap, _rev) = spawn_engine(ToolProfile::Full).await;
    let mut child = spawn_binary(&sock, &cap);
    let pid = child.id();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut inp = child.stdin.take().unwrap();
    // A successful native call proves the channel path (PO_SERVER_URL is unset,
    // so the HTTP branch cannot be the one that answered).
    let _ = mcp(&mut out, &mut inp, INIT).await;
    if let Some(pid) = pid {
        // Best effort: if lsof exists, assert no TCP LISTEN socket on the child.
        let lsof = std::process::Command::new("lsof")
            .args(["-nP", "-a", "-p", &pid.to_string(), "-iTCP", "-sTCP:LISTEN"])
            .output();
        if let Ok(o) = lsof {
            let s = String::from_utf8_lossy(&o.stdout);
            let listening = s.lines().skip(1).any(|l| l.contains("LISTEN"));
            assert!(!listening, "native mcp_server must not listen on TCP: {s}");
        }
    }
}

/// Native mode is mandatory and never falls back to HTTP: with `PO_MCP_CHANNEL`
/// pointing at a socket that does not exist and `PO_SERVER_URL` a live decoy, the
/// binary must fail on the native connect and NEVER reach the decoy.
#[tokio::test]
async fn native_endpoint_unavailable_never_falls_back_to_a_decoy_http_url() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let decoy = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let decoy_addr = decoy.local_addr().unwrap();
    let connections = Arc::new(AtomicUsize::new(0));
    let seen = connections.clone();
    tokio::spawn(async move {
        while decoy.accept().await.is_ok() {
            seen.fetch_add(1, Ordering::SeqCst);
        }
    });

    let missing = std::env::temp_dir().join(format!("po-absent-{}.sock", uuid::Uuid::new_v4()));
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_mcp_server"))
        .env("PO_MCP_CHANNEL", &missing)
        .env("PO_SERVER_URL", format!("http://{decoy_addr}"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mcp_server");

    let status = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
        .await
        .expect("binary must exit on an unavailable native endpoint")
        .expect("wait child");
    assert!(
        !status.success(),
        "the relay must fail (not answer) on a missing endpoint"
    );
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert_eq!(
        connections.load(Ordering::SeqCst),
        0,
        "native mode must never fall back to the decoy HTTP URL"
    );
}

/// No endpoint at all: the binary must fail promptly (bail), never idle. Run from
/// a temp dir so no stray .env is picked up.
#[tokio::test]
async fn no_endpoint_at_all_errors_and_never_idles() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_mcp_server"))
        .current_dir(dir.path())
        .env_remove("PO_MCP_CHANNEL")
        .env_remove("PO_MCP_TRANSPORT")
        .env_remove("PO_SERVER_URL")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mcp_server");
    let status = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
        .await
        .expect("no-endpoint must exit promptly")
        .expect("wait child");
    assert!(
        !status.success(),
        "no endpoint at all must fail, got {status:?}"
    );
}

/// `PO_MCP_TRANSPORT=native` with no channel endpoint and a live decoy
/// `PO_SERVER_URL`: the marker forces native, so the binary exits and NEVER
/// reaches the decoy.
#[tokio::test]
async fn native_marker_without_channel_never_uses_a_decoy_http_url() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let decoy = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let decoy_addr = decoy.local_addr().unwrap();
    let connections = Arc::new(AtomicUsize::new(0));
    let seen = connections.clone();
    tokio::spawn(async move {
        while decoy.accept().await.is_ok() {
            seen.fetch_add(1, Ordering::SeqCst);
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_mcp_server"))
        .current_dir(dir.path())
        .env("PO_MCP_TRANSPORT", "native")
        .env_remove("PO_MCP_CHANNEL")
        .env("PO_SERVER_URL", format!("http://{decoy_addr}"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mcp_server");
    let status = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
        .await
        .expect("binary must exit (native, no channel)")
        .expect("wait child");
    assert!(
        !status.success(),
        "PO_MCP_TRANSPORT=native without a channel must fail, got {status:?}"
    );
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert_eq!(
        connections.load(Ordering::SeqCst),
        0,
        "the native marker must never fall back to the decoy HTTP URL"
    );
}
