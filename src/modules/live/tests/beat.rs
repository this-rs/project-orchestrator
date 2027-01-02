//! Who holds its socket and answers no ping is cut, on each of the four, and who answers is not.
//!
//! The clients of `tokio-tungstenite` answer the pings by themselves as soon as they are read. The one of these tests is a
//! bare connection: it answers when the test says so, or reads nothing at all. The beat is that of the tests: a ping every
//! 250 ms, waited for 600 ms.

use std::net::SocketAddr;
use std::time::Duration;

use axum::extract::ws::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::Instant;

use super::an_execution;
use super::keepalive::rig;
use crate::modules::live::beat::{BoundedSink, Liveness, BLOCKED_WRITES, LONGEST_WRITE};

const EVERY: Duration = Duration::from_millis(250);
const PATIENCE: Duration = Duration::from_millis(600);

// ── The pings, without a network ───────────────────────────────────────

#[tokio::test(start_paused = true)]
async fn the_unanswered_ping_expires_after_the_timeout_not_before() {
    let mut live = Liveness::new(Duration::from_secs(60));
    let t0 = Instant::now();
    live.ping(t0).unwrap();
    assert!(live.ping(t0 + Duration::from_secs(30)).is_ok());
    let err = live.ping(t0 + Duration::from_secs(60)).unwrap_err();
    assert_eq!(err.waited, Duration::from_secs(60));
    assert_eq!(err.unanswered, 2);
}

#[tokio::test(start_paused = true)]
async fn a_pong_acknowledges_its_ping_and_the_older_ones() {
    let mut live = Liveness::new(Duration::from_secs(60));
    let t0 = Instant::now();
    let p0 = live.ping(t0).unwrap();
    let p1 = live.ping(t0 + Duration::from_secs(30)).unwrap();
    assert_eq!(live.unanswered(), 2);
    assert!(
        live.answered(&p1, t0 + Duration::from_secs(31)),
        "a Pong for the newest acknowledges the older"
    );
    assert_eq!(live.unanswered(), 0);
    assert!(
        !live.answered(&p0, t0 + Duration::from_secs(32)),
        "a second Pong for a gone ping counts for nothing"
    );
    assert!(live.ping(t0 + Duration::from_secs(300)).is_ok());
}

#[tokio::test(start_paused = true)]
async fn malformed_unsolicited_or_future_pongs_acknowledge_nothing() {
    let mut live = Liveness::new(Duration::from_secs(60));
    let t0 = Instant::now();
    live.ping(t0).unwrap();
    assert!(!live.answered(&[], t0));
    assert!(!live.answered(&[0, 1, 2], t0));
    assert!(!live.answered(&99u64.to_be_bytes(), t0));
    assert_eq!(live.unanswered(), 1);
    assert!(live.ping(t0 + Duration::from_secs(60)).is_err());
}

#[tokio::test(start_paused = true)]
async fn answering_only_the_old_ping_leaves_the_new_one_due() {
    let mut live = Liveness::new(Duration::from_secs(60));
    let t0 = Instant::now();
    let p0 = live.ping(t0).unwrap();
    live.ping(t0 + Duration::from_secs(30)).unwrap();
    assert!(live.answered(&p0, t0 + Duration::from_secs(40)));
    // The second one left at +30 s, and has its whole time from the last sign of life on: a client that was blocked for
    // long answers its pings one after the other once it reads them.
    assert!(live.ping(t0 + Duration::from_secs(99)).is_ok());
    let silent = live.ping(t0 + Duration::from_secs(100)).unwrap_err();
    assert_eq!(silent.waited, Duration::from_secs(60));
}

// ── A bare client ──────────────────────────────────────────────────────

struct Raw {
    tcp: TcpStream,
    buf: Vec<u8>,
}

#[derive(Debug)]
enum Frame {
    Ping(Vec<u8>),
    Close,
    Other,
    /// The server has closed the connection.
    Eof,
    /// Nothing came in time, and the connection is still open.
    Quiet,
}

impl Raw {
    async fn connect(addr: SocketAddr, path: &str) -> Raw {
        let tcp = TcpStream::connect(addr).await.unwrap();
        Raw::upgrade(tcp, addr, path).await
    }

    async fn upgrade(tcp: TcpStream, addr: SocketAddr, path: &str) -> Raw {
        Raw::upgrade_with(tcp, addr, path, 600).await
    }

    async fn upgrade_with(mut tcp: TcpStream, addr: SocketAddr, path: &str, pong_ms: u64) -> Raw {
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\
             Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             x-test-ws-ping-ms: 250\r\nx-test-ws-pong-ms: {pong_ms}\r\n\r\n"
        );
        tcp.write_all(req.as_bytes()).await.unwrap();
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            tcp.read_exact(&mut byte).await.unwrap();
            head.push(byte[0]);
        }
        let head = String::from_utf8_lossy(&head).to_string();
        assert!(head.starts_with("HTTP/1.1 101"), "upgrade refused: {head}");
        Raw {
            tcp,
            buf: Vec::new(),
        }
    }

    /// A frame of a client is masked: with a key of zeros, it stays as it is.
    async fn send(&mut self, opcode: u8, payload: &[u8]) {
        let mut f = vec![0x80 | opcode];
        match payload.len() {
            n if n < 126 => f.push(0x80 | n as u8),
            n if n <= 0xFFFF => {
                f.push(0x80 | 126);
                f.extend_from_slice(&(n as u16).to_be_bytes());
            }
            n => {
                f.push(0x80 | 127);
                f.extend_from_slice(&(n as u64).to_be_bytes());
            }
        }
        f.extend_from_slice(&[0, 0, 0, 0]);
        f.extend_from_slice(payload);
        // Bounded: a server that stopped reading must not block the test client.
        let _ = tokio::time::timeout(Duration::from_millis(300), self.tcp.write_all(&f)).await;
    }

    async fn next(&mut self, within: Duration) -> Frame {
        let deadline = Instant::now() + within;
        loop {
            if let Some((frame, used)) = parse(&self.buf) {
                self.buf.drain(..used);
                return frame;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            let mut chunk = [0u8; 4096];
            match tokio::time::timeout(left, self.tcp.read(&mut chunk)).await {
                Err(_) => return Frame::Quiet,
                Ok(Ok(0)) | Ok(Err(_)) => return Frame::Eof,
                Ok(Ok(n)) => self.buf.extend_from_slice(&chunk[..n]),
            }
        }
    }
}

fn parse(buf: &[u8]) -> Option<(Frame, usize)> {
    if buf.len() < 2 {
        return None;
    }
    let opcode = buf[0] & 0x0f;
    let (len, head) = match buf[1] & 0x7f {
        126 if buf.len() >= 4 => (u16::from_be_bytes([buf[2], buf[3]]) as usize, 4),
        127 if buf.len() >= 10 => (
            u64::from_be_bytes(buf[2..10].try_into().unwrap()) as usize,
            10,
        ),
        126 | 127 => return None,
        n => (n as usize, 2),
    };
    if buf.len() < head + len {
        return None;
    }
    let payload = buf[head..head + len].to_vec();
    let frame = match opcode {
        0x9 => Frame::Ping(payload),
        0x8 => Frame::Close,
        _ => Frame::Other,
    };
    Some((frame, head + len))
}

#[derive(Clone, Copy, Debug)]
enum Socket {
    Events,
    Activity,
    Run,
    Chat,
}

async fn open(which: Socket) -> Raw {
    let rig = rig(false).await;
    let mut raw = Raw::connect(rig.addr, &path_for(which, &rig.sid, rig.run)).await;
    raw.send(0x1, b"ready").await;
    raw
}

/// Reads until the server closes: how many pings were seen, and how long after `since`. Fails when it has not by `limit`.
async fn until_closed(raw: &mut Raw, since: Instant, limit: Duration) -> (usize, Duration) {
    let mut pings = 0;
    loop {
        match raw.next(limit.saturating_sub(since.elapsed())).await {
            Frame::Ping(_) => pings += 1,
            Frame::Close | Frame::Eof => {
                // It then lets go of the connection too.
                let mut tail = raw.next(Duration::from_secs(3)).await;
                while matches!(tail, Frame::Other | Frame::Ping(_) | Frame::Close) {
                    tail = raw.next(Duration::from_secs(3)).await;
                }
                assert!(
                    matches!(tail, Frame::Eof),
                    "TCP still open after Close: {tail:?}"
                );
                return (pings, since.elapsed());
            }
            Frame::Other => {}
            Frame::Quiet => panic!("the server never closed a silent peer (after {pings} pings)"),
        }
    }
}

/// Who reads the pings and never answers is cut: not before its time, nor long after.
async fn silent_peer_is_closed(which: Socket) {
    let mut raw = open(which).await;
    let start = Instant::now();
    let (pings, at) = until_closed(&mut raw, start, PATIENCE * 5).await;
    assert!(pings >= 2, "{which:?}: only {pings} pings before the close");
    assert!(
        at >= PATIENCE,
        "{which:?}: closed after {at:?}, before the timeout {PATIENCE:?}"
    );
    assert!(
        at <= PATIENCE + EVERY * 3,
        "{which:?}: closed after {at:?}, far after the timeout"
    );
}

/// Who answers stays, well after the time of the first ping.
async fn answering_peer_stays_open(which: Socket) {
    let mut raw = open(which).await;
    let start = Instant::now();
    let mut answered = 0;
    while start.elapsed() < PATIENCE * 5 {
        match raw.next(EVERY * 4).await {
            Frame::Ping(p) => {
                raw.send(0xA, &p).await;
                answered += 1;
            }
            Frame::Close | Frame::Eof => panic!("{which:?}: closed a peer that answers"),
            Frame::Other | Frame::Quiet => {}
        }
    }
    assert!(
        answered as u128 >= (PATIENCE.as_millis() * 5 / EVERY.as_millis()) / 2,
        "{which:?}: only {answered} pings seen, the heartbeat did not run"
    );
}

/// Neither what is said besides nor an answer that is empty, made up or that came already gives more time.
async fn noise_does_not_extend(which: Socket) {
    let mut raw = open(which).await;
    let start = Instant::now();
    let mut first: Option<Vec<u8>> = None;
    let mut noise = tokio::time::interval(Duration::from_millis(50));
    let limit = PATIENCE * 5;
    let pings = loop {
        tokio::select! {
            f = raw.next(Duration::from_millis(40)) => match f {
                // The first one is answered, once.
                Frame::Ping(p) if first.is_none() => {
                    raw.send(0xA, &p).await;
                    first = Some(p);
                }
                Frame::Close | Frame::Eof => break start.elapsed(),
                _ => {}
            },
            _ = noise.tick() => {
                raw.send(0x1, b"{\"type\":\"noise\"}").await; // what a client says
                raw.send(0xA, b"").await;                       // an empty answer
                raw.send(0xA, &777u64.to_be_bytes()).await;     // to a ping that never left
                if let Some(p) = &first {
                    raw.send(0xA, p).await;                     // that came already
                }
            }
        }
        assert!(
            start.elapsed() < limit,
            "{which:?}: noise kept the peer alive"
        );
    };
    // The first one was answered, at 250 ms. The one of 500 ms never is: its time ends at 1100 ms, which the next beat sees.
    assert!(pings >= PATIENCE, "{which:?}: closed too early ({pings:?})");
    assert!(
        pings <= EVERY * 2 + PATIENCE + EVERY * 3,
        "{which:?}: noise extended the deadline ({pings:?})"
    );
}

macro_rules! per_socket {
    ($($name:ident => $f:ident($s:expr);)*) => {
        $(#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn $name() { $f($s).await }) *
    };
}

per_socket! {
    events_silent_peer_is_closed => silent_peer_is_closed(Socket::Events);
    activity_silent_peer_is_closed => silent_peer_is_closed(Socket::Activity);
    run_silent_peer_is_closed => silent_peer_is_closed(Socket::Run);
    chat_silent_peer_is_closed => silent_peer_is_closed(Socket::Chat);
    events_answering_peer_stays_open => answering_peer_stays_open(Socket::Events);
    activity_answering_peer_stays_open => answering_peer_stays_open(Socket::Activity);
    run_answering_peer_stays_open => answering_peer_stays_open(Socket::Run);
    chat_answering_peer_stays_open => answering_peer_stays_open(Socket::Chat);
    events_noise_does_not_extend => noise_does_not_extend(Socket::Events);
    activity_noise_does_not_extend => noise_does_not_extend(Socket::Activity);
    run_noise_does_not_extend => noise_does_not_extend(Socket::Run);
    chat_noise_does_not_extend => noise_does_not_extend(Socket::Chat);
}

// ── A client that stops reading ────────────────────────────────────────
//
// It reads nothing more, with a small buffer, while the server writes enough to fill what is between them: the write blocks,
// and without an end of its own nothing would look at the pings again. What is looked at is on the side of the server: the
// descriptor of this process whose peer is the client has to go.

use std::sync::Arc;

use crate::chat::manager::{test_support, ChatManager};
use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
use crate::neo4j::traits::ChatStore;
use crate::test_helpers::{mock_app_state_with_graph, test_chat_session};

struct Full {
    addr: SocketAddr,
    sid: String,
    run: uuid::Uuid,
    manager: Arc<ChatManager>,
    bus: Arc<crate::events::HybridEmitter>,
}

async fn full_rig() -> Full {
    let graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
    let session = test_chat_session(None);
    graph.create_chat_session(&session).await.unwrap();
    let run = an_execution(&graph, None).await;
    let app_state = mock_app_state_with_graph(graph.clone());
    let manager = Arc::new(ChatManager::new_without_memory(
        graph.clone(),
        app_state.meili.clone(),
        test_support::chat_config(),
    ));
    let sid = session.id.to_string();
    let client = nexus_claude::InteractiveClient::new(nexus_claude::ClaudeCodeOptions {
        model: Some("test".into()),
        cli_path: Some("/nonexistent/claude".into()),
        ..Default::default()
    })
    .unwrap();
    test_support::insert_session_with_client(&manager, &sid, client, false, &[]).await;
    let state = crate::test_helpers::server_state_with_chat(manager.clone(), graph).await;
    let bus = state.event_bus.clone();
    let app = crate::api::routes::create_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Full {
        addr,
        sid,
        run,
        manager,
        bus,
    }
}

/// Whether this process still has the socket that it accepted from this client.
fn server_side_socket_exists(client_local: SocketAddr) -> bool {
    use std::os::fd::FromRawFd;
    let Ok(dir) = std::fs::read_dir("/dev/fd") else {
        panic!("/dev/fd unreadable: cannot observe descriptors");
    };
    for entry in dir.flatten() {
        let Some(fd) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<i32>().ok())
        else {
            continue;
        };
        // SAFETY: never dropped (ManuallyDrop): the descriptor stays owned by its real owner.
        let sock = std::mem::ManuallyDrop::new(unsafe { std::net::TcpStream::from_raw_fd(fd) });
        if sock.peer_addr().ok() == Some(client_local) {
            return true;
        }
    }
    false
}

fn big() -> String {
    "x".repeat(128 * 1024)
}

fn crud(entity_type: EntityType, payload: serde_json::Value) -> CrudEvent {
    CrudEvent {
        entity_type,
        action: CrudAction::Updated,
        entity_id: big(),
        related: None,
        payload,
        timestamp: "2026-01-01T00:00:00Z".to_string(),
        project_id: None,
    }
}

/// One big application message for `which`, produced server-side.
async fn emit_one(which: Socket, rig: &Full) {
    match which {
        Socket::Events | Socket::Activity => rig
            .bus
            .emit(crud(EntityType::Project, serde_json::json!({ "p": big() }))),
        Socket::Run => {
            let ev = crate::runner::RunnerEvent::PlanStarted {
                run_id: rig.run,
                plan_id: uuid::Uuid::new_v4(),
                plan_title: big(),
                total_tasks: 1,
                total_waves: 1,
                prediction: None,
            };
            rig.bus
                .emit(crud(EntityType::Runner, serde_json::to_value(&ev).unwrap()))
        }
        Socket::Chat => {
            rig.manager
                .emit_on_session(
                    &rig.sid,
                    crate::chat::ChatEvent::UserMessage { content: big() },
                )
                .await
        }
    }
}

fn path_for(which: Socket, session: &str, run: uuid::Uuid) -> String {
    match which {
        Socket::Events => "/ws/events".to_string(),
        Socket::Activity => "/ws/activity".to_string(),
        Socket::Run => format!("/ws/run/{run}"),
        Socket::Chat => format!("/ws/chat/{session}?last_event=999999999999999"),
    }
}

/// Tests that block a server write (the stall tests, the error-path test, the race
/// tests) run one at a time: the race tests detect "the server is blocked" through
/// the process-wide [`BLOCKED_WRITES`] counter (one count per socket, the first time
/// its write goes pending), which only means something if no other test blocks a
/// write meanwhile. Only tests that FILL a socket buffer can raise it; the other
/// tests that open real WebSockets send a few bytes.
static BLOCKING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// A Pong that is READY while the loop is blocked in a long write must not lose
/// the race against the (overdue) Ping tick once the loop is free again.
///
/// Six clients connect to one server and read up to their first Ping. The server is
/// then asked for a lot of data while they read NOTHING; the test waits until the
/// server REPORTS that all six writes are blocked (the `BLOCKED_WRITES` counter
/// of `BoundedSink`: a measured precondition, not a sleep), and only then do the
/// clients answer their Ping. The Pongs sit unread in the server's socket for
/// 1.5 Pong deadlines; when the clients start reading, the loop frees up with BOTH
/// the overdue tick and the Pong ready. Without `biased` + reading first, the
/// select! picks the tick and closes a live connection.
async fn pong_race(which: Socket) {
    use std::sync::atomic::Ordering::SeqCst;
    const N: usize = 6;
    let _g = BLOCKING.lock().await;
    // A looser Pong deadline than the other tests: the point is the ORDER in which
    // a ready Pong and an overdue tick are served, not machine speed.
    let race_pong = Duration::from_millis(2500);
    let rig = full_rig().await;
    let mut raws = Vec::new();
    let mut firsts = Vec::new();
    for _ in 0..N {
        let sock = tokio::net::TcpSocket::new_v4().unwrap();
        sock.set_recv_buffer_size(4096).unwrap();
        let tcp = sock.connect(rig.addr).await.unwrap();
        let mut raw =
            Raw::upgrade_with(tcp, rig.addr, &path_for(which, &rig.sid, rig.run), 2500).await;
        raw.send(0x1, b"ready").await;
        let first = loop {
            match raw.next(Duration::from_secs(3)).await {
                Frame::Ping(p) => break p,
                Frame::Close | Frame::Eof | Frame::Quiet => panic!("{which:?}: no first Ping"),
                Frame::Other => {}
            }
        };
        raws.push(raw);
        firsts.push(first);
    }
    // Make every server write block; the clients read nothing.
    let before = BLOCKED_WRITES.load(SeqCst);
    for _ in 0..60 {
        emit_one(which, &rig).await;
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while BLOCKED_WRITES.load(SeqCst) < before + N as u64 {
        assert!(
            Instant::now() < deadline,
            "{which:?}: precondition not met, the server never reported {N} blocked writes \
             (saw {})",
            BLOCKED_WRITES.load(SeqCst) - before
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // The server IS blocked: answer now, still without reading.
    for (raw, first) in raws.iter_mut().zip(&firsts) {
        raw.send(0xA, first).await;
    }
    tokio::time::sleep(race_pong * 3 / 2).await;
    // Then behave: read everything, answer every Ping, for several periods.
    let results =
        futures::future::join_all(raws.iter_mut().map(|raw| async move {
            let until = Instant::now() + race_pong * 3;
            let mut pings = 0;
            while Instant::now() < until {
                match raw.next(EVERY * 4).await {
                    Frame::Ping(p) => {
                        pings += 1;
                        raw.send(0xA, &p).await;
                    }
                    Frame::Close | Frame::Eof => return Err(
                        "a live connection was closed (the Pong lost the race against the tick)"
                            .to_string(),
                    ),
                    Frame::Other | Frame::Quiet => {}
                }
            }
            if pings < 2 {
                return Err(format!("heartbeat did not resume ({pings} pings)"));
            }
            Ok(())
        }))
        .await;
    let failures: Vec<_> = results.into_iter().filter_map(|r| r.err()).collect();
    assert!(
        failures.is_empty(),
        "{which:?}: {} of {N} connections failed: {failures:?}",
        failures.len()
    );
}

macro_rules! race_tests {
    ($($name:ident => $s:expr;)*) => {
        $(#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn $name() { pong_race($s).await }) *
    };
}

race_tests! {
    events_pong_in_flight_is_not_lost_to_the_tick => Socket::Events;
    activity_pong_in_flight_is_not_lost_to_the_tick => Socket::Activity;
    run_pong_in_flight_is_not_lost_to_the_tick => Socket::Run;
    chat_pong_in_flight_is_not_lost_to_the_tick => Socket::Chat;
}

async fn stalled_reader_is_dropped(which: Socket) {
    let _g = BLOCKING.lock().await;
    let rig = full_rig().await;
    let path = path_for(which, &rig.sid, rig.run);
    // A tiny receive buffer, set BEFORE connecting so the window stays small.
    let sock = tokio::net::TcpSocket::new_v4().unwrap();
    sock.set_recv_buffer_size(4096).unwrap();
    let tcp = sock.connect(rig.addr).await.unwrap();
    let client_local = tcp.local_addr().unwrap();
    let mut raw = Raw::upgrade(tcp, rig.addr, &path).await;
    raw.send(0x1, b"ready").await;
    // The handler subscribes after the upgrade (and `ready`): let it get there.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        server_side_socket_exists(client_local),
        "{which:?}: no server-side socket"
    );

    // The server produces far more than the socket buffers hold; the client reads NOTHING.
    for _ in 0..200 {
        emit_one(which, &rig).await;
        tokio::task::yield_now().await;
    }

    // Bounded: the stalled write fails after its limit, the handler leaves
    // its loop, the socket is dropped. Nothing else (no Pong, no read) helps it.
    // The messages are up to ~256 KiB (activity: id + payload): the limit plus
    // ~32 s at the 8 KiB/s minimum rate. A wide margin: the point is `bounded`, not speed.
    let deadline = Instant::now() + PATIENCE * 6 + Duration::from_secs(75);
    while server_side_socket_exists(client_local) {
        assert!(
            Instant::now() < deadline,
            "{which:?}: the server still holds the socket of a client that stopped reading"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    drop(raw);
}

macro_rules! stall_tests {
    ($($name:ident => $s:expr;)*) => {
        $(#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn $name() { stalled_reader_is_dropped($s).await }) *
    };
}

stall_tests! {
    events_stalled_reader_is_dropped => Socket::Events;
    activity_stalled_reader_is_dropped => Socket::Activity;
    run_stalled_reader_is_dropped => Socket::Run;
    chat_stalled_reader_is_dropped => Socket::Chat;
}

/// A write that blocks fails in time.
#[tokio::test(start_paused = true)]
async fn a_blocked_sink_fails_after_its_limit() {
    use futures::SinkExt;
    // A sink that never becomes ready: `Poll::Pending` forever.
    struct Never;
    impl futures::Sink<Message> for Never {
        type Error = axum::Error;
        fn poll_ready(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Result<(), Self::Error>> {
            std::task::Poll::Pending
        }
        fn start_send(self: std::pin::Pin<&mut Self>, _: Message) -> Result<(), Self::Error> {
            Ok(())
        }
        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Result<(), Self::Error>> {
            std::task::Poll::Pending
        }
        fn poll_close(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Result<(), Self::Error>> {
            std::task::Poll::Pending
        }
    }
    let mut sink = BoundedSink::within(Never, Duration::from_secs(5));
    let t0 = Instant::now();
    let r = sink.send(Message::Text("x".into())).await;
    assert!(r.is_err());
    assert_eq!(t0.elapsed(), Duration::from_secs(5));
}

/// A client that sends what cannot be read, and does not read the long refusals: it is let go of as well.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chat_error_reply_path_with_a_client_that_stopped_reading_is_dropped() {
    let _g = BLOCKING.lock().await;
    let rig = full_rig().await;
    let sock = tokio::net::TcpSocket::new_v4().unwrap();
    sock.set_recv_buffer_size(4096).unwrap();
    let tcp = sock.connect(rig.addr).await.unwrap();
    let client_local = tcp.local_addr().unwrap();
    let mut raw = Raw::upgrade(
        tcp,
        rig.addr,
        &format!("/ws/chat/{}?last_event=999999999999999", rig.sid),
    )
    .await;
    raw.send(0x1, b"ready").await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(server_side_socket_exists(client_local));
    let bad = format!("{{\"type\":\"{}\"}}", "v".repeat(60_000));
    for _ in 0..120 {
        raw.send(0x1, bad.as_bytes()).await;
    }
    let deadline = Instant::now() + PATIENCE * 8 + Duration::from_secs(30);
    while server_side_socket_exists(client_local) {
        assert!(
            Instant::now() < deadline,
            "the chat handler kept the socket of a client that stopped reading (error path)"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    drop(raw);
}

/// A sink whose flush takes `delay` (it advances, slowly) after each message.
struct SlowFlush {
    delay: Duration,
    sleep: Option<std::pin::Pin<Box<tokio::time::Sleep>>>,
}

impl futures::Sink<Message> for SlowFlush {
    type Error = axum::Error;
    fn poll_ready(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }
    fn start_send(mut self: std::pin::Pin<&mut Self>, _: Message) -> Result<(), Self::Error> {
        let d = self.delay;
        self.sleep = Some(Box::pin(tokio::time::sleep(d)));
        Ok(())
    }
    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        use std::future::Future;
        let this = self.get_mut();
        if let Some(sleep) = this.sleep.as_mut() {
            if sleep.as_mut().poll(cx).is_pending() {
                return std::task::Poll::Pending;
            }
        }
        this.sleep = None;
        std::task::Poll::Ready(Ok(()))
    }
    fn poll_close(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }
}

/// A multi-megabyte message to a slow client that IS advancing (a mobile link)
/// is not cut: the allowed time grows with the message (8 KiB/s minimum rate).
/// A client slower than that, or stopped, is. Red with a flat 60 s total bound.
#[tokio::test(start_paused = true)]
async fn a_big_message_to_a_slow_but_advancing_client_is_not_cut() {
    use futures::SinkExt;
    let big = Message::Text("x".repeat(1_000_000).into()); // 122 s extra at 8 KiB/s
    let mut ok = BoundedSink::within(
        SlowFlush {
            delay: Duration::from_secs(100),
            sleep: None,
        },
        Duration::from_secs(5),
    );
    let t0 = Instant::now();
    ok.send(big.clone())
        .await
        .expect("a slow client that advances must not be cut");
    assert_eq!(t0.elapsed(), Duration::from_secs(100));

    let mut stuck = BoundedSink::within(
        SlowFlush {
            delay: Duration::from_secs(500),
            sleep: None,
        },
        Duration::from_secs(5),
    );
    let t0 = Instant::now();
    assert!(stuck.send(big).await.is_err());
    assert_eq!(t0.elapsed(), Duration::from_secs(5 + 122));
}

/// A client blocked on a huge message is cut at the ABSOLUTE ceiling, not after
/// the proportional time (20 MiB would be 2560 s extra): red without the ceiling.
#[tokio::test(start_paused = true)]
async fn a_client_blocked_on_a_huge_message_is_cut_at_the_absolute_ceiling() {
    use futures::SinkExt;
    let huge = Message::Text("x".repeat(20 * 1024 * 1024).into());
    let mut stuck = BoundedSink::within(
        SlowFlush {
            delay: Duration::from_secs(1_000_000),
            sleep: None,
        },
        Duration::from_secs(5),
    );
    let t0 = Instant::now();
    assert!(stuck.send(huge).await.is_err());
    assert_eq!(t0.elapsed(), LONGEST_WRITE);
}

/// A socket whose write blocks, frees and blocks again counts ONCE in
/// `BLOCKED_WRITES`: otherwise the race tests could see "6 blocked" with 5 sockets.
/// Red if every blocking episode counts.
#[tokio::test(start_paused = true)]
async fn a_socket_that_blocks_again_is_counted_once() {
    use futures::SinkExt;
    use std::sync::atomic::Ordering::SeqCst;
    let _g = BLOCKING.lock().await; // no other test may raise the counter meanwhile
    let before = BLOCKED_WRITES.load(SeqCst);
    // Each write takes 400 ms (it goes pending, then completes): three episodes.
    let mut sink = BoundedSink::new(SlowFlush {
        delay: Duration::from_millis(400),
        sleep: None,
    });
    for _ in 0..3 {
        sink.send(Message::Text("x".into())).await.unwrap();
    }
    assert!(sink.has_counted());
    assert_eq!(
        BLOCKED_WRITES.load(SeqCst) - before,
        1,
        "one count per socket"
    );
}
