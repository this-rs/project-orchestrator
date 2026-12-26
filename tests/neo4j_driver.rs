//! What PO's copy of the Neo4j driver corrects (`vendor/neo4rs/PATCH.md`).
//!
//! A query that is dropped before its answer came must not answer the next one. A future is dropped when the
//! browser cuts a request, when a timeout expires, when a task is aborted. `neo4rs 0.8.0` then gave the
//! connection back to the pool with the answer still on its way, and the next query on it read that answer as its
//! own: "no rows" for a node that is there, "done" for a write that the server refused, or nothing at all, for ever.
//!
//! A query that loses a deadlock is run again. The driver says that it does, but the server finds out while it works,
//! when the rows are asked for, and there it gave up: linking a note while the code is analysed was an error 500.
//!
//! No Neo4j here: the server below speaks just enough Bolt to answer late, or to refuse, on purpose.

use neo4rs::{query, ConfigBuilder, Graph};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

const LATE: Duration = Duration::from_millis(200);
const CUT: Duration = Duration::from_millis(50);
const SOON: Duration = Duration::from_secs(5);

/// SUCCESS {}, and the same with the only column of every query, `n`.
const SUCCESS: &[u8] = b"\xB1\x70\xA0";
const COLUMNS: &[u8] = b"\xB1\x70\xA1\x86fields\x91\x81n";
const REFUSED: &[u8] = b"\xB1\x7F\xA2\x84code\x8FNeo.ClientError\x87message\x87refused";
const DEADLOCK: &[u8] =
    b"\xB1\x7F\xA2\x84code\xD0\x2FNeo.TransientError.Transaction.DeadlockDetected\x87message\x84lost";

/// Answers `RETURN 3` with 3. `late` in the text of a query makes it wait before the rows, `later` before it
/// says that it accepts the query, `torn` in the middle of an answer; `refused` makes it fail at the end, as a
/// constraint does, and `deadlock` the first two times.
async fn answer(mut socket: TcpStream) -> std::io::Result<()> {
    socket.set_nodelay(true)?;
    let mut hello = [0; 20];
    socket.read_exact(&mut hello).await?;
    socket.write_all(&[0, 0, 1, 4]).await?;

    let mut asked = String::new();
    let mut deadlocks = 2;
    loop {
        let mut message = Vec::new();
        loop {
            let size = usize::from(socket.read_u16().await?);
            if size == 0 {
                break;
            }
            let from = message.len();
            message.resize(from + size, 0);
            socket.read_exact(&mut message[from..]).await?;
        }
        let (run, rows, discard) = (0x10, 0x3F, 0x2F);
        let kind = message[1];
        if kind == run {
            asked = String::from_utf8_lossy(&message).into_owned();
        }
        if (kind == run && asked.contains("later")) || (kind == rows && asked.contains("late ")) {
            sleep(LATE).await;
        }
        let digit = asked.split("RETURN ").nth(1).map_or(0, |n| n.as_bytes()[0]);
        let record = [0xB1, 0x71, 0x91, digit.wrapping_sub(b'0')];
        let works = kind == rows || kind == discard;
        let loses = works && asked.contains("deadlock") && deadlocks > 0;
        deadlocks -= usize::from(loses);
        let answers: &[&[u8]] = match kind {
            _ if loses => &[DEADLOCK],
            _ if works && asked.contains("refused") => &[REFUSED],
            _ if kind == run => &[COLUMNS],
            _ if kind == rows => &[&record, SUCCESS],
            _ => &[SUCCESS],
        };
        for bytes in answers {
            let framed = [&[0, bytes.len() as u8], *bytes, &[0, 0]].concat();
            let (start, end) = framed.split_at(3);
            socket.write_all(start).await?;
            if asked.contains("torn") {
                sleep(LATE).await;
            }
            socket.write_all(end).await?;
        }
    }
}

/// A client that has one connection for everything.
async fn client() -> Graph {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            tokio::spawn(answer(socket));
        }
    });
    let config = ConfigBuilder::default()
        .uri(format!("bolt://{address}"))
        .user("")
        .password("")
        .max_connections(1)
        .build()
        .unwrap();
    let graph = Graph::connect(config).await.unwrap();
    assert_eq!(read(&graph, "RETURN 1").await, [1]);
    graph
}

async fn read(graph: &Graph, text: &str) -> Vec<i64> {
    let mut rows = graph.execute(query(text)).await.unwrap();
    let mut read = Vec::new();
    while let Some(row) = rows.next().await.unwrap() {
        read.push(row.get("n").unwrap());
    }
    read
}

#[tokio::test]
async fn a_read_never_gets_the_answer_of_a_dropped_one() {
    for dropped in ["RETURN 1 // late ", "RETURN 1 // later", "RETURN 1 // torn"] {
        let graph = client().await;
        assert!(timeout(CUT, read(&graph, dropped)).await.is_err());
        for n in 2..6 {
            let text = format!("RETURN {n}");
            let answered = timeout(SOON, read(&graph, &text)).await;
            assert_eq!(answered, Ok(vec![n]), "{text} after {dropped}");
        }
    }
}

#[tokio::test]
async fn a_refused_write_is_never_told_as_done_after_a_dropped_one() {
    let graph = client().await;
    let dropped = graph.run(query("CREATE (:A) // later"));
    assert!(timeout(CUT, dropped).await.is_err());
    let refused = graph.run(query("CREATE (:B) // refused")).await;
    assert!(refused.is_err(), "the server refused it: {refused:?}");
}

#[tokio::test]
async fn what_loses_a_deadlock_is_run_again() {
    let graph = client().await;
    assert_eq!(read(&graph, "MERGE (:C) RETURN 4 // deadlock").await, [4]);
    let graph = client().await;
    graph.run(query("MERGE (:C) // deadlock")).await.unwrap();
}

#[tokio::test]
async fn what_the_server_refuses_is_told_with_its_code() {
    let graph = client().await;
    for refused in [
        graph
            .execute(query("CREATE (:B) RETURN 1 // refused"))
            .await
            .err(),
        graph.run(query("CREATE (:B) // refused")).await.err(),
    ] {
        let Some(neo4rs::Error::Neo4j(why)) = refused else {
            panic!("{refused:?}");
        };
        assert_eq!((why.code(), why.message()), ("Neo.ClientError", "refused"));
    }
}
