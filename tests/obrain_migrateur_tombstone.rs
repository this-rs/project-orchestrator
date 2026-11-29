//! D02b — `Tombstone.issued_at` through the REAL path: a throwaway Neo4j → the
//! migrator (`Neo4jToObrain::copy`) → the base reopened by PO.
//!
//! ISOLATION. Every test starts ITS OWN Neo4j container and removes it at the end
//! (`Throwaway`): a fresh instance, `127.0.0.1` on a DYNAMIC host port picked by
//! Docker (`-p 127.0.0.1::7687`), labelled with a random token this test then reads
//! back from `docker inspect`. Nothing here wipes, purges or reuses anything:
//! there is no deletion statement of any kind in this file. Before ANY write — and before
//! `Neo4jClient::new`, whose `init_schema` writes too — the instance is proved
//! EMPTY (no node, no relationship, no constraint); if it is not, the test panics
//! having written nothing. The ports 7687, 17687, 27688 and 27689 (PO's live base,
//! the harness, the frozen G6 copy…) are refused outright and no existing container
//! is ever addressed: only the one this test created, by its own name.
//!
//! Needs Docker and the image below; `#[ignore]`d so a plain `cargo test` never
//! looks for either:
//!
//! ```text
//! cargo test --features obrain-backend --test obrain_migrateur_tombstone -- --ignored --test-threads=1
//! ```

#![cfg(feature = "obrain-backend")]

use chrono::{DateTime, Utc};
use ed25519_dalek::SigningKey;
use neo4rs::{query, ConfigBuilder, Graph};
use project_orchestrator::neo4j::client::Neo4jClient;
use project_orchestrator::neo4j::traits::SharingStore;
use project_orchestrator::sharing::tombstone::sign_tombstone_with_key;
use project_orchestrator::storage::migrate::{Migrator, DONE_MARKER};
use project_orchestrator::storage::migrator::Neo4jToObrain;
use std::process::Command;

const IMAGE: &str = "neo4j:5.26.20-community";
/// Never addressed, whatever the test: PO's live base, the harness, the frozen G6
/// copy and its neighbour.
const FORBIDDEN_PORTS: [u16; 4] = [7687, 17687, 27688, 27689];

/// `bolt://127.0.0.1:<port>` with a port that is not one of the forbidden ones.
fn check_instance(uri: &str) -> Result<u16, String> {
    let rest = uri
        .strip_prefix("bolt://127.0.0.1:")
        .ok_or_else(|| format!("{uri}: only bolt://127.0.0.1:<port> is accepted"))?;
    let port: u16 = rest
        .parse()
        .map_err(|_| format!("{uri}: unreadable port"))?;
    if FORBIDDEN_PORTS.contains(&port) {
        return Err(format!("{uri}: port {port} is one of {FORBIDDEN_PORTS:?}"));
    }
    Ok(port)
}

#[test]
fn the_instance_guard_refuses_every_known_base_and_any_non_loopback_address() {
    assert_eq!(check_instance("bolt://127.0.0.1:49153"), Ok(49153));
    for refused in [
        "bolt://127.0.0.1:7687",
        "bolt://127.0.0.1:17687",
        "bolt://127.0.0.1:27688",
        "bolt://127.0.0.1:27689",
        "bolt://localhost:49153",
        "bolt://0.0.0.0:49153",
        "bolt://example.com:49153",
        "neo4j://127.0.0.1:49153",
        "bolt://127.0.0.1",
    ] {
        assert!(check_instance(refused).is_err(), "{refused}");
    }
}

fn docker(args: &[&str]) -> String {
    let out = Command::new("docker")
        .args(args)
        .output()
        .expect("docker must be installed to run this test");
    assert!(
        out.status.success(),
        "docker {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A Neo4j this test created, and only that one. Removed on drop, by its own name.
struct Throwaway {
    name: String,
    uri: String,
}

impl Throwaway {
    async fn start() -> Self {
        let token = uuid::Uuid::new_v4().to_string();
        let name = format!("po-d02b-{}", &token[..8]);
        docker(&[
            "run",
            "-d",
            "--rm",
            "--name",
            &name,
            "--label",
            &format!("po.d02b.token={token}"),
            "-p",
            "127.0.0.1::7687",
            "-e",
            "NEO4J_AUTH=none",
            IMAGE,
        ]);
        // From here on the container exists: build the guard first so that every
        // failure below removes it.
        let mut me = Throwaway {
            name: name.clone(),
            uri: String::new(),
        };
        // STRONG ATTESTATION: the container carries the token we just generated
        // and is bound to loopback only.
        let label = docker(&[
            "inspect",
            "-f",
            "{{index .Config.Labels \"po.d02b.token\"}}",
            &name,
        ]);
        assert_eq!(label, token, "not the container this test created");
        let mapping = docker(&["port", &name, "7687/tcp"]);
        let host_port = mapping
            .lines()
            .find_map(|l| l.strip_prefix("127.0.0.1:"))
            .unwrap_or_else(|| panic!("no loopback mapping in {mapping:?}"));
        me.uri = format!("bolt://127.0.0.1:{host_port}");
        check_instance(&me.uri).unwrap_or_else(|why| panic!("refused: {why}"));
        // Ready? (read-only probe)
        for _ in 0..120 {
            if let Ok(g) = try_connect(&me.uri).await {
                if g.run(query("RETURN 1")).await.is_ok() {
                    return me;
                }
            }
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
        panic!("the throwaway Neo4j {name} did not become ready in 120 s");
    }

    async fn graph(&self) -> Graph {
        try_connect(&self.uri).await.unwrap()
    }
}

impl Drop for Throwaway {
    fn drop(&mut self) {
        // Only the container created by THIS test, by its own name.
        let _ = Command::new("docker")
            .args(["rm", "-f", &self.name])
            .output();
    }
}

async fn try_connect(uri: &str) -> Result<Graph, neo4rs::Error> {
    Graph::connect(
        ConfigBuilder::new()
            .uri(uri)
            .user("")
            .password("")
            .build()
            .unwrap(),
    )
    .await
}

async fn count(g: &Graph, cypher: &str) -> i64 {
    let mut rows = g.execute(query(cypher)).await.unwrap();
    rows.next().await.unwrap().unwrap().get("c").unwrap()
}

/// PROOF OF EMPTINESS, read-only, BEFORE any write: no node, no relationship, no
/// constraint. Anything else is somebody's data: panic having written nothing.
async fn assert_fresh(g: &Graph) {
    let nodes = count(g, "MATCH (n) RETURN count(n) AS c").await;
    let rels = count(g, "MATCH ()-[r]->() RETURN count(r) AS c").await;
    let constraints = count(g, "SHOW CONSTRAINTS YIELD name RETURN count(name) AS c").await;
    assert_eq!(
        (nodes, rels, constraints),
        (0, 0, 0),
        "not a fresh instance (nodes, relationships, constraints): refused, nothing written"
    );
}

fn key() -> SigningKey {
    // Deterministic: a failure must reproduce with the same bytes.
    SigningKey::from_bytes(&[7u8; 32])
}

fn at(rfc3339: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(rfc3339)
        .unwrap()
        .with_timezone(&Utc)
}

/// The SERVER's own account of what it holds, independent of every converter:
/// `toString` (the text) and `valueType`.
async fn server_view(g: &Graph, hash: &str) -> (String, String) {
    let mut rows = g
        .execute(
            query(
                "MATCH (t:Tombstone {content_hash: $h}) \
                 RETURN toString(t.issued_at) AS s, valueType(t.issued_at) AS ty",
            )
            .param("h", hash.to_string()),
        )
        .await
        .unwrap();
    let row = rows.next().await.unwrap().expect("the tombstone is there");
    (row.get("s").unwrap(), row.get("ty").unwrap())
}

/// What the CURRENT code does with a tombstone signed at `.123456789`, on the
/// real path. The source is written by PO's own client (`persist_tombstone`,
/// `datetime($issued_at)`) and read back by the SERVER (`valueType`, `toString`)
/// before the copy: the proof that it really holds nine decimals does not go
/// through any converter.
#[tokio::test]
#[ignore = "needs Docker and the neo4j image: starts its own throwaway instance"]
async fn today_a_tombstone_signed_at_nine_decimals_refuses_the_copy_by_name() {
    let inst = Throwaway::start().await;
    let g = inst.graph().await;
    assert_fresh(&g).await;
    let client = Neo4jClient::new(&inst.uri, "", "").await.unwrap();
    let signed = sign_tombstone_with_key(
        &key(),
        "hash-d02b-1".into(),
        at("2026-11-20T10:00:00.123456789Z"),
        Some("rgpd".into()),
    );
    client.persist_tombstone(&signed).await.unwrap();

    let (s, ty) = server_view(&g, "hash-d02b-1").await;
    println!("SOURCE toString = {s} ; valueType = {ty}");
    assert!(
        s.ends_with(".123456789Z"),
        "the source keeps 9 decimals: {s}"
    );

    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let err = Neo4jToObrain::new(&inst.uri, "", "")
        .copy(&base)
        .await
        .expect_err("a signed instant that the copy would truncate is refused today");
    let why = format!("{err:#}");
    println!("REFUSAL: {why}");
    assert!(why.contains("issued_at"), "the cause is named: {why}");
    assert!(
        !base.join(DONE_MARKER).exists(),
        "no marker: PO stays on the source"
    );
}
