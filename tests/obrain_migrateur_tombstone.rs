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
//! having written nothing. The ports 7687, 17687, 27687, 27688 and 27689
//! are refused outright. Container operations use the ID returned by Docker.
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
use project_orchestrator::obrain::{
    base_marker_valid, Creation, ObrainGraphStore, RapportOuverture,
};
use project_orchestrator::reception::anchor::SignedTombstone;
use project_orchestrator::sharing::tombstone::{
    sign_tombstone_with_key, verify_tombstone_authority, verify_tombstone_ed25519,
};
use project_orchestrator::storage::migrate::Migrator;
use project_orchestrator::storage::migrator::Neo4jToObrain;
use std::process::Command;

/// The local recipe's image. The tests assert nothing about the version: only
/// what Neo4j stores for a `datetime` at nine decimals.
const IMAGE: &str = "neo4j:5.26.20-community";

/// The image actually run. `PO_D02B_NEO4J_IMAGE` lets CI substitute the FROZEN
/// mirror (`ghcr.io/this-rs/ci-mirror/neo4j:5.26.31@sha256:c7d25c0e…`, see
/// `.github/ci-images.txt`), which is digest-pinned and read with the workflow
/// token: the mirror exists because an anonymous Docker Hub pull is rate-limited.
fn image() -> String {
    std::env::var("PO_D02B_NEO4J_IMAGE").unwrap_or_else(|_| IMAGE.to_string())
}
/// Never addressed, whatever the test: PO's live base, the harness, the frozen G6
/// copy and its neighbour.
const FORBIDDEN_PORTS: [u16; 5] = [7687, 17687, 27687, 27688, 27689];

/// `bolt://127.0.0.1:<port>` with a port that is not one of the forbidden ones.
fn check_instance(uri: &str) -> Result<u16, String> {
    let rest = uri
        .strip_prefix("bolt://127.0.0.1:")
        .ok_or_else(|| format!("{uri}: only bolt://127.0.0.1:<port> is accepted"))?;
    let port: u16 = rest
        .parse()
        .map_err(|_| format!("{uri}: unreadable port"))?;
    if port == 0 || FORBIDDEN_PORTS.contains(&port) {
        return Err(format!("{uri}: port {port} is reserved or invalid"));
    }
    Ok(port)
}

fn instance_uri(mapping: &str) -> Result<String, String> {
    let uri = format!("bolt://{mapping}");
    check_instance(&uri)?;
    Ok(uri)
}

#[test]
fn the_instance_guard_refuses_every_known_base_and_any_non_loopback_address() {
    assert_eq!(check_instance("bolt://127.0.0.1:49153"), Ok(49153));
    assert_eq!(
        instance_uri("127.0.0.1:49153").as_deref(),
        Ok("bolt://127.0.0.1:49153")
    );
    for refused in [
        "bolt://127.0.0.1:0",
        "bolt://127.0.0.1:7687",
        "bolt://127.0.0.1:17687",
        "bolt://127.0.0.1:27687",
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
    for refused in [
        "127.0.0.1:49153\n0.0.0.0:49153",
        "[::]:49153\n127.0.0.1:49153",
        "127.0.0.1:49153\n127.0.0.1:49154",
    ] {
        assert!(instance_uri(refused).is_err(), "{refused}");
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

/// A Neo4j this test created, and only that one. Removed on drop by container ID.
struct Throwaway {
    id: String,
    uri: String,
}

impl Throwaway {
    async fn start() -> Self {
        let token = uuid::Uuid::new_v4().to_string();
        let name = format!("po-d02b-{}", &token[..8]);
        let image = image();
        let id = docker(&[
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
            &image,
        ]);
        assert!(
            id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()),
            "docker run did not return a full container ID"
        );
        // From here on the container exists: build the guard first so that every
        // failure below removes it.
        let mut me = Throwaway {
            id,
            uri: String::new(),
        };
        // STRONG ATTESTATION: the container carries the token we just generated
        // and is bound to loopback only.
        let label = docker(&[
            "inspect",
            "-f",
            "{{index .Config.Labels \"po.d02b.token\"}}",
            &me.id,
        ]);
        assert_eq!(label, token, "not the container this test created");
        let mapping = docker(&["port", &me.id, "7687/tcp"]);
        me.uri = instance_uri(&mapping).unwrap_or_else(|why| panic!("refused: {why}"));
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
        // Only the container created by this test.
        let _ = Command::new("docker").args(["rm", "-f", &self.id]).output();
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

/// Store a tombstone in the source with the instant spelled `at` (any offset),
/// with the SAME Cypher as `Neo4jClient::persist_tombstone`
/// (`datetime($issued_at)`), parameters passed as such.
async fn store(g: &Graph, t: &SignedTombstone, at: &str) {
    g.run(
        query(
            "MERGE (t:Tombstone {content_hash: $content_hash}) \
             SET t.issuer_did = $issuer_did, t.signature_hex = $signature_hex, \
                 t.issued_at = datetime($issued_at), t.reason = $reason",
        )
        .param("content_hash", t.content_hash.clone())
        .param("issuer_did", t.issuer_did.clone())
        .param("signature_hex", t.signature_hex.clone())
        .param("issued_at", at.to_string())
        .param("reason", t.reason.clone().unwrap_or_default()),
    )
    .await
    .unwrap();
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

/// D02b, the gate of docs/migration/GATES.md (G7): sign at `.123456789`, store
/// in Neo4j, migrate, reopen through PO, verify the instant, the signature and
/// the authority — here for the nine-decimal case and the variants that matter.
#[tokio::test]
#[ignore = "needs Docker and the neo4j image: starts its own throwaway instance"]
async fn signed_tombstones_survive_the_copy_and_po_verifies_them_after_reopening() {
    let inst = Throwaway::start().await;
    let g = inst.graph().await;
    assert_fresh(&g).await;
    let client = Neo4jClient::new(&inst.uri, "", "").await.unwrap();

    // (hash, instant SIGNED, how the SOURCE spells it)
    let cases = [
        ("nine", "2026-11-20T10:00:00.123456789Z", None),
        (
            "offset",
            "2026-11-20T10:00:00.123456789Z",
            Some("2026-11-20T11:00:00.123456789+01:00"),
        ),
        ("negative", "1969-07-20T20:17:40.999999999Z", None),
        ("same-us-a", "2026-11-20T10:00:00.123456001Z", None),
        ("same-us-b", "2026-11-20T10:00:00.123456999Z", None),
        ("aligned", "2026-11-20T10:00:00.123456Z", None),
    ];
    let mut signed = Vec::new();
    for (hash, instant, spelled) in cases {
        let t = sign_tombstone_with_key(&key(), hash.into(), at(instant), Some("rgpd".into()));
        match spelled {
            None => client.persist_tombstone(&t).await.unwrap(), // PO's own writer
            Some(s) => store(&g, &t, s).await,
        }
        // Independent source proof: the server's text names the signed instant.
        let (text, ty) = server_view(&g, hash).await;
        println!("SOURCE {hash}: toString = {text} ; valueType = {ty}");
        assert!(ty.starts_with("ZONED DATETIME"), "{hash}: {ty}");
        assert_eq!(
            DateTime::parse_from_rfc3339(&text)
                .unwrap()
                .with_timezone(&Utc),
            t.issued_at,
            "{hash}: the source holds the signed instant"
        );
        signed.push(t);
    }
    // Sign this hash, then change only its instant by one nanosecond.
    let altered = sign_tombstone_with_key(
        &key(),
        "altered".into(),
        at("2026-11-20T10:00:00.123456789Z"),
        None,
    );
    assert!(verify_tombstone_ed25519(&altered));
    store(&g, &altered, "2026-11-20T10:00:00.123456788Z").await;

    // PO's own Neo4j reader, before the copy: the reference to compare with.
    let reference: std::collections::BTreeMap<String, SignedTombstone> = client
        .list_tombstones()
        .await
        .unwrap()
        .into_iter()
        .map(|t| (t.content_hash.clone(), t))
        .collect();

    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let migrator = Neo4jToObrain::new(&inst.uri, "", "");
    let source_counts = migrator.source_counts().await.unwrap();
    // Neo4jClient::new seeds the built-in profiles on the empty source.
    let expected_nodes = std::collections::BTreeMap::from([
        (
            "AnalysisProfile".to_owned(),
            project_orchestrator::graph::models::builtin_profiles().len(),
        ),
        ("Tombstone".to_owned(), 7),
    ]);
    assert_eq!(source_counts.nodes, expected_nodes);
    assert!(source_counts.relationships.is_empty());
    let copy = migrator
        .copy_reporting(&base)
        .await
        .expect("an exactly representable signed instant is copied");
    assert_eq!(copy.sub_microsecond_datetimes, 0);
    assert!(base_marker_valid(&base));
    assert_eq!(migrator.target_counts(&base).await.unwrap(), source_counts);

    let b = base.clone();
    let store = tokio::task::spawn_blocking(move || ObrainGraphStore::open(b, Creation::Interdite))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(*store.rapport_d_ouverture(), RapportOuverture::default());
    let migrated: std::collections::BTreeMap<String, SignedTombstone> = store
        .list_tombstones()
        .await
        .unwrap()
        .into_iter()
        .map(|t| (t.content_hash.clone(), t))
        .collect();
    assert_eq!(migrated.len(), reference.len());

    for t in &signed {
        let h = t.content_hash.as_str();
        let (m, r) = (&migrated[h], &reference[h]);
        assert_eq!(
            m.issued_at, t.issued_at,
            "{h}: the signed instant, to the ns"
        );
        assert_eq!(m.issued_at, r.issued_at, "{h}: same as PO's Neo4j reader");
        assert!(
            verify_tombstone_ed25519(m),
            "{h}: signature after reopening"
        );
        assert_eq!(
            verify_tombstone_authority(m, Some(&t.issuer_did)),
            Ok(()),
            "{h}"
        );
        assert!(verify_tombstone_authority(m, Some("did:key:z6MkOther")).is_err());
        assert!(verify_tombstone_authority(m, None).is_err());
        assert!(store.is_tombstoned(h).await.unwrap(), "{h}: still revoked");
    }
    // Two instants in the same microsecond are still two.
    assert_ne!(
        migrated["same-us-a"].issued_at,
        migrated["same-us-b"].issued_at
    );
    // The altered one is carried as it is and does NOT verify — in the source
    // reader and in the migrated base alike.
    let alt = &migrated["altered"];
    assert_eq!(alt.issued_at, at("2026-11-20T10:00:00.123456788Z"));
    assert_eq!(alt.issued_at, reference["altered"].issued_at);
    assert_eq!(alt.signature_hex, altered.signature_hex);
    assert!(!verify_tombstone_ed25519(alt));
    assert!(!verify_tombstone_ed25519(&reference["altered"]));
}

/// What does not convert exactly is still refused, by name.
#[tokio::test]
#[ignore = "needs Docker and the neo4j image: starts its own throwaway instance"]
async fn a_signed_instant_with_a_zone_name_still_refuses_the_copy() {
    let inst = Throwaway::start().await;
    let g = inst.graph().await;
    assert_fresh(&g).await;
    let t = sign_tombstone_with_key(
        &key(),
        "zoned".into(),
        at("2026-11-20T09:00:00.123456789Z"),
        None,
    );
    store(&g, &t, "2026-11-20T10:00:00.123456789[Europe/Paris]").await;
    let (text, ty) = server_view(&g, "zoned").await;
    println!("SOURCE zoned: toString = {text} ; valueType = {ty}");
    assert!(ty.starts_with("ZONED DATETIME"), "{ty}");
    assert!(text.ends_with("[Europe/Paris]"), "{text}");

    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let err = Neo4jToObrain::new(&inst.uri, "", "")
        .copy(&base)
        .await
        .expect_err("a zone NAME is not kept by obrain: refused");
    let why = format!("{err:#}");
    println!("REFUSAL: {why}");
    assert!(why.to_ascii_lowercase().contains("zone name"), "{why}");
    assert!(!base_marker_valid(&base));
}
