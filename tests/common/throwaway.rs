//! D02b/T02 shared: a throwaway Neo4j instance (`Throwaway`).
//!
//! Every test instance:
//! * starts its own container on a DYNAMIC host port picked by Docker (`-p 127.0.0.1::7687`)
//! * is labelled with a random token this test reads back via `docker inspect` (STRONG attestation)
//! * is proven EMPTY before any write (no node, no relationship, no constraint)
//! * is removed on drop by container ID (never purges, nothing here deletes or reuses)
//!
//! Needs Docker and the Neo4j image:
//! ```text
//! cargo test --features obrain-backend --test test_your_neo4j_isolation -- --ignored --test-threads=1
//! ```

use neo4rs::{query, ConfigBuilder, Graph};
use std::process::Command;

/// Never addressed, whatever the test: PO's live base, the harness, the frozen G6
/// copy and its neighbour.
pub const FORBIDDEN_PORTS: [u16; 5] = [7687, 17687, 27687, 27688, 27689];

/// The local recipe's default image.
pub const DEFAULT_NEO4J_IMAGE: &str = "neo4j:5.26.20-community";

/// The image to run. Environment variable `PO_THROWAWAY_NEO4J_IMAGE` lets you
/// override with a digest-pinned mirror (e.g. for CI).
pub fn neo4j_image() -> String {
    // An EMPTY variable falls back to the local image: a CI job that passes an
    // unset repository variable (`vars.X` renders as "") must not ask Docker for
    // an image named "".
    std::env::var("PO_THROWAWAY_NEO4J_IMAGE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_NEO4J_IMAGE.to_string())
}

/// Check that an instance URI is `bolt://127.0.0.1:<port>` with a port that is
/// not reserved and not 0.
pub fn check_instance(uri: &str) -> Result<u16, String> {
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

/// Build an instance URI from a Docker port mapping (e.g. `127.0.0.1:12345`).
pub fn instance_uri(mapping: &str) -> Result<String, String> {
    let uri = format!("bolt://{mapping}");
    check_instance(&uri)?;
    Ok(uri)
}

/// Count rows matching a Cypher query. Panics if the query fails.
async fn count_rows(g: &Graph, cypher: &str) -> i64 {
    let mut rows = g.execute(query(cypher)).await.unwrap();
    rows.next().await.unwrap().unwrap().get("c").unwrap()
}

/// Proof of emptiness (read-only, before any write): no node, no relationship,
/// no constraint. Panics if the instance is not fresh.
pub async fn assert_fresh(g: &Graph) {
    let nodes = count_rows(g, "MATCH (n) RETURN count(n) AS c").await;
    let rels = count_rows(g, "MATCH ()-[r]->() RETURN count(r) AS c").await;
    let constraints = count_rows(g, "SHOW CONSTRAINTS YIELD name RETURN count(name) AS c").await;
    assert_eq!(
        (nodes, rels, constraints),
        (0, 0, 0),
        "not a fresh instance (nodes, relationships, constraints): refused, nothing written"
    );
}

/// Helper: run a docker command and return stdout as a string. Panics on failure.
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

/// A Neo4j instance created by this test, and only that one. Removed on drop by
/// container ID (never reused, never persists).
pub struct Throwaway {
    pub id: String,
    pub uri: String,
}

impl Throwaway {
    /// Start a fresh throwaway Neo4j instance and wait for it to be ready.
    pub async fn start() -> Self {
        Self::start_with_image(&neo4j_image()).await
    }

    /// Start a fresh throwaway with an explicit image. For tests that need a
    /// specific Neo4j version or mirror.
    pub async fn start_with_image(image: &str) -> Self {
        let token = uuid::Uuid::new_v4().to_string();
        let name = format!("po-throwaway-{}", &token[..8]);
        let id = docker(&[
            "run",
            "-d",
            "--rm",
            "--name",
            &name,
            "--label",
            &format!("po.throwaway.token={token}"),
            "-p",
            "127.0.0.1::7687",
            "-e",
            "NEO4J_AUTH=none",
            image,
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
            "{{index .Config.Labels \"po.throwaway.token\"}}",
            &me.id,
        ]);
        assert_eq!(label, token, "not the container this test created");
        let mapping = docker(&["port", &me.id, "7687/tcp"]);
        me.uri = instance_uri(&mapping).unwrap_or_else(|why| panic!("refused: {why}"));
        // Ready? (read-only probe)
        for _ in 0..120 {
            if let Ok(g) = Self::try_connect(&me.uri).await {
                if g.run(query("RETURN 1")).await.is_ok() {
                    return me;
                }
            }
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
        panic!("the throwaway Neo4j {name} did not become ready in 120 s");
    }

    /// Get a connected graph for this instance.
    pub async fn graph(&self) -> Graph {
        Self::try_connect(&self.uri).await.unwrap()
    }

    /// Try to connect to the given URI. Returns a graph or an error.
    pub async fn try_connect(uri: &str) -> Result<Graph, neo4rs::Error> {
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
}

impl Drop for Throwaway {
    fn drop(&mut self) {
        // Only the container created by this test.
        let _ = Command::new("docker").args(["rm", "-f", &self.id]).output();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_guard_refuses_reserved_ports() {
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
    }
}
