//! D02b/T02 shared: a throwaway Neo4j instance (`Throwaway`).
//!
//! Every test instance:
//! * starts its own container on a DYNAMIC host port picked by Docker (`-p 127.0.0.1::7687`)
//! * is labelled with a random token this test reads back via `docker inspect` (STRONG attestation)
//! * is proven EMPTY before any write (no node, no relationship, no constraint)
//! * is removed on drop by its ATTESTED id, or else by its own label nonce — never by
//!   an unverified id, so a destructor can never name a container this test did not create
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

/// Label key of a throwaway container. The nonce is the ONLY handle a cleanup may
/// act on: it is random per test, so it can never name somebody else's container.
const TOKEN_LABEL: &str = "po.throwaway.token";

/// A full 64-hex container id, as `docker run -d` prints it.
fn is_container_id(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Does `id` carry OUR nonce? Never panics: a wrong id, a vanished container or a
/// docker failure all answer `false`, which means "do not touch it by id".
fn carries_token(id: &str, token: &str) -> bool {
    let out = Command::new("docker")
        .args([
            "inspect",
            "-f",
            &format!("{{{{index .Config.Labels \"{TOKEN_LABEL}\"}}}}"),
            id,
        ])
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim() == token,
        _ => false,
    }
}

/// Remove ONLY containers carrying `token`. The filter is evaluated by Docker on
/// the label, so this can never reach a container this test did not create.
fn remove_by_token(token: &str) {
    let out = Command::new("docker")
        .args([
            "ps",
            "-aq",
            "--no-trunc",
            "--filter",
            &format!("label={TOKEN_LABEL}={token}"),
        ])
        .output();
    let Ok(out) = out else { return };
    if !out.status.success() {
        return;
    }
    for id in String::from_utf8_lossy(&out.stdout).split_whitespace() {
        // THE SAME DOOR AS THE NOMINAL PATH: a FULL id, and the nonce re-read on the
        // container before anything is removed. `ps -aq` truncates the id, and an id
        // we cannot attest is an id we do not act on.
        if is_container_id(id) && carries_token(id, token) {
            let _ = Command::new("docker").args(["rm", "-f", id]).output();
        }
    }
}

/// A Neo4j instance created by this test, and only that one. Removed on drop.
///
/// The identity is PRIVATE on purpose: the destructor acts on it, so a caller able
/// to rewrite `id` could make `Drop` remove a container it never created. The only
/// readable identity is [`Throwaway::uri`].
pub struct Throwaway {
    /// The id `docker run` printed, when it was readable at all.
    id: Option<String>,
    /// The nonce written as the container label. The only handle a cleanup may use.
    token: String,
    uri: String,
}

impl Throwaway {
    /// `bolt://127.0.0.1:<port>` of this instance — the only readable identity.
    pub fn uri(&self) -> &str {
        &self.uri
    }

    /// Start a fresh throwaway Neo4j instance and wait for it to be ready.
    pub async fn start() -> Self {
        Self::start_with_image(&neo4j_image()).await
    }

    /// Start a fresh throwaway with an explicit image. For tests that need a
    /// specific Neo4j version or mirror.
    pub async fn start_with_image(image: &str) -> Self {
        let token = uuid::Uuid::new_v4().to_string();
        let name = format!("po-throwaway-{}", &token[..8]);
        // THE GUARD EXISTS BEFORE THE CONTAINER. The name and the nonce are known
        // BEFORE `docker run`, so a launch that succeeds and then fails to read its
        // identity still has a live `Drop`, and that `Drop` finds the container by
        // label instead of by an id it could not parse.
        let mut me = Throwaway {
            id: None,
            token: token.clone(),
            uri: String::new(),
        };
        let id = docker(&[
            "run",
            "-d",
            "--rm",
            "--name",
            &name,
            "--label",
            &format!("{TOKEN_LABEL}={token}"),
            "-p",
            "127.0.0.1::7687",
            "-e",
            "NEO4J_AUTH=none",
            image,
        ]);
        // Validated BEFORE it becomes the destroyed identity: an unreadable output
        // must stay on the `id = None` path, which is already guarded and cleans up
        // by nonce.
        assert!(
            is_container_id(&id),
            "docker run did not return a full container ID: {id:?}"
        );
        me.id = Some(id);
        let id = me.id.as_deref().unwrap_or_default();
        // STRONG ATTESTATION: the container carries the token we just generated and
        // is bound to loopback only.
        let label = docker(&[
            "inspect",
            "-f",
            &format!("{{{{index .Config.Labels \"{TOKEN_LABEL}\"}}}}"),
            id,
        ]);
        assert_eq!(label, token, "not the container this test created");
        let mapping = docker(&["port", id, "7687/tcp"]);
        me.uri = instance_uri(&mapping).unwrap_or_else(|why| panic!("refused: {why}"));
        // Ready? (read-only probe)
        for _ in 0..120 {
            if let Ok(g) = Self::try_connect(me.uri()).await {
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
        Self::try_connect(self.uri()).await.unwrap()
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
        // By id ONLY when the attestation holds. Anything else — an id we could not
        // read, a container whose label is not ours — goes through the nonce, which
        // is the only thing this test can name without risking somebody else's
        // container.
        if let Some(id) = self.id.as_deref() {
            if carries_token(id, &self.token) {
                let _ = Command::new("docker").args(["rm", "-f", id]).output();
                return;
            }
        }
        remove_by_token(&self.token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Un conteneur que le TEST crée (pas le code testé) : garde armée AVANT
    /// `docker create`, donc une assertion qui échoue en cours de montage ne laisse
    /// pas de conteneur derrière. Le nettoyage passe par le MÊME chemin attesté.
    struct Fixture {
        id: Option<String>,
        token: String,
    }

    impl Fixture {
        fn armed(token: String) -> Self {
            Fixture { id: None, token }
        }

        fn created(mut self, id: String) -> Self {
            assert!(
                is_container_id(&id),
                "identifiant de fixture tronqué : {id}"
            );
            self.id = Some(id);
            self
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            if let Some(id) = self.id.as_deref() {
                if carries_token(id, &self.token) {
                    let _ = Command::new("docker").args(["rm", "-f", id]).output();
                    return;
                }
            }
            remove_by_token(&self.token);
        }
    }

    fn exists(id: &str) -> bool {
        Command::new("docker")
            .args(["inspect", "-f", "{{.Id}}", id])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    /// NÉGATIF CIBLÉ : un identifiant qui ne porte PAS notre nonce n'est jamais
    /// supprimé. `docker create` seulement — aucun démarrage Neo4j.
    #[test]
    #[ignore = "creates a container: needs Docker"]
    fn drop_never_removes_a_container_that_is_not_ours() {
        let token = uuid::Uuid::new_v4().to_string();
        let name = format!("po-decoy-{}", &token[..8]);
        // Armée AVANT le lancement : si `create` réussit puis que la suite panique,
        // le conteneur part quand même.
        let fixture = Fixture::armed(token.clone());
        let decoy = docker(&[
            "create",
            "--name",
            &name,
            "--label",
            "po.throwaway.decoy=1",
            "--label",
            &format!("{TOKEN_LABEL}={token}"),
            &neo4j_image(),
            "false",
        ]);
        let fixture = fixture.created(decoy.clone());

        // Le code testé reçoit cet identifiant, mais un nonce qui n'est pas le sien :
        // il ne doit donc RIEN supprimer.
        let foreign = Throwaway {
            id: Some(decoy.clone()),
            token: "00000000-0000-4000-8000-000000000000".to_string(),
            uri: String::new(),
        };
        drop(foreign);
        assert!(
            exists(&decoy),
            "un conteneur tiers a été supprimé : le Drop a agi sans attestation"
        );
        // La garde de fixture, elle, enlève bien SON conteneur.
        drop(fixture);
        assert!(
            !exists(&decoy),
            "la garde de fixture n'a pas nettoyé son conteneur"
        );
    }

    /// NÉGATIF CIBLÉ : le secours du chemin `id = None` ne prend QUE les conteneurs
    /// de notre nonce — et il est déclenché par un vrai `Drop`, pas par un appel
    /// direct à `remove_by_token`.
    #[test]
    #[ignore = "creates containers: needs Docker"]
    fn drop_without_id_removes_only_our_nonce() {
        let ours = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let suffix = &ours[..8];

        let ours_fixture = Fixture::armed(ours.clone());
        let mine = docker(&[
            "create",
            "--name",
            &format!("po-clean-ours-{suffix}"),
            "--label",
            &format!("{TOKEN_LABEL}={ours}"),
            &neo4j_image(),
            "false",
        ]);
        let ours_fixture = ours_fixture.created(mine.clone());

        let other_fixture = Fixture::armed(other.clone());
        let theirs = docker(&[
            "create",
            "--name",
            &format!("po-clean-other-{suffix}"),
            "--label",
            &format!("{TOKEN_LABEL}={other}"),
            &neo4j_image(),
            "false",
        ]);
        let other_fixture = other_fixture.created(theirs.clone());

        assert!(
            exists(&mine) && exists(&theirs),
            "les deux témoins existent"
        );

        // C'EST LE CHEMIN DE LA FUITE INITIALE : identité illisible, donc `id = None`.
        let leaky = Throwaway {
            id: None,
            token: ours.clone(),
            uri: String::new(),
        };
        drop(leaky);

        let mine_gone = !exists(&mine);
        let theirs_alive = exists(&theirs);
        drop(other_fixture);
        let other_gone = !exists(&theirs);
        drop(ours_fixture);

        assert!(mine_gone, "le conteneur portant notre nonce doit partir");
        assert!(
            theirs_alive,
            "un conteneur d'un AUTRE nonce ne doit jamais partir"
        );
        assert!(
            other_gone,
            "la garde de fixture n'a pas nettoyé le second témoin"
        );
    }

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
