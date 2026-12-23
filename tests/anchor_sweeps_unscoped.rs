//! The UNSCOPED anchor sweeps — `backfill_project_anchors`, `revert_inferred_anchors`,
//! `backfill_spawned_by_edges` — through the `GraphStore` trait, against a real Neo4j.
//!
//! One test, alone in its own binary, on purpose. An unscoped sweep writes to every session
//! of the database, so it cannot share a binary with tests that run in parallel on the same
//! database: `harness_neo4j` measured that interference (CI, 11/11/2026) and its tests use
//! the scoped `*_for(Some(..))` variants since. Cargo runs test binaries one after another,
//! so this one sees a quiet database. Only what this test created is asserted on; whatever
//! another suite left behind is swept too — that IS the unscoped behaviour — and is counted
//! but not checked.
//!
//! Like `harness_neo4j`, the test prints a notice and returns when no Neo4j is reachable;
//! `HARNESS_NEO4J_REQUIRED=1` turns that into a failure. Local run:
//!   NEO4J_URI=bolt://localhost:17687 NEO4J_PASSWORD=testpassword \
//!     cargo test --test anchor_sweeps_unscoped
mod common;

use common::sweeps::the_sweeps_reach_every_session;
use project_orchestrator::neo4j::client::Neo4jClient;

/// The three sweeps as the operator runs them: no scope, through the trait.
#[tokio::test]
async fn the_unscoped_sweeps_reach_every_session_of_neo4j() {
    let common::harness::Neo4jTarget {
        uri,
        user,
        password,
    } = common::harness::neo4j_target();
    let Ok(store) = Neo4jClient::new(&uri, &user, &password).await else {
        assert!(
            std::env::var("HARNESS_NEO4J_REQUIRED").is_err(),
            "HARNESS_NEO4J_REQUIRED is set but no Neo4j answers at {uri}"
        );
        eprintln!("Skipping anchor_sweeps_unscoped: no Neo4j at {uri}");
        return;
    };
    the_sweeps_reach_every_session(&store).await;
}
