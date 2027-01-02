//! Helpers shared by the integration tests. Each test binary uses a subset,
//! hence the `dead_code` allowance.

#![allow(dead_code)]
#[allow(unused_imports)]
use project_orchestrator::neo4j::traits::*;

pub mod analysis;
pub mod code_graph;
pub mod code_vectors;
pub mod conversations;
pub mod documents;
pub mod feature_graphs;
pub mod hand_links;
pub mod harness;
pub mod knowledge;
pub mod linked_entities;
pub mod metamorphic;
pub mod on_obrain;
pub mod paths;
pub mod personas;
pub mod project_deletion;
pub mod runs;
pub mod sharing;
pub mod skills;
pub mod sweeps;
pub mod throwaway;
pub mod trajectories;
pub mod triggers;
pub mod vectors;

/// A list over the whole base, once its total is its own. Neo4j counts, then lists, and the tests that run
/// beside this one write in the same base: something may come or go in between.
pub async fn whole<T, F>(list: impl Fn() -> F) -> Vec<T>
where
    F: std::future::Future<Output = anyhow::Result<(Vec<T>, usize)>>,
{
    for _ in 0..100 {
        let (told, total) = list().await.unwrap();
        if told.len() == total {
            return told;
        }
    }
    panic!("the total is never that of the list")
}
