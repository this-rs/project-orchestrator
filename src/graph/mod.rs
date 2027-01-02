//! Graph analytics engine.
//!
//! Provides in-process graph data science capabilities using petgraph and
//! rustworkx-core. Computes PageRank, betweenness centrality, community
//! detection (Louvain), clustering coefficients, and weakly connected
//! components on the code knowledge graph.
//!
//! ## Architecture
//!
//! ```text
//! Neo4j (GraphStore) ──► extraction ──► petgraph::DiGraph
//!                                            │
//!                                       algorithms
//!                                            │
//!                                    GraphAnalytics result
//!                                            │
//!                                        writer ──► Neo4j (batch update)
//!                                            │
//!                              AnalyticsEngine (orchestrator)
//! ```
//!
//! ## Modules
//!
//! - [`models`] — Data structures (NodeMetrics, CommunityInfo, GraphAnalytics, AnalyticsConfig)
//! - [`algorithms`] — Algorithm implementations (PageRank, Betweenness, Louvain, Clustering, WCC)
//! - [`extraction`] — Neo4j → petgraph conversion via GraphStore trait
//! - [`writer`] — Batch-write results back to Neo4j via GraphStore trait
//! - [`engine`] — `AnalyticsEngine` trait and `GraphAnalyticsEngine` orchestrator
//! - [`debouncer`] — `AnalyticsDebouncer` for coalescing rapid-fire triggers
//! - [`mock`] — `MockAnalyticsEngine` for testing (cfg(test) only)
//! - [`drawing`] — the graph of a project as it is drawn, layer by layer; [`delta`], what changed of it
//! - [`transverse`] — what belongs to no project
//! - [`overview`] — what is known of a project, in numbers; [`projection`], its notes as points
//! - [`layout`] — how its code is laid out: languages, modules, files that nothing is linked to
//! - [`impact`] — what a change to the code may touch, and how risky it is
//! - [`links`] — the links that are set by hand, and taken away the same way
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod algorithms;
pub mod confidence;
pub mod cpu;
pub mod debouncer;
pub mod delta;
pub mod drawing;
pub mod engine;
pub mod enrichment;
pub mod extraction;
pub mod features;
pub mod guard;
pub mod health;
pub mod impact;
pub mod layout;
pub mod likeness;
pub mod links;
pub mod map;
pub mod models;
pub mod neighborhood;
pub mod overview;
pub mod process;
pub mod projection;
pub mod rules;
pub mod schema;
pub mod scores;
pub mod topology;
pub mod transverse;
pub mod writer;

#[cfg(test)]
pub mod mock;

#[cfg(test)]
mod self_model_tests;

// Re-export primary types for convenience
pub use confidence::{
    confidence_from_graph_density, confidence_from_signal_convergence, ConfidenceBasis,
    ConfidenceFeedback, ConfidenceScore, ConfidenceTracker, PredictionOutcome, SystemConfidence,
};
pub use debouncer::{
    AnalyticsDebouncer, CoChangeDebouncer, NeuralReinforcementDebouncer, ReinforcementPayload,
};
pub use engine::{AnalyticsEngine, GraphAnalyticsEngine, ProjectAnalytics};
pub use models::{
    AnalyticsConfig, CodeEdge, CodeEdgeType, CodeGraph, CodeHealthReport, CodeNode, CodeNodeType,
    CommunityInfo, ComponentInfo, FabricFileAnalyticsUpdate, FabricWeights, FileAnalyticsUpdate,
    FunctionAnalyticsUpdate, GraphAnalytics, NodeMetrics,
};
