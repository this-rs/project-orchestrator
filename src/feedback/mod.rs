//! OutcomeTracker — Closed-loop learning system.
//!
//! This module implements the feedback loop that closes the learning cycle:
//! 1. **Explicit feedback** (API): Users rate decisions, notes, plans via POST /api/feedback
//! 2. **Implicit signals**: Automatic detection of CommitReverted, TaskRestarted, etc.
//! 3. **Score propagation**: Boost/penalize notes, synapses, profiles based on signals
//!
//! The OutcomeTracker works standalone (explicit feedback API) even if other
//! subsystems (HeartbeatEngine, NeuralFeedback) are not deployed.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod models;
pub mod propagator;
pub mod signals;
pub mod tracker;

pub use models::*;
pub use tracker::OutcomeTracker;

use std::sync::Arc;

use crate::neo4j::GraphStore;

/// Keeps what somebody thinks of a result. What is known of it moves with it, behind.
pub async fn learn(store: Arc<dyn GraphStore>, said: ExplicitFeedback) {
    let tracker = OutcomeTracker::global();
    tracker.record_explicit_feedback(said.clone()).await;
    tokio::spawn(async move {
        if let Err(error) = propagator::propagate_feedback(store, &said).await {
            tracing::warn!(feedback = %said.id, %error, "[feedback] propagation failed");
        }
    });
}
