//! OutcomeTracker — central coordinator for the closed-loop learning system.
//!
//! Maintains in-memory stores for feedback and signal state, provides
//! aggregation queries, and coordinates the signal detector + propagator.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use tokio::sync::RwLock;
use tracing::debug;
use uuid::Uuid;

use super::models::*;
use super::signals::ImplicitSignalDetector;

// ============================================================================
// Global singleton
// ============================================================================

static GLOBAL_TRACKER: LazyLock<OutcomeTracker> = LazyLock::new(OutcomeTracker::new);

// ============================================================================
// OutcomeTracker
// ============================================================================

/// Central coordinator for the closed-loop learning system.
///
/// The OutcomeTracker:
/// 1. Stores explicit feedback entries, in memory: they go when the server stops
/// 2. Manages the ImplicitSignalDetector
/// 3. Tracks signal processing statistics
/// 4. Provides aggregation queries for stats endpoints
///
/// Designed to work standalone — explicit feedback API works even without
/// HeartbeatEngine, NeuralFeedback, or other subsystems.
#[derive(Debug)]
pub struct OutcomeTracker {
    /// Explicit feedback store (in-memory)
    feedback_store: Arc<RwLock<Vec<ExplicitFeedback>>>,
    /// Implicit signal detector
    pub signal_detector: Arc<ImplicitSignalDetector>,
    /// Processing counters
    counters: Arc<RwLock<TrackerCounters>>,
}

#[derive(Debug, Default)]
struct TrackerCounters {
    /// Count of implicit signals processed, by type
    signal_counts: HashMap<String, usize>,
    /// Number of positive propagations
    positive_propagations: usize,
    /// Number of negative propagations
    negative_propagations: usize,
}

/// Zero when nobody said anything.
fn mean(said: &[&ExplicitFeedback]) -> f64 {
    let sum = crate::utils::total(said.iter().map(|one| one.score));
    sum / said.len().max(1) as f64
}

impl OutcomeTracker {
    /// Create a new OutcomeTracker.
    pub fn new() -> Self {
        Self {
            feedback_store: Arc::new(RwLock::new(Vec::new())),
            signal_detector: Arc::new(ImplicitSignalDetector::new()),
            counters: Arc::new(RwLock::new(TrackerCounters::default())),
        }
    }

    /// Get the global OutcomeTracker instance.
    pub fn global() -> &'static OutcomeTracker {
        &GLOBAL_TRACKER
    }

    // ========================================================================
    // Explicit Feedback
    // ========================================================================

    /// Record an explicit feedback entry.
    pub async fn record_explicit_feedback(&self, feedback: ExplicitFeedback) {
        debug!(
            "[tracker] Recording feedback {} for {:?}/{}",
            feedback.id, feedback.target_type, feedback.target_id
        );
        let mut store = self.feedback_store.write().await;
        store.push(feedback);
    }

    /// What was said about these, the last first.
    pub async fn list_feedback(
        &self,
        about: &FeedbackStatsQuery,
        limit: usize,
        offset: usize,
    ) -> Vec<ExplicitFeedback> {
        let store = self.feedback_store.read().await;
        let said = store.iter().rev().filter(|said| about.wants(said));
        said.skip(offset).take(limit).cloned().collect()
    }

    /// What it adds up to, for each of the things that it is about: the last judged first.
    pub async fn compute_stats(&self, about: &FeedbackStatsQuery) -> FeedbackStatsResponse {
        let store = self.feedback_store.read().await;
        let said: Vec<&ExplicitFeedback> = store.iter().filter(|s| about.wants(s)).collect();
        let mut of_each: HashMap<(String, Uuid), Vec<&ExplicitFeedback>> = HashMap::new();
        for one in &said {
            let of = (one.target_type.to_string(), one.target_id);
            of_each.entry(of).or_default().push(one);
        }
        let stats = of_each.into_iter().map(|((target_type, target_id), said)| {
            let scores = said.iter().map(|one| one.score);
            FeedbackStats {
                target_id,
                target_type,
                count: said.len(),
                avg_score: mean(&said),
                min_score: scores.clone().fold(f64::INFINITY, f64::min),
                max_score: scores.fold(f64::NEG_INFINITY, f64::max),
                last_feedback_at: said.iter().map(|one| one.created_at).max(),
            }
        });
        let mut stats: Vec<FeedbackStats> = stats.collect();
        stats.sort_by_key(|of| Reverse((of.last_feedback_at, of.target_id)));
        FeedbackStatsResponse {
            stats,
            total_feedback_count: said.len(),
            avg_score: mean(&said),
        }
    }

    // ========================================================================
    // Implicit Signal Tracking
    // ========================================================================

    /// Record that an implicit signal was processed.
    pub async fn record_signal_processed(&self, signal: &ImplicitSignal) {
        let mut counters = self.counters.write().await;
        *counters
            .signal_counts
            .entry(signal.label().to_string())
            .or_insert(0) += 1;

        if signal.is_positive() {
            counters.positive_propagations += 1;
        } else {
            counters.negative_propagations += 1;
        }
    }

    // ========================================================================
    // Learning Stats (for admin MCP action)
    // ========================================================================

    /// Get comprehensive learning statistics.
    pub async fn get_learning_stats(&self) -> LearningStats {
        let store = self.feedback_store.read().await;
        let counters = self.counters.read().await;

        let total_explicit = store.len();
        let avg_score = if total_explicit > 0 {
            store.iter().map(|f| f.score).sum::<f64>() / total_explicit as f64
        } else {
            0.0
        };

        let total_implicit: usize = counters.signal_counts.values().sum();

        LearningStats {
            total_explicit_feedback: total_explicit,
            total_implicit_signals: total_implicit,
            avg_explicit_score: avg_score,
            signal_counts: counters.signal_counts.clone(),
            positive_propagations: counters.positive_propagations,
            negative_propagations: counters.negative_propagations,
        }
    }
}

impl Default for OutcomeTracker {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    fn all_of_it() -> FeedbackStatsQuery {
        FeedbackStatsQuery::default()
    }

    /// Each thing once, the last judged first, whatever the order in which they are kept.
    #[tokio::test]
    async fn what_was_judged_last_is_told_first() {
        let tracker = OutcomeTracker::new();
        let things = [(); 8].map(|_| Uuid::new_v4());
        for (rank, thing) in things.iter().chain(&things[..1]).enumerate() {
            let said = ExplicitFeedback::new(FeedbackTarget::Task, *thing, 1.0, "me".into());
            let mut said = said.unwrap();
            said.created_at = chrono::DateTime::from_timestamp(rank as i64, 0).unwrap();
            tracker.record_explicit_feedback(said).await;
        }
        let told = tracker.compute_stats(&all_of_it()).await.stats;
        let told: Vec<_> = told.iter().map(|of| (of.target_id, of.count)).collect();
        let mut expected: Vec<_> = things[1..].iter().rev().map(|thing| (*thing, 1)).collect();
        expected.insert(0, (things[0], 2));
        assert_eq!(told, expected);
    }

    #[tokio::test]
    async fn test_record_and_list_feedback() {
        let tracker = OutcomeTracker::new();
        let note_id = Uuid::new_v4();

        let fb1 =
            ExplicitFeedback::new(FeedbackTarget::Note, note_id, 0.8, "agent-1".into()).unwrap();
        let fb2 =
            ExplicitFeedback::new(FeedbackTarget::Note, note_id, -0.3, "agent-2".into()).unwrap();

        tracker.record_explicit_feedback(fb1).await;
        tracker.record_explicit_feedback(fb2).await;

        let all = tracker.list_feedback(&all_of_it(), 50, 0).await;
        let scores: Vec<f64> = all.iter().map(|said| said.score).collect();
        assert_eq!(scores, [-0.3, 0.8], "the last first");

        // Filter by target_id
        let about = |target_id| FeedbackStatsQuery {
            target_id: Some(target_id),
            ..all_of_it()
        };
        let filtered = tracker.list_feedback(&about(note_id), 50, 0).await;
        assert_eq!(filtered.len(), 2);

        // Filter by non-existent target
        let empty = tracker.list_feedback(&about(Uuid::new_v4()), 50, 0).await;
        assert!(empty.is_empty());
        let of_tasks = FeedbackStatsQuery {
            target_type: Some(FeedbackTarget::Task),
            ..all_of_it()
        };
        assert!(tracker.list_feedback(&of_tasks, 50, 0).await.is_empty());
    }

    #[tokio::test]
    async fn test_compute_stats() {
        let tracker = OutcomeTracker::new();
        let note_id = Uuid::new_v4();

        let fb1 =
            ExplicitFeedback::new(FeedbackTarget::Note, note_id, 0.8, "agent".into()).unwrap();
        let fb2 =
            ExplicitFeedback::new(FeedbackTarget::Note, note_id, 0.4, "agent".into()).unwrap();

        tracker.record_explicit_feedback(fb1).await;
        tracker.record_explicit_feedback(fb2).await;

        let stats = tracker.compute_stats(&all_of_it()).await;
        assert_eq!(stats.total_feedback_count, 2);
        assert!((stats.avg_score - 0.6).abs() < 0.01);
        assert_eq!(stats.stats.len(), 1);
        assert_eq!(stats.stats[0].count, 2);
        assert!((stats.stats[0].avg_score - 0.6).abs() < 0.01);
        assert!((stats.stats[0].min_score - 0.4).abs() < 0.01);
        assert!((stats.stats[0].max_score - 0.8).abs() < 0.01);
    }

    #[tokio::test]
    async fn test_empty_stats() {
        let tracker = OutcomeTracker::new();
        let stats = tracker.compute_stats(&all_of_it()).await;
        assert_eq!(stats.total_feedback_count, 0);
        assert_eq!(stats.avg_score, 0.0);
        assert!(stats.stats.is_empty());
    }

    #[tokio::test]
    async fn test_learning_stats() {
        let tracker = OutcomeTracker::new();

        // Add some feedback
        let fb = ExplicitFeedback::new(FeedbackTarget::Note, Uuid::new_v4(), 0.5, "agent".into())
            .unwrap();
        tracker.record_explicit_feedback(fb).await;

        // Record some signals
        let sig1 = ImplicitSignal::CommitReverted {
            commit_id: Uuid::new_v4(),
            revert_commit_id: None,
        };
        let sig2 = ImplicitSignal::PlanCompletedClean {
            plan_id: Uuid::new_v4(),
            task_count: 3,
        };
        tracker.record_signal_processed(&sig1).await;
        tracker.record_signal_processed(&sig2).await;

        let stats = tracker.get_learning_stats().await;
        assert_eq!(stats.total_explicit_feedback, 1);
        assert_eq!(stats.total_implicit_signals, 2);
        assert!((stats.avg_explicit_score - 0.5).abs() < 0.01);
        assert_eq!(stats.positive_propagations, 1);
        assert_eq!(stats.negative_propagations, 1);
        assert_eq!(stats.signal_counts.get("commit_reverted"), Some(&1));
        assert_eq!(stats.signal_counts.get("plan_completed_clean"), Some(&1));
    }

    #[tokio::test]
    async fn test_pagination() {
        let tracker = OutcomeTracker::new();

        // Add 10 feedback entries
        for i in 0..10 {
            let fb = ExplicitFeedback::new(
                FeedbackTarget::Note,
                Uuid::new_v4(),
                (i as f64) * 0.1,
                "agent".into(),
            )
            .unwrap();
            tracker.record_explicit_feedback(fb).await;
        }

        // Page 1: first 3
        let page1 = tracker.list_feedback(&all_of_it(), 3, 0).await;
        assert_eq!(page1.len(), 3);

        // Page 2: next 3
        let page2 = tracker.list_feedback(&all_of_it(), 3, 3).await;
        assert_eq!(page2.len(), 3);

        // Verify different entries
        assert_ne!(page1[0].id, page2[0].id);
    }
}
