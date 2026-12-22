//! Forgetting: the only path allowed to remove a synapse.
//!
//! # Why this module exists
//!
//! Measured on 01/11/2026 (production graph: 59 254 `SYNAPSE`, 44 013 `cosine`
//! never reinforced, 2 092 edges in [0.05, 0.15), 23 of 48 projects above the
//! density threshold): the legacy decay subtracted a fixed amount per PASS
//! (`w - 0.02` every 6 h) and then deleted with `DELETE`, without a trace.
//!
//! Four consequences, all measured:
//!
//! 1. **Forgetting was counted in passes, not in time.** A server down for three
//!    days forgot nothing; a restart that ran two checks close together forgot
//!    twice as fast. The same graph, the same age, two different outcomes.
//! 2. **Subtraction is anti-proportional.** An edge at 0.2 lost 0.02 per pass:
//!    gone in 1.9 days. Under a proportional decay of the same calendar rate it
//!    lives 5.5 days. The old model therefore erased the WEAK structure — most
//!    of the graph — and only kept the hubs.
//! 3. **`DELETE` is unmeasurable and irreversible.** "Forgotten" and "never
//!    known" were the same thing, so no run could be judged on data loss.
//! 4. **The edge's own history was ignored.** `reinforcement_count`,
//!    `last_reinforced_at` and `created_at` were written on every edge and read
//!    by no part of the decay.
//!
//! # The model
//!
//! - **Proportional to elapsed time**, not to passes: `w · 2^(−Δt / h)`, with
//!   `Δt = now − decayed_at`. The stored weight is valid as of `decayed_at`,
//!   the last time a pass (or a reinforcement) wrote it: never measured from
//!   creation, because the legacy pass already charged for that age. An edge
//!   with no `decayed_at` is STAMPED, not decayed. Idempotent, cadence
//!   independent, and a downtime is caught up automatically.
//! - **Per provenance.** A co-activation edge (validated by use) halves every
//!   [`DecayPolicy::half_life_days`]; a similarity edge (created by the
//!   embedding backfill, never reinforced) halves twice as fast.
//! - **Protected by evidence.** An edge reinforced
//!   [`DecayPolicy::protected_after`] times never falls below
//!   [`DecayPolicy::protection_floor`] and is never forgotten: forgetting must
//!   not be able to erase what has served repeatedly.
//! - **Dormant, then archived.** Below [`DecayPolicy::dormancy_threshold`] an
//!   edge is still there but no longer travelled; below
//!   [`DecayPolicy::forget_threshold`], and untouched for
//!   [`DecayPolicy::forget_after_days`], it is ARCHIVED (`:FORGOTTEN`, with its
//!   weight, provenance, counters and the date), never destroyed. A later
//!   reinforcement revives it at the weight it had.
//! - **Bounded.** One pass never archives more than
//!   [`DecayPolicy::max_archive_fraction`] of the edges it walked, and never
//!   takes a node below [`DecayPolicy::min_degree`] edges.
//! - **Only between notes that keep their links.** Measured on 16/12/2026 (one
//!   production project: 552 410 `SYNAPSE` for 2 201 active notes, 29 % of them
//!   pointing at an archived or obsolete note): no status change ever touched
//!   an edge, and the protection floor kept a thrice-reinforced edge at 0.15
//!   for ever, even towards a note nobody can reach. An edge with an end that
//!   no longer keeps its links ([`crate::notes::LINK_KEEPING_NOTE_STATUSES`]:
//!   the note is `obsolete` or `archived` — a `stale` note keeps them) is
//!   therefore ARCHIVED by the pass ([`FORGOTTEN_ENDPOINT_INACTIVE`]) whatever
//!   its weight, age, reinforcement count or the degree of its ends — archived,
//!   never destroyed: the note can come back (`confirm_note`), and a
//!   reinforcement then revives the edge at the weight it had.
//! - **A dead-end edge is frozen.** Until the pass archives it (the cap can
//!   make it wait several passes), its weight does not move: the archive holds
//!   the weight the edge had when its note stopped being reachable, not what a
//!   few more passes left of it.
//! - **A proven edge never becomes dormant.** Between two notes that keep their
//!   links, an edge reinforced [`DecayPolicy::protected_after`] times is HELD
//!   AT the protection floor: stopped when it falls, raised when it is under
//!   it. `legacy` used to put that floor at 7.5 × the caller's threshold (0.75
//!   with the default of the admin action), so a "decay" pass pushed every
//!   proven edge UP to 0.75: the floor of `legacy` is now capped at the default
//!   one ([`DecayPolicy::legacy`]). "Never dormant" holds for the default policy
//!   and for a `legacy` threshold at or under the floor; with a higher `legacy`
//!   threshold a proven edge held at the floor is still COUNTED as dormant in
//!   the report (the only reader of that threshold), and nothing else changes.
//! - **One archive per direction, never poorer.** Archiving a pair that already
//!   has a `:FORGOTTEN` edge (archived, recreated by the backfill, archived
//!   again) merges the two instead of stacking a second one: the highest weight
//!   and the highest reinforcement count are kept.
//!
//! The formula is not new: [`crate::neurons::synaptic_shadow::proportional_decay`]
//! already applied it to `shadow_weight`, calibrated by `DAYS_TO_DORMANT`. This
//! module applies the same family to the REAL weight, which is what every
//! existing reader traverses.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Days for an edge at weight 1.0, reinforced by use, to reach the forget
/// threshold without any further reinforcement.
///
/// Anchored on the measured legacy cadence (0.02 every 6 h: 1.0 → 0.05 in
/// 47.5 passes, 11.9 days), so switching models does not change how long a
/// USED edge survives — only how gently the weak ones fade.
pub const DAYS_TO_FORGET: f64 = 11.9;

/// `forgotten_reason` of an edge archived because it faded (weak, unproven,
/// untouched for [`DecayPolicy::forget_after_days`]).
pub const FORGOTTEN_BY_DECAY: &str = "decay";

/// `forgotten_reason` of an edge archived because one of its ends no longer
/// keeps its links (the note is `obsolete` or `archived`; see
/// [`crate::notes::LINK_KEEPING_NOTE_STATUSES`]).
pub const FORGOTTEN_ENDPOINT_INACTIVE: &str = "endpoint_inactive";

/// The stable code of the refusal of [`archive_inactive_synapses`] when asked
/// to WRITE without a project. It opens the error message, on both entries.
pub const ARCHIVE_INACTIVE_REQUIRES_PROJECT: &str = "archive_inactive_requires_project";

/// The refusal itself: writing needs a project. `None` when the call is
/// allowed (a dry run, or a write scoped to one project).
pub fn archive_inactive_refusal(project_id: Option<uuid::Uuid>, dry_run: bool) -> Option<String> {
    (!dry_run && project_id.is_none()).then(|| {
        format!(
            "{ARCHIVE_INACTIVE_REQUIRES_PROJECT}: dry_run=false needs a project_id — without \
             one only the dry run (the instance-wide count) is allowed, so that one call \
             cannot archive the edges of every project, the dormant ones included"
        )
    })
}

/// Edges one batch of the stock catch-up archives
/// (`archive_inactive_synapses`): bounded, so the call is safe on a live
/// instance.
pub const INACTIVE_ARCHIVE_BATCH: usize = 5_000;

/// Batches one catch-up call runs at most (5 000 × 400 = 2 000 000 edges).
pub const INACTIVE_ARCHIVE_MAX_BATCHES: usize = 400;

/// How the graph forgets.
///
/// One policy, one threshold: the heartbeat, the homeostasis controller, the
/// skills maintenance and the protocol executor all pass THIS, so an edge can
/// no longer be spared by one and deleted by another on the same day.
#[derive(Debug, Clone, PartialEq)]
pub struct DecayPolicy {
    /// Half-life (days) of an edge validated by use (`coactivation`).
    pub half_life_days: f64,
    /// Half-life (days) of an edge created by similarity and never reinforced.
    pub similarity_half_life_days: f64,
    /// Below this, an edge is dormant: kept, no longer travelled.
    pub dormancy_threshold: f64,
    /// Below this, an edge becomes eligible for archival.
    pub forget_threshold: f64,
    /// An edge untouched for this many days may be archived.
    pub forget_after_days: i64,
    /// Reinforcements after which an edge is protected for good.
    pub protected_after: u32,
    /// Floor a protected edge never falls below.
    pub protection_floor: f64,
    /// Edges a node keeps whatever happens (its strongest are never taken).
    pub min_degree: usize,
    /// Share of the walked edges one pass may archive at most.
    pub max_archive_fraction: f64,
    /// Outgoing synapses above which a note gets no NEW edge.
    ///
    /// A ceiling at the WRITE: `reinforce_synapses` and `coactivate_session`
    /// create (or revive) an edge only when both endpoints are under it, and
    /// keep reinforcing the edges that exist. Without it a note's degree was
    /// bounded only by the size of its project (measured: ~250 edges per note
    /// on a 2 201-note project). Twice the largest co-activation set
    /// ([`crate::notes::coactivation::MAX_COACTIVATION_SET`]): a note can sit
    /// in two full contexts before its neighbourhood closes.
    pub max_degree: usize,
}

impl Default for DecayPolicy {
    fn default() -> Self {
        let forget_threshold = 0.02;
        let half_life_days = Self::half_life_days_for(DAYS_TO_FORGET, forget_threshold);
        Self {
            half_life_days,
            // A similarity edge decays twice as fast, as the legacy model did.
            similarity_half_life_days: half_life_days / 2.0,
            // The single threshold: the legacy split (0.05 in the heartbeat,
            // 0.15 in the homeostasis) let the same edge survive one path and
            // die in the other on the same day.
            dormancy_threshold: 0.15,
            forget_threshold,
            forget_after_days: 14,
            protected_after: 3,
            protection_floor: 0.15,
            min_degree: 3,
            max_archive_fraction: 0.05,
            max_degree: 48,
        }
    }
}

impl DecayPolicy {
    /// Half-life that brings a weight of 1.0 to `threshold` in `days`.
    pub fn half_life_days_for(days: f64, threshold: f64) -> f64 {
        if days <= 0.0 || threshold <= 0.0 || threshold >= 1.0 {
            return 1.0;
        }
        days / (1.0 / threshold).log2()
    }

    /// Half-life of an edge, by provenance.
    ///
    /// Anything that is not `coactivation` is a similarity edge: the backfill
    /// creates it, no reader ever rewards it, so it decays at the faster rate.
    pub fn half_life_for(&self, source: &str) -> f64 {
        if source == "coactivation" {
            self.half_life_days
        } else {
            self.similarity_half_life_days
        }
    }

    /// The weight after `elapsed_secs` without reinforcement.
    ///
    /// `w · 2^(−Δt / h)`: the SAME result whether the caller runs one pass over
    /// 6 hours or two passes over 3 hours. A non-positive elapsed time leaves
    /// the weight untouched (clock skew never resurrects nor erases).
    pub fn decayed(&self, weight: f64, elapsed_secs: f64, source: &str) -> f64 {
        let h = self.half_life_for(source);
        if elapsed_secs <= 0.0 || h <= 0.0 {
            return weight;
        }
        weight * 0.5_f64.powf(elapsed_secs / (h * 86_400.0))
    }

    /// [`Self::decayed`], with the protection floor applied: an edge reinforced
    /// enough never becomes dormant, whatever its age. Both ends are taken to
    /// keep their links; see [`Self::decayed_in_pass`].
    pub fn decayed_protected(
        &self,
        weight: f64,
        elapsed_secs: f64,
        source: &str,
        reinforcements: u32,
    ) -> f64 {
        self.decayed_in_pass(weight, elapsed_secs, source, reinforcements, true)
    }

    /// The weight one pass writes on an edge: what the Cypher of the store and
    /// the in-memory store both compute.
    ///
    /// - `both_alive` false (an end is a note that no longer keeps its links):
    ///   the edge is FROZEN. It is waiting to be archived, and the archive must
    ///   hold the weight it had when the note stopped being reachable — the cap
    ///   can make it wait several passes.
    /// - otherwise [`Self::decayed`], then the protection floor
    ///   ([`Self::protected`]): a proven edge is held AT the floor, raised when
    ///   it is under it.
    pub fn decayed_in_pass(
        &self,
        weight: f64,
        elapsed_secs: f64,
        source: &str,
        reinforcements: u32,
        both_alive: bool,
    ) -> f64 {
        if !both_alive {
            return weight;
        }
        self.protected(self.decayed(weight, elapsed_secs, source), reinforcements)
    }

    /// Raise `weight` to the protection floor when the edge is proven.
    pub fn protected(&self, weight: f64, reinforcements: u32) -> f64 {
        if reinforcements >= self.protected_after && weight < self.protection_floor {
            self.protection_floor
        } else {
            weight
        }
    }

    /// Whether an edge may be archived now.
    ///
    /// Three conditions, all required: below the forget threshold, not proven
    /// by use, and untouched for [`Self::forget_after_days`]. `last_touch` is
    /// `coalesce(last_reinforced_at, created_at)`: an edge created recently is
    /// never forgotten, even if nothing reinforced it yet.
    pub fn is_forgettable(
        &self,
        weight: f64,
        reinforcements: u32,
        last_touch: Option<DateTime<Utc>>,
        now: DateTime<Utc>,
    ) -> bool {
        if weight >= self.forget_threshold || reinforcements >= self.protected_after {
            return false;
        }
        match last_touch {
            Some(at) => (now - at).num_days() >= self.forget_after_days,
            // No timestamp at all: an edge of unknown age is left alone. The
            // migrator is what fills `created_at`, never this pass.
            None => false,
        }
    }

    /// The policy a legacy caller asked for, in the terms of this model.
    ///
    /// `decay_amount` is the amount the old subtractive model removed per
    /// pass at weight 1.0; it becomes the calendar: the same edge forgets after
    /// the same number of days. `prune_threshold` becomes the forget threshold
    /// (the only cut-off), and the dormancy threshold stays above it. The
    /// protection floor is the dormancy threshold, capped at the default floor.
    pub fn legacy(decay_amount: f64, prune_threshold: f64) -> Self {
        let mut policy = Self::default();
        let threshold = prune_threshold.clamp(0.001, 0.5);
        let days = if decay_amount > 0.0 {
            DAYS_TO_FORGET * (decay_amount / 0.02)
        } else {
            DAYS_TO_FORGET
        };
        policy.forget_threshold = threshold;
        policy.half_life_days = Self::half_life_days_for(days, threshold);
        policy.similarity_half_life_days = policy.half_life_days / 2.0;
        policy.dormancy_threshold = (threshold * 7.5).min(1.0);
        // The floor follows the dormancy threshold but never exceeds the
        // default one. Uncapped, `legacy(_, 0.1)` — the default of the admin
        // action — put it at 0.75, and since a proven edge is HELD AT the
        // floor, a "decay" pass raised every proven edge to 0.75.
        policy.protection_floor = policy
            .dormancy_threshold
            .min(Self::default().protection_floor);
        policy
    }

    /// How many edges one pass may archive, out of `walked` edges walked.
    ///
    /// Always at least one so a small project can still forget, and never more
    /// than a twentieth of the graph by default: a single pass cannot empty it.
    pub fn archive_cap(&self, walked: usize) -> usize {
        let cap = (walked as f64 * self.max_archive_fraction).ceil() as usize;
        cap.max(1)
    }
}

/// What one forgetting pass did. Journaled, so the loss stops being invisible.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassReport {
    /// Edges walked and decayed.
    pub decayed: usize,
    /// Of those, the ones now below the dormancy threshold (kept, not travelled).
    pub dormant: usize,
    /// Of those, the ones protected by their reinforcement count.
    pub protected: usize,
    /// Edges moved to `:FORGOTTEN` (never destroyed), whatever the reason.
    pub archived: usize,
    /// Of those, the ones archived because an end is no longer a live note
    /// ([`FORGOTTEN_ENDPOINT_INACTIVE`]).
    #[serde(default)]
    pub archived_inactive: usize,
    /// The archive cap was reached: the pass stopped early and the rest is
    /// left for the next one.
    pub capped: bool,
}

impl PassReport {
    /// A pass that walked `decayed` edges, of which `dormant` fell asleep.
    pub fn new(decayed: usize, dormant: usize, protected: usize) -> Self {
        Self {
            decayed,
            dormant,
            protected,
            archived: 0,
            archived_inactive: 0,
            capped: false,
        }
    }
}

/// The stock catch-up: report the `SYNAPSE` edges that lead nowhere (an end
/// that no longer keeps its links) and — unless `dry_run` — archive them.
///
/// The forgetting pass now archives a capped share of them at each run; this is
/// the operator's way to see the stock and clear it at once. One function for
/// the HTTP route and the MCP action, so the two cannot drift. `dry_run` is the
/// default everywhere: a question must not be answered with a write. Nothing is
/// destroyed: each edge becomes a `:FORGOTTEN` archive
/// ([`FORGOTTEN_ENDPOINT_INACTIVE`]) a reinforcement revives.
///
/// WRITING NEEDS A PROJECT. Without `project_id` only the dry run is accepted
/// (the instance-wide count); `dry_run = false` without one is refused
/// ([`ARCHIVE_INACTIVE_REQUIRES_PROJECT`]) before anything is read or written.
pub async fn archive_inactive_synapses(
    graph: &dyn crate::neo4j::traits::GraphStore,
    project_id: Option<uuid::Uuid>,
    dry_run: bool,
) -> anyhow::Result<serde_json::Value> {
    if let Some(refusal) = archive_inactive_refusal(project_id, dry_run) {
        anyhow::bail!(refusal);
    }
    let (to_archive, protected) = graph.count_inactive_synapses(project_id).await?;

    if dry_run {
        return Ok(serde_json::json!({
            "dry_run": true,
            "project_id": project_id,
            "to_archive": to_archive,
            "protected": protected,
            "archived": 0,
            "hint": "POST the same body with dry_run=false to archive them as FORGOTTEN (never deleted)",
        }));
    }

    let archived = graph.archive_inactive_synapses(project_id).await?;
    let (remaining, _) = graph.count_inactive_synapses(project_id).await?;

    Ok(serde_json::json!({
        "dry_run": false,
        "project_id": project_id,
        "to_archive": to_archive,
        "protected": protected,
        "archived": archived,
        "remaining": remaining,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 11, 2, 12, 0, 0).unwrap()
    }

    /// The whole point of the change: the cadence of the pass no longer decides
    /// how much is forgotten. Two passes over three hours and one pass over six
    /// hours land on the same weight.
    #[test]
    fn two_short_passes_forget_exactly_as_one_long_pass() {
        let p = DecayPolicy::default();
        let six_hours = 6.0 * 3600.0;
        let three_hours = 3.0 * 3600.0;

        let once = p.decayed(0.8, six_hours, "coactivation");
        let twice = p.decayed(
            p.decayed(0.8, three_hours, "coactivation"),
            three_hours,
            "coactivation",
        );

        assert!((once - twice).abs() < 1e-12, "once={once} twice={twice}");
    }

    /// A server that ran nothing for three days catches up in one pass, instead
    /// of forgetting as if only one interval had elapsed.
    #[test]
    fn a_downtime_is_caught_up_by_the_next_pass() {
        let p = DecayPolicy::default();
        let six_hours = 6.0 * 3600.0;
        let three_days = 72.0 * 3600.0;

        let hourly = p.decayed(1.0, six_hours, "coactivation");
        let after_downtime = p.decayed(1.0, three_days, "coactivation");

        // One interval costs ~8 % at the top weight (the exponential is steeper
        // than the subtraction it replaced); three days cost two thirds.
        assert!(hourly > 0.90 && hourly < 0.95, "hourly={hourly}");
        assert!(
            after_downtime < 0.5,
            "three days must be far lower: {after_downtime}"
        );
    }

    /// The measured defect: a weak edge died in 1.9 days under subtraction.
    /// Under a proportional decay of the same calendar rate it lives longer.
    #[test]
    fn a_weak_edge_forgets_much_slower_than_subtraction_did() {
        let p = DecayPolicy::default();
        let day = 86_400.0;

        // 0.2 -> below the forget threshold, in whole days.
        let mut w = 0.2;
        let mut days = 0.0;
        while w >= p.forget_threshold && days < 400.0 {
            days += 1.0;
            w = p.decayed(0.2, days * day, "coactivation");
        }

        // Legacy: (0.2 - 0.05) / 0.02 = 7.5 passes of 6 h = 1.9 days.
        assert!(
            days > 4.0,
            "a weak edge must not vanish in 1.9 days, measured {days}"
        );
    }

    /// The calendar rate is the legacy one for a USED edge: 1.0 reaches the
    /// forget threshold in roughly the measured 11.9 days.
    #[test]
    fn a_used_edge_forgets_on_the_legacy_calendar() {
        let p = DecayPolicy::default();
        let w = p.decayed(1.0, DAYS_TO_FORGET * 86_400.0, "coactivation");
        assert!((w - p.forget_threshold).abs() < 1e-9, "w={w}");
    }

    /// A similarity edge halves twice as fast, as the legacy 2x rate did.
    #[test]
    fn an_unrewarded_similarity_edge_decays_twice_as_fast() {
        let p = DecayPolicy::default();
        let day = 86_400.0;
        let sim = p.decayed(1.0, day, "cosine");
        let coact = p.decayed(1.0, day, "coactivation");
        assert!(sim < coact, "sim={sim} coact={coact}");
        // Half the half-life means twice the exponent: one day of similarity
        // decays exactly as much as two days of co-activation.
        let coact_two = p.decayed(1.0, 2.0 * day, "coactivation");
        assert!(
            (sim - coact_two).abs() < 1e-9,
            "sim={sim} coact_two={coact_two}"
        );
    }

    /// Forgetting must not be able to erase what has served repeatedly.
    #[test]
    fn a_proven_edge_never_become_dormant_nor_forgettable() {
        let p = DecayPolicy::default();
        let ancient = 10_000.0 * 86_400.0;

        let w = p.decayed_protected(0.9, ancient, "coactivation", p.protected_after);
        assert!((w - p.protection_floor).abs() < 1e-9, "w={w}");
        assert!(!p.is_forgettable(
            w,
            p.protected_after,
            Some(now() - chrono::Duration::days(365)),
            now()
        ));
    }

    /// The floor of `legacy` never exceeds the default one: with the default of
    /// the admin action (`legacy(_, 0.1)`) it used to be 0.75, and a pass
    /// raised every proven edge to 0.75.
    #[test]
    fn the_legacy_floor_never_exceeds_the_default_one() {
        let default_floor = DecayPolicy::default().protection_floor;
        for threshold in [0.0, 0.001, 0.01, 0.02, 0.1, 0.5, 9.0] {
            let p = DecayPolicy::legacy(0.01, threshold);
            assert!(
                p.protection_floor <= default_floor,
                "threshold {threshold}: floor {}",
                p.protection_floor
            );
            assert!(p.protection_floor <= p.dormancy_threshold);
        }
        let legacy = DecayPolicy::legacy(0.01, 0.1);
        for elapsed in [0.0, 3600.0, 30.0 * 86_400.0] {
            let w = legacy.decayed_in_pass(0.3, elapsed, "coactivation", 3, true);
            assert!(w <= 0.3, "elapsed {elapsed}: 0.3 became {w}");
        }
        // Under the floor, a proven edge is raised TO the floor, no higher.
        let w = legacy.decayed_in_pass(0.05, 3600.0, "coactivation", 3, true);
        assert!((w - default_floor).abs() < 1e-9, "w={w}");
    }

    /// An edge with a dead end is frozen: whatever the elapsed time, the
    /// source or the reinforcement count, its weight does not move.
    #[test]
    fn an_edge_with_a_dead_end_is_frozen() {
        let p = DecayPolicy::default();
        let ancient = 10_000.0 * 86_400.0;
        for (w, rc) in [
            (0.9, 0),
            (0.9, p.protected_after),
            (0.05, p.protected_after),
        ] {
            for source in ["coactivation", "cosine"] {
                assert_eq!(p.decayed_in_pass(w, ancient, source, rc, false), w);
            }
        }
    }

    /// An edge created recently is never archived, even if nothing reinforced
    /// it yet: the backfill must not be undone the day it ran.
    #[test]
    fn a_fresh_edge_is_not_forgettable() {
        let p = DecayPolicy::default();
        let fresh = now() - chrono::Duration::days(1);
        assert!(!p.is_forgettable(0.001, 0, Some(fresh), now()));
    }

    /// ...but an edge untouched for longer than the policy says, below the
    /// threshold, and never proven, is.
    #[test]
    fn an_abandoned_weak_edge_is_forgettable() {
        let p = DecayPolicy::default();
        let old = now() - chrono::Duration::days(p.forget_after_days + 1);
        assert!(p.is_forgettable(0.001, 0, Some(old), now()));
        assert!(p.is_forgettable(0.001, 0, Some(old), now()) || p.protected_after == 0);
    }

    /// An edge with no timestamp is left alone: unknown age is not an excuse.
    ///
    /// (This is the FORGET clock 2014 last reinforcement or creation. The DECAY
    /// clock is `decayed_at`, and it is never a reason to forget.)
    #[test]
    fn an_edge_of_unknown_age_is_never_forgotten() {
        let p = DecayPolicy::default();
        assert!(!p.is_forgettable(0.0, 0, None, now()));
    }

    /// One pass can never empty a graph: the cap is a twentieth, at least one.
    #[test]
    fn one_pass_cannot_empty_the_graph() {
        let p = DecayPolicy::default();
        assert_eq!(p.archive_cap(0), 1, "a small project can still forget");
        assert_eq!(p.archive_cap(10), 1);
        assert_eq!(p.archive_cap(1000), 50);
        assert_eq!(p.archive_cap(59_254), 2_963);
    }

    /// The default policy forgets at one single threshold, not two: the value
    /// the heartbeat and the homeostasis both use is this one.
    #[test]
    fn the_thresholds_are_ordered_and_single() {
        let p = DecayPolicy::default();
        assert!(p.forget_threshold < p.dormancy_threshold);
        assert_eq!(p.protection_floor, p.dormancy_threshold);
        assert!(p.half_life_days > 0.0 && p.similarity_half_life_days > 0.0);
    }
}

/// The pass, against the in-memory store: what the graph DOES, not only what
/// the formula says. Every assertion here is one line of the contract the
/// twenty-eight measured defects asked for.
#[cfg(test)]
mod pass {
    use super::*;
    use crate::neo4j::mock::{MockGraphStore, MockSynapseMeta};
    use crate::neo4j::traits::*;
    use crate::notes::{Note, NoteType};
    use std::sync::Arc;
    use uuid::Uuid;

    /// Two notes of ONE project (a reinforcement skips a cross-project pair).
    async fn pair(store: &MockGraphStore, weight: f64) -> (Uuid, Uuid) {
        let project = Uuid::new_v4();
        let a = Note::new(Some(project), NoteType::Gotcha, "a".into(), "a".into());
        let b = Note::new(Some(project), NoteType::Gotcha, "b".into(), "b".into());
        let (a_id, b_id) = (a.id, b.id);
        store.create_note(&a).await.unwrap();
        store.create_note(&b).await.unwrap();
        store
            .create_synapses(a_id, &[(b_id, weight)])
            .await
            .unwrap();
        (a_id, b_id)
    }

    async fn weight(store: &MockGraphStore, a: Uuid, b: Uuid) -> f64 {
        store
            .get_synapses(a)
            .await
            .unwrap()
            .into_iter()
            .find(|(id, _)| *id == b)
            .map(|(_, w)| w)
            .expect("the edge is still there")
    }

    /// Age the edge and give it a reinforcement count.
    async fn age(store: &MockGraphStore, a: Uuid, b: Uuid, days: i64, reinforcements: u32) {
        let key = if a < b { (a, b) } else { (b, a) };
        store.synapse_meta.write().await.insert(
            key,
            MockSynapseMeta {
                last_touch: Utc::now() - chrono::Duration::days(days),
                reinforcements,
            },
        );
    }

    /// The whole reason for the change: a pass that runs twice in a row decays
    /// nothing the second time. The legacy model subtracted per PASS, so a
    /// restart or a catch-up erased twice as fast.
    #[tokio::test]
    async fn a_second_pass_in_a_row_forgets_nothing() {
        let store = Arc::new(MockGraphStore::new());
        let (a, b) = pair(&store, 0.9).await;
        let policy = DecayPolicy::default();

        store.decay_synapses(&policy).await.unwrap();
        let after_one = weight(&store, a, b).await;
        let second = store.decay_synapses(&policy).await.unwrap();
        let after_two = weight(&store, a, b).await;

        assert!(second.decayed > 0, "the pass still walks the edges");
        assert_eq!(
            after_one, after_two,
            "no elapsed time, no forgetting: {after_one} -> {after_two}"
        );
        assert!(after_one < 0.9, "the first pass did decay it");
    }

    /// An abandoned edge leaves the traversal but NOT the graph: it becomes a
    /// `:FORGOTTEN` archive the store still holds.
    #[tokio::test]
    async fn an_abandoned_edge_is_archived_never_destroyed() {
        let store = Arc::new(MockGraphStore::new());
        let (a, b) = pair(&store, 0.01).await;
        age(&store, a, b, 30, 0).await;
        let policy = DecayPolicy {
            min_degree: 0,
            ..DecayPolicy::default()
        };

        let report = store.decay_synapses(&policy).await.unwrap();

        assert_eq!(report.archived, 1, "one pair archived: {report:?}");
        assert!(store.get_synapses(a).await.unwrap().is_empty());
        let archived = store.forgotten_synapses.read().await;
        let key = if a < b { (a, b) } else { (b, a) };
        assert!(
            archived.contains_key(&key),
            "the archive is the trace the legacy DELETE never left"
        );
    }

    /// A node is never orphaned by forgetting: the two ends must each keep more
    /// than `min_degree` edges for an edge to go.
    #[tokio::test]
    async fn a_pass_never_orphans_a_node() {
        let store = Arc::new(MockGraphStore::new());
        let (a, b) = pair(&store, 0.01).await;
        age(&store, a, b, 30, 0).await;

        let report = store.decay_synapses(&DecayPolicy::default()).await.unwrap();

        assert_eq!(report.archived, 0, "min_degree protects the last edges");
        assert_eq!(weight(&store, a, b).await, weight(&store, a, b).await);
    }

    /// Evidence outranks age: an edge reinforced enough is raised to the floor
    /// and never archived, however long it slept.
    #[tokio::test]
    async fn a_proven_edge_is_protected_for_good() {
        let store = Arc::new(MockGraphStore::new());
        let (a, b) = pair(&store, 0.01).await;
        age(&store, a, b, 365, 3).await;
        let policy = DecayPolicy {
            min_degree: 0,
            ..DecayPolicy::default()
        };

        let report = store.decay_synapses(&policy).await.unwrap();

        assert_eq!(report.archived, 0);
        assert_eq!(report.protected, 2, "both directions are reported");
        let w = weight(&store, a, b).await;
        assert!(
            (w - policy.protection_floor).abs() < 1e-9,
            "a proven edge sits on the floor, not under it: {w}"
        );
    }

    /// The admin action's default policy (`legacy(_, 0.1)`) had its floor at
    /// 0.75: a "decay" pass pushed a thrice-reinforced edge at 0.3 UP to 0.75.
    /// It decays or stays, never rises; and a proven edge under the floor is
    /// raised to the default floor (0.15) at most.
    #[tokio::test]
    async fn a_legacy_pass_never_raises_a_proven_edge() {
        let policy = DecayPolicy::legacy(0.01, 0.1);
        let default_floor = DecayPolicy::default().protection_floor;

        let store = Arc::new(MockGraphStore::new());
        let (a, b) = pair(&store, 0.3).await;
        age(&store, a, b, 1, 3).await;
        store.decay_synapses(&policy).await.unwrap();
        let w = weight(&store, a, b).await;
        assert!(w <= 0.3, "a decay pass raised 0.3 to {w}");
        assert!(
            w >= default_floor,
            "a proven edge fell under the floor: {w}"
        );

        let store = Arc::new(MockGraphStore::new());
        let (a, b) = pair(&store, 0.05).await;
        age(&store, a, b, 1, 3).await;
        store.decay_synapses(&policy).await.unwrap();
        let w = weight(&store, a, b).await;
        assert!(
            (w - default_floor).abs() < 1e-9,
            "a proven edge under the floor is raised to 0.15, no higher: {w}"
        );
    }

    /// Five active notes of one project; A↔B reinforced three times (so
    /// protected); a few edges between the others.
    async fn five_notes(store: &MockGraphStore) -> (Uuid, [Uuid; 5]) {
        let project = Uuid::new_v4();
        let mut ids = [Uuid::nil(); 5];
        for (i, id) in ids.iter_mut().enumerate() {
            let n = Note::new(
                Some(project),
                NoteType::Gotcha,
                format!("n{i}"),
                "test".into(),
            );
            *id = n.id;
            store.create_note(&n).await.unwrap();
        }
        let [a, b, c, d, e] = ids;
        for _ in 0..3 {
            store.reinforce_synapses(&[a, b], 0.05).await.unwrap();
        }
        store
            .create_synapses(a, &[(c, 0.8), (d, 0.8), (e, 0.8)])
            .await
            .unwrap();
        store.create_synapses(c, &[(d, 0.8)]).await.unwrap();
        // The in-memory store is born one interval old: no elapsed time here,
        // so that only the rule under test moves a weight.
        *store.synapses_decayed_at.write().await = None;
        (project, ids)
    }

    async fn set_status(store: &MockGraphStore, id: Uuid, status: crate::notes::NoteStatus) {
        store
            .update_note(id, None, None, Some(status), None, None)
            .await
            .unwrap()
            .expect("the note exists");
    }

    fn key(a: Uuid, b: Uuid) -> (Uuid, Uuid) {
        if a < b {
            (a, b)
        } else {
            (b, a)
        }
    }

    /// The measured defect (16/12/2026: 29 % of 552 410 edges pointed at an
    /// archived or obsolete note): no status change touched an edge, and three
    /// reinforcements kept it at the floor for ever. An edge that leads nowhere
    /// is archived by the pass — whatever its weight, age, reinforcements or
    /// the degree of its ends — and never destroyed.
    #[tokio::test]
    async fn a_protected_edge_to_an_archived_note_is_archived_not_kept() {
        let store = Arc::new(MockGraphStore::new());
        let (_project, [a, b, c, d, e]) = five_notes(&store).await;
        let before = weight(&store, a, b).await;
        set_status(&store, b, crate::notes::NoteStatus::Archived).await;
        let policy = DecayPolicy::default();

        let report = store.decay_synapses(&policy).await.unwrap();

        // No SYNAPSE A↔B any more, in either direction.
        assert!(
            store
                .get_synapses(a)
                .await
                .unwrap()
                .iter()
                .all(|(id, _)| *id != b),
            "A still reaches the archived note"
        );
        assert!(
            store.get_synapses(b).await.unwrap().is_empty(),
            "the archived note still has synapses"
        );
        assert_eq!(report.archived_inactive, 1, "{report:?}");
        assert_eq!(report.archived, 1, "{report:?}");

        // One archive for the pair, with its reason, weight and counter.
        {
            let forgotten = store.forgotten_synapses.read().await;
            assert_eq!(forgotten.len(), 1, "one archive, not two");
            assert_eq!(forgotten.get(&key(a, b)), Some(&before));
            let meta = store.forgotten_meta.read().await;
            let m = meta.get(&key(a, b)).expect("the archive says why");
            assert_eq!(m.reason, FORGOTTEN_ENDPOINT_INACTIVE);
            assert_eq!(m.reinforcements, 3, "the evidence is kept, not erased");
        }

        // The edges between live notes are untouched.
        for (x, y) in [(a, c), (a, d), (a, e), (c, d)] {
            assert_eq!(weight(&store, x, y).await, 0.8);
            assert_eq!(weight(&store, y, x).await, 0.8);
        }

        // Idempotent: an archived edge is no longer a SYNAPSE.
        let second = store.decay_synapses(&policy).await.unwrap();
        assert_eq!((second.archived, second.archived_inactive), (0, 0));
    }

    /// Archived, not lost: the note comes back, a reinforcement finds the pair
    /// and revives it AT THE WEIGHT IT HAD.
    #[tokio::test]
    async fn an_edge_archived_for_a_dead_end_revives_when_the_note_comes_back() {
        let store = Arc::new(MockGraphStore::new());
        let (_project, [a, b, ..]) = five_notes(&store).await;
        let before = weight(&store, a, b).await;
        set_status(&store, b, crate::notes::NoteStatus::Archived).await;
        store.decay_synapses(&DecayPolicy::default()).await.unwrap();
        assert!(store.get_synapses(b).await.unwrap().is_empty());

        set_status(&store, b, crate::notes::NoteStatus::Active).await;
        store.reinforce_synapses(&[a, b], 0.0).await.unwrap();

        assert_eq!(weight(&store, a, b).await, before);
        assert_eq!(weight(&store, b, a).await, before);
        assert!(store.forgotten_synapses.read().await.is_empty());
        // ...and the pass leaves it alone now that both ends are live.
        let report = store.decay_synapses(&DecayPolicy::default()).await.unwrap();
        assert_eq!(report.archived, 0);
    }

    /// Archived (0.9-ish, three reinforcements), recreated by the backfill —
    /// which does not look at the archive — as a fresh, weaker, never
    /// reinforced edge, then archived again: the pair has ONE archive, and it
    /// keeps the RICHER weight and counter. An archive never gets poorer.
    #[tokio::test]
    async fn a_pair_archived_twice_has_one_archive() {
        let store = Arc::new(MockGraphStore::new());
        let (_project, [a, b, ..]) = five_notes(&store).await;
        let policy = DecayPolicy::default();
        let rich = weight(&store, a, b).await;
        set_status(&store, b, crate::notes::NoteStatus::Archived).await;
        store.decay_synapses(&policy).await.unwrap();
        assert_eq!(
            store.forgotten_synapses.read().await.get(&key(a, b)),
            Some(&rich)
        );

        // The note comes back; the backfill recreates a poorer edge and the
        // store forgets the pair was ever reinforced.
        set_status(&store, b, crate::notes::NoteStatus::Active).await;
        let poor = 0.3;
        assert!(poor < rich, "the case under test: {poor} < {rich}");
        store.create_synapses(a, &[(b, poor)]).await.unwrap();
        store
            .synapse_meta
            .write()
            .await
            .get_mut(&key(a, b))
            .expect("the pair has a meta")
            .reinforcements = 0;
        assert_eq!(
            store.forgotten_synapses.read().await.len(),
            1,
            "the backfill left the first archive in place"
        );
        set_status(&store, b, crate::notes::NoteStatus::Obsolete).await;
        let report = store.decay_synapses(&policy).await.unwrap();

        assert_eq!(report.archived_inactive, 1);
        assert!(store.get_synapses(b).await.unwrap().is_empty());
        let forgotten = store.forgotten_synapses.read().await;
        assert_eq!(forgotten.len(), 1, "merged, not doubled");
        assert_eq!(
            forgotten.get(&key(a, b)),
            Some(&rich),
            "the archive keeps the highest weight, not the latest"
        );
        let meta = store.forgotten_meta.read().await;
        assert_eq!(meta.len(), 1);
        assert_eq!(
            meta[&key(a, b)].reinforcements,
            3,
            "the archive keeps the highest counter, not the latest"
        );
        assert_eq!(meta[&key(a, b)].reason, FORGOTTEN_ENDPOINT_INACTIVE);
    }

    /// ...and the merge goes both ways: a RICHER edge archived over a poorer
    /// archive wins.
    #[tokio::test]
    async fn a_richer_edge_enriches_the_archive_of_its_pair() {
        let store = Arc::new(MockGraphStore::new());
        let (_project, [a, b, ..]) = five_notes(&store).await;
        store
            .forgotten_synapses
            .write()
            .await
            .insert(key(a, b), 0.01);
        let rich = weight(&store, a, b).await;
        set_status(&store, b, crate::notes::NoteStatus::Archived).await;

        store.decay_synapses(&DecayPolicy::default()).await.unwrap();

        assert_eq!(
            store.forgotten_synapses.read().await.get(&key(a, b)),
            Some(&rich)
        );
        assert_eq!(
            store.forgotten_meta.read().await[&key(a, b)].reinforcements,
            3
        );
    }

    /// A dead-end edge the cap left for the next pass keeps EXACTLY its weight
    /// while it waits — a year goes by between the two passes — and is then
    /// archived with that weight: the archive holds what the edge was worth
    /// when its note stopped being reachable.
    #[tokio::test]
    async fn a_dead_end_edge_left_by_the_cap_is_frozen_until_it_is_archived() {
        let store = Arc::new(MockGraphStore::new());
        let (_project, [a, b, c, d, e]) = five_notes(&store).await;
        // Two dead ends, A↔B (protected) and A↔E (never reinforced), and a cap
        // of ONE edge per pass (5 pairs walked in both directions, 5 %).
        set_status(&store, b, crate::notes::NoteStatus::Archived).await;
        set_status(&store, e, crate::notes::NoteStatus::Obsolete).await;
        let before = [(a, b, weight(&store, a, b).await), (a, e, 0.8)];
        let policy = DecayPolicy::default();
        let a_year_ago = || Some(Utc::now() - chrono::Duration::days(365));

        *store.synapses_decayed_at.write().await = a_year_ago();
        let first = store.decay_synapses(&policy).await.unwrap();
        assert_eq!(
            (first.archived_inactive, first.capped),
            (1, true),
            "the cap leaves one dead end for the next pass: {first:?}"
        );

        // The one that waits did not move, in either direction...
        let mut left = Vec::new();
        for (x, y, w) in before {
            let still = store
                .get_synapses(x)
                .await
                .unwrap()
                .iter()
                .any(|(id, _)| *id == y);
            if still {
                assert_eq!(weight(&store, x, y).await, w, "frozen while it waits");
                assert_eq!(weight(&store, y, x).await, w, "frozen while it waits");
                left.push((x, y, w));
            } else {
                assert_eq!(
                    store.forgotten_synapses.read().await.get(&key(x, y)),
                    Some(&w),
                    "archived at the weight it had"
                );
            }
        }
        assert_eq!(left.len(), 1);
        // ...while a live edge did decay over that year (the pass is not idle).
        assert!(weight(&store, c, d).await < 0.8, "a live edge decays");

        // Another year, another pass: archived AT THAT WEIGHT.
        *store.synapses_decayed_at.write().await = a_year_ago();
        let second = store.decay_synapses(&policy).await.unwrap();
        assert!(second.archived_inactive >= 1, "{second:?}");
        let (x, y, w) = left[0];
        assert_eq!(
            store.forgotten_synapses.read().await.get(&key(x, y)),
            Some(&w),
            "the archive holds the weight the edge had when its note went away"
        );
    }

    /// `stale` is set by the freshness score on a note nobody confirmed for a
    /// while: it keeps its edges. Only an invalidated note (`obsolete`,
    /// `archived`) loses them.
    #[tokio::test]
    async fn a_stale_note_keeps_its_edges_and_an_obsolete_one_loses_them() {
        let store = Arc::new(MockGraphStore::new());
        let (project, [a, b, c, _d, e]) = five_notes(&store).await;
        set_status(&store, b, crate::notes::NoteStatus::Stale).await;
        set_status(&store, c, crate::notes::NoteStatus::NeedsReview).await;
        let w_ab = weight(&store, a, b).await;

        let report = store.decay_synapses(&DecayPolicy::default()).await.unwrap();

        assert_eq!(report.archived_inactive, 0, "{report:?}");
        assert_eq!(
            weight(&store, a, b).await,
            w_ab,
            "the stale note is reached"
        );
        assert_eq!(weight(&store, b, a).await, w_ab);
        assert_eq!(weight(&store, a, c).await, 0.8);
        assert!(store.forgotten_synapses.read().await.is_empty());
        assert_eq!(
            store.count_inactive_synapses(Some(project)).await.unwrap(),
            (0, 0),
            "the catch-up counts nothing either"
        );

        set_status(&store, e, crate::notes::NoteStatus::Obsolete).await;
        let report = store.decay_synapses(&DecayPolicy::default()).await.unwrap();

        assert_eq!(report.archived_inactive, 1, "{report:?}");
        assert!(store.get_synapses(e).await.unwrap().is_empty());
        assert!(
            (weight(&store, a, b).await - w_ab).abs() < 1e-6,
            "the stale note's edge is still there"
        );
    }

    /// Writing needs a project: `dry_run = false` without `project_id` is
    /// refused by name, and NOTHING is written — on a store full of dead ends.
    #[tokio::test]
    async fn the_catch_up_refuses_to_write_without_a_project() {
        let store = Arc::new(MockGraphStore::new());
        let (_project, [a, b, ..]) = five_notes(&store).await;
        set_status(&store, b, crate::notes::NoteStatus::Archived).await;
        let w_ab = weight(&store, a, b).await;

        let refused = archive_inactive_synapses(store.as_ref(), None, false)
            .await
            .expect_err("a write without a project is refused");
        assert!(
            refused
                .to_string()
                .starts_with(ARCHIVE_INACTIVE_REQUIRES_PROJECT),
            "{refused}"
        );
        assert_eq!(weight(&store, a, b).await, w_ab, "nothing was written");
        assert!(store.forgotten_synapses.read().await.is_empty());

        // The instance-wide DRY RUN stays allowed: it is the useful count.
        let dry = archive_inactive_synapses(store.as_ref(), None, true)
            .await
            .unwrap();
        assert_eq!(dry["to_archive"], 2, "{dry}");
        assert_eq!(dry["archived"], 0);
        assert!(store.forgotten_synapses.read().await.is_empty());

        assert_eq!(archive_inactive_refusal(None, true), None);
        assert_eq!(archive_inactive_refusal(Some(Uuid::new_v4()), false), None);
        assert!(archive_inactive_refusal(None, false).is_some());
    }

    /// The stock catch-up: the dry run counts and writes nothing; the real run
    /// archives everything; a second run finds nothing.
    #[tokio::test]
    async fn the_catch_up_counts_first_then_archives_then_finds_nothing() {
        let store = Arc::new(MockGraphStore::new());
        let (project, [a, b, c, d, _e]) = five_notes(&store).await;
        // Two dead ends: B (A↔B, protected) and D (A↔D, C↔D, unproven).
        set_status(&store, b, crate::notes::NoteStatus::Archived).await;
        set_status(&store, d, crate::notes::NoteStatus::Obsolete).await;
        let w_ab = weight(&store, a, b).await;

        let dry = archive_inactive_synapses(store.as_ref(), Some(project), true)
            .await
            .unwrap();
        assert_eq!(dry["dry_run"], true);
        assert_eq!(dry["to_archive"], 6, "three pairs, both directions: {dry}");
        assert_eq!(dry["protected"], 2, "A↔B, both directions: {dry}");
        assert_eq!(dry["archived"], 0);
        assert_eq!(weight(&store, a, b).await, w_ab, "a dry run writes nothing");
        assert!(store.forgotten_synapses.read().await.is_empty());

        // Another project sees nothing of it.
        let elsewhere = archive_inactive_synapses(store.as_ref(), Some(Uuid::new_v4()), true)
            .await
            .unwrap();
        assert_eq!(elsewhere["to_archive"], 0);

        let real = archive_inactive_synapses(store.as_ref(), Some(project), false)
            .await
            .unwrap();
        assert_eq!(real["archived"], 6, "{real}");
        assert_eq!(real["remaining"], 0, "{real}");
        assert!(store.get_synapses(b).await.unwrap().is_empty());
        assert!(store.get_synapses(d).await.unwrap().is_empty());
        assert_eq!(weight(&store, a, c).await, 0.8, "live edges untouched");
        {
            let meta = store.forgotten_meta.read().await;
            assert_eq!(meta.len(), 3);
            assert!(meta
                .values()
                .all(|m| m.reason == FORGOTTEN_ENDPOINT_INACTIVE));
            assert_eq!(meta[&key(a, b)].reinforcements, 3);
        }

        let again = archive_inactive_synapses(store.as_ref(), Some(project), false)
            .await
            .unwrap();
        assert_eq!(again["to_archive"], 0);
        assert_eq!(again["archived"], 0);
    }

    /// Forgetting is a sleep, not a loss: reinforcing an archived pair brings it
    /// back AT THE WEIGHT IT HAD, not at the 0.5 of a new edge.
    #[tokio::test]
    async fn a_reinforced_archived_edge_comes_back_at_its_own_weight() {
        let store = Arc::new(MockGraphStore::new());
        let (a, b) = pair(&store, 0.01).await;
        age(&store, a, b, 30, 0).await;
        let policy = DecayPolicy {
            min_degree: 0,
            ..DecayPolicy::default()
        };
        store.decay_synapses(&policy).await.unwrap();
        assert!(store.get_synapses(a).await.unwrap().is_empty());
        let archived = {
            let forgotten = store.forgotten_synapses.read().await;
            let key = if a < b { (a, b) } else { (b, a) };
            *forgotten.get(&key).expect("archived")
        };

        // A bare reinforcement, without boost: only the revival moves the weight.
        store.reinforce_synapses(&[a, b], 0.0).await.unwrap();

        let w = weight(&store, a, b).await;
        // The archived weight is under the forget threshold by construction:
        // the edge comes back right at the threshold, never dead.
        let expected = archived.max(policy.forget_threshold);
        assert!(
            (w - expected).abs() < 1e-12,
            "revived at {expected} (archived {archived}), got {w}"
        );
        assert!(w < 0.5, "never the 0.5 of a brand-new edge: {w}");
    }

    /// A backfilled edge is born now: the pass must not undo what the backfill
    /// did the same day, even at a weight under the forget threshold.
    #[tokio::test]
    async fn a_fresh_edge_survives_its_first_passes() {
        let store = Arc::new(MockGraphStore::new());
        let (a, _b) = pair(&store, 0.01).await;
        let policy = DecayPolicy {
            min_degree: 0,
            ..DecayPolicy::default()
        };

        let report = store.decay_synapses(&policy).await.unwrap();

        assert_eq!(report.archived, 0, "too young to be forgotten");
        assert!(!store.get_synapses(a).await.unwrap().is_empty());
    }
}
