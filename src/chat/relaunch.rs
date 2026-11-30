//! Bounded relaunch of a finished child session (RFC 46e6bb67, decisions 98e0b6bb).
//!
//! This module is the decision only: it does no I/O and changes no behaviour. The caller
//! gathers the facts (flag, budget, counters, close reason) and asks [`decide`] whether a
//! relaunch is allowed, and if not, why. Wiring it to storage, the release path and the
//! trace is a separate step, so that each guard is proven here first.
//!
//! Guards, in the order they are checked (the first refusal wins):
//! 1. `Disabled`: the plan's `auto_relaunch` flag is off (the default).
//! 2. `NoBudget`: the plan has no budget. Without a budget, nothing relaunches.
//! 3. `BudgetExhausted`: the plan has spent its budget.
//! 4. `NotDirectChild`: only the parent that opened the child may relaunch it.
//! 5. `HumanClosed`: a person closed the child. That decision is never overridden.
//! 6. `NotDone`: only a child whose mission ended (`done`) is relaunched in v1. A crash
//!    (`process_died`) is not, since it could repeat the same failure forever.
//! 7. `ChildLimit`: the child was already relaunched [`MAX_RELAUNCHES_PER_CHILD`] times.
//! 8. `PlanLimit`: the plan was already relaunched [`MAX_RELAUNCHES_PER_PLAN_DAY`] times
//!    in the last [`RELAUNCH_WINDOW_MS`].

use crate::episodes::models::close_reason;

/// Relaunches allowed for one child session.
pub const MAX_RELAUNCHES_PER_CHILD: u32 = 2;
/// Relaunches allowed for one plan within [`RELAUNCH_WINDOW_MS`].
pub const MAX_RELAUNCHES_PER_PLAN_DAY: u32 = 10;
/// The sliding window of the per-plan limit: 24 hours.
pub const RELAUNCH_WINDOW_MS: u64 = 24 * 60 * 60 * 1000;

/// The facts a relaunch decision rests on. Everything is read by the caller; none is
/// assumed here.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaunchFacts<'a> {
    /// The plan's `auto_relaunch` flag.
    pub enabled: bool,
    /// The plan's budget in USD. `None` = no budget set.
    pub plan_budget_usd: Option<f64>,
    /// What the plan's linked sessions have cost so far, in USD.
    pub plan_cost_usd: f64,
    /// Whether the session asking to relaunch is the child's direct parent.
    pub is_direct_child: bool,
    /// Why the child was closed (`episodes::models::close_reason`), if it was closed.
    pub close_reason: Option<&'a str>,
    /// Relaunches already made for this child.
    pub child_relaunches: u32,
    /// Relaunches already made for this plan within the window.
    pub plan_relaunches_in_window: u32,
}

/// The outcome of [`decide`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Relaunch,
    Refuse(Refusal),
}

/// Why a relaunch is refused. Each variant is recorded in the trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Disabled,
    NoBudget,
    BudgetExhausted,
    NotDirectChild,
    HumanClosed,
    NotDone,
    ChildLimit,
    PlanLimit,
}

impl Refusal {
    /// A stable, machine-readable name for the trace.
    pub fn as_str(self) -> &'static str {
        match self {
            Refusal::Disabled => "disabled",
            Refusal::NoBudget => "no_budget",
            Refusal::BudgetExhausted => "budget_exhausted",
            Refusal::NotDirectChild => "not_direct_child",
            Refusal::HumanClosed => "human_closed",
            Refusal::NotDone => "not_done",
            Refusal::ChildLimit => "child_limit",
            Refusal::PlanLimit => "plan_limit",
        }
    }
}

/// Decides whether a finished child may be relaunched, and if not, why.
pub fn decide(facts: &RelaunchFacts<'_>) -> Verdict {
    if !facts.enabled {
        return Verdict::Refuse(Refusal::Disabled);
    }
    let Some(budget) = facts.plan_budget_usd else {
        return Verdict::Refuse(Refusal::NoBudget);
    };
    if facts.plan_cost_usd >= budget {
        return Verdict::Refuse(Refusal::BudgetExhausted);
    }
    if !facts.is_direct_child {
        return Verdict::Refuse(Refusal::NotDirectChild);
    }
    match facts.close_reason {
        Some(close_reason::USER_CLOSED) => return Verdict::Refuse(Refusal::HumanClosed),
        Some(close_reason::DONE) => {}
        _ => return Verdict::Refuse(Refusal::NotDone),
    }
    if facts.child_relaunches >= MAX_RELAUNCHES_PER_CHILD {
        return Verdict::Refuse(Refusal::ChildLimit);
    }
    if facts.plan_relaunches_in_window >= MAX_RELAUNCHES_PER_PLAN_DAY {
        return Verdict::Refuse(Refusal::PlanLimit);
    }
    Verdict::Relaunch
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A facts value where every guard passes: the baseline each test breaks one part of.
    fn allowed() -> RelaunchFacts<'static> {
        RelaunchFacts {
            enabled: true,
            plan_budget_usd: Some(10.0),
            plan_cost_usd: 1.0,
            is_direct_child: true,
            close_reason: Some(close_reason::DONE),
            child_relaunches: 0,
            plan_relaunches_in_window: 0,
        }
    }

    #[test]
    fn the_baseline_is_relaunched() {
        assert_eq!(decide(&allowed()), Verdict::Relaunch);
    }

    #[test]
    fn disabled_by_default_refuses_first() {
        let facts = RelaunchFacts {
            enabled: false,
            plan_budget_usd: None,
            ..allowed()
        };
        assert_eq!(decide(&facts), Verdict::Refuse(Refusal::Disabled));
    }

    #[test]
    fn a_plan_without_budget_never_relaunches() {
        let facts = RelaunchFacts {
            plan_budget_usd: None,
            ..allowed()
        };
        assert_eq!(decide(&facts), Verdict::Refuse(Refusal::NoBudget));
    }

    #[test]
    fn a_spent_budget_refuses_including_at_exactly_the_limit() {
        let at_limit = RelaunchFacts {
            plan_cost_usd: 10.0,
            ..allowed()
        };
        assert_eq!(decide(&at_limit), Verdict::Refuse(Refusal::BudgetExhausted));
        let just_under = RelaunchFacts {
            plan_cost_usd: 9.99,
            ..allowed()
        };
        assert_eq!(decide(&just_under), Verdict::Relaunch);
    }

    #[test]
    fn only_the_direct_parent_may_relaunch() {
        let facts = RelaunchFacts {
            is_direct_child: false,
            ..allowed()
        };
        assert_eq!(decide(&facts), Verdict::Refuse(Refusal::NotDirectChild));
    }

    #[test]
    fn a_human_close_is_never_relaunched() {
        let facts = RelaunchFacts {
            close_reason: Some(close_reason::USER_CLOSED),
            ..allowed()
        };
        assert_eq!(decide(&facts), Verdict::Refuse(Refusal::HumanClosed));
    }

    #[test]
    fn v1_relaunches_only_a_done_child_not_a_crash() {
        for reason in [
            Some(close_reason::PROCESS_DIED),
            Some(close_reason::IDLE_TIMEOUT),
            None,
        ] {
            let facts = RelaunchFacts {
                close_reason: reason,
                ..allowed()
            };
            assert_eq!(
                decide(&facts),
                Verdict::Refuse(Refusal::NotDone),
                "{reason:?}"
            );
        }
    }

    #[test]
    fn a_child_gets_two_relaunches_and_no_more() {
        let second = RelaunchFacts {
            child_relaunches: 1,
            ..allowed()
        };
        assert_eq!(decide(&second), Verdict::Relaunch);
        let third = RelaunchFacts {
            child_relaunches: 2,
            ..allowed()
        };
        assert_eq!(decide(&third), Verdict::Refuse(Refusal::ChildLimit));
    }

    #[test]
    fn a_plan_gets_ten_relaunches_in_the_window() {
        let tenth = RelaunchFacts {
            plan_relaunches_in_window: 9,
            ..allowed()
        };
        assert_eq!(decide(&tenth), Verdict::Relaunch);
        let eleventh = RelaunchFacts {
            plan_relaunches_in_window: 10,
            ..allowed()
        };
        assert_eq!(decide(&eleventh), Verdict::Refuse(Refusal::PlanLimit));
    }

    #[test]
    fn the_order_of_guards_is_fixed() {
        // Every guard fails at once: the first one in the documented order is reported.
        let everything_wrong = RelaunchFacts {
            enabled: false,
            plan_budget_usd: None,
            plan_cost_usd: 99.0,
            is_direct_child: false,
            close_reason: Some(close_reason::USER_CLOSED),
            child_relaunches: 9,
            plan_relaunches_in_window: 99,
        };
        assert_eq!(
            decide(&everything_wrong),
            Verdict::Refuse(Refusal::Disabled)
        );
    }

    #[test]
    fn every_refusal_has_a_distinct_trace_name() {
        let names = [
            Refusal::Disabled,
            Refusal::NoBudget,
            Refusal::BudgetExhausted,
            Refusal::NotDirectChild,
            Refusal::HumanClosed,
            Refusal::NotDone,
            Refusal::ChildLimit,
            Refusal::PlanLimit,
        ]
        .map(Refusal::as_str);
        let mut sorted = names.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len());
    }
}
