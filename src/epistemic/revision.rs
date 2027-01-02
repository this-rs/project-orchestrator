//! Belief revision: a certainty stays only as long as its support does.
//!
//! The network holds observations (base nodes) and deductions (nodes that
//! rest on premises). Two things can unsettle a node:
//!
//! - a **retraction**: its source was withdrawn or found wrong;
//! - a **contradiction**: a newer observation disagrees with it.
//!
//! A contested or retracted base node does not delete anything. Every
//! deduction that rests on it, directly or through other deductions, is
//! reported as [`Standing::ToRevalidate`]. Nothing is forced to be validated by
//! a person: the standing is derived from the state, and restoring the state
//! restores the standing. Each change is recorded in a journal with its cause.

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};
use thiserror::Error;
use uuid::Uuid;

use super::model::Deduction;

/// The derived standing of a node. Never stored: always computed from the
/// current state, so it is reversible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standing {
    /// Its whole support is intact and uncontested.
    Valid,
    /// Something it rests on is retracted or contested. It must be checked
    /// again before anyone relies on it.
    ToRevalidate,
    /// The node itself was retracted.
    Retracted,
}

impl Standing {
    pub fn name(self) -> &'static str {
        match self {
            Standing::Valid => "valid",
            Standing::ToRevalidate => "to_revalidate",
            Standing::Retracted => "retracted",
        }
    }
}

/// One recorded change to the network, with its cause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalEntry {
    pub seq: u64,
    pub node: Uuid,
    pub change: Change,
    pub cause: String,
}

/// A journal entry as persisted in the graph, dated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevisionRecord {
    pub node: Uuid,
    pub change: Change,
    pub cause: String,
    pub at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Change {
    Added,
    Retracted,
    Restored,
    ContradictionOpened { with: Uuid },
    ContradictionResolved { with: Uuid },
}

impl Change {
    /// The stored name of the change.
    pub fn name(&self) -> &'static str {
        match self {
            Change::Added => "added",
            Change::Retracted => "retracted",
            Change::Restored => "restored",
            Change::ContradictionOpened { .. } => "contradiction_opened",
            Change::ContradictionResolved { .. } => "contradiction_resolved",
        }
    }

    /// The other side of a contradiction, when the change has one.
    pub fn other(&self) -> Option<Uuid> {
        match self {
            Change::ContradictionOpened { with } | Change::ContradictionResolved { with } => {
                Some(*with)
            }
            _ => None,
        }
    }

    /// The inverse of [`Self::name`] and [`Self::other`].
    pub fn from_stored(name: &str, other: Option<Uuid>) -> Option<Self> {
        Some(match (name, other) {
            ("added", _) => Change::Added,
            ("retracted", _) => Change::Retracted,
            ("restored", _) => Change::Restored,
            ("contradiction_opened", Some(with)) => Change::ContradictionOpened { with },
            ("contradiction_resolved", Some(with)) => Change::ContradictionResolved { with },
            _ => return None,
        })
    }
}

/// Why a change is refused, for what it asks: every store says it with this type. Any other error is a fault of the base.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RevisionError {
    #[error("unknown node {0}")]
    UnknownNode(Uuid),
    #[error("premises not in the graph: {}", listed(.0))]
    MissingPremises(Vec<Uuid>),
    #[error("the conversation that concludes is not in the graph: {0}")]
    MissingProducer(Uuid),
    #[error("node {0} already exists")]
    Duplicate(Uuid),
    #[error("a contradiction needs two different nodes")]
    SelfContradiction,
}

fn listed(ids: &[Uuid]) -> String {
    let ids: Vec<String> = ids.iter().map(Uuid::to_string).collect();
    ids.join(", ")
}

#[derive(Debug, Default)]
struct Node {
    /// `None` for a base observation, `Some(premises)` for a deduction.
    premises: Option<Vec<Uuid>>,
    retracted: bool,
    contradicts: HashSet<Uuid>,
}

#[derive(Debug, Default)]
pub struct BeliefNetwork {
    nodes: HashMap<Uuid, Node>,
    journal: Vec<JournalEntry>,
    next_seq: u64,
}

impl BeliefNetwork {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a base observation.
    pub fn add_observation(&mut self, id: Uuid, cause: &str) -> Result<(), RevisionError> {
        self.insert(id, Node::default(), cause)
    }

    /// Register a deduction. Its premises must already be known, which keeps
    /// the network acyclic by construction.
    pub fn add_deduction(
        &mut self,
        deduction: &Deduction,
        cause: &str,
    ) -> Result<(), RevisionError> {
        for premise in &deduction.premises {
            if !self.nodes.contains_key(premise) {
                return Err(RevisionError::UnknownNode(*premise));
            }
        }
        let node = Node {
            premises: Some(deduction.premises.clone()),
            ..Node::default()
        };
        self.insert(deduction.id, node, cause)
    }

    fn insert(&mut self, id: Uuid, node: Node, cause: &str) -> Result<(), RevisionError> {
        if self.nodes.contains_key(&id) {
            return Err(RevisionError::Duplicate(id));
        }
        self.nodes.insert(id, node);
        self.record(id, Change::Added, cause);
        Ok(())
    }

    /// Withdraw a node's support. Reversible with [`Self::restore`].
    pub fn retract(&mut self, id: Uuid, cause: &str) -> Result<(), RevisionError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(RevisionError::UnknownNode(id))?;
        node.retracted = true;
        self.record(id, Change::Retracted, cause);
        Ok(())
    }

    /// Give back a retracted node's support.
    pub fn restore(&mut self, id: Uuid, cause: &str) -> Result<(), RevisionError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(RevisionError::UnknownNode(id))?;
        node.retracted = false;
        self.record(id, Change::Restored, cause);
        Ok(())
    }

    /// Record that two nodes disagree. Both become contested until resolved.
    pub fn contradict(&mut self, a: Uuid, b: Uuid, cause: &str) -> Result<(), RevisionError> {
        if a == b {
            return Err(RevisionError::SelfContradiction);
        }
        if !self.nodes.contains_key(&a) {
            return Err(RevisionError::UnknownNode(a));
        }
        if !self.nodes.contains_key(&b) {
            return Err(RevisionError::UnknownNode(b));
        }
        self.nodes.get_mut(&a).unwrap().contradicts.insert(b);
        self.nodes.get_mut(&b).unwrap().contradicts.insert(a);
        self.record(a, Change::ContradictionOpened { with: b }, cause);
        self.record(b, Change::ContradictionOpened { with: a }, cause);
        Ok(())
    }

    /// Close a contradiction once someone has settled it.
    pub fn resolve_contradiction(
        &mut self,
        a: Uuid,
        b: Uuid,
        cause: &str,
    ) -> Result<(), RevisionError> {
        if !self.nodes.contains_key(&a) {
            return Err(RevisionError::UnknownNode(a));
        }
        if !self.nodes.contains_key(&b) {
            return Err(RevisionError::UnknownNode(b));
        }
        self.nodes.get_mut(&a).unwrap().contradicts.remove(&b);
        self.nodes.get_mut(&b).unwrap().contradicts.remove(&a);
        self.record(a, Change::ContradictionResolved { with: b }, cause);
        self.record(b, Change::ContradictionResolved { with: a }, cause);
        Ok(())
    }

    /// The standing of a node, derived from the current state.
    pub fn standing(&self, id: Uuid) -> Result<Standing, RevisionError> {
        if !self.nodes.contains_key(&id) {
            return Err(RevisionError::UnknownNode(id));
        }
        let node = &self.nodes[&id];
        if node.retracted {
            return Ok(Standing::Retracted);
        }
        if !node.contradicts.is_empty() {
            return Ok(Standing::ToRevalidate);
        }
        if let Some(premises) = &node.premises {
            for premise in premises {
                if self.standing(*premise)? != Standing::Valid {
                    return Ok(Standing::ToRevalidate);
                }
            }
        }
        Ok(Standing::Valid)
    }

    /// The deductions resting, directly or not, on any of `ids`.
    pub fn dependents(&self, ids: &[Uuid]) -> Vec<Uuid> {
        let mut reached: HashSet<Uuid> = ids.iter().copied().collect();
        let mut found = Vec::new();
        loop {
            let next: Vec<Uuid> = self
                .nodes
                .iter()
                .filter(|(id, node)| {
                    !reached.contains(id)
                        && node
                            .premises
                            .as_ref()
                            .is_some_and(|p| p.iter().any(|p| reached.contains(p)))
                })
                .map(|(id, _)| *id)
                .collect();
            if next.is_empty() {
                return found;
            }
            reached.extend(next.iter().copied());
            found.extend(next);
        }
    }

    pub fn journal(&self) -> &[JournalEntry] {
        &self.journal
    }

    fn record(&mut self, node: Uuid, change: Change, cause: &str) {
        self.journal.push(JournalEntry {
            seq: self.next_seq,
            node,
            change,
            cause: cause.to_owned(),
        });
        self.next_seq += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epistemic::model::Deduction;

    fn deduce(premises: Vec<Uuid>) -> Deduction {
        Deduction::new("conclusion", "rule", 1, premises).unwrap()
    }

    #[test]
    fn a_retracted_premise_makes_its_deduction_revalidate() {
        let mut net = BeliefNetwork::new();
        let obs = Uuid::new_v4();
        net.add_observation(obs, "lu dans la page A").unwrap();
        let d = deduce(vec![obs]);
        net.add_deduction(&d, "déduit").unwrap();
        assert_eq!(net.standing(d.id).unwrap(), Standing::Valid);

        net.retract(obs, "source retirée").unwrap();
        assert_eq!(net.standing(obs).unwrap(), Standing::Retracted);
        assert_eq!(net.standing(d.id).unwrap(), Standing::ToRevalidate);
    }

    #[test]
    fn revision_propagates_through_a_chain_of_deductions() {
        let mut net = BeliefNetwork::new();
        let obs = Uuid::new_v4();
        net.add_observation(obs, "lu").unwrap();
        let d1 = deduce(vec![obs]);
        net.add_deduction(&d1, "d1").unwrap();
        let d2 = deduce(vec![d1.id]);
        net.add_deduction(&d2, "d2").unwrap();

        net.retract(obs, "faux").unwrap();
        assert_eq!(net.standing(d2.id).unwrap(), Standing::ToRevalidate);
    }

    #[test]
    fn restoring_the_support_restores_the_standing() {
        let mut net = BeliefNetwork::new();
        let obs = Uuid::new_v4();
        net.add_observation(obs, "lu").unwrap();
        let d = deduce(vec![obs]);
        net.add_deduction(&d, "d").unwrap();

        net.retract(obs, "doute").unwrap();
        net.restore(obs, "vérifié à nouveau").unwrap();
        assert_eq!(net.standing(d.id).unwrap(), Standing::Valid);
    }

    #[test]
    fn a_new_contradiction_contests_both_sides_and_their_dependents() {
        let mut net = BeliefNetwork::new();
        let old = Uuid::new_v4();
        let new = Uuid::new_v4();
        net.add_observation(old, "ancienne version").unwrap();
        net.add_observation(new, "nouvelle version").unwrap();
        let d = deduce(vec![old]);
        net.add_deduction(&d, "d").unwrap();

        net.contradict(old, new, "découverte nouvelle").unwrap();
        assert_eq!(net.standing(old).unwrap(), Standing::ToRevalidate);
        assert_eq!(net.standing(new).unwrap(), Standing::ToRevalidate);
        assert_eq!(net.standing(d.id).unwrap(), Standing::ToRevalidate);

        net.resolve_contradiction(old, new, "ancienne version obsolète")
            .unwrap();
        assert_eq!(net.standing(d.id).unwrap(), Standing::Valid);
    }

    #[test]
    fn a_deduction_cannot_rest_on_an_unknown_node() {
        let mut net = BeliefNetwork::new();
        let d = deduce(vec![Uuid::new_v4()]);
        assert!(matches!(
            net.add_deduction(&d, "d"),
            Err(RevisionError::UnknownNode(_))
        ));
    }

    #[test]
    fn a_node_cannot_contradict_itself() {
        let mut net = BeliefNetwork::new();
        let a = Uuid::new_v4();
        net.add_observation(a, "a").unwrap();
        assert_eq!(
            net.contradict(a, a, "x"),
            Err(RevisionError::SelfContradiction)
        );
    }

    #[test]
    fn dependents_are_found_through_a_chain() {
        let mut net = BeliefNetwork::new();
        let obs = Uuid::new_v4();
        net.add_observation(obs, "lu").unwrap();
        let d1 = deduce(vec![obs]);
        net.add_deduction(&d1, "d1").unwrap();
        let d2 = deduce(vec![d1.id]);
        net.add_deduction(&d2, "d2").unwrap();
        let found = net.dependents(&[obs]);
        assert_eq!(found.len(), 2);
        assert!(found.contains(&d1.id) && found.contains(&d2.id));
    }

    #[test]
    fn every_change_is_journaled_with_its_cause() {
        let mut net = BeliefNetwork::new();
        let a = Uuid::new_v4();
        net.add_observation(a, "ingestion de la page").unwrap();
        net.retract(a, "page retirée par l'auteur").unwrap();
        let journal = net.journal();
        assert_eq!(journal.len(), 2);
        assert_eq!(journal[1].change, Change::Retracted);
        assert_eq!(journal[1].cause, "page retirée par l'auteur");
        assert!(journal[0].seq < journal[1].seq);
    }
}
