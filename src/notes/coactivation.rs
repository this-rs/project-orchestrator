//! Project-safe Hebbian reinforcement of a set of co-activated notes.
//!
//! The note sets handed to `reinforce_synapses` by the chat, the bridge
//! subgraph and the isomorphic-group paths come from `get_notes_for_entity`,
//! which is not scoped to a project: one file path can anchor notes of several
//! projects. Synapses never cross projects, so the set is split per project
//! first; each group is reinforced on its own and the returned count is the
//! number of synapses really written.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::BTreeMap;

use anyhow::Result;
use uuid::Uuid;

use super::models::Note;
use crate::neo4j::traits::GraphStore;
/// Note ids grouped by owning project. Duplicates are merged; notes without a
/// `project_id` belong to no group (they cannot be reinforced).
pub fn group_by_project(notes: &[Note]) -> BTreeMap<Uuid, Vec<Uuid>> {
    let mut groups: BTreeMap<Uuid, Vec<Uuid>> = BTreeMap::new();
    for note in notes {
        if let Some(project) = note.project_id {
            let ids = groups.entry(project).or_default();
            if !ids.contains(&note.id) {
                ids.push(note.id);
            }
        }
    }
    groups
}

/// Most notes one co-activation may wire together.
///
/// A set of `n` notes is `n × (n − 1)` directed synapses, and the sets handed
/// to `reinforce_synapses` used to be whatever a query returned: "every note
/// linked to this file" has no `LIMIT` and counts the propagated links, so one
/// file with 250 notes wrote 62 250 edges on a single tool call (measured on a
/// production base: 552 410 `SYNAPSE` for 2 201 notes). Same ceiling as the
/// notes a session keeps in context
/// ([`crate::chat::activation_registry::MAX_NOTES`]): a co-activation is what
/// was in front of the agent together, and that is never more than this.
pub const MAX_COACTIVATION_SET: usize = crate::chat::activation_registry::MAX_NOTES;

/// The set a co-activation really wires: the first [`MAX_COACTIVATION_SET`]
/// items, in the order received.
///
/// The order is the caller's ranking (`get_notes_for_entity` sorts by
/// importance, then by date), so the truncation keeps the most important
/// notes. Every caller that builds a set from a query or from a client goes
/// through here; it does not deduplicate.
pub fn coactivation_set<T>(mut items: Vec<T>) -> Vec<T> {
    items.truncate(MAX_COACTIVATION_SET);
    items
}

/// What [`plan_pairs`] decided for a set of candidate pairs.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PairPlan {
    /// Pairs allowed to CREATE what they miss (both directions are written:
    /// created, revived from the archive, or reinforced when already there).
    pub write: Vec<(Uuid, Uuid)>,
    /// DIRECTED edges that already exist and are only reinforced: either the
    /// pair is complete, or it misses a direction that the degree ceiling
    /// refuses to create.
    pub reinforce: Vec<(Uuid, Uuid)>,
    /// Pairs that got no new edge because an endpoint is at the ceiling.
    pub refused: usize,
}

/// Decide, pair by pair, what a co-activation may write under the degree
/// ceiling ([`crate::neurons::forgetting::DecayPolicy::max_degree`]).
///
/// One rule for every store (the Cypher and the mock both call this): an edge
/// is CREATED only when both endpoints have fewer than `max_degree` outgoing
/// synapses; an edge that already exists is always reinforced. Reviving an
/// archived edge is a creation, so a refused pair leaves its archive alone.
///
/// `degree` is the outgoing degree of each note BEFORE the call and is updated
/// as edges are granted, so the ceiling holds inside one call as well as
/// across calls. `existing` holds the directed edges already there. Pairs are
/// taken in the order given: the first ones (the most important notes) are
/// served first.
pub fn plan_pairs(
    pairs: &[(Uuid, Uuid)],
    degree: &mut std::collections::HashMap<Uuid, usize>,
    existing: &std::collections::HashSet<(Uuid, Uuid)>,
    max_degree: usize,
) -> PairPlan {
    let mut plan = PairPlan::default();
    for &(a, b) in pairs {
        if a == b {
            continue;
        }
        let forward = existing.contains(&(a, b));
        let backward = existing.contains(&(b, a));
        if forward && backward {
            plan.reinforce.push((a, b));
            plan.reinforce.push((b, a));
            continue;
        }
        let room = degree.get(&a).copied().unwrap_or(0) < max_degree
            && degree.get(&b).copied().unwrap_or(0) < max_degree;
        if room {
            if !forward {
                *degree.entry(a).or_insert(0) += 1;
            }
            if !backward {
                *degree.entry(b).or_insert(0) += 1;
            }
            plan.write.push((a, b));
            continue;
        }
        plan.refused += 1;
        if forward {
            plan.reinforce.push((a, b));
        }
        if backward {
            plan.reinforce.push((b, a));
        }
    }
    plan
}

/// Reinforce the synapses between the notes of each project separately.
///
/// Returns the sum of the synapses written. Groups of fewer than two notes are
/// skipped, and a group is cut to [`MAX_COACTIVATION_SET`] notes (the first
/// ones received). Every group is attempted; the first error (if any) is
/// returned after the others have been tried.
pub async fn reinforce_per_project(
    graph: &dyn GraphStore,
    notes: &[Note],
    boost: f64,
) -> Result<usize> {
    let mut total = 0usize;
    let mut first_err: Option<anyhow::Error> = None;
    for ids in group_by_project(notes).into_values() {
        let ids = coactivation_set(ids);
        if ids.len() < 2 {
            continue;
        }
        match graph.reinforce_synapses(&ids, boost).await {
            Ok(n) => total += n,
            Err(e) => {
                first_err.get_or_insert(e);
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(total),
    }
}

/// The notes of `project` only, duplicates merged.
///
/// The energy boost follows the same rule as the chat (`neural_reinforcement`):
/// a caller warms the notes of ITS project, never those of another project
/// that happen to be anchored on the same path, and never global notes.
pub fn of_project(notes: Vec<Note>, project: Uuid) -> Vec<Note> {
    let mut out: Vec<Note> = Vec::with_capacity(notes.len());
    for note in notes {
        if note.project_id == Some(project) && !out.iter().any(|n| n.id == note.id) {
            out.push(note);
        }
    }
    out
}

/// The notes anchored on an entity that belong to `project`.
pub async fn project_notes_for_entity(
    graph: &dyn GraphStore,
    entity_type: &super::models::EntityType,
    entity_id: &str,
    project: Uuid,
) -> Result<Vec<Note>> {
    let notes = graph.get_notes_for_entity(entity_type, entity_id).await?;
    Ok(of_project(notes, project))
}

/// Of `ids`, the ones that are notes of `project` (order kept, duplicates
/// merged). Other ids (decisions, unknown ids, notes of another project or
/// global notes) are dropped: `boost_energy` and `reinforce_synapses` only act
/// on notes, and only on those of the caller's project.
pub async fn note_ids_of_project(graph: &dyn GraphStore, ids: &[Uuid], project: Uuid) -> Vec<Uuid> {
    let mut out: Vec<Uuid> = Vec::with_capacity(ids.len());
    for id in ids {
        if out.contains(id) {
            continue;
        }
        if let Ok(Some(note)) = graph.get_note(*id).await {
            if note.project_id == Some(project) {
                out.push(*id);
            }
        }
    }
    out
}

/// Project of a chat session (its `project_slug` resolved), if any.
pub async fn session_project_id(graph: &dyn GraphStore, session_id: Uuid) -> Option<Uuid> {
    let session = graph.get_chat_session(session_id).await.ok().flatten()?;
    let slug = session.project_slug?;
    graph
        .get_project_by_slug(&slug)
        .await
        .ok()
        .flatten()
        .map(|p| p.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::notes::models::NoteType;

    fn note(project: Option<Uuid>) -> Note {
        Note::new(project, NoteType::Guideline, "n".into(), "t".into())
    }

    #[tokio::test]
    async fn counts_only_the_synapses_written_inside_each_project() {
        let mock = MockGraphStore::new();
        let (p, q) = (Uuid::new_v4(), Uuid::new_v4());
        let notes = vec![
            note(Some(p)),
            note(Some(p)),
            note(Some(p)),
            note(Some(q)),
            note(None),
        ];
        for n in &notes {
            mock.create_note(n).await.unwrap();
        }
        // Project p: 3 notes = 3 pairs = 6 synapses; q has 1 note, the
        // project-less note has none: the 9 cross-group pairs add nothing.
        let n = reinforce_per_project(&mock, &notes, 0.1).await.unwrap();
        assert_eq!(n, 6);
        assert!(mock.get_synapses(notes[3].id).await.unwrap().is_empty());
        assert!(mock.get_synapses(notes[4].id).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn reinforces_each_project_on_its_own() {
        let mock = MockGraphStore::new();
        let (p, q) = (Uuid::new_v4(), Uuid::new_v4());
        let notes = vec![note(Some(p)), note(Some(q)), note(Some(p)), note(Some(q))];
        for n in &notes {
            mock.create_note(n).await.unwrap();
        }
        let n = reinforce_per_project(&mock, &notes, 0.1).await.unwrap();
        assert_eq!(n, 4);
        let syn = mock.get_synapses(notes[0].id).await.unwrap();
        assert_eq!(syn.len(), 1);
        assert_eq!(syn[0].0, notes[2].id);
    }

    #[tokio::test]
    async fn duplicates_and_lone_notes_are_not_an_error() {
        let mock = MockGraphStore::new();
        let p = Uuid::new_v4();
        let a = note(Some(p));
        mock.create_note(&a).await.unwrap();
        let n = reinforce_per_project(&mock, &[a.clone(), a.clone()], 0.1)
            .await
            .unwrap();
        assert_eq!(n, 0);
    }

    #[tokio::test]
    async fn project_filters_keep_only_the_notes_of_the_project() {
        let mock = MockGraphStore::new();
        let (p, q) = (Uuid::new_v4(), Uuid::new_v4());
        let (a, b, g) = (note(Some(p)), note(Some(q)), note(None));
        for n in [&a, &b, &g] {
            mock.create_note(n).await.unwrap();
        }
        let kept = of_project(vec![a.clone(), b.clone(), g.clone(), a.clone()], p);
        assert_eq!(kept.iter().map(|n| n.id).collect::<Vec<_>>(), vec![a.id]);
        let ghost = Uuid::new_v4();
        let ids = note_ids_of_project(&mock, &[b.id, a.id, g.id, ghost, a.id], p).await;
        assert_eq!(ids, vec![a.id]);
    }

    #[test]
    fn group_by_project_drops_unknown_project() {
        let p = Uuid::new_v4();
        let (a, b) = (note(Some(p)), note(None));
        let g = group_by_project(&[a.clone(), b]);
        assert_eq!(g.len(), 1);
        assert_eq!(g[&p], vec![a.id]);
    }

    #[test]
    fn the_coactivation_set_keeps_the_order_and_cuts_at_the_ceiling() {
        let ids: Vec<Uuid> = (0..MAX_COACTIVATION_SET + 10)
            .map(|_| Uuid::new_v4())
            .collect();
        let set = coactivation_set(ids.clone());
        assert_eq!(set.len(), MAX_COACTIVATION_SET);
        assert_eq!(set, ids[..MAX_COACTIVATION_SET], "the first ones, in order");
    }

    #[test]
    fn the_coactivation_set_leaves_a_small_set_alone() {
        let ids = vec![Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4()];
        assert_eq!(coactivation_set(ids.clone()), ids);
        let one = vec![Uuid::new_v4()];
        assert_eq!(coactivation_set(one.clone()), one, "one note: no pair");
        assert!(coactivation_set(Vec::<Uuid>::new()).is_empty());
    }

    #[test]
    fn the_ceiling_is_the_one_of_a_session_context() {
        assert_eq!(
            MAX_COACTIVATION_SET,
            crate::chat::activation_registry::MAX_NOTES
        );
        // A full set of new notes must fit under the degree ceiling.
        assert!(
            MAX_COACTIVATION_SET - 1
                <= crate::neurons::forgetting::DecayPolicy::default().max_degree
        );
    }

    #[test]
    fn plan_pairs_grants_until_the_ceiling_then_only_reinforces() {
        use std::collections::{HashMap, HashSet};
        let (a, b, c, d) = (
            Uuid::new_v4(),
            Uuid::new_v4(),
            Uuid::new_v4(),
            Uuid::new_v4(),
        );
        // a is one edge under a ceiling of 2 and already linked to b both ways.
        let mut degree: HashMap<Uuid, usize> = [(a, 1), (b, 1)].into_iter().collect();
        let existing: HashSet<(Uuid, Uuid)> = [(a, b), (b, a)].into_iter().collect();
        let plan = plan_pairs(&[(a, b), (a, c), (a, d), (c, d)], &mut degree, &existing, 2);
        assert_eq!(
            plan.reinforce,
            vec![(a, b), (b, a)],
            "what exists is reinforced"
        );
        assert_eq!(
            plan.write,
            vec![(a, c), (c, d)],
            "a takes its last slot, then c–d"
        );
        assert_eq!(plan.refused, 1, "a–d: a is at the ceiling");
        assert_eq!(degree[&a], 2);
        assert_eq!(degree[&c], 2);
        assert_eq!(degree[&d], 1);
    }

    #[test]
    fn plan_pairs_reinforces_the_existing_direction_of_a_refused_pair() {
        use std::collections::{HashMap, HashSet};
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        let mut degree: HashMap<Uuid, usize> = [(a, 2), (b, 0)].into_iter().collect();
        let existing: HashSet<(Uuid, Uuid)> = [(a, b)].into_iter().collect();
        let plan = plan_pairs(&[(a, b)], &mut degree, &existing, 2);
        assert!(plan.write.is_empty(), "b → a would be a creation");
        assert_eq!(plan.reinforce, vec![(a, b)]);
        assert_eq!(plan.refused, 1);
        assert_eq!(degree[&b], 0);
    }

    /// A note with `max_degree` neighbours, each of them a note of `project`.
    async fn saturated(mock: &MockGraphStore, project: Uuid) -> (Note, Vec<Note>) {
        let max_degree = crate::neurons::forgetting::DecayPolicy::default().max_degree;
        let hub = note(Some(project));
        mock.create_note(&hub).await.unwrap();
        let mut neighbours = Vec::new();
        for _ in 0..max_degree {
            let n = note(Some(project));
            mock.create_note(&n).await.unwrap();
            mock.create_synapses(hub.id, &[(n.id, 0.5)]).await.unwrap();
            neighbours.push(n);
        }
        (hub, neighbours)
    }

    async fn weight(mock: &MockGraphStore, from: Uuid, to: Uuid) -> Option<f64> {
        mock.get_synapses(from)
            .await
            .unwrap()
            .into_iter()
            .find(|(id, _)| *id == to)
            .map(|(_, w)| w)
    }

    #[tokio::test]
    async fn a_note_at_the_ceiling_gets_no_new_edge_but_its_edges_are_reinforced() {
        let mock = MockGraphStore::new();
        let p = Uuid::new_v4();
        let max_degree = crate::neurons::forgetting::DecayPolicy::default().max_degree;
        let (hub, neighbours) = saturated(&mock, p).await;
        let known = neighbours[0].id;
        let fresh = note(Some(p));
        mock.create_note(&fresh).await.unwrap();

        let n = mock
            .reinforce_synapses(&[hub.id, fresh.id, known], 0.1)
            .await
            .unwrap();

        assert_eq!(
            weight(&mock, hub.id, fresh.id).await,
            None,
            "no new edge for a note at the ceiling"
        );
        assert_eq!(weight(&mock, fresh.id, hub.id).await, None);
        assert_eq!(mock.get_synapses(hub.id).await.unwrap().len(), max_degree);
        let w = weight(&mock, hub.id, known).await.unwrap();
        assert!(
            (w - 0.6).abs() < 1e-9,
            "the existing edge is reinforced: {w}"
        );
        let back = weight(&mock, known, hub.id).await.unwrap();
        assert!((back - 0.6).abs() < 1e-9, "both directions: {back}");
        assert_eq!(
            weight(&mock, fresh.id, known).await,
            Some(0.5),
            "two notes under the ceiling are still wired"
        );
        // hub↔known reinforced (2) + fresh↔known created (2); hub↔fresh refused.
        assert_eq!(n, 4, "the count is what was written");
    }

    #[tokio::test]
    async fn the_ceiling_holds_across_successive_calls() {
        let mock = MockGraphStore::new();
        let p = Uuid::new_v4();
        let max_degree = crate::neurons::forgetting::DecayPolicy::default().max_degree;
        let hub = note(Some(p));
        mock.create_note(&hub).await.unwrap();

        // Each call brings the hub and a full set of notes it has never met.
        for _ in 0..4 {
            let mut set = vec![hub.id];
            for _ in 0..MAX_COACTIVATION_SET - 1 {
                let n = note(Some(p));
                mock.create_note(&n).await.unwrap();
                set.push(n.id);
            }
            mock.reinforce_synapses(&set, 0.03).await.unwrap();
            for id in &set {
                let degree = mock.get_synapses(*id).await.unwrap().len();
                assert!(degree <= max_degree, "{degree} > {max_degree}");
            }
        }
        assert_eq!(
            mock.get_synapses(hub.id).await.unwrap().len(),
            max_degree,
            "4 × 23 new neighbours offered, the hub stops at the ceiling"
        );
    }

    #[tokio::test]
    async fn an_archived_edge_is_not_revived_for_a_note_at_the_ceiling() {
        let mock = MockGraphStore::new();
        let p = Uuid::new_v4();
        let (hub, _) = saturated(&mock, p).await;
        let old = note(Some(p));
        mock.create_note(&old).await.unwrap();
        let key = if hub.id < old.id {
            (hub.id, old.id)
        } else {
            (old.id, hub.id)
        };
        mock.forgotten_synapses.write().await.insert(key, 0.3);

        let n = mock
            .reinforce_synapses(&[hub.id, old.id], 0.1)
            .await
            .unwrap();

        assert_eq!(n, 0, "a revival is a creation: refused at the ceiling");
        assert_eq!(weight(&mock, hub.id, old.id).await, None);
        assert_eq!(
            mock.forgotten_synapses.read().await.get(&key),
            Some(&0.3),
            "the archive is kept, never destroyed"
        );

        // Under the ceiling the same pair revives at its archived weight.
        let free = note(Some(p));
        mock.create_note(&free).await.unwrap();
        let key2 = if free.id < old.id {
            (free.id, old.id)
        } else {
            (old.id, free.id)
        };
        mock.forgotten_synapses.write().await.insert(key2, 0.3);
        assert_eq!(
            mock.reinforce_synapses(&[free.id, old.id], 0.1)
                .await
                .unwrap(),
            2
        );
        assert_eq!(weight(&mock, free.id, old.id).await, Some(0.3));
        assert!(!mock.forgotten_synapses.read().await.contains_key(&key2));
    }

    #[tokio::test]
    async fn a_session_co_activation_obeys_the_same_ceiling() {
        let mock = MockGraphStore::new();
        let p = Uuid::new_v4();
        let max_degree = crate::neurons::forgetting::DecayPolicy::default().max_degree;
        let (hub, neighbours) = saturated(&mock, p).await;
        let fresh = note(Some(p));
        mock.create_note(&fresh).await.unwrap();
        let provenance = crate::graph::rules::AccountableProvenance::new(
            crate::graph::rules::SESSION_CO_ACTIVATION.name,
            "3 note(s)".to_string(),
        )
        .unwrap();

        let n = mock
            .coactivate_session(
                p,
                &[hub.id, fresh.id, neighbours[0].id],
                Uuid::new_v4(),
                &provenance,
            )
            .await
            .unwrap();

        assert_eq!(weight(&mock, hub.id, fresh.id).await, None);
        assert_eq!(mock.get_synapses(hub.id).await.unwrap().len(), max_degree);
        let w = weight(&mock, hub.id, neighbours[0].id).await.unwrap();
        assert!((w - 0.7).abs() < 1e-9, "an existing edge gains 0.2: {w}");
        assert_eq!(n, 4);
        assert!(
            !mock.synapses.read().await.contains_key(&(hub.id, fresh.id)),
            "a refused pair is not recorded as welded"
        );
    }
}
