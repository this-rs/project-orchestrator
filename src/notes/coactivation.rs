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

use super::models::{EntityType, Note};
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

/// Every note of `notes` once, best first: the order a co-activation is cut in.
///
/// The rank is computed here and never taken from the order received:
/// `get_notes_for_entity` sorts on `importance` as it is STORED, a string, so
/// its order is alphabetical (`medium`, `low`, `high`, `critical`) and its
/// first notes are not the most important ones; a set gathered from several
/// files arrives in the order of a `HashSet`. Sorted by:
///
/// 1. importance, by its real rank ([`NoteImportance::weight`]: critical >
///    high > medium > low);
/// 2. energy, highest first (a value that is not finite counts as 0);
/// 3. `created_at`, newest first;
/// 4. id, so that two calls on the same notes always agree.
///
/// Duplicates (same id) are merged BEFORE the sort, the first occurrence wins.
///
/// Known limit: a note reached through a PROPAGATED `LINKED_TO` ranks like a
/// direct one. `get_notes_for_entity` does not return the `propagated` flag
/// of the relation, so it cannot be used here to put direct links first.
///
/// [`NoteImportance::weight`]: super::models::NoteImportance::weight
pub fn ranked_ids<'a>(notes: impl IntoIterator<Item = &'a Note>) -> Vec<Uuid> {
    let mut seen = std::collections::HashSet::new();
    let mut unique: Vec<&Note> = notes.into_iter().filter(|n| seen.insert(n.id)).collect();
    let energy = |n: &Note| if n.energy.is_finite() { n.energy } else { 0.0 };
    unique.sort_by(|a, b| {
        b.importance
            .weight()
            .total_cmp(&a.importance.weight())
            .then_with(|| energy(b).total_cmp(&energy(a)))
            .then_with(|| b.created_at.cmp(&a.created_at))
            .then_with(|| a.id.cmp(&b.id))
    });
    unique.into_iter().map(|n| n.id).collect()
}

/// The set a co-activation really wires, CHOSEN: the [`MAX_COACTIVATION_SET`]
/// best notes of `notes` ([`ranked_ids`]), whatever the order received.
///
/// This is the helper that RANKS. Every caller that holds the notes themselves
/// (a file's notes, the union of a commit's files, an isomorphic group) goes
/// through here: the same notes presented in two orders give the same set.
/// A caller that only holds ids uses [`coactivation_ids`], which only bounds.
pub fn coactivation_set<'a>(notes: impl IntoIterator<Item = &'a Note>) -> Vec<Uuid> {
    let mut ids = ranked_ids(notes);
    ids.truncate(MAX_COACTIVATION_SET);
    ids
}

/// The set a co-activation really wires, only BOUNDED: the first
/// [`MAX_COACTIVATION_SET`] distinct ids, in the order received.
///
/// This helper does NOT rank: it knows ids, not notes. It is for the sets
/// whose order belongs to someone else (the ids a client sent, the nodes of a
/// reasoning tree, the notes a session saw); duplicates are merged first, so a
/// repeated id never takes the place of another note. A caller that holds the
/// notes uses [`coactivation_set`].
pub fn coactivation_ids(ids: &[Uuid]) -> Vec<Uuid> {
    let mut seen = std::collections::HashSet::new();
    ids.iter()
        .copied()
        .filter(|id| seen.insert(*id))
        .take(MAX_COACTIVATION_SET)
        .collect()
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
/// taken in the order given: the first ones (the best ranked notes, when the
/// set comes from [`coactivation_set`]) are served first. A pair given twice,
/// in either direction, is decided once: the second occurrence is ignored, so
/// a duplicate in the set neither takes a slot nor counts twice.
pub fn plan_pairs(
    pairs: &[(Uuid, Uuid)],
    degree: &mut std::collections::HashMap<Uuid, usize>,
    existing: &std::collections::HashSet<(Uuid, Uuid)>,
    max_degree: usize,
) -> PairPlan {
    let mut plan = PairPlan::default();
    let mut decided: std::collections::HashSet<(Uuid, Uuid)> = std::collections::HashSet::new();
    for &(a, b) in pairs {
        if a == b || !decided.insert(if a < b { (a, b) } else { (b, a) }) {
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
/// skipped, and a group is cut to its [`MAX_COACTIVATION_SET`] best notes
/// ([`coactivation_set`]). Every group is attempted; the first error (if any)
/// is returned after the others have been tried.
pub async fn reinforce_per_project(
    graph: &dyn GraphStore,
    notes: &[Note],
    boost: f64,
) -> Result<usize> {
    let mut total = 0usize;
    let mut first_err: Option<anyhow::Error> = None;
    for project in group_by_project(notes).into_keys() {
        let ids = coactivation_set(notes.iter().filter(|n| n.project_id == Some(project)));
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

/// Reinforces what links the notes of these files to each other, project by project: how many links were written.
pub async fn reinforce_around(
    graph: &dyn GraphStore,
    files: &[String],
    boost: f64,
) -> Result<usize> {
    let mut notes = Vec::new();
    for file in files {
        notes.extend(graph.get_notes_for_entity(&EntityType::File, file).await?);
    }
    reinforce_per_project(graph, &notes, boost).await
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
    use crate::notes::models::{NoteImportance, NoteType};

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

    fn ranked(project: Uuid, importance: NoteImportance) -> Note {
        let mut n = note(Some(project));
        n.importance = importance;
        n
    }

    /// The measured failure: the store sorts `importance` as a string, so 30
    /// medium notes came before 5 critical ones and the cut kept 24 medium.
    #[test]
    fn the_coactivation_set_keeps_the_most_important_notes_not_the_first_received() {
        let p = Uuid::new_v4();
        let mut notes: Vec<Note> = (0..30).map(|_| ranked(p, NoteImportance::Medium)).collect();
        let critical: Vec<Note> = (0..5)
            .map(|_| ranked(p, NoteImportance::Critical))
            .collect();
        notes.extend(critical.iter().cloned());
        notes.push(ranked(p, NoteImportance::High));
        notes.push(ranked(p, NoteImportance::Low));
        let high = notes[35].id;
        let low = notes[36].id;

        let set = coactivation_set(&notes);

        assert_eq!(set.len(), MAX_COACTIVATION_SET);
        for (i, c) in critical.iter().enumerate() {
            assert!(set[..5].contains(&c.id), "critical note {i} comes first");
        }
        assert_eq!(set[5], high, "then high, before any medium");
        assert!(!set.contains(&low), "low is the first one cut");
    }

    #[test]
    fn the_rank_is_importance_then_energy_then_date_then_id() {
        let p = Uuid::new_v4();
        let at = chrono::Utc::now();
        let mk = |importance, energy: f64, age_days: i64| {
            let mut n = ranked(p, importance);
            n.energy = energy;
            n.created_at = at - chrono::Duration::days(age_days);
            n
        };
        let critical_cold = mk(NoteImportance::Critical, 0.1, 9);
        let high_hot = mk(NoteImportance::High, 1.0, 0);
        let medium_hot = mk(NoteImportance::Medium, 0.9, 5);
        let medium_new = mk(NoteImportance::Medium, 0.4, 1);
        let medium_old = mk(NoteImportance::Medium, 0.4, 3);
        let mut twin_a = mk(NoteImportance::Low, 0.4, 2);
        let mut twin_b = twin_a.clone();
        twin_a.id = Uuid::from_u128(1);
        twin_b.id = Uuid::from_u128(2);
        let mut broken = mk(NoteImportance::Low, f64::NAN, 0);
        broken.id = Uuid::from_u128(3);
        let notes = vec![
            broken.clone(),
            twin_b.clone(),
            medium_old.clone(),
            twin_a.clone(),
            medium_new.clone(),
            high_hot.clone(),
            medium_hot.clone(),
            critical_cold.clone(),
        ];
        assert_eq!(
            ranked_ids(&notes),
            vec![
                critical_cold.id,
                high_hot.id,
                medium_hot.id,
                medium_new.id,
                medium_old.id,
                twin_a.id,
                twin_b.id,
                broken.id,
            ],
            "importance, then energy (NaN = 0), then newest, then id"
        );
    }

    /// The union of a commit's files is gathered in the order of a `HashSet`:
    /// the same notes in another order must give the same set.
    #[test]
    fn the_coactivation_set_does_not_depend_on_the_order_received() {
        let p = Uuid::new_v4();
        let at = chrono::Utc::now();
        let mut notes: Vec<Note> = Vec::new();
        for i in 0..40i64 {
            let mut n = ranked(
                p,
                match i % 4 {
                    0 => NoteImportance::Low,
                    1 => NoteImportance::Medium,
                    2 => NoteImportance::High,
                    _ => NoteImportance::Critical,
                },
            );
            // Ties on purpose: same energy and same date for whole groups.
            n.energy = if i % 3 == 0 { 0.5 } else { 1.0 };
            n.created_at = at;
            notes.push(n);
        }
        let reference = coactivation_set(&notes);
        assert_eq!(reference.len(), MAX_COACTIVATION_SET);

        let mut reversed = notes.clone();
        reversed.reverse();
        assert_eq!(coactivation_set(&reversed), reference);
        let mut rotated = notes.clone();
        rotated.rotate_left(17);
        // A file listed twice brings its notes twice: merged, not counted.
        rotated.extend(notes[..10].iter().cloned());
        assert_eq!(coactivation_set(&rotated), reference);
    }

    #[test]
    fn the_coactivation_set_merges_duplicates_before_it_cuts() {
        let p = Uuid::new_v4();
        let notes: Vec<Note> = (0..MAX_COACTIVATION_SET).map(|_| note(Some(p))).collect();
        // Every note twice: 48 entries, 24 notes. None may be pushed out.
        let doubled: Vec<Note> = notes.iter().chain(notes.iter()).cloned().collect();
        let set = coactivation_set(&doubled);
        assert_eq!(set.len(), MAX_COACTIVATION_SET);
        for n in &notes {
            assert_eq!(set.iter().filter(|id| **id == n.id).count(), 1);
        }
    }

    #[test]
    fn coactivation_ids_only_bounds_in_the_order_received_without_duplicates() {
        let ids: Vec<Uuid> = (0..MAX_COACTIVATION_SET + 10)
            .map(|_| Uuid::new_v4())
            .collect();
        let set = coactivation_ids(&ids);
        assert_eq!(set, ids[..MAX_COACTIVATION_SET], "the first ones, in order");

        // A repeated id does not take the place of another note.
        let mut repeated = vec![ids[0], ids[0], ids[1], ids[0]];
        repeated.extend_from_slice(&ids[2..]);
        assert_eq!(coactivation_ids(&repeated), ids[..MAX_COACTIVATION_SET]);

        let small = vec![ids[3], ids[1], ids[2]];
        assert_eq!(coactivation_ids(&small), small, "a small set is left alone");
        assert!(coactivation_ids(&[]).is_empty());
    }

    #[tokio::test]
    async fn a_group_of_a_project_is_cut_to_its_most_important_notes() {
        let mock = MockGraphStore::new();
        let p = Uuid::new_v4();
        let mut notes: Vec<Note> = (0..30).map(|_| ranked(p, NoteImportance::Medium)).collect();
        let critical: Vec<Note> = (0..5)
            .map(|_| ranked(p, NoteImportance::Critical))
            .collect();
        notes.extend(critical.iter().cloned());
        for n in &notes {
            mock.create_note(n).await.unwrap();
        }
        reinforce_per_project(&mock, &notes, 0.1).await.unwrap();
        for c in &critical {
            assert_eq!(
                mock.get_synapses(c.id).await.unwrap().len(),
                MAX_COACTIVATION_SET - 1,
                "a critical note is in the set wired"
            );
        }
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

    #[test]
    fn plan_pairs_decides_a_pair_given_twice_only_once() {
        use std::collections::{HashMap, HashSet};
        let (a, b, c) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
        let mut degree: HashMap<Uuid, usize> = HashMap::new();
        let existing: HashSet<(Uuid, Uuid)> = HashSet::new();
        // What the set [a, b, a, c] expands to: a–b twice (once reversed), a–c twice.
        let plan = plan_pairs(
            &[(a, b), (a, c), (b, a), (b, c), (a, c)],
            &mut degree,
            &existing,
            2,
        );
        assert_eq!(plan.write, vec![(a, b), (a, c), (b, c)]);
        assert_eq!(plan.refused, 0, "the repeated pair takes no slot");
        assert_eq!((degree[&a], degree[&b], degree[&c]), (2, 2, 2));
    }

    #[tokio::test]
    async fn a_duplicate_in_the_set_is_neither_counted_nor_reinforced_twice() {
        let mock = MockGraphStore::new();
        let p = Uuid::new_v4();
        let (a, b) = (note(Some(p)), note(Some(p)));
        for n in [&a, &b] {
            mock.create_note(n).await.unwrap();
        }
        let n = mock
            .reinforce_synapses(&[a.id, b.id, a.id], 0.1)
            .await
            .unwrap();
        assert_eq!(n, 2, "one pair, two directed edges");
        assert_eq!(
            weight(&mock, a.id, b.id).await,
            Some(0.5),
            "created once, not created then reinforced by its own duplicate"
        );
        assert_eq!(mock.get_synapses(a.id).await.unwrap().len(), 1);
    }

    /// The Cypher requires `a.project_id = $project AND b.project_id = $project`
    /// and `MATCH`es both notes: the mock must refuse the same pairs.
    #[tokio::test]
    async fn a_session_co_activation_never_welds_another_project_or_an_unknown_note() {
        let mock = MockGraphStore::new();
        let (p, q) = (Uuid::new_v4(), Uuid::new_v4());
        let (mine, also_mine, foreign, global) =
            (note(Some(p)), note(Some(p)), note(Some(q)), note(None));
        for n in [&mine, &also_mine, &foreign, &global] {
            mock.create_note(n).await.unwrap();
        }
        let ghost = Uuid::new_v4();
        let provenance = crate::graph::rules::AccountableProvenance::new(
            crate::graph::rules::SESSION_CO_ACTIVATION.name,
            "2 note(s)".to_string(),
        )
        .unwrap();

        let n = mock
            .coactivate_session(p, &[mine.id, foreign.id], Uuid::new_v4(), &provenance)
            .await
            .unwrap();
        assert_eq!(n, 0, "two notes of two projects are not linked");
        assert_eq!(weight(&mock, mine.id, foreign.id).await, None);
        assert_eq!(weight(&mock, foreign.id, mine.id).await, None);
        assert!(mock.synapses.read().await.is_empty(), "nothing welded");

        let n = mock
            .coactivate_session(
                p,
                &[mine.id, foreign.id, global.id, ghost, also_mine.id],
                Uuid::new_v4(),
                &provenance,
            )
            .await
            .unwrap();
        assert_eq!(n, 2, "only the pair of the session's project");
        assert_eq!(weight(&mock, mine.id, also_mine.id).await, Some(0.5));
        for other in [foreign.id, global.id, ghost] {
            assert!(mock.get_synapses(other).await.unwrap().is_empty());
        }
        assert_eq!(mock.synapses.read().await.len(), 1);
    }
}
