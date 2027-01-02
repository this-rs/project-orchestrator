//! The labels of a base.
//!
//! The first 64 labels of a base have a bit of their own in the engine, which has long refused a 65th. This
//! backend has more than that, and a base copied from Neo4j brings some that nothing reads any more. The
//! labels that a base holds in numbers have their own bit ([`A_SON_BIT`]); all the others share the one of
//! [`PARTAGEE`], where each node says its label in a property ([`DITE`]). What the engine tells of the labels
//! is of these alone: it does not know what an edge leads to when its end shares ([`partage`]).
//!
//! No other module names a label to the engine: a test of `mod.rs` refuses it.

use std::collections::BTreeMap;

use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::lpg::Node;
use obrain_engine::ObrainDB;

use super::task::supprimer_a_l_ouverture;
use super::{Ecriture, RapportOuverture};

/// The labels that have their own bit. One that is not here shares: to move it here later is to rewrite the
/// nodes that a base already holds.
const A_SON_BIT: [&str; 49] = [
    "AgentExecution",
    "Alert",
    "Anchor",
    "AnchorEvent",
    "ChatEvent",
    "ChatSession",
    "Commit",
    "Constraint",
    "ConsultRun",
    "ConversationBoundary",
    "ConversationSegment",
    "Decision",
    "Deduction",
    "DocumentChunk",
    "Enum",
    "ExecutionPlaceEvent",
    "ExternalDelivery",
    "ExternalEvent",
    "File",
    "Function",
    "Impl",
    "Import",
    "Note",
    "Observation",
    "Plan",
    "PlanRun",
    "Process",
    "Project",
    "ProtocolRun",
    "RechercheCode",
    "RechercheDecision",
    "RechercheMessage",
    "RechercheNote",
    "RevisionEntry",
    "RoutingDecision",
    "RuntimeState",
    "SessionEpisode",
    "Skill",
    "Step",
    "Struct",
    "SynapseShadowTrace",
    "Task",
    "ToolNode",
    "TouchedNode",
    "Trait",
    "Trajectory",
    "TrajectoryNode",
    "TriggerFiring",
    "TriggerSignal",
];

const _: () = assert!(A_SON_BIT.len() < 64);

/// The label of all the others, and the property where a node says its own.
const PARTAGEE: &str = "Autre";
const DITE: &str = "_etiquette";
/// On a copied node that has nothing to say but its label: it is whole ([`achever`]).
const NU: &str = "_nu";

/// Whether the nodes of this label share one with those of others.
pub(super) fn partage(etiquette: &str) -> bool {
    !A_SON_BIT.contains(&etiquette)
}

/// How a node of this label is written: the label that the engine is given, and the property that says the
/// label when it is shared.
pub(crate) fn ecrite(etiquette: &str) -> (&str, Option<(&'static str, Value)>) {
    if !partage(etiquette) {
        return (etiquette, None);
    }
    (PARTAGEE, Some((DITE, Value::from(etiquette))))
}

/// What a node of this label is given on top of its own properties, when it is copied whole.
pub(crate) fn en_plus(etiquette: &str, sans_propriete: bool) -> Vec<(&'static str, Value)> {
    let dite = ecrite(etiquette).1;
    let nu = (sans_propriete && dite.is_some()).then(|| (NU, Value::from(true)));
    dite.into_iter().chain(nu).collect()
}

/// A new node. That of a shared label is made in two writes: [`achever`] removes what a stop between them, or
/// the refusal of the second, leaves.
pub(super) fn nouveau(w: &mut Ecriture<'_>, etiquette: &str) -> NodeId {
    let (donnee, dite) = ecrite(etiquette);
    let noeud = w.db.create_node(&[donnee]);
    if let Some((cle, dite)) = dite {
        w.poser(noeud, cle, dite);
    }
    noeud
}

/// [`nouveau`], behind the backend: for the tests.
#[cfg(any(test, feature = "mock-store"))]
pub fn creer(db: &ObrainDB, etiquette: &str) -> NodeId {
    creer_avec(db, etiquette, Vec::new())
}

/// A new node that holds these properties, as a base written elsewhere could: for the tests.
#[cfg(any(test, feature = "mock-store"))]
pub fn creer_avec(db: &ObrainDB, etiquette: &str, tenues: Vec<(&str, Value)>) -> NodeId {
    let (donnee, dite) = ecrite(etiquette);
    let noeud = db.create_node(&[donnee]);
    for (cle, valeur) in dite.into_iter().chain(tenues) {
        // hors-poser: what a test writes behind the backend
        db.set_node_property(noeud, cle, valeur);
    }
    noeud
}

/// The nodes of a label, the oldest first.
pub fn noeuds(db: &ObrainDB, etiquette: &str) -> Vec<NodeId> {
    au_plus(db, etiquette, usize::MAX)
}

/// The first nodes of a label.
pub(super) fn au_plus(db: &ObrainDB, etiquette: &str, combien: usize) -> Vec<NodeId> {
    let store = db.store();
    let (donnee, dite) = ecrite(etiquette);
    let Some((_, voulue)) = dite else {
        return store.nodes_by_label_capped(donnee, combien);
    };
    let partages = store.nodes_by_label(donnee).into_iter();
    let dit = |noeud: &NodeId| lue(db, *noeud).as_ref() == Some(&voulue);
    partages.filter(dit).take(combien).collect()
}

fn lue(db: &ObrainDB, noeud: NodeId) -> Option<Value> {
    db.store().get_node_property(noeud, &PropertyKey::new(DITE))
}

/// The label of a node; none for one that is gone.
pub fn de(db: &ObrainDB, noeud: NodeId) -> Option<String> {
    let donnee = db.store().get_node_labels(noeud)?.into_iter().next()?;
    dite_ou(&donnee, || lue(db, noeud))
}

/// The label of a node that was read.
pub(crate) fn du_lu(lu: &Node) -> Option<String> {
    let donnee = lu.labels.first()?;
    dite_ou(donnee, || lu.get_property(DITE).cloned())
}

/// The properties of a node that was read, but for those that its label takes.
pub(crate) fn proprietes(lu: &Node) -> impl Iterator<Item = (&str, &Value)> {
    let partage = lu
        .labels
        .first()
        .is_some_and(|donnee| donnee.as_str() == PARTAGEE);
    let tenues = lu
        .properties
        .iter()
        .map(|(cle, valeur)| (cle.as_str(), valeur));
    tenues.filter(move |(cle, _)| !partage || ![DITE, NU].contains(cle))
}

fn dite_ou(donnee: &str, dite: impl FnOnce() -> Option<Value>) -> Option<String> {
    if donnee != PARTAGEE {
        return Some(donnee.to_string());
    }
    dite()?.as_str().map(str::to_string)
}

/// Whether a node has this label.
pub(super) fn porte(db: &ObrainDB, noeud: NodeId, etiquette: &str) -> bool {
    let dit = || lue(db, noeud).as_ref().and_then(Value::as_str) == Some(etiquette);
    a_le_bit(db, noeud, etiquette) || (a_le_bit(db, noeud, PARTAGEE) && dit())
}

/// [`porte`] for a label that has its own bit, and nothing else to read: for the walks that ask it of each
/// node that they meet.
pub(super) fn a_le_bit(db: &ObrainDB, noeud: NodeId, etiquette: &str) -> bool {
    db.store().node_has_label(noeud, etiquette) == Some(true)
}

/// The labels of the nodes of the base, and how many nodes each has. The engine keeps the count of those
/// that have their own bit.
pub(crate) fn comptes(db: &ObrainDB) -> BTreeMap<String, u64> {
    let donnees = db.label_counts().into_iter();
    let mut comptes: BTreeMap<String, u64> = donnees
        .filter(|(donnee, combien)| donnee.as_str() != PARTAGEE && *combien > 0)
        .collect();
    let partages = db.store().nodes_by_label(PARTAGEE).into_iter();
    for etiquette in partages.filter_map(|noeud| de(db, noeud)) {
        *comptes.entry(etiquette).or_default() += 1;
    }
    comptes
}

/// At open, before anything is read: a node of the shared label that says nothing but its label, and leads
/// nowhere, is a creation that a stop cut, and goes. One that was copied so says that it is whole.
pub(super) fn achever(db: &ObrainDB, rapport: &mut RapportOuverture) {
    let store = db.store();
    for noeud in store.nodes_by_label(PARTAGEE) {
        let lu = db.get_node(noeud);
        let mut cles = lu.iter().flat_map(|n| n.properties.iter());
        let seule = lu.is_some() && cles.all(|(cle, _)| cle.as_str() == DITE);
        if seule && store.out_degree(noeud) == 0 {
            supprimer_a_l_ouverture(db, noeud);
            rapport.brouillons_supprimes += 1;
        } else if lu.as_ref().and_then(du_lu).is_none() {
            let muet = format!("nœud {PARTAGEE} {noeud:?} : ne dit pas son étiquette");
            rapport.en_quarantaine.push(muet);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_base_holds_more_labels_than_the_engine_has_bits() {
        let db = ObrainDB::new_in_memory();
        let inconnues: Vec<String> = (0..100).map(|n| format!("Inconnue{n}")).collect();
        let voulues = A_SON_BIT
            .into_iter()
            .chain(inconnues.iter().map(String::as_str));
        let voulues: Vec<&str> = voulues.collect();
        let ecrits: Vec<NodeId> = voulues.iter().map(|e| creer(&db, e)).collect();
        for (etiquette, noeud) in voulues.iter().zip(&ecrits) {
            assert_eq!(noeuds(&db, etiquette), [*noeud], "{etiquette}");
            assert_eq!(de(&db, *noeud).as_deref(), Some(*etiquette));
            let lu = db.get_node(*noeud).unwrap();
            assert_eq!(du_lu(&lu).as_deref(), Some(*etiquette));
            assert!(porte(&db, *noeud, etiquette), "{etiquette}");
            assert!(!porte(&db, *noeud, "Inconnue"), "{etiquette}");
        }
        assert!(noeuds(&db, "Inconnue").is_empty());
        assert!(noeuds(&db, PARTAGEE).is_empty());
        let voulues = voulues
            .into_iter()
            .map(|etiquette| (etiquette.to_string(), 1));
        assert_eq!(comptes(&db), voulues.collect());
    }

    /// The walks of the code ask [`a_le_bit`] of these.
    #[test]
    fn the_symbols_of_the_code_have_their_own_bit() {
        let du_code = crate::obrain::code::LABELS;
        assert!(du_code.iter().all(|e| A_SON_BIT.contains(e)));
    }

    #[test]
    fn a_creation_that_stopped_goes_and_what_says_nothing_is_told() {
        let db = ObrainDB::new_in_memory();
        let ecrit = |etiquette: &str, cle: &str| {
            let noeud = creer(&db, etiquette);
            // hors-poser: what a test writes behind the backend
            db.set_node_property(noeud, cle, Value::from("x"));
            noeud
        };
        let (entier, muet) = (ecrit("Persona", "name"), db.create_node(&[PARTAGEE]));
        // hors-poser: what a test writes behind the backend
        db.set_node_property(muet, "name", Value::from("x"));
        let relie = creer(&db, "Persona");
        db.create_edge(relie, entier, "EXTENDS");
        let coupes = [db.create_node(&[PARTAGEE]), creer(&db, "Persona")];

        let mut rapport = RapportOuverture::default();
        achever(&db, &mut rapport);
        assert_eq!(rapport.brouillons_supprimes, coupes.len());
        assert_eq!(
            rapport.en_quarantaine.len(),
            1,
            "{:?}",
            rapport.en_quarantaine
        );
        assert_eq!(noeuds(&db, "Persona"), [entier, relie]);
        assert!(db.get_node(muet).is_some() && coupes.iter().all(|n| db.get_node(*n).is_none()));
    }
}
