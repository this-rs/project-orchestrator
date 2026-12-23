//! The part of the code around a function: what a feature graph is built from
//! (`featuregraph/construction.rs`). Reference: `auto_build_feature_graph`, `refresh_feature_graph` and
//! `get_top_entry_functions` of `src/neo4j/feature_graph.rs`.
//!
//! # The walk
//!
//! From the functions of this name in the project:
//!
//! 1. the functions that they call and those that call them, by as many steps as asked;
//! 2. the files of all these functions, the structs and the enums of these files, the traits that they
//!    implement;
//! 3. the files that these files import.
//!
//! What the project does not contain is passed through, and is not given.
//!
//! The analysis of the code gives its files and its functions communities. A build then stays in that
//! of the function, except for what is one call away, and adds the most central files of the communities
//! it touches. Code that was never analysed has none: nothing is left out, nothing is added.
//!
//! # Differences with the Neo4j adapter
//!
//! - The functions given are those reached. Neo4j then adds every function of the project that has the
//!   name of one of them (`new`, `default`…).
//! - The functions that resemble these are not looked for: no function has an embedding here yet.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::Result;
use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::aretes::{APPELLE, IMPORTE};
use super::lectures::{atteints, fichiers_du_projet, fonctions_nommees};
use super::symboles::{enfants, Genre, POUR, REALISE};
use super::CONTIENT;
use crate::graph::features::{follows, is_common_trait};
use crate::obrain::vues::{degre, texte, voisins};
use crate::obrain::{Etat, ObrainGraphStore};

/// How many files of a community a build adds.
const CENTRAUX: usize = 5;

/// How far to go from a function.
pub(in crate::obrain) struct Etendue {
    pub(in crate::obrain) pas: u32,
    /// The relations to follow besides the calls: all of them when nothing is said.
    pub(in crate::obrain) relations: Option<Vec<String>>,
    /// To stay in the community of the function.
    pub(in crate::obrain) bornee: bool,
    /// To add the most central files of the communities touched.
    pub(in crate::obrain) elargie: bool,
}

fn communaute(db: &ObrainDB, noeud: NodeId) -> Option<i64> {
    let cle = PropertyKey::new("community_id");
    db.store().get_node_property(noeud, &cle)?.as_int64()
}

fn centralite(db: &ObrainDB, noeud: NodeId) -> f64 {
    let rang = db
        .store()
        .get_node_property(noeud, &PropertyKey::new("pagerank"));
    rang.as_ref().and_then(Value::as_float64).unwrap_or(0.0)
}

/// What surrounds the functions of this name in a project, each with its role in the feature (module
/// doc): nothing when the project has no function of this name.
pub(in crate::obrain) fn autour_de(
    db: &ObrainDB,
    etat: &Etat,
    projet: Uuid,
    nom: &str,
    etendue: &Etendue,
) -> Vec<(NodeId, &'static str)> {
    let contenus = etat.code.contenus_de(projet);
    let est_dans = |noeud: NodeId, cle: &str| {
        let chemin = texte(db, noeud, cle);
        chemin.is_some_and(|chemin| contenus.contains(&chemin))
    };
    let entrees = fonctions_nommees(db, &etat.code.noms, nom, &Some(contenus.clone()));

    // The functions.
    let liees = |pas: u32| -> BTreeSet<NodeId> {
        let sens = [Direction::Outgoing, Direction::Incoming].into_iter();
        let liees = sens.flat_map(|sens| atteints(db, &entrees, sens, APPELLE, pas));
        liees.filter(|n| est_dans(*n, "file_path")).collect()
    };
    let mut fonctions = liees(etendue.pas);
    let siennes: HashSet<i64> = entrees.iter().filter_map(|n| communaute(db, *n)).collect();
    if etendue.bornee && !siennes.is_empty() {
        let directes = liees(1);
        let est_sienne = |n| communaute(db, n).is_none_or(|c| siennes.contains(&c));
        fonctions.retain(|n| directes.contains(n) || est_sienne(*n));
    }
    fonctions.extend(&entrees);

    // Their files, with their types and what these implement.
    let vers = |noeuds: &BTreeSet<NodeId>, sens, relation| -> BTreeSet<NodeId> {
        let voisins = noeuds.iter().flat_map(|n| voisins(db, *n, sens, relation));
        voisins.map(|(noeud, _)| noeud).collect()
    };
    let mut fichiers = vers(&fonctions, Direction::Incoming, CONTIENT);
    let suivie = |relation| follows(etendue.relations.as_deref(), relation);
    let (mut types, mut traits) = (BTreeSet::new(), BTreeSet::new());
    if suivie("implements_trait") || suivie("implements_for") {
        let est_un_type = |genre| matches!(genre, Genre::Structure | Genre::Enumeration);
        let symboles = fichiers.iter().flat_map(|f| enfants(db, *f));
        types.extend(symboles.filter(|(_, g)| est_un_type(*g)).map(|(n, _)| n));
        let blocs = vers(&types, Direction::Incoming, POUR);
        traits = vers(&blocs, Direction::Outgoing, REALISE);
        let en_dit_long = |n| texte(db, n, "name").is_some_and(|nom| !is_common_trait(&nom));
        traits.retain(|n| est_dans(*n, "file_path") && en_dit_long(*n));
    }
    if suivie("imports") {
        let importes = vers(&fichiers, Direction::Outgoing, IMPORTE);
        fichiers.extend(importes.into_iter().filter(|n| est_dans(*n, "path")));
    }
    if etendue.elargie {
        let centraux = centraux_des_communautes(db, etat, projet, &fichiers);
        fichiers.extend(centraux);
    }

    let entrees: HashSet<NodeId> = entrees.into_iter().collect();
    let role = |fonction: &NodeId| match entrees.contains(fonction) {
        true => "entry_point",
        false => "core_logic",
    };
    let fonctions = fonctions.into_iter().map(|n| (n, role(&n)));
    let de_role = |noeuds: BTreeSet<NodeId>, role| noeuds.into_iter().map(move |n| (n, role));
    fonctions
        .chain(de_role(fichiers, "support"))
        .chain(de_role(types, "data_model"))
        .chain(de_role(traits, "trait_contract"))
        .collect()
}

/// The most central of the other files of the project, in each community that these files have.
fn centraux_des_communautes(
    db: &ObrainDB,
    etat: &Etat,
    projet: Uuid,
    fichiers: &BTreeSet<NodeId>,
) -> Vec<NodeId> {
    let touchees: HashSet<i64> = fichiers.iter().filter_map(|n| communaute(db, *n)).collect();
    if touchees.is_empty() {
        return Vec::new();
    }
    let mut par_communaute: BTreeMap<i64, Vec<(f64, String, NodeId)>> = BTreeMap::new();
    for chemin in etat.code.contenus_de(projet).iter() {
        let Some(noeud) = etat.code.noeud_de(chemin).filter(|n| !fichiers.contains(n)) else {
            continue;
        };
        if let Some(sienne) = communaute(db, noeud).filter(|c| touchees.contains(c)) {
            let rang = (centralite(db, noeud), chemin.clone(), noeud);
            par_communaute.entry(sienne).or_default().push(rang);
        }
    }
    let des_plus_centraux = par_communaute.into_values().flat_map(|mut siens| {
        siens.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        siens.truncate(CENTRAUX);
        siens
    });
    des_plus_centraux.map(|(_, _, noeud)| noeud).collect()
}

impl ObrainGraphStore {
    /// The names of the functions of a project that have the most calls, given and received, then by
    /// descending identifier.
    pub(in crate::obrain) async fn fonctions_les_plus_liees(
        &self,
        projet: Uuid,
        limite: usize,
    ) -> Result<Vec<String>> {
        self.lire_le_graphe(
            move |etat| Ok(fichiers_du_projet(etat, projet)),
            move |db, fichiers| {
                let mut liees = Vec::new();
                let symboles = fichiers.into_iter().flat_map(|f| enfants(db, f));
                for (noeud, _) in symboles.filter(|(_, genre)| *genre == Genre::Fonction) {
                    let appels = degre(db, noeud, Direction::Both, APPELLE);
                    if appels > 0 {
                        liees.push((appels, texte(db, noeud, "id").unwrap_or_default(), noeud));
                    }
                }
                liees.sort_unstable_by(|a, b| b.cmp(a));
                liees.truncate(limite);
                let nom = |(_, _, noeud)| texte(db, noeud, "name");
                Ok(liees.into_iter().filter_map(nom).collect())
            },
        )
        .await
    }
}
