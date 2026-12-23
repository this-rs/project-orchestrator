//! The notes that reach an entity through the graph, on obrain: `get_propagated_notes`. Reference:
//! `src/neo4j/note.rs`.
//!
//! # What is followed
//!
//! The relations asked for, walked back from the entity: a file is reached by what contains it and by
//! what imports it. `CO_CHANGED` and `CO_CHANGED_TRANSITIVE`, of which one edge holds for both files,
//! are followed from either end. The answer is the notes linked to what is met on the way; those of the
//! entity itself are at distance 0.
//!
//! # The score
//!
//! `1 / (distance + 1) × importance × (1 + 5 × page rank) × relations × (1 − scars / 2) × (0.4 + 0.6 ×
//! energy)`, where the page rank is the mean of those of the path, the note included, and the relations
//! count for the product of their weights ([`poids`]).
//!
//! **A note is told once, by the path that gives it its best score**: a file that ten others import, all
//! linked to one note, has that note once. Of two paths that are worth the same, the shortest.
//!
//! # What it costs
//!
//! An edge met on the way is read once per step asked for, whatever the number of paths that go through
//! it: of the paths of one length that lead to a node, only those that no other beats on both the weight
//! and the page rank go on. The best path never goes twice through a node, as long as none holds a fifth
//! of the page rank of the graph. And [`TOTAL`] notes of each node are looked at, the most relevant
//! ([`Rang`](super::ancres::Rang)): a project has as many as one likes.
//!
//! # Differences with the Neo4j adapter
//!
//! - Neo4j follows `CO_CHANGED` from the first of the two files only: a note on the other never reaches
//!   it.
//! - `LINKED_TO_TRANSITIVE`, which Neo4j reads too, is not read: nothing writes it any more.

use std::collections::HashMap;

use anyhow::Result;
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::{refus, EntreeNote};
use crate::notes::{
    EntityType, NoteImportance, NoteStatus, PropagatedNote, PropagationScope, RelationHop,
};
use crate::obrain::entites::{admettre, noeuds_de, nom_du_noeud};
use crate::obrain::vues::{texte, voisins};
use crate::obrain::{lire_l_etat, ObrainGraphStore, ESSAIS_SANS_VERROU};

/// How many notes are told.
const TOTAL: usize = 20;
/// What a node without a `pagerank` counts for on a path: the code analytics write one on files and
/// functions only.
const PAGERANK_PAR_DEFAUT: f64 = 0.05;
const SYNAPSE: &str = "SYNAPSE";

/// What a note is worth wherever it is linked.
pub(super) fn merite(e: &EntreeNote) -> f64 {
    let importance = match e.note.importance {
        NoteImportance::Critical => 1.0,
        NoteImportance::High => 0.8,
        NoteImportance::Medium => 0.5,
        NoteImportance::Low => 0.3,
    };
    importance * (1.0 - e.note.scar_intensity * 0.5) * (0.4 + e.energie_projection * 0.6)
}

/// What a relation of a path is worth.
fn poids(db: &ObrainDB, relation: &str, arete: EdgeId) -> f64 {
    match relation {
        "CONTAINS" | "IMPORTS" => 1.0,
        "CALLS" | "AFFECTS" => 0.9,
        "IMPLEMENTS_TRAIT" | "IMPLEMENTS_FOR" => 0.85,
        "MODIFIES" => 0.7,
        "TOUCHES" | "CO_CHANGED" => 0.6,
        "CO_CHANGED_TRANSITIVE" => 0.4,
        SYNAPSE => {
            let cle = PropertyKey::new("weight");
            let force = db.store().get_edge_property(arete, &cle);
            force.and_then(|v| v.as_float64()).unwrap_or(0.5)
        }
        _ => 0.5,
    }
}

/// Where an edge of this relation is taken from to walk it back.
fn sens(relation: &str) -> Direction {
    match relation {
        "CO_CHANGED" | "CO_CHANGED_TRANSITIVE" => Direction::Both,
        _ => Direction::Incoming,
    }
}

fn pagerank(db: &ObrainDB, noeud: NodeId) -> f64 {
    let lu = db
        .store()
        .get_node_property(noeud, &PropertyKey::new("pagerank"));
    lu.as_ref()
        .and_then(Value::as_float64)
        .unwrap_or(PAGERANK_PAR_DEFAUT)
}

/// A path from a node to the entity asked for, by its first step.
struct Voie {
    noeud: NodeId,
    /// The rest of the path, with the relation that leads there and its weight.
    suite: Option<(usize, &'static str, f64)>,
    distance: u32,
    /// The product of the weights of the relations.
    poids: f64,
    /// The sum of the page ranks of the nodes.
    rangs: f64,
}

impl Voie {
    fn pagerank_moyen(&self) -> f64 {
        (self.rangs + PAGERANK_PAR_DEFAUT) / f64::from(self.distance + 2)
    }

    /// What it leaves of a note ([`merite`]) linked to its first node.
    fn facteur(&self) -> f64 {
        self.poids * (1.0 + self.pagerank_moyen() * 5.0) / f64::from(self.distance + 1)
    }

    /// Whether the other one, of the same length and from the same node, does better nowhere.
    fn vaut(&self, autre: &Self) -> bool {
        self.poids >= autre.poids && self.rangs >= autre.rangs
    }
}

/// The paths that lead to these nodes in this many steps at most, the shortest first.
fn remonter(db: &ObrainDB, cibles: &[NodeId], relations: &[&'static str], pas: u32) -> Vec<Voie> {
    let depart = |noeud: &NodeId| Voie {
        noeud: *noeud,
        suite: None,
        distance: 0,
        poids: 1.0,
        rangs: pagerank(db, *noeud),
    };
    let mut voies: Vec<Voie> = cibles.iter().map(depart).collect();
    let mut front = 0..voies.len();
    for distance in 1..=pas {
        let mut trouvees: HashMap<NodeId, Vec<Voie>> = HashMap::new();
        for rang in front {
            let suite = &voies[rang];
            for relation in relations {
                for (noeud, arete) in voisins(db, suite.noeud, sens(relation), relation) {
                    if etapes(&voies, rang).any(|v| v.noeud == noeud) {
                        continue;
                    }
                    let poids = poids(db, relation, arete);
                    let voie = Voie {
                        noeud,
                        suite: Some((rang, relation, poids)),
                        distance,
                        poids: suite.poids * poids,
                        rangs: suite.rangs + pagerank(db, noeud),
                    };
                    let autres = trouvees.entry(noeud).or_default();
                    if !autres.iter().any(|autre| autre.vaut(&voie)) {
                        autres.retain(|autre| !voie.vaut(autre));
                        autres.push(voie);
                    }
                }
            }
        }
        // By name: the same graph gives the same answer, in whatever order it was written.
        let mut trouvees: Vec<(Option<String>, Voie)> = trouvees
            .into_values()
            .flatten()
            .map(|voie| (designation(db, voie.noeud), voie))
            .collect();
        trouvees.sort_by(|(a, x), (b, y)| a.cmp(b).then_with(|| y.poids.total_cmp(&x.poids)));
        front = voies.len()..voies.len() + trouvees.len();
        voies.extend(trouvees.into_iter().map(|(_, voie)| voie));
        if front.is_empty() {
            break;
        }
    }
    voies
}

/// The steps of a path, from its first node to the entity.
fn etapes(voies: &[Voie], rang: usize) -> impl Iterator<Item = &Voie> {
    let suite = |voie: &&Voie| Some(&voies[voie.suite?.0]);
    std::iter::successors(Some(&voies[rang]), suite)
}

/// What tells a node from the others of its kind.
fn designation(db: &ObrainDB, noeud: NodeId) -> Option<String> {
    let cles = ["id", "path", "hash"];
    cles.into_iter().find_map(|cle| texte(db, noeud, cle))
}

impl ObrainGraphStore {
    /// The notes that reach an entity, the best scored first, then the greatest identifier.
    pub(super) async fn notes_propagees(
        &self,
        genre: &EntityType,
        id: &str,
        pas: u32,
        score_minimal: f64,
        relations: Vec<&'static str>,
        perimetre: PropagationScope,
    ) -> Result<Vec<PropagatedNote>> {
        const M: &str = "NoteStore::get_propagated_notes";
        admettre(M, genre, id)?;
        let projet = match perimetre {
            PropagationScope::CrossProject(_) => {
                return refus(M, "couplage entre projets : hors de ce lot")
            }
            PropagationScope::Project(projet) => Some(projet),
            PropagationScope::Unscoped => None,
        };
        // The synapses are the one relation whose writes the reads of the graph do not see.
        let essais = match relations.contains(&SYNAPSE) {
            true => 0,
            false => ESSAIS_SANS_VERROU,
        };
        let (genre, id) = (genre.clone(), id.to_string());
        self.lire_un_etat_du_graphe(essais, move |interne| {
            let db = &interne.db;
            let cibles = {
                let etat = lire_l_etat(interne)?;
                noeuds_de(db, &etat, &genre, &id, projet.as_slice())?
            };
            let cibles: Vec<NodeId> = cibles.into_iter().map(|(noeud, _)| noeud).collect();
            let voies = remonter(db, &cibles, &relations, pas);
            // The best path from each node.
            let mut meilleures: HashMap<NodeId, usize> = HashMap::new();
            for (rang, voie) in voies.iter().enumerate() {
                let tenue = meilleures.entry(voie.noeud).or_insert(rang);
                if voie.facteur() > voies[*tenue].facteur() {
                    *tenue = rang;
                }
            }
            let mut meilleures: Vec<usize> = meilleures.into_values().collect();
            meilleures.sort_unstable();
            // The best node of each note.
            let mut trouvees: HashMap<Uuid, (usize, PropagatedNote)> = HashMap::new();
            let etat = lire_l_etat(interne)?;
            for rang in meilleures {
                let voie = &voies[rang];
                let admise = |e: &&EntreeNote| {
                    e.note.status == NoteStatus::Active && perimetre.admits(e.note.project_id)
                };
                for e in etat.notes.liees(voie.noeud)?.filter(admise).take(TOTAL) {
                    let relevance_score = voie.facteur() * merite(e);
                    let tenue = trouvees.get(&e.note.id);
                    if tenue.is_some_and(|(_, n)| n.relevance_score >= relevance_score) {
                        continue;
                    }
                    let propagee = PropagatedNote {
                        note: e.note.clone(),
                        relevance_score,
                        source_entity: String::new(),
                        propagation_path: vec![],
                        distance: voie.distance,
                        path_pagerank: Some(voie.pagerank_moyen()),
                        relation_path: vec![],
                        path_rel_weight: Some(voie.poids),
                        scar_intensity: e.note.scar_intensity,
                    };
                    trouvees.insert(e.note.id, (rang, propagee));
                }
            }
            drop(etat);
            let mut trouvees: Vec<(usize, PropagatedNote)> = trouvees.into_values().collect();
            trouvees.retain(|(_, n)| n.relevance_score >= score_minimal);
            trouvees.sort_by(|(_, a), (_, b)| {
                let score = b.relevance_score.total_cmp(&a.relevance_score);
                score.then_with(|| b.note.id.cmp(&a.note.id))
            });
            trouvees.truncate(TOTAL);
            let dites = trouvees.into_iter().map(|(rang, mut n)| {
                let nom = |voie: &Voie| nom_du_noeud(db, voie.noeud).unwrap_or_default();
                n.propagation_path = vec![n.note.id.to_string()];
                n.propagation_path.extend(etapes(&voies, rang).map(nom));
                n.source_entity = n.propagation_path[1].clone();
                let relations = etapes(&voies, rang).filter_map(|voie| voie.suite);
                n.relation_path = relations
                    .map(|(_, relation, poids)| match relation {
                        SYNAPSE => RelationHop::neural(poids),
                        _ => RelationHop::structural(relation),
                    })
                    .collect();
                n
            });
            Ok(dites.collect())
        })
        .await
    }
}
