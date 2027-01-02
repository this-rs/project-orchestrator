//! Why things are as they are, on obrain: the chain of the links that carry a reason, the shortest one
//! between two nodes, and the shape of the graph. The methods belong to `AnalyticsStore`
//! (`analytics.rs`), which delegates here. Reference: `src/neo4j/graph_schema.rs`.
//!
//! # Rules
//!
//! - A walk follows no link twice on one way, as Neo4j's variable-length patterns.
//! - A segment of a conversation precedes those that its boundaries lead to: this backend keeps the
//!   boundaries, and draws no edge (`chat.rs`).
//! - **The types and their volumes are counted by the engine; the shapes are those of a sample** of the
//!   nodes of each label ([`ECHANTILLON`]), as Neo4j's are. Each label at an end of a type is in one of
//!   its shapes at least; two that few links join may not be told together.
//! - **A link that this backend keeps as a name** (`tenus.rs`) is of its type too. What no edge draws is counted on
//!   the same sample: exactly for a label of [`ECHANTILLON`] nodes at most, in proportion for another.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{bail, Result};
use obrain_common::types::{EdgeId, NodeId};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;

use super::entites::{etiquette, noeud_de};
use super::vues::{aretes_de_type, texte};
use super::{etiquettes, lire_l_etat, search, tenus, trajectoire, Etat, ObrainGraphStore};
use crate::graph::schema::{
    causal_depth, CausalStep, CausalWalk, PathNode, RelationShape, SchemaCatalog, TypedPath,
    CAUSAL_ANCHORS, CAUSAL_STEPS, CAUSAL_TYPES,
};
use crate::notes::EntityType;

/// How many nodes of a label, and how many edges of them all, the shapes are read from.
const ECHANTILLON: usize = 1000;
const ARETES_LUES: usize = 100_000;

const SEGMENT: &str = "ConversationSegment";
const PRECEDE: &str = "PRECEDES";

/// A link that carries a reason: its type, where it leads, and its edge, when there is one.
type Lien = (&'static str, NodeId, Option<EdgeId>);

/// The links that carry a reason, from this node.
fn liens(db: &ObrainDB, etat: &Etat, noeud: NodeId) -> Vec<Lien> {
    let store = db.store();
    let mut liens: Vec<Lien> = Vec::new();
    for (autre, arete) in store.edges_from(noeud, Direction::Outgoing) {
        let relation = store.edge_type(arete);
        let relation = relation.and_then(|r| CAUSAL_TYPES.iter().find(|t| **t == &*r));
        liens.extend(relation.map(|relation| (*relation, autre, Some(arete))));
    }
    if etiquette(db, noeud).as_deref() == Some(SEGMENT) {
        // A base that comes from Neo4j has the edge too: a chain tells each step once.
        let suivants = texte(db, noeud, "id").map(|id| etat.chat.segments_apres(&id));
        let suivants = suivants.into_iter().flatten();
        liens.extend(suivants.map(|suivant| (PRECEDE, suivant, None)));
    }
    liens
}

/// The identifier of a node of a chain: a commit has its hash.
fn identifiant(db: &ObrainDB, noeud: NodeId) -> String {
    let id = texte(db, noeud, "id").or_else(|| texte(db, noeud, "hash"));
    id.unwrap_or_default()
}

fn titre(db: &ObrainDB, noeud: NodeId) -> Option<String> {
    let cles = ["title", "name", "slug", "path"].into_iter();
    cles.filter_map(|cle| texte(db, noeud, cle)).next()
}

/// The node that a chain starts from, or ends at.
fn bout(db: &ObrainDB, etat: &Etat, label: &str, id: &str) -> Result<Option<NodeId>> {
    match (label, label.parse::<EntityType>()) {
        (SEGMENT, _) => Ok(etat.chat.noeud_de_segment(id)),
        (trajectoire::DECISION, _) => Ok(etat.trajectoires.noeud_de_la_decision(id)),
        (_, Ok(genre)) => noeud_de(db, etat, &genre, id),
        (_, Err(_)) => Ok(None),
    }
}

fn verifier_l_ancre(label: &str) -> Result<()> {
    if !CAUSAL_ANCHORS.contains(&label) {
        bail!(
            "{label} is not a causal anchor: {}",
            CAUSAL_ANCHORS.join(", ")
        );
    }
    Ok(())
}

/// A shape of this type: its label at this end is that one, and the other is read from the first of its nodes that
/// has such an edge.
fn une_forme(
    db: &ObrainDB,
    relation: &str,
    sens: Direction,
    label: String,
) -> Option<(String, String, String)> {
    let mut noeuds = etiquettes::noeuds(db, &label).into_iter();
    let autre = noeuds.find_map(|noeud| {
        let aretes = aretes_de_type(db, noeud, sens, relation);
        etiquette(db, aretes.first()?.0)
    })?;
    let relation = relation.to_string();
    Some(match sens {
        Direction::Incoming => (relation, autre, label),
        _ => (relation, label, autre),
    })
}

fn suivies() -> Vec<String> {
    CAUSAL_TYPES.iter().map(|t| t.to_string()).collect()
}

impl ObrainGraphStore {
    pub(super) async fn marche_causale(
        &self,
        label: &str,
        id: &str,
        profondeur: u32,
    ) -> Result<CausalWalk> {
        verifier_l_ancre(label)?;
        let (label, id, profondeur) = (label.to_string(), id.to_string(), causal_depth(profondeur));
        self.lire_un_etat_du_graphe(0, move |interne| {
            let (db, etat) = (&interne.db, lire_l_etat(interne)?);
            let mut etapes: BTreeMap<(u32, String, &str), NodeId> = BTreeMap::new();
            let mut pistes: Vec<(NodeId, Vec<EdgeId>)> = Vec::new();
            pistes.extend(bout(db, &etat, &label, &id)?.map(|depart| (depart, Vec::new())));
            for etape in 1..=profondeur {
                let mut suivantes = Vec::new();
                for (noeud, prises) in pistes {
                    for (relation, autre, arete) in liens(db, &etat, noeud) {
                        if arete.is_some_and(|arete| prises.contains(&arete)) {
                            continue;
                        }
                        etapes.insert((etape, identifiant(db, autre), relation), autre);
                        let prises = prises.iter().copied().chain(arete).collect();
                        suivantes.push((autre, prises));
                    }
                }
                pistes = suivantes;
            }
            let steps = etapes.into_iter().take(CAUSAL_STEPS);
            let (mut truncated, mut dites) = (false, Vec::new());
            for ((depth, id, relation), noeud) in steps {
                truncated |= depth == profondeur && !liens(db, &etat, noeud).is_empty();
                dites.push(CausalStep {
                    depth,
                    edge: relation.to_string(),
                    label: etiquette(db, noeud).unwrap_or_default(),
                    id,
                    title: titre(db, noeud),
                });
            }
            Ok(CausalWalk {
                anchor_label: label.clone(),
                anchor_id: id.clone(),
                max_depth: profondeur,
                edges_followed: suivies(),
                steps: dites,
                truncated,
            })
        })
        .await
    }

    pub(super) async fn chaine_causale(
        &self,
        de: (&str, &str),
        vers: (&str, &str),
        profondeur: u32,
    ) -> Result<TypedPath> {
        verifier_l_ancre(de.0)?;
        verifier_l_ancre(vers.0)?;
        if de == vers {
            bail!(
                "the path needs two distinct nodes, got {} {} twice",
                de.0,
                de.1
            );
        }
        let profondeur = causal_depth(profondeur);
        let bouts = [de, vers].map(|(label, id)| (label.to_string(), id.to_string()));
        self.lire_un_etat_du_graphe(0, move |interne| {
            let (db, etat) = (&interne.db, lire_l_etat(interne)?);
            let [de, vers] = &bouts;
            let demande = |(label, id): &(String, String)| PathNode {
                label: label.clone(),
                id: id.clone(),
                title: None,
            };
            let mut chaine = TypedPath {
                from: demande(de),
                to: demande(vers),
                max_depth: profondeur,
                edges_followed: suivies(),
                endpoints_found: false,
                nodes: Vec::new(),
                edges: Vec::new(),
            };
            let trouve = |(label, id): &(String, String)| bout(db, &etat, label, id);
            let (Some(depart), Some(arrivee)) = (trouve(de)?, trouve(vers)?) else {
                return Ok(chaine);
            };
            chaine.endpoints_found = true;
            // Of each node reached: the one before it, and the type of the link between them.
            let mut avant: BTreeMap<NodeId, (NodeId, &str)> = BTreeMap::new();
            let (mut vus, mut front) = (HashSet::from([depart]), vec![depart]);
            for _ in 0..profondeur {
                let mut suivants = Vec::new();
                for noeud in front {
                    let mut liens = liens(db, &etat, noeud);
                    liens.sort_by_cached_key(|(relation, n, _)| (*relation, identifiant(db, *n)));
                    for (relation, autre, _) in liens {
                        if vus.insert(autre) {
                            avant.insert(autre, (noeud, relation));
                            suivants.push(autre);
                        }
                    }
                }
                front = suivants;
            }
            let (mut noeuds, mut noeud) = (vec![arrivee], arrivee);
            while let Some((precedent, relation)) = avant.get(&noeud) {
                chaine.edges.push(relation.to_string());
                noeuds.push(*precedent);
                noeud = *precedent;
            }
            if noeud == depart {
                chaine.edges.reverse();
                let montrer = |noeud: NodeId| PathNode {
                    label: etiquette(db, noeud).unwrap_or_default(),
                    id: identifiant(db, noeud),
                    title: titre(db, noeud),
                };
                chaine.nodes = noeuds.into_iter().rev().map(montrer).collect();
            }
            Ok(chaine)
        })
        .await
    }

    pub(super) async fn forme_du_graphe(&self) -> Result<SchemaCatalog> {
        self.lire_le_graphe_indexe(|db, etat| {
            let store = db.store();
            let mut comptes = store.edge_counts_by_type();
            let mut types: BTreeSet<String> = match &comptes {
                Some(comptes) => comptes.keys().cloned().collect(),
                None => store.all_edge_types().into_iter().collect(),
            };
            let (mut labels, mut formes) = (BTreeSet::new(), BTreeSet::new());
            for label in etiquettes::comptes(db).into_keys() {
                // The search documents are no part of the graph: Neo4j has them in another server.
                if search::LABELS.contains(&&*label) {
                    continue;
                }
                let noeuds = etiquettes::noeuds(db, &label);
                if noeuds.is_empty() {
                    // The last one went since they were counted.
                    continue;
                }
                let (tous, pas) = (noeuds.len(), noeuds.len().div_ceil(ECHANTILLON));
                let lus = tous.div_ceil(pas);
                let part = ARETES_LUES / lus;
                let mut nommes: BTreeMap<&str, usize> = BTreeMap::new();
                for noeud in noeuds.into_iter().step_by(pas) {
                    for tenu in tenus::non_traces(db, etat, noeud, &label) {
                        *nommes.entry(tenu.kind).or_default() += 1;
                        let (de, vers) = tenu.ends();
                        formes.insert((tenu.kind.to_string(), de.to_string(), vers.to_string()));
                    }
                    let aretes = store.edges_from(noeud, Direction::Outgoing);
                    // From one end to the other: the edges of a type were often written together, and the
                    // first ones may all be of one.
                    let pas = aretes.len().div_ceil(part).max(1);
                    for (autre, arete) in aretes.into_iter().step_by(pas) {
                        let relation = store.edge_type(arete);
                        if let (Some(relation), Some(to)) = (relation, etiquette(db, autre)) {
                            formes.insert((relation.to_string(), label.clone(), to));
                        }
                    }
                }
                if let Some(comptes) = &mut comptes {
                    for (relation, vus) in nommes {
                        *comptes.entry(relation.to_string()).or_default() += vus * tous / lus;
                    }
                }
                labels.insert(label);
            }
            types.extend(formes.iter().map(|(relation, ..)| relation.clone()));
            // What arrives at a label that shares: the engine only knows the one that they share.
            for label in labels.iter().filter(|label| etiquettes::partage(label)) {
                for noeud in etiquettes::noeuds(db, label) {
                    let aretes = store.edges_from(noeud, Direction::Incoming);
                    let pas = aretes.len().div_ceil(ECHANTILLON).max(1);
                    for (autre, arete) in aretes.into_iter().step_by(pas) {
                        let relation = store.edge_type(arete);
                        if let (Some(relation), Some(de)) = (relation, etiquette(db, autre)) {
                            formes.insert((relation.to_string(), de, label.clone()));
                        }
                    }
                }
            }
            // The sample passes over what few nodes have. The engine knows the labels at each end of a type.
            for relation in &types {
                for sens in [Direction::Outgoing, Direction::Incoming] {
                    let labels = match sens {
                        Direction::Incoming => store.edge_target_labels(relation),
                        _ => store.edge_source_labels(relation),
                    };
                    for label in labels {
                        let dite = formes.iter().any(|(du_type, from, to)| {
                            let ici = if sens == Direction::Incoming {
                                to
                            } else {
                                from
                            };
                            du_type == relation && *ici == label
                        });
                        if !dite {
                            formes.extend(une_forme(db, relation, sens, label));
                        }
                    }
                }
            }
            let formes = formes.into_iter();
            let volumes = comptes.unwrap_or_default().into_iter();
            Ok(SchemaCatalog {
                labels: labels.into_iter().collect(),
                types: types.into_iter().collect(),
                edges: formes
                    .map(|(edge, from, to)| RelationShape { edge, from, to })
                    .collect(),
                volumes: volumes.map(|(t, n)| (t, n as u64)).collect(),
            })
        })
        .await
    }
}
