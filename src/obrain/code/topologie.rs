//! The rules that a project is held to, and what lies between two of its files, on obrain. The methods
//! belong to `AnalyticsStore` (`analytics.rs`), which delegates here; the rules themselves are kept there,
//! and judged in `src/graph/topology.rs`. Reference: `src/neo4j/topology.rs`, `src/neo4j/code.rs`.
//!
//! # Rules
//!
//! - The links of a file are read once for all the rules of a call.
//! - **Nothing goes through every pair of files**: a cycle is looked for among the files that import one
//!   another alone, a distance from one end, and both by increasing length, until enough are told.
//!
//! # Difference with the Neo4j adapter
//!
//! - The files of a project are those that it contains; there, those that say its identifier.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use anyhow::Result;
use obrain_common::types::NodeId;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use petgraph::algo::tarjan_scc;
use petgraph::graph::{DiGraph, NodeIndex};
use uuid::Uuid;

use super::aretes::{APPELLE, IMPORTE};
use super::lectures::fonctions_de;
use crate::graph::models::{
    BridgeRawEdge, BridgeRawNode, TopologyRule, TopologyRuleType, TopologyViolation,
};
use crate::graph::topology::{
    self, bridge_relations, Forbidden, Scope, CYCLES_TOLD, FARTHEST, LONGEST_CYCLE,
    NEIGHBOURS_TOLD, TOLD,
};
use crate::neo4j::traits::AnalyticsStore;
use crate::obrain::vues::{texte, voisins};
use crate::obrain::ObrainGraphStore;

/// The files of a project, by path, and what they import.
struct Imports<'a> {
    db: &'a ObrainDB,
    fichiers: BTreeMap<&'a str, NodeId>,
    chemins: HashMap<NodeId, &'a str>,
    lus: RefCell<HashMap<NodeId, Rc<Vec<NodeId>>>>,
}

impl<'a> Imports<'a> {
    fn de(db: &'a ObrainDB, fichiers: &'a [(String, NodeId)]) -> Self {
        Self {
            db,
            fichiers: fichiers.iter().map(|(c, n)| (c.as_str(), *n)).collect(),
            chemins: fichiers.iter().map(|(c, n)| (*n, c.as_str())).collect(),
            lus: RefCell::default(),
        }
    }

    /// The files that this one imports, whatever holds them, but itself.
    fn importes(&self, fichier: NodeId) -> Rc<Vec<NodeId>> {
        if let Some(lus) = self.lus.borrow().get(&fichier) {
            return lus.clone();
        }
        let importes = voisins(self.db, fichier, Direction::Outgoing, IMPORTE).into_iter();
        let importes = importes.map(|(n, _)| n).filter(|n| *n != fichier);
        let importes = Rc::new(importes.collect::<Vec<_>>());
        self.lus.borrow_mut().insert(fichier, importes.clone());
        importes
    }

    /// The files of the project that the rule is about, by path.
    fn sources<'b>(&'b self, portee: &'b Scope) -> impl Iterator<Item = (&'a str, NodeId)> + 'b {
        let fichiers = self.fichiers.iter().map(|(chemin, n)| (*chemin, *n));
        fichiers.filter(|(chemin, _)| portee.is_source(chemin))
    }

    /// The paths of those of these files that are of the project and that the rule is about, in order.
    fn vises(&self, portee: &Scope, fichiers: &[NodeId]) -> BTreeSet<&'a str> {
        let chemins = fichiers.iter().filter_map(|n| self.chemins.get(n));
        chemins.copied().filter(|c| portee.is_target(c)).collect()
    }

    /// The files at each distance from this one, from 1 to `portee`: each at its least.
    fn par_distance(&self, depart: NodeId, portee: usize) -> Vec<Vec<NodeId>> {
        let mut vus = HashSet::from([depart]);
        let mut niveaux: Vec<Vec<NodeId>> = Vec::new();
        let mut front = vec![depart];
        while niveaux.len() < portee && !front.is_empty() {
            let suivants = front.iter().flat_map(|n| self.importes(*n).to_vec());
            front = suivants.filter(|n| vus.insert(*n)).collect();
            niveaux.push(front.clone());
        }
        niveaux
    }

    /// Whether this file imports itself in so many steps or less.
    fn revient(&self, fichier: NodeId, etapes: usize) -> bool {
        let autour = self.par_distance(fichier, etapes - 1);
        let mut importes = autour.iter().flatten().map(|n| self.importes(*n));
        importes.any(|importes| importes.contains(&fichier))
    }

    /// The files that import one another, directly or not.
    fn en_boucle(&self) -> HashSet<NodeId> {
        let mut graphe: DiGraph<NodeId, ()> = DiGraph::new();
        let mut places: HashMap<NodeId, NodeIndex> = HashMap::new();
        let mut a_lire: Vec<NodeId> = self.fichiers.values().copied().collect();
        for fichier in &a_lire {
            places.insert(*fichier, graphe.add_node(*fichier));
        }
        while let Some(fichier) = a_lire.pop() {
            for importe in self.importes(fichier).iter() {
                let vers = *places.entry(*importe).or_insert_with(|| {
                    a_lire.push(*importe);
                    graphe.add_node(*importe)
                });
                graphe.add_edge(places[&fichier], vers, ());
            }
        }
        let boucles = tarjan_scc(&graphe).into_iter().filter(|b| b.len() > 1);
        boucles.flatten().map(|place| graphe[place]).collect()
    }
}

/// What a rule finds broken.
fn infractions(
    imports: &Imports<'_>,
    regle: &TopologyRule,
    portee: &Scope,
) -> Vec<TopologyViolation> {
    match regle.rule_type {
        TopologyRuleType::MustNotImport => {
            let liens = imports.sources(portee).flat_map(|(source, n)| {
                let vises = imports.vises(portee, &imports.importes(n));
                vises.into_iter().map(move |vise| (source, vise))
            });
            let dire = |(violator, target)| {
                let functions = None;
                topology::forbidden(
                    regle,
                    Forbidden {
                        relation: IMPORTE,
                        violator,
                        target,
                        functions,
                    },
                )
            };
            liens.take(TOLD).map(dire).collect()
        }
        TopologyRuleType::MustNotCall => appels_interdits(imports, regle, portee),
        TopologyRuleType::MaxFanOut => {
            let compter = |(chemin, n)| {
                let importes = voisins(imports.db, n, Direction::Outgoing, IMPORTE);
                (importes.len() as i64, chemin)
            };
            let comptes = imports.sources(portee).map(compter);
            let seuil = topology::threshold_of(regle);
            let mut trop: Vec<(i64, &str)> = comptes.filter(|(n, _)| *n > seuil).collect();
            trop.sort_unstable_by(|a, b| b.cmp(a));
            let dire = |(n, chemin): (i64, &str)| topology::too_many_imports(regle, chemin, n);
            trop.into_iter().take(TOLD).map(dire).collect()
        }
        TopologyRuleType::NoCircular => {
            let boucles = imports.en_boucle();
            let mut restent: Vec<(&str, NodeId)> = imports
                .sources(portee)
                .filter(|(_, n)| boucles.contains(n))
                .collect();
            let mut dites = Vec::new();
            for etapes in 2..=LONGEST_CYCLE {
                restent.retain(|(chemin, n)| {
                    if dites.len() == CYCLES_TOLD || !imports.revient(*n, etapes) {
                        return true;
                    }
                    dites.push(topology::circular(regle, chemin, etapes as i64));
                    false
                });
            }
            dites
        }
        TopologyRuleType::MaxDistance => {
            let mut dites = Vec::new();
            let seuil = topology::threshold_of(regle);
            for distance in (1..=FARTHEST).take_while(|d| (*d as i64) < seuil) {
                for (source, n) in imports.sources(portee) {
                    if dites.len() == NEIGHBOURS_TOLD {
                        return dites;
                    }
                    let niveaux = imports.par_distance(n, distance);
                    let a_cette_distance = niveaux.get(distance - 1).map_or(&[][..], |n| n);
                    let vises = imports.vises(portee, a_cette_distance).into_iter();
                    let reste = NEIGHBOURS_TOLD - dites.len();
                    let dire = |vise| topology::too_near(regle, source, vise, distance as i64);
                    dites.extend(vises.take(reste).map(dire));
                }
            }
            dites
        }
    }
}

/// What the two functions of a call say, the one that calls first.
type Deux = [Option<String>; 2];

/// The calls that the rule forbids: by file, then by file called, then by function.
fn appels_interdits(
    imports: &Imports<'_>,
    regle: &TopologyRule,
    portee: &Scope,
) -> Vec<TopologyViolation> {
    let db = imports.db;
    let mut dites = Vec::new();
    for (source, fichier) in imports.sources(portee) {
        if dites.len() >= TOLD {
            break;
        }
        let mut appels: BTreeSet<(&str, Deux, Deux)> = BTreeSet::new();
        for appelante in fonctions_de(db, fichier) {
            for (appelee, _) in voisins(db, appelante, Direction::Outgoing, APPELLE) {
                let vise = texte(db, appelee, "file_path");
                let vise = vise.and_then(|c| imports.fichiers.get_key_value(c.as_str()));
                let Some((vise, _)) = vise.filter(|(c, _)| portee.is_target(c)) else {
                    continue;
                };
                let lire = |cle| [appelante, appelee].map(|n| texte(db, n, cle));
                appels.insert((vise, lire("id"), lire("name")));
            }
        }
        for (vise, _, noms) in appels {
            let [appelante, appelee] = noms.map(Option::unwrap_or_default);
            let lien = Forbidden {
                relation: APPELLE,
                violator: source,
                target: vise,
                functions: Some((&appelante, &appelee)),
            };
            dites.push(topology::forbidden(regle, lien));
        }
    }
    dites.truncate(TOLD);
    dites
}

impl ObrainGraphStore {
    /// The root of a project: what the patterns of its rules start from.
    fn racine_du(&self, projet: &str) -> Result<Option<String>> {
        let Ok(projet) = projet.parse::<Uuid>() else {
            return Ok(None);
        };
        self.lire(|_, etat| {
            let projet = etat.projets.projet(projet);
            Ok(projet.and_then(|p| p.expanded_root_path()))
        })
    }

    pub(in crate::obrain) async fn infractions_du_projet(
        &self,
        projet: &str,
    ) -> Result<Vec<TopologyViolation>> {
        let regles = self.list_topology_rules(projet).await?;
        if regles.is_empty() {
            return Ok(Vec::new());
        }
        let (racine, projet) = (self.racine_du(projet)?, projet.parse::<Uuid>()?);
        let mut jugees = Vec::with_capacity(regles.len());
        for regle in regles {
            let portee = Scope::of(&regle, racine.as_deref())?;
            jugees.push((regle, portee));
        }
        self.lire_le_graphe(
            move |etat| Ok(etat.code.fichiers_de(projet)),
            move |db, fichiers| {
                let imports = Imports::de(db, &fichiers);
                let infractions = jugees.iter().map(|(r, p)| infractions(&imports, r, p));
                Ok(topology::worst_first(infractions.flatten().collect()))
            },
        )
        .await
    }

    pub(in crate::obrain) async fn infractions_a_venir(
        &self,
        projet: &str,
        fichier: &str,
        imports: &[String],
    ) -> Result<Vec<TopologyViolation>> {
        if imports.is_empty() {
            return Ok(Vec::new());
        }
        let (regles, racine) = (
            self.list_topology_rules(projet).await?,
            self.racine_du(projet)?,
        );
        let racine = racine.as_deref();
        Ok(topology::new_imports(&regles, racine, fichier, imports))
    }

    /// What lies between two files of a project: the files that are within so many links of both, and the
    /// links between these. By path.
    pub(in crate::obrain) async fn pont_entre(
        &self,
        source: &str,
        cible: &str,
        sauts: u32,
        relations: &[String],
        projet: &str,
    ) -> Result<(Vec<BridgeRawNode>, Vec<BridgeRawEdge>)> {
        let projet: Uuid = projet.parse()?;
        let bouts = [source, cible].map(str::to_string);
        let relations = bridge_relations(relations);
        self.lire_le_graphe(
            move |etat| Ok(etat.code.fichiers_de(projet)),
            move |db, fichiers| {
                let chemins: HashMap<NodeId, &String> =
                    fichiers.iter().map(|(c, n)| (*n, c)).collect();
                let noeud_de = |bout: &String| {
                    let trouve = fichiers.iter().find(|(chemin, _)| chemin == bout);
                    trouve.map(|(_, noeud)| *noeud)
                };
                let (Some(de), Some(vers)) = (noeud_de(&bouts[0]), noeud_de(&bouts[1])) else {
                    return Ok(Default::default());
                };
                let autour = |depart: NodeId| {
                    let (mut vus, mut front) = (HashSet::from([depart]), vec![depart]);
                    for _ in 0..sauts.clamp(1, 5) {
                        let suivants = front.iter().flat_map(|n| {
                            let relations = relations.iter();
                            relations.flat_map(|r| voisins(db, *n, Direction::Both, r))
                        });
                        let suivants: Vec<NodeId> = suivants.map(|(n, _)| n).collect();
                        front = suivants.into_iter().filter(|n| vus.insert(*n)).collect();
                    }
                    vus
                };
                let mut entre: HashSet<NodeId> = &autour(de) & &autour(vers);
                entre.extend([de, vers]);
                let entre: BTreeMap<&String, NodeId> = entre
                    .into_iter()
                    .filter_map(|n| Some((*chemins.get(&n)?, n)))
                    .collect();
                let mut liens: BTreeSet<(&String, &str, &String)> = BTreeSet::new();
                for (chemin, noeud) in &entre {
                    for relation in &relations {
                        let suivants =
                            voisins(db, *noeud, Direction::Outgoing, relation).into_iter();
                        let suivants = suivants.filter_map(|(n, _)| chemins.get(&n).copied());
                        let suivants = suivants.filter(|c| entre.contains_key(c));
                        liens.extend(suivants.map(|c| (*chemin, *relation, c)));
                    }
                }
                let noeuds = entre.keys().map(|chemin| BridgeRawNode {
                    path: chemin.to_string(),
                    node_type: "File".to_string(),
                });
                let liens = liens.into_iter().map(|(de, relation, vers)| BridgeRawEdge {
                    from_path: de.clone(),
                    to_path: vers.clone(),
                    rel_type: relation.to_string(),
                });
                Ok((noeuds.collect(), liens.collect()))
            },
        )
        .await
    }
}
