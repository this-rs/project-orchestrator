//! The processes of the code, on obrain: the chains of calls that the analysis follows from where they
//! start. The methods belong to `AnalyticsStore` and to `CodeStore` (`analytics.rs`, `code.rs`), which
//! delegate here. Reference: `src/neo4j/code.rs`; how they are found: `src/graph/process.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! `(:Process {id, label, process_type, step_count, entry_point_id, terminal_id, communities,
//! project_id})-[:STEP_IN_PROCESS {step}]->(:Function)`
//!
//! # Rules
//!
//! - **An analysis deletes those of the one before**, then writes its own: what a stop left out, the next
//!   one writes.
//! - **Whole or absent**: `id` is written last, and removed first. Opening deletes a process without it.
//! - A step goes with its function; the others keep their places.
//!
//! # Differences with the Neo4j adapter
//!
//! - A process of a project that is not there is refused; Neo4j creates it outside any project.
//! - Of a base written elsewhere, two processes of one identifier are both listed, and both deleted.

use std::collections::{BTreeSet, HashMap};

use anyhow::{bail, Result};
use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use serde_json::json;
use uuid::Uuid;

use super::analyse::PAR_SECTION;
use super::lectures::Lu;
use super::symboles::{Genre, Regard};
use crate::neo4j::models::ProcessNode;
use crate::neo4j::Missing;
use crate::obrain::entites::etiquette;
use crate::obrain::task::{detacher, ecritures, supprimer_a_l_ouverture};
use crate::obrain::vues::{aretes_de_type, degre, texte, voisins};
use crate::obrain::{etiquettes, trace, Ecriture, ObrainGraphStore, RapportOuverture};

pub(super) const PROCESSUS: &str = "Process";
const ETAPE: &str = "STEP_IN_PROCESS";
/// What makes a node a process: see the module header.
const ID: &str = "id";
/// How many processes a section deletes.
const PAR_SUPPRESSION: usize = 100;

/// The processes of the base, rebuilt at open: a project has 75 of them at most.
#[derive(Default)]
pub(super) struct IndexProcessus {
    par_id: HashMap<String, NodeId>,
    par_projet: HashMap<Uuid, BTreeSet<NodeId>>,
}

impl IndexProcessus {
    fn inscrire(&mut self, id: String, projet: Option<Uuid>, noeud: NodeId) {
        self.par_id.entry(id).or_insert(noeud);
        if let Some(projet) = projet {
            self.par_projet.entry(projet).or_default().insert(noeud);
        }
    }

    /// These are no longer in the base.
    pub(super) fn oublier(&mut self, noeuds: &[NodeId]) {
        self.par_id.retain(|_, noeud| !noeuds.contains(noeud));
        for siens in self.par_projet.values_mut() {
            siens.retain(|noeud| !noeuds.contains(noeud));
        }
    }

    pub(super) fn noeud_de(&self, id: &str) -> Option<NodeId> {
        self.par_id.get(id).copied()
    }

    fn du_projet(&self, projet: Uuid) -> Vec<NodeId> {
        let siens = self.par_projet.get(&projet);
        siens.into_iter().flatten().copied().collect()
    }

    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Self {
        let mut index = Self::default();
        for noeud in etiquettes::noeuds(db, PROCESSUS) {
            let Some(id) = texte(db, noeud, ID) else {
                supprimer_a_l_ouverture(db, noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            };
            trace::achever(db, noeud, rapport);
            let projet = texte(db, noeud, "project_id").and_then(|p| p.parse().ok());
            index.inscrire(id, projet, noeud);
        }
        index
    }
}

/// All the properties of a process, but its identifier.
fn proprietes(p: &ProcessNode) -> Vec<(&'static str, Value)> {
    let communautes = p.communities.iter().map(|c| Value::from(i64::from(*c)));
    let projet = p.project_id.map(|id| id.to_string());
    vec![
        ("label", Value::from(p.label.clone())),
        ("process_type", Value::from(p.process_type.clone())),
        ("step_count", Value::from(i64::from(p.step_count))),
        ("entry_point_id", Value::from(p.entry_point_id.clone())),
        ("terminal_id", Value::from(p.terminal_id.clone())),
        (
            "communities",
            Value::List(communautes.collect::<Vec<_>>().into()),
        ),
        ("project_id", Value::from(projet.unwrap_or_default())),
    ]
}

/// The place of a step in its process.
fn place(db: &ObrainDB, etape: obrain_common::types::EdgeId) -> Option<i64> {
    let place = db
        .store()
        .get_edge_property(etape, &PropertyKey::new("step"));
    place?.as_int64()
}

/// What a process says of itself, to which `suite` adds its steps.
fn montrer(lu: &Lu, suite: (&str, serde_json::Value)) -> serde_json::Value {
    let texte = |cle| lu.texte(cle).unwrap_or_default();
    let mut dit = json!({
        "id": texte(ID),
        "label": texte("label"),
        "process_type": texte("process_type"),
        "entry_point": texte("entry_point_id"),
        "terminal": texte("terminal_id"),
    });
    dit[suite.0] = suite.1;
    dit
}

impl ObrainGraphStore {
    pub(in crate::obrain) async fn ecrire_les_processus(
        &self,
        processus: &[ProcessNode],
    ) -> Result<()> {
        for section in processus.chunks(PAR_SECTION) {
            let section = section.to_vec();
            self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
                let mut connus: HashMap<String, NodeId> = {
                    let etat = w.index()?;
                    let projets = section.iter().filter_map(|p| p.project_id);
                    for projet in projets.collect::<BTreeSet<_>>() {
                        if !etat.projets.contient(projet) {
                            bail!(Missing::new("Project", projet));
                        }
                    }
                    let connu = |p: &ProcessNode| {
                        let noeud = etat.code.processus.par_id.get(&p.id)?;
                        Some((p.id.clone(), *noeud))
                    };
                    section.iter().filter_map(connu).collect()
                };
                let anciens: Vec<NodeId> = connus.values().copied().collect();
                w.verifier_vivants(&anciens, "écriture des processus")?;
                ecritures(w, |w| {
                    for p in &section {
                        w.etape()?;
                        let noeud = match connus.get(&p.id) {
                            Some(noeud) => {
                                w.db.remove_node_property(*noeud, ID);
                                *noeud
                            }
                            None => etiquettes::nouveau(w, PROCESSUS),
                        };
                        let siennes = proprietes(p).into_iter();
                        for (cle, valeur) in siennes.chain([(ID, Value::from(p.id.clone()))]) {
                            w.etape()?;
                            w.poser(noeud, cle, valeur);
                        }
                        connus.insert(p.id.clone(), noeud);
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let index = &mut w.index_mut()?.code.processus;
                index.oublier(&anciens);
                for p in section {
                    let noeud = connus[&p.id];
                    index.inscrire(p.id, p.project_id, noeud);
                }
                Ok(())
            })
            .await?;
        }
        Ok(())
    }

    /// Gives these processes these steps: the identifier of each, that of the function, its place. A
    /// process or a function that is not there gives none.
    pub(in crate::obrain) async fn ecrire_les_etapes(
        &self,
        etapes: &[(String, String, u32)],
    ) -> Result<()> {
        for section in etapes.chunks(PAR_SECTION) {
            let section = section.to_vec();
            self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
                let etapes: Vec<(NodeId, NodeId, u32)> = {
                    let etat = w.index()?;
                    let mut regard = Regard::sur(w.db, &etat);
                    let mut noeuds = |(processus, fonction, place): &(String, String, u32)| {
                        let de = etat.code.processus.par_id.get(processus)?;
                        let mut fichiers = etat.code.fichiers_possibles(fonction).into_iter();
                        let vers = fichiers
                            .find_map(|f| regard.contenu(f).de_cet_id(Genre::Fonction, fonction))?;
                        Some((*de, vers, *place))
                    };
                    section.iter().filter_map(&mut noeuds).collect()
                };
                for (processus, fonction, place) in etapes {
                    let tenues = aretes_de_type(w.db, processus, Direction::Outgoing, ETAPE);
                    let tenue = tenues.into_iter().find(|(vers, _)| *vers == fonction);
                    let place = vec![("step", Value::from(i64::from(place)))];
                    let tenue = tenue.map(|(_, arete)| arete);
                    trace::tracer(w, processus, fonction, ETAPE, tenue, place)?;
                }
                Ok(())
            })
            .await?;
        }
        Ok(())
    }

    pub(in crate::obrain) async fn supprimer_les_processus(&self, projet: Uuid) -> Result<u64> {
        let mut supprimes = 0;
        loop {
            let partis = self
                .ecrire_le_code(move |w: &mut Ecriture<'_>| {
                    let mut noeuds = w.index()?.code.processus.du_projet(projet);
                    noeuds.truncate(PAR_SUPPRESSION);
                    w.verifier_vivants(&noeuds, "suppression des processus")?;
                    ecritures(w, |w| {
                        for noeud in &noeuds {
                            w.etape()?;
                            w.db.remove_node_property(*noeud, ID);
                            detacher(w, *noeud)?;
                        }
                        Ok(())
                    })?;
                    w.rendre_durable()?;
                    w.index_mut()?.code.processus.oublier(&noeuds);
                    Ok(noeuds.len())
                })
                .await?;
            supprimes += partis as u64;
            if partis < PAR_SUPPRESSION {
                return Ok(supprimes);
            }
        }
    }

    /// The processes of a project, the longest first, then the greatest identifier.
    pub(super) async fn processus_du_projet(&self, projet: Uuid) -> Result<Vec<serde_json::Value>> {
        self.lire_le_graphe(
            move |etat| Ok(etat.code.processus.du_projet(projet)),
            |db, noeuds| {
                let decrire = |noeud| {
                    let (lu, etapes) = (
                        Lu::de(db, noeud),
                        degre(db, noeud, Direction::Outgoing, ETAPE),
                    );
                    let cle = (etapes, lu.texte(ID));
                    (cle, montrer(&lu, ("step_count", json!(etapes))))
                };
                let mut processus: Vec<_> = noeuds.into_iter().map(decrire).collect();
                processus.sort_by(|a, b| b.0.cmp(&a.0));
                Ok(processus.into_iter().map(|(_, dit)| dit).collect())
            },
        )
        .await
    }

    /// A process with its steps, in their order.
    pub(super) async fn detail_du_processus(&self, id: &str) -> Result<Option<serde_json::Value>> {
        let id = id.to_string();
        self.lire_le_graphe(
            move |etat| Ok(etat.code.processus.par_id.get(&id).copied()),
            |db, noeud| {
                let Some(noeud) = noeud else {
                    return Ok(None);
                };
                let etapes = voisins(db, noeud, Direction::Outgoing, ETAPE).into_iter();
                // An old base has steps that lead to a file: a process goes through functions.
                let est_fonction = |n| etiquette(db, n).as_deref() == Some("Function");
                let etapes = etapes.filter(|(n, _)| est_fonction(*n));
                let etapes = etapes.map(|(fonction, etape)| {
                    let (lu, place) = (Lu::de(db, fonction), place(db, etape));
                    let id = lu.texte(ID);
                    let dite = json!({
                        "function_id": id,
                        "name": lu.texte("name"),
                        "file_path": lu.texte("file_path"),
                        "order": place,
                    });
                    ((place, id), dite)
                });
                let mut etapes: Vec<_> = etapes.collect();
                etapes.sort_by(|a, b| a.0.cmp(&b.0));
                let etapes: Vec<_> = etapes.into_iter().map(|(_, dite)| dite).collect();
                Ok(Some(montrer(&Lu::de(db, noeud), ("steps", json!(etapes)))))
            },
        )
        .await
    }
}
