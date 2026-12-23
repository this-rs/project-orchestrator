//! What a decision affects, on obrain, and the decisions that concern an entity. The methods belong to
//! `DecisionStore` (`decision.rs`), which delegates here. Reference: `src/neo4j/decision.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! `(:Decision)-[:AFFECTS {impact_description, created_at}]->(entity)`. What a decision can affect, and
//! how it is named: `entites.rs`. The edges are read from the engine, nothing of them is kept in memory.
//!
//! # Rules
//!
//! - **One edge per pair**, written whole ([`trace::tracer`]), with the description and the date of the
//!   last call.
//! - **What is not there fails**: an end of the link to draw, or the link to remove. The caller asserts
//!   something of the graph.
//! - **Nothing partial.** What opening could not read, on the way to an answer, refuses it by name.
//!
//! # The decisions of an entity
//!
//! Those that affect it; for a task, those it recorded; for a file, those of the tasks that name it
//! among their files (`TaskNode::affected_files`). A task names a file by its path, or by the end of its
//! path: the file is then one of its project.

use std::collections::{BTreeSet, HashSet};
use std::str::FromStr;

use anyhow::{anyhow, bail, Result};
use chrono::Utc;
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::{plus_recente, Attaches, EntreeDecision, IndexDecisions};
use crate::neo4j::models::{AffectsRelation, DecisionNode};
use crate::notes::EntityType;
use crate::obrain::entites::{admettre, entite_du_noeud, noeuds_de, nom_du_noeud};
use crate::obrain::vues::{aretes_de_type, texte, voisins};
use crate::obrain::{trace, Ecriture, Etat, ObrainGraphStore};

pub(in crate::obrain) const AFFECTE: &str = "AFFECTS";

/// The kind of an entity, by its label or by its snake case.
fn genre_dit(methode: &str, genre: &str) -> Result<EntityType> {
    let lu = EntityType::from_str(genre);
    lu.map_err(|e| {
        let genre = genre.escape_debug();
        anyhow!("{methode}: invalid entity_type '{genre}': {e}")
    })
}

/// What a decision affects, by kind then identifier. `Err` for an entity that no domain serves.
pub(in crate::obrain) fn effets(
    db: &ObrainDB,
    etat: &Etat,
    decision: NodeId,
) -> Result<Vec<AffectsRelation>> {
    let description = PropertyKey::new("impact_description");
    let mut effets = Vec::new();
    for (noeud, arete) in voisins(db, decision, Direction::Outgoing, AFFECTE) {
        let Some((genre, id)) = entite_du_noeud(db, etat, noeud) else {
            bail!(
                "la décision {decision:?} affecte {noeud:?}, qu'aucun domaine ne sert (quarantaine, \
                 ou domaine non porté) : la liste serait partielle, elle est refusée"
            );
        };
        let description = db.store().get_edge_property(arete, &description);
        let description = description.and_then(|d| d.as_str().map(str::to_string));
        effets.push(AffectsRelation {
            entity_type: genre.neo4j_label().to_string(),
            entity_id: id,
            entity_name: nom_du_noeud(db, noeud),
            impact_description: description.filter(|d| !d.is_empty()),
        });
    }
    effets.sort_by(|a, b| {
        let cle = |e: &AffectsRelation| (e.entity_type.clone(), e.entity_id.clone());
        cle(a).cmp(&cle(b))
    });
    Ok(effets)
}

impl IndexDecisions {
    /// The decision that a node is; `Err` for one that opening could not read.
    fn entree_du_noeud(&self, db: &ObrainDB, noeud: NodeId) -> Result<&EntreeDecision> {
        let id = texte(db, noeud, "id").and_then(|id| id.parse::<Uuid>().ok());
        let e = id.and_then(|id| self.par_id.get(&id));
        e.filter(|e| e.noeud == noeud).ok_or_else(|| {
            anyhow!(
                "le nœud Decision {noeud:?} est en quarantaine (illisible à l'ouverture) : la \
                 réponse serait partielle, elle est refusée"
            )
        })
    }

    /// The decisions that affect a node, among those that opening could read: for what is counted, not
    /// listed.
    pub(in crate::obrain) fn lisibles(&self, db: &ObrainDB, noeud: NodeId) -> Vec<&DecisionNode> {
        let decisions = voisins(db, noeud, Direction::Incoming, AFFECTE).into_iter();
        let lisible = |(decision, _)| self.entree_du_noeud(db, decision).ok();
        decisions.filter_map(lisible).map(|e| &e.decision).collect()
    }

    /// The decisions that affect one of these nodes, each once.
    fn qui_affectent(&self, db: &ObrainDB, noeuds: &[NodeId]) -> Result<Vec<&EntreeDecision>> {
        let aretes = noeuds
            .iter()
            .flat_map(|n| aretes_de_type(db, *n, Direction::Incoming, AFFECTE));
        let decisions: BTreeSet<NodeId> = aretes.map(|(decision, _)| decision).collect();
        let entree = |noeud| self.entree_du_noeud(db, noeud);
        decisions.into_iter().map(entree).collect()
    }
}

/// The tasks that name this file among theirs (module doc).
fn taches_qui_nomment(etat: &Etat, chemin: &str) -> HashSet<Uuid> {
    let finit_par = |chemin: &str, fin: &str| {
        let reste = chemin.strip_suffix(fin);
        reste.is_some_and(|reste| reste.ends_with('/'))
    };
    let entier = chemin.starts_with('/');
    let nomme = |tache: Uuid, dit: &str| {
        if dit == chemin || !entier && finit_par(dit, chemin) {
            return true;
        }
        if !entier || dit.starts_with('/') || !finit_par(chemin, dit) {
            return false;
        }
        let projets = Attaches::projets_de_la_tache(etat, tache);
        let projets: Vec<Uuid> = projets.into_iter().collect();
        etat.code.est_d_un_de(&projets, chemin)
    };
    let taches = etat.taches.par_nom_de_fichier(chemin);
    taches
        .filter(|t| t.affected_files.iter().any(|dit| nomme(t.id, dit)))
        .map(|t| t.id)
        .collect()
}

impl ObrainGraphStore {
    /// The node of a decision, and the projects whose files it names first.
    fn decision_et_projets(etat: &Etat, id: Uuid) -> Option<(NodeId, Vec<Uuid>)> {
        let e = etat.decisions.par_id.get(&id)?;
        Some((
            e.noeud,
            e.attaches.tous_les_projets(etat).into_iter().collect(),
        ))
    }

    pub(super) async fn affecter(
        &self,
        decision: Uuid,
        genre: &str,
        id: &str,
        description: Option<&str>,
    ) -> Result<()> {
        const M: &str = "add_decision_affects";
        let genre = genre_dit(M, genre)?;
        admettre("DecisionStore::add_decision_affects", &genre, id)?;
        let id = id.to_string();
        let description = description.unwrap_or_default().to_string();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            Self::refuser_si_reserve(w, decision, M)?;
            let bouts = {
                let etat = w.index()?;
                let depart = Self::decision_et_projets(&etat, decision);
                depart
                    .map(|(noeud, projets)| {
                        Ok::<_, anyhow::Error>((
                            noeud,
                            noeuds_de(w.db, &etat, &genre, &id, &projets)?,
                        ))
                    })
                    .transpose()?
            };
            let Some((noeud, cibles)) = bouts.filter(|(_, cibles)| !cibles.is_empty()) else {
                bail!(
                    "{M}: no matching {} found for {id} (the decision {decision} or the target \
                     entity does not exist in the graph)",
                    genre.neo4j_label()
                );
            };
            let tenues = voisins(w.db, noeud, Direction::Outgoing, AFFECTE);
            for (cible, _) in cibles {
                let tenue = tenues.iter().find(|(n, _)| *n == cible).map(|(_, a)| *a);
                let proprietes = vec![
                    ("impact_description", Value::from(description.clone())),
                    ("created_at", Value::from(Utc::now().to_rfc3339())),
                ];
                trace::tracer(w, noeud, cible, AFFECTE, tenue, proprietes)?;
            }
            Ok(())
        })
        .await
    }

    pub(super) async fn ne_plus_affecter(
        &self,
        decision: Uuid,
        genre: &str,
        id: &str,
    ) -> Result<()> {
        const M: &str = "remove_decision_affects";
        let genre = genre_dit(M, genre)?;
        admettre("DecisionStore::remove_decision_affects", &genre, id)?;
        let id = id.to_string();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            Self::refuser_si_reserve(w, decision, M)?;
            let aretes: Vec<EdgeId> = {
                let etat = w.index()?;
                let noeud = etat.decisions.noeud_de(decision);
                let vises = noeuds_de(w.db, &etat, &genre, &id, &[])?;
                let vises: HashSet<NodeId> = vises.into_iter().map(|(n, _)| n).collect();
                let aretes = noeud
                    .into_iter()
                    .flat_map(|n| aretes_de_type(w.db, n, Direction::Outgoing, AFFECTE));
                let aretes = aretes.filter(|(cible, _)| vises.contains(cible));
                aretes.map(|(_, arete)| arete).collect()
            };
            if aretes.is_empty() {
                bail!(
                    "{M}: no AFFECTS edge from decision {decision} to {} {id}",
                    genre.neo4j_label()
                );
            }
            for arete in aretes {
                w.etape()?;
                super::super::note::supprimer_arete(w, arete, M)?;
            }
            Ok(())
        })
        .await
    }

    /// `Err` for a decision that opening could not read.
    pub(super) async fn effets_de_la_decision(&self, id: Uuid) -> Result<Vec<AffectsRelation>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            if etat.decisions.est_reservee(id) {
                bail!("la décision {id} est en quarantaine (illisible à l'ouverture)");
            }
            let noeud = etat.decisions.noeud_de(id);
            noeud.map_or_else(|| Ok(vec![]), |noeud| effets(db, etat, noeud))
        })
        .await
    }

    /// The decisions of this status that affect an entity, the latest first.
    pub(super) async fn decisions_qui_affectent(
        &self,
        genre: &str,
        id: &str,
        statut: Option<&str>,
    ) -> Result<Vec<DecisionNode>> {
        const M: &str = "get_decisions_affecting";
        let genre = genre_dit(M, genre)?;
        admettre("DecisionStore::get_decisions_affecting", &genre, id)?;
        let id = id.to_string();
        let statut = statut.unwrap_or("accepted").to_string();
        self.lire_le_graphe_indexe(move |db, etat| {
            let noeuds = noeuds_de(db, etat, &genre, &id, &[])?;
            let noeuds: Vec<NodeId> = noeuds.into_iter().map(|(n, _)| n).collect();
            let mut decisions = etat.decisions.qui_affectent(db, &noeuds)?;
            decisions.retain(|e| e.statut.as_ref() == Some(&statut));
            decisions.sort_by(|a, b| plus_recente(a, b));
            Ok(decisions.into_iter().map(|e| e.decision.clone()).collect())
        })
        .await
    }

    /// The decisions that concern an entity (module doc), the latest first.
    pub(super) async fn decisions_de_l_entite(
        &self,
        genre: &str,
        id: &str,
        limite: u32,
    ) -> Result<Vec<DecisionNode>> {
        const M: &str = "get_decisions_for_entity";
        let genre = genre_dit(M, genre)?;
        admettre("DecisionStore::get_decisions_for_entity", &genre, id)?;
        let id = id.to_string();
        self.lire_le_graphe_indexe(move |db, etat| {
            let noeuds = noeuds_de(db, etat, &genre, &id, &[])?;
            let noeuds: Vec<NodeId> = noeuds.into_iter().map(|(n, _)| n).collect();
            let mut decisions = etat.decisions.qui_affectent(db, &noeuds)?;
            let taches = match (&genre, id.parse()) {
                (EntityType::Task, Ok(tache)) => HashSet::from([tache]),
                (EntityType::File, _) => taches_qui_nomment(etat, &id),
                _ => HashSet::new(),
            };
            decisions.extend(etat.decisions.entrees_des_taches(&taches)?);
            decisions.sort_by(|a, b| plus_recente(a, b));
            decisions.dedup_by_key(|e| e.decision.id);
            decisions.truncate(limite as usize);
            Ok(decisions.into_iter().map(|e| e.decision.clone()).collect())
        })
        .await
    }
}
