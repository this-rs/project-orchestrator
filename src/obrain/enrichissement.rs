//! What the graph of a plan says of each of its tasks, on obrain: its steps, the notes linked to
//! it, the decisions taken in it, the sessions started for it and the files they discussed.
//!
//! The two methods belong to `PlanStore` (`plan.rs`), which delegates here. Reference:
//! `src/neo4j/plan.rs`.
//!
//! - An identifier that names no task counts nothing: no entry in the counts, an empty one in the
//!   details, as the reference.
//! - **Nothing partial.** A task with a step, a decision, a note or a session that opening could
//!   not read refuses, by name.
//! - Order: the steps by `order, id`, the files by mentions then path, as the reference; the sessions,
//!   for which it states none, by `created_at, id`.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use obrain_common::types::NodeId;
use uuid::Uuid;

use super::discussions::fichiers_discutes;
use super::{step, Etat, ObrainGraphStore};
use crate::neo4j::models::StepStatus;
use crate::neo4j::plan::{
    StepSummary, TaskEnrichmentCounts, TaskEnrichmentData, TaskSessionSummary,
};

/// The tasks among these identifiers that the base holds, with the way each was asked for.
fn connues<'a>(etat: &Etat, ids: &'a [String]) -> Result<HashMap<Uuid, &'a String>> {
    let mut connues = HashMap::new();
    for brut in ids {
        let Some(id) = brut
            .parse::<Uuid>()
            .ok()
            .filter(|id| id.to_string() == *brut)
        else {
            continue;
        };
        if etat.taches.tache(id)?.is_some() {
            etat.taches.complet(id)?;
            connues.insert(id, brut);
        }
    }
    Ok(connues)
}

fn compter(
    etat: &Etat,
    connues: &HashMap<Uuid, &String>,
    methode: &'static str,
) -> Result<HashMap<String, TaskEnrichmentCounts>> {
    let ids: HashSet<Uuid> = connues.keys().copied().collect();
    let decisions = etat.decisions.compter_par_tache(&ids)?;
    let mut comptes = HashMap::new();
    for (id, brut) in connues {
        let Some(e) = etat.taches.taches.get(id) else {
            continue;
        };
        let etapes = step::etapes_triees(&etat.taches, *id);
        let faites = etapes.iter().filter(|s| s.status == StepStatus::Completed);
        comptes.insert(
            brut.to_string(),
            TaskEnrichmentCounts {
                step_count: etapes.len(),
                completed_step_count: faites.count(),
                note_count: etat.notes.liees_une_fois(e.noeud, methode)?.len(),
                decision_count: decisions.get(id).copied().unwrap_or(0),
            },
        );
    }
    Ok(comptes)
}

impl ObrainGraphStore {
    pub(super) fn comptes_des_taches(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, TaskEnrichmentCounts>> {
        self.lire(|_, etat| {
            let connues = connues(etat, ids)?;
            compter(etat, &connues, "PlanStore::get_task_enrichment_counts")
        })
    }

    pub(super) async fn details_des_taches(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, TaskEnrichmentData>> {
        const M: &str = "PlanStore::get_task_enrichment_data";
        let ids = ids.to_vec();
        self.lire_le_graphe_indexe(move |db, etat| {
            let connues = connues(etat, &ids)?;
            let mut comptes = compter(etat, &connues, M)?;
            let mut details: HashMap<String, TaskEnrichmentData> = ids
                .iter()
                .map(|id| (id.clone(), TaskEnrichmentData::default()))
                .collect();
            let mut sessions = etat
                .chat
                .lancees_pour(&connues.keys().copied().collect::<HashSet<Uuid>>())?;
            for (id, brut) in connues {
                let Some(detail) = details.get_mut(brut) else {
                    continue;
                };
                detail.counts = comptes.remove(brut).unwrap_or_default();
                let etapes = step::etapes_triees(&etat.taches, id).into_iter();
                detail.steps = etapes
                    .map(|s| StepSummary {
                        id: s.id.to_string(),
                        order: s.order,
                        description: s.description,
                        status: step::nom_statut(&s.status).to_string(),
                        verification: s.verification,
                    })
                    .collect();
                let lancees = sessions.remove(&id).unwrap_or_default();
                let noeuds: Vec<NodeId> = lancees.iter().map(|l| l.noeud).collect();
                detail.discussed_files = fichiers_discutes(db, etat, &noeuds)?;
                let resumer = |l: crate::obrain::chat::Lancee<'_>| TaskSessionSummary {
                    session_id: l.session.id.to_string(),
                    title: l.session.title.clone(),
                    child_count: l.enfants,
                };
                detail.sessions = lancees.into_iter().map(resumer).collect();
            }
            Ok(details)
        })
        .await
    }
}
