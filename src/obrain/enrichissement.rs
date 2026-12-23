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
//! - What links a session to the files it discussed is not ported yet: no session has any here, and
//!   a base written elsewhere where one does refuses.
//! - Order: the steps by `order, id`, as the reference; the sessions, for which it states none, by
//!   `created_at, id`.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use obrain_core::graph::Direction;
use uuid::Uuid;

use super::vues::aretes_de_type;
use super::{step, Etat, NonPorte, ObrainGraphStore};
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

    pub(super) fn details_des_taches(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, TaskEnrichmentData>> {
        const M: &str = "PlanStore::get_task_enrichment_data";
        self.lire(|db, etat| {
            let connues = connues(etat, ids)?;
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
                for lancee in sessions.remove(&id).unwrap_or_default() {
                    let session = lancee.session;
                    let discutes =
                        aretes_de_type(db, lancee.noeud, Direction::Outgoing, "DISCUSSED");
                    if !discutes.is_empty() {
                        return Err(anyhow::Error::new(NonPorte(M)).context(format!(
                            "la session {} de la tâche {id} a discuté des fichiers (DISCUSSED) : \
                             ces liens ne sont pas encore portés",
                            session.id
                        )));
                    }
                    detail.sessions.push(TaskSessionSummary {
                        session_id: session.id.to_string(),
                        title: session.title.clone(),
                        child_count: lancee.enfants,
                    });
                }
            }
            Ok(details)
        })
    }
}
