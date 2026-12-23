//! The reasoning effort of a conversation, and what each of its turns ran at, on obrain. The methods
//! belong to `ChatStore` (`chat.rs`), which delegates here. Reference: `src/neo4j/chat.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! - On the session: `effort`, what the person chose, and `effort_applied`, what the engine confirmed;
//!   `""` for none.
//! - On the stored `result` event of a turn: `turn_effort`, `turn_effort_source`, `turn_model`,
//!   `turn_tool_calls`, `turn_stalled`.
//!
//! # Rules
//!
//! - **A turn is recorded whole or not at all**, and so is what replaces its record: the five
//!   properties go first in one ([`MAJ`]), and opening finishes what a stop cut after it.
//! - **The report reads no event**: its counts are kept in memory, one per effort, source and model.
//! - A record that opening could not read refuses the report by name, instead of leaving it short.
//!
//! # Difference with the Neo4j adapter
//!
//! `delete_chat_session` takes the events of the conversation along (Neo4j leaves them): the turns
//! that they recorded leave the report.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};
use chrono::Utc;
use obrain_common::types::{NodeId, Value};
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::{poser, IndexChat};
use crate::chat::effort::{EffortStallRow, TurnEffort};
use crate::obrain::analytics::{achever_la_mise_a_jour, poser_par_marqueur, sans_marqueur, MAJ};
use crate::obrain::protocol::Lecteur;
use crate::obrain::task::ecritures;
use crate::obrain::{Ecriture, ObrainGraphStore};

const EFFORT: &str = "turn_effort";
const SOURCE: &str = "turn_effort_source";
const MODELE: &str = "turn_model";
const OUTILS: &str = "turn_tool_calls";
const CALE: &str = "turn_stalled";

/// At open: finishes the record that a stop cut. Whether there was one.
pub(super) fn achever(db: &ObrainDB, evenement: NodeId, get: Lecteur) -> bool {
    get(MAJ).is_some() && achever_la_mise_a_jour(db, evenement)
}

pub(super) fn a_un_tour(get: Lecteur) -> bool {
    get(EFFORT).is_some() || get(MAJ).is_some()
}

/// What a stored event says of its turn; `None` when nothing was recorded there.
pub(super) fn lire_tour(get: Lecteur) -> Result<Option<TurnEffort>> {
    sans_marqueur(get, "effort d'un tour", lire)
}

fn lire(get: Lecteur) -> Result<Option<TurnEffort>> {
    let texte = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let Some(effort) = texte(EFFORT) else {
        return Ok(None);
    };
    let manque = |cle: &str| anyhow!("effort d'un tour sans `{cle}`");
    Ok(Some(TurnEffort {
        effort,
        source: texte(SOURCE).ok_or_else(|| manque(SOURCE))?,
        model: texte(MODELE).ok_or_else(|| manque(MODELE))?,
        tool_calls: get(OUTILS)
            .and_then(|v| v.as_int64())
            .ok_or_else(|| manque(OUTILS))?,
        stalled: get(CALE)
            .and_then(|v| v.as_bool())
            .ok_or_else(|| manque(CALE))?,
    }))
}

/// The recorded turns, counted by effort, source and model.
#[derive(Default)]
pub(super) struct Tours {
    comptes: BTreeMap<(String, String, String), Compte>,
    /// How many records opening could not read.
    pub(super) illisibles: usize,
}

#[derive(Default)]
struct Compte {
    tours: i64,
    sans_outil: i64,
    cales: i64,
}

impl Tours {
    pub(super) fn ajouter(&mut self, tour: &TurnEffort) {
        self.compter(tour, 1);
    }

    pub(super) fn retirer(&mut self, tour: &TurnEffort) {
        self.compter(tour, -1);
    }

    fn compter(&mut self, tour: &TurnEffort, n: i64) {
        let cle = (tour.effort.clone(), tour.source.clone(), tour.model.clone());
        let compte = self.comptes.entry(cle.clone()).or_default();
        compte.tours += n;
        compte.sans_outil += n * i64::from(tour.tool_calls == 0);
        compte.cales += n * i64::from(tour.stalled);
        if compte.tours == 0 {
            self.comptes.remove(&cle);
        }
    }
}

impl IndexChat {
    /// The turns that the events of this session recorded leave the report.
    pub(super) fn oublier_les_tours(&mut self, session: Uuid) {
        let evenements = self.evenements.get(&session).into_iter().flatten();
        for tour in evenements.filter_map(|e| e.tour.as_ref()) {
            self.tours.retirer(tour);
        }
    }
}

impl ObrainGraphStore {
    pub(super) async fn choisir_l_effort(&self, id: Uuid, effort: Option<&str>) -> Result<bool> {
        let effort = effort.unwrap_or_default().to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(false);
                };
                let maintenant = Utc::now();
                let proprietes = vec![
                    ("effort", Value::from(effort.clone())),
                    ("updated_at", Value::from(maintenant.to_rfc3339())),
                ];
                poser(w, noeud, proprietes)?;
                w.rendre_durable()?;
                if let Some(e) = w.index_mut()?.chat.sessions.get_mut(&id) {
                    e.session.effort = Some(effort).filter(|e| !e.is_empty());
                    e.session.updated_at = maintenant;
                }
                Ok(true)
            },
        )
        .await
    }

    /// `updated_at` stays: nobody touched the session.
    pub(super) async fn noter_l_effort_applique(
        &self,
        id: Uuid,
        applique: Option<&str>,
    ) -> Result<()> {
        let applique = applique.unwrap_or_default().to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(());
                };
                let proprietes = vec![("effort_applied", Value::from(applique.clone()))];
                poser(w, noeud, proprietes)?;
                w.rendre_durable()?;
                if let Some(e) = w.index_mut()?.chat.sessions.get_mut(&id) {
                    e.session.effort_applied = Some(applique).filter(|e| !e.is_empty());
                }
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn noter_l_effort_du_tour(
        &self,
        session: Uuid,
        seq: i64,
        tour: &TurnEffort,
    ) -> Result<()> {
        let tour = tour.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let vises: Vec<NodeId> = {
                    let etat = w.index()?;
                    let siens = etat.chat.evenements.get(&session).into_iter().flatten();
                    let vises = siens.filter(|e| e.du_resultat(seq));
                    vises.map(|e| e.noeud).collect()
                };
                if vises.is_empty() {
                    return Ok(());
                }
                ecritures(w, |w| {
                    for noeud in vises {
                        let proprietes = vec![
                            (EFFORT, Value::from(tour.effort.clone())),
                            (SOURCE, Value::from(tour.source.clone())),
                            (MODELE, Value::from(tour.model.clone())),
                            (OUTILS, Value::from(tour.tool_calls)),
                            (CALE, Value::from(tour.stalled)),
                        ];
                        poser_par_marqueur(w, noeud, proprietes)?;
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                let IndexChat {
                    evenements, tours, ..
                } = &mut etat.chat;
                let siens = evenements.get_mut(&session).into_iter().flatten();
                for e in siens.filter(|e| e.du_resultat(seq)) {
                    if let Some(avant) = e.tour.replace(tour.clone()) {
                        tours.retirer(&avant);
                    }
                    tours.ajouter(&tour);
                }
                Ok(())
            },
        )
        .await
    }

    pub(super) fn tours_par_effort(&self) -> Result<Vec<EffortStallRow>> {
        self.lire(|_, etat| {
            let tours = &etat.chat.tours;
            if tours.illisibles > 0 {
                bail!(
                    "ChatStore::turn_effort_stalls : l'effort de {} tour(s) est illisible depuis \
                     l'ouverture (quarantaine), le compte serait partiel",
                    tours.illisibles
                );
            }
            let ligne =
                |((effort, source, model), compte): (&(String, String, String), &Compte)| {
                    EffortStallRow {
                        effort: effort.clone(),
                        source: source.clone(),
                        model: model.clone(),
                        turns: compte.tours,
                        turns_without_tools: compte.sans_outil,
                        stalled: compte.cales,
                    }
                };
            Ok(tours.comptes.iter().map(ligne).collect())
        })
    }
}
