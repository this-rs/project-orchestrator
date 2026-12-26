//! The reasoning effort of a conversation, and what each of its turns ran at, on obrain. The methods
//! belong to `ChatStore` (`chat.rs`), which delegates here. Reference: `src/neo4j/chat.rs`.
//!
//! # Layout
//!
//! - On the session: `effort`, what the person chose, and `effort_applied`, what the engine confirmed;
//!   `""` for none.
//! - On the stored `result` event of a turn: `turn_effort`, `turn_effort_source`, `turn_model`,
//!   `turn_tool_calls`, `turn_stalled`. This much is the layout of Neo4j.
//! - On the session again, [`TOURS`]: how many turns its events recorded, by effort, source and model.
//!
//! # Rules
//!
//! - **A turn is recorded whole or not at all**, and so is what replaces its record: all that is about to be
//!   written goes first on the session, in one property ([`EN_COURS`]), and opening finishes what a stop cut
//!   after it.
//! - **The report reads no event**: it adds up what the sessions say.
//! - A session that opening could not read refuses the report by name, instead of leaving it short.
//!
//! # Difference with the Neo4j adapter
//!
//! `delete_chat_session` takes the events of the conversation along (Neo4j leaves them): the turns
//! that they recorded leave the report.

use std::collections::BTreeMap;

use anyhow::{anyhow, Result};
use chrono::Utc;
use obrain_common::types::{NodeId, Value};
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::evenements::{places_pour_ecrire, Genre};
use super::{lecteur, poser, IndexChat};
use crate::chat::effort::{EffortStallRow, TurnEffort};
use crate::obrain::protocol::Lecteur;
use crate::obrain::task::ecritures;
use crate::obrain::{Ecriture, ObrainGraphStore};

const EFFORT: &str = "turn_effort";
const SOURCE: &str = "turn_effort_source";
const MODELE: &str = "turn_model";
const OUTILS: &str = "turn_tool_calls";
const CALE: &str = "turn_stalled";
pub(super) const TOURS: &str = "_tours";
const EN_COURS: &str = "_tour_en_cours";

fn proprietes(tour: &TurnEffort) -> Vec<(&'static str, Value)> {
    vec![
        (EFFORT, Value::from(tour.effort.clone())),
        (SOURCE, Value::from(tour.source.clone())),
        (MODELE, Value::from(tour.model.clone())),
        (OUTILS, Value::from(tour.tool_calls)),
        (CALE, Value::from(tour.stalled)),
    ]
}

/// What a stored event says of its turn; `None` when nothing was recorded there.
pub(super) fn lire_tour(get: Lecteur) -> Result<Option<TurnEffort>> {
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

/// An effort, its source and the model.
type Cle = (String, String, String);

/// How many turns, how many called no tool, how many stalled.
type Compte = [i64; 3];

/// The turns that the events of a session recorded.
#[derive(Default, Clone)]
pub(super) struct Tours(BTreeMap<Cle, Compte>);

impl Tours {
    pub(super) fn ajouter(&mut self, tour: &TurnEffort) {
        self.compter(tour, 1);
    }

    fn retirer(&mut self, tour: &TurnEffort) {
        self.compter(tour, -1);
    }

    fn compter(&mut self, tour: &TurnEffort, n: i64) {
        let cle = (tour.effort.clone(), tour.source.clone(), tour.model.clone());
        let sans_outil = i64::from(tour.tool_calls == 0);
        self.reunir(cle, [n, n * sans_outil, n * i64::from(tour.stalled)]);
    }

    fn reunir(&mut self, cle: Cle, autre: Compte) {
        let compte = self.0.entry(cle.clone()).or_default();
        for (ici, la) in compte.iter_mut().zip(autre) {
            *ici += la;
        }
        if compte[0] == 0 {
            self.0.remove(&cle);
        }
    }

    fn ecrits(&self) -> Result<Value> {
        let lignes: Vec<_> = self.0.iter().collect();
        Ok(Value::from(serde_json::to_string(&lignes)?))
    }
}

/// The counts that a session holds; `None` when they do not read.
pub(super) fn lire_les_tours(get: Lecteur) -> Option<Tours> {
    let Some(ecrits) = get(TOURS) else {
        // A record that was cut and that opening could not finish.
        return get(EN_COURS).is_none().then(Tours::default);
    };
    let lignes: Vec<(Cle, Compte)> = serde_json::from_str(ecrits.as_str()?).ok()?;
    Some(Tours(lignes.into_iter().collect()))
}

/// The record of a turn that is being written: the events, what each will say, what the session will count.
type EnCours = (Vec<u64>, (String, String, String, i64, bool), String);

/// At open: finishes the record that a stop cut. Whether there was one.
pub(super) fn achever(db: &ObrainDB, session: NodeId, get: Lecteur) -> bool {
    let coupe = get(EN_COURS).and_then(|v| serde_json::from_str::<EnCours>(v.as_str()?).ok());
    let Some((evenements, (effort, source, model, tool_calls, stalled), tours)) = coupe else {
        return false;
    };
    let tour = TurnEffort {
        effort,
        source,
        model,
        tool_calls,
        stalled,
    };
    for evenement in evenements {
        for (cle, valeur) in proprietes(&tour) {
            // hors-poser: recovery at open, outside a write closure (no `Ecriture`); open flushes after
            db.set_node_property(NodeId(evenement), cle, valeur);
        }
    }
    // hors-poser: as above
    db.set_node_property(session, TOURS, Value::from(tours));
    db.remove_node_property(session, EN_COURS);
    true
}

impl IndexChat {
    fn tours_de(&self, session: Uuid) -> Result<Tours> {
        let siens = self.sessions.get(&session).and_then(|e| e.tours.clone());
        siens.ok_or_else(|| anyhow!("session {session} : le compte de ses tours est illisible"))
    }

    fn tenir_les_tours(&mut self, session: Uuid, tours: Tours) {
        if let Some(e) = self.sessions.get_mut(&session) {
            e.tours = Some(tours);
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
                let Some(porteur) = w.index()?.chat.noeud_de_session(session) else {
                    return Ok(());
                };
                let places = places_pour_ecrire(w, session)?.into_iter();
                let fins = places.filter(|p| p.seq == seq && p.genre == Genre::Fin);
                let fins: Vec<NodeId> = fins.map(|p| p.noeud).collect();
                if fins.is_empty() {
                    return Ok(());
                }
                let mut tours = w.index()?.chat.tours_de(session)?;
                for fin in &fins {
                    if let Some(avant) = lire_tour(&lecteur(w.db, *fin)?)? {
                        tours.retirer(&avant);
                    }
                    tours.ajouter(&tour);
                }
                let compte = tours.ecrits()?;
                let en_cours = serde_json::json!([
                    fins.iter().map(|fin| fin.0).collect::<Vec<_>>(),
                    [
                        tour.effort,
                        tour.source,
                        tour.model,
                        tour.tool_calls,
                        tour.stalled
                    ],
                    compte.as_str(),
                ]);
                ecritures(w, |w| {
                    w.etape()?;
                    w.poser(porteur, EN_COURS, Value::from(en_cours.to_string()));
                    for fin in fins {
                        poser(w, fin, proprietes(&tour))?;
                    }
                    w.etape()?;
                    w.poser(porteur, TOURS, compte);
                    w.etape()?;
                    w.db.remove_node_property(porteur, EN_COURS);
                    Ok(())
                })?;
                w.rendre_durable()?;
                w.index_mut()?.chat.tenir_les_tours(session, tours);
                Ok(())
            },
        )
        .await
    }

    /// What a session counts, when its events were written elsewhere.
    pub(super) async fn compter_les_tours(&self, session: Uuid, tours: Tours) -> Result<()> {
        if tours.0.is_empty() {
            return Ok(());
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(porteur) = w.index()?.chat.noeud_de_session(session) else {
                    return Ok(());
                };
                w.etape()?;
                w.poser(porteur, TOURS, tours.ecrits()?);
                w.rendre_durable()?;
                w.index_mut()?.chat.tenir_les_tours(session, tours);
                Ok(())
            },
        )
        .await
    }

    pub(super) fn tours_par_effort(&self) -> Result<Vec<EffortStallRow>> {
        self.lire(|_, etat| {
            let illisibles = etat.chat.sessions_en_quarantaine();
            anyhow::ensure!(
                illisibles == 0,
                "ChatStore::turn_effort_stalls : {illisibles} session(s) en quarantaine depuis \
                 l'ouverture, le compte serait partiel"
            );
            let mut tous = Tours::default();
            for session in etat.chat.sessions.keys() {
                for (cle, compte) in etat.chat.tours_de(*session)?.0 {
                    tous.reunir(cle, compte);
                }
            }
            let ligne = |(cle, compte): (Cle, Compte)| {
                let ((effort, source, model), [turns, turns_without_tools, stalled]) =
                    (cle, compte);
                EffortStallRow {
                    effort,
                    source,
                    model,
                    turns,
                    turns_without_tools,
                    stalled,
                }
            };
            Ok(tous.0.into_iter().map(ligne).collect())
        })
    }
}
