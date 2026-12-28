//! The events of the conversations, on obrain. The methods belong to `ChatStore` (`chat.rs`), which
//! delegates here. Reference: `src/neo4j/chat.rs`.
//!
//! # They stay in the base
//!
//! Seven nodes out of ten are events (2.7 millions of them in production): neither the opening nor the
//! memory can hold them. A session leads to its own by its `HAS_EVENT` edges, as on Neo4j. The first time
//! that someone asks for the events of a session, their PLACES are read and kept: the number, the node, the
//! kind. What they say is read from the base each time.
//!
//! # Rules
//!
//! - **An event is there whole or not at all.** An empty node, the edge that leads to it, the draft marker,
//!   what it says, and the marker goes last. An event goes before its edge: one that says something is
//!   never left with nothing that leads to it.
//! - **Places are read under the writer lock.** No write is under way then: none is missed nor held twice,
//!   and a draft that is met there is what a stop left. It goes.
//! - An event that does not read refuses, by its name, the reading that needs it. The opening does not look
//!   for them; the copy of a Neo4j base does ([`ObrainGraphStore::reprendre_les_conversations`]).

use std::sync::RwLockReadGuard;

use obrain_common::types::PropertyKey;

use super::effort::{lire_tour, Tours};
use super::*;
use crate::chat::provenance::{
    decode_stored_provenance, AttributedChatEvent, RawProp, StoredProvenance, PROVENANCE_ACTOR_KEY,
    PROVENANCE_VISIBLE_TEXT_KEY,
};
use crate::obrain::vues::aretes_de_type;
use crate::obrain::{ferme_ou_indetermine, lire_l_etat, Etat, Interne};

pub(super) const A_EVENEMENT: &str = "HAS_EVENT";

/// The kinds that someone looks for. The others are read with what they say.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Genre {
    Question,
    Reponse,
    /// The end of a turn.
    Fin,
    /// What waits for a person, or tells them that it failed.
    Attente,
    Autre,
}

impl Genre {
    fn de(dit: &str) -> Self {
        match dit {
            "user_message" => Self::Question,
            "assistant_text" => Self::Reponse,
            "result" => Self::Fin,
            "permission_request"
            | "permission_decision"
            | "ask_user_question"
            | "session_error" => Self::Attente,
            _ => Self::Autre,
        }
    }
}

/// Where an event stands in its session.
#[derive(Clone, Copy, Debug)]
pub(super) struct Place {
    pub(super) seq: i64,
    pub(super) noeud: NodeId,
    pub(super) genre: Genre,
}

/// The places of the sessions that someone asked for, each in order.
#[derive(Default)]
pub(super) struct Places(HashMap<Uuid, Vec<Place>>);

impl Places {
    fn tenir(&mut self, session: Uuid, mut places: Vec<Place>) {
        places.sort_unstable_by_key(|p| (p.seq, p.noeud));
        self.0.insert(session, places);
    }

    /// New events: kept if the others are.
    fn ajouter(&mut self, session: Uuid, nouvelles: Vec<Place>) {
        if let Some(places) = self.0.get_mut(&session) {
            places.extend(nouvelles);
            places.sort_by_key(|p| (p.seq, p.noeud));
        }
    }

    pub(super) fn oublier(&mut self, session: Uuid) {
        self.0.remove(&session);
    }
}

/// The events of a session, with the edge that leads to each.
pub(super) fn evenements_de(db: &ObrainDB, session: NodeId) -> Vec<(NodeId, EdgeId)> {
    aretes_de_type(db, session, Direction::Outgoing, A_EVENEMENT)
}

/// What an event says; `None` when it went since its place was read.
fn dire(db: &ObrainDB, noeud: NodeId) -> Result<Option<ChatEventRecord>> {
    let Some(lu) = db.get_node(noeud) else {
        return Ok(None);
    };
    let lu = lire_evenement(&|cle: &str| {
        let valeur = lu.get_property(cle).filter(|v| !matches!(v, Value::Null));
        valeur.cloned()
    });
    lu.map(Some)
        .with_context(|| format!("événement {noeud:?} illisible"))
}

/// The place of an event; `None` when it is a draft, or no longer there.
fn place(db: &ObrainDB, noeud: NodeId) -> Result<Option<Place>> {
    let lire = |cle: &str| {
        let valeur = db.store().get_node_property(noeud, &PropertyKey::new(cle));
        valeur.filter(|v| !matches!(v, Value::Null))
    };
    let seq = lire("seq").and_then(|v| v.as_int64());
    let genre = lire("event_type").and_then(|v| v.as_str().map(Genre::de));
    if let (Some(seq), Some(genre), None) = (seq, genre, lire(BROUILLON)) {
        return Ok(Some(Place { seq, noeud, genre }));
    }
    match db.get_node(noeud) {
        Some(n) if n.get_property(BROUILLON).is_none() && !n.properties.is_empty() => {
            bail!("événement {noeud:?} illisible : sans `seq` ou sans `event_type`")
        }
        _ => Ok(None),
    }
}

/// The places of a session, read if nobody asked for them yet. The caller holds the writer lock, and no
/// lock of the indexes.
fn places<'i>(interne: &'i Interne, session: Uuid) -> Result<RwLockReadGuard<'i, Etat>> {
    let etat = lire_l_etat(interne)?;
    let porteur = match etat.chat.noeud_de_session(session) {
        Some(porteur) if !etat.chat.places.0.contains_key(&session) => porteur,
        _ => return Ok(etat),
    };
    drop(etat);
    let db = &interne.db;
    let mut lues = Vec::new();
    for (noeud, arete) in evenements_de(db, porteur) {
        match place(db, noeud)? {
            Some(place) => lues.push(place),
            // hors-poser: what a stop left goes; the next write makes it durable, or the next reading does it again
            None => supprimer_l_evenement(db, noeud, arete),
        }
    }
    let etat = interne.etat.write();
    let mut etat = etat.map_err(|_| anyhow!("verrou de l'état obrain empoisonné"))?;
    etat.chat.places.tenir(session, lues);
    drop(etat);
    lire_l_etat(interne)
}

pub(super) fn supprimer_l_evenement(db: &ObrainDB, noeud: NodeId, arete: EdgeId) {
    db.delete_node(noeud);
    db.delete_edge(arete);
}

impl IndexChat {
    fn places_de(&self, session: Uuid) -> &[Place] {
        self.places.0.get(&session).map_or(&[], Vec::as_slice)
    }
}

/// Inside a write: the places of a session, copied.
pub(super) fn places_pour_ecrire(w: &Ecriture<'_>, session: Uuid) -> Result<Vec<Place>> {
    let etat = places(w.interne, session)?;
    Ok(etat.chat.places_de(session).to_vec())
}

fn creer_l_evenement(
    w: &mut Ecriture<'_>,
    session: NodeId,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<NodeId> {
    let noeud = etiquettes::nouveau(w, EVENEMENT);
    w.etape()?;
    w.db.create_edge(session, noeud, A_EVENEMENT);
    remplir(w, noeud, proprietes)?;
    Ok(noeud)
}

impl ObrainGraphStore {
    /// Reads the events of a session: `choisir` takes what it wants of their places, `lire` reads that in
    /// the base, and holds nobody meanwhile.
    async fn sur_les_evenements<C, R>(
        &self,
        session: Uuid,
        choisir: impl FnOnce(&[Place]) -> C + Send + 'static,
        lire: impl FnOnce(&ObrainDB, C) -> Result<R> + Send + 'static,
    ) -> Result<R>
    where
        R: Send + 'static,
    {
        self.garde()?;
        let interne = self.interne.clone();
        let lecture = move || {
            let etat = lire_l_etat(&interne)?;
            let choisies = if etat.chat.places.0.contains_key(&session) {
                choisir(etat.chat.places_de(session))
            } else {
                drop(etat);
                let ecrivain = interne.ecrivain.lock();
                let _ecrivain =
                    ecrivain.map_err(|_| anyhow!("verrou d'écriture obrain empoisonné"))?;
                ferme_ou_indetermine(&interne)?;
                choisir(places(&interne, session)?.chat.places_de(session))
            };
            lire(&interne.db, choisies)
        };
        tokio::task::spawn_blocking(lecture)
            .await
            .context("tâche bloquante obrain interrompue")?
    }

    /// What the events of these places say, in their order.
    async fn evenements(
        &self,
        session: Uuid,
        choisir: impl FnOnce(&[Place]) -> Vec<Place> + Send + 'static,
    ) -> Result<Vec<ChatEventRecord>> {
        let lire = |db: &ObrainDB, places: Vec<Place>| {
            let dits = places.into_iter().map(|p| dire(db, p.noeud));
            dits.filter_map(Result::transpose).collect()
        };
        self.sur_les_evenements(session, choisir, lire).await
    }

    pub(super) async fn garder_des_evenements(
        &self,
        session: Uuid,
        evenements: Vec<(ChatEventRecord, Vec<(&'static str, Value)>)>,
    ) -> Result<()> {
        if evenements.is_empty() {
            return Ok(());
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(porteur) = w.index()?.chat.noeud_de_session(session) else {
                    return Ok(());
                };
                let mut nouvelles = Vec::with_capacity(evenements.len());
                for (evenement, en_plus) in evenements {
                    let mut proprietes = proprietes_evenement(session, &evenement);
                    proprietes.extend(en_plus);
                    nouvelles.push(Place {
                        seq: evenement.seq,
                        noeud: creer_l_evenement(w, porteur, proprietes)?,
                        genre: Genre::de(&evenement.event_type),
                    });
                }
                w.rendre_durable()?;
                w.index_mut()?.chat.places.ajouter(session, nouvelles);
                Ok(())
            },
        )
        .await
    }

    /// The record and its provenance are properties of ONE node.
    pub(super) async fn garder_un_evenement_attribue(
        &self,
        session: Uuid,
        evenement: AttributedChatEvent,
    ) -> Result<()> {
        let provenance = vec![
            (
                PROVENANCE_ACTOR_KEY,
                Value::from(evenement.provenance.actor.to_string()),
            ),
            (
                PROVENANCE_VISIBLE_TEXT_KEY,
                Value::from(evenement.visible_text),
            ),
        ];
        self.garder_des_evenements(session, vec![(evenement.record, provenance)])
            .await
    }

    /// Private read, scoped to `(session, event)`: the ordinary readers stay blind to it. Two events of the
    /// pair are ambiguous and refused; the decoding is the shared one (`decode_stored_provenance`: absent,
    /// valid, or refused).
    pub(super) async fn provenance_d_un_evenement(
        &self,
        session: Uuid,
        evenement: Uuid,
    ) -> Result<Option<StoredProvenance>> {
        let lire = move |db: &ObrainDB, places: Vec<Place>| {
            let voulu = Value::from(evenement.to_string());
            let cle = PropertyKey::new("id");
            let est_lui =
                |p: &&Place| db.store().get_node_property(p.noeud, &cle).as_ref() == Some(&voulu);
            let trouves: Vec<&Place> = places.iter().filter(est_lui).collect();
            let [lui] = trouves[..] else {
                if trouves.is_empty() {
                    return Ok(None);
                }
                bail!(
                    "{} lignes portent l'événement {evenement} de la session {session} : ambigu, refusé",
                    trouves.len()
                );
            };
            let get = lecteur(db, lui.noeud)?;
            let brut = |cle: &str| match get(cle) {
                None => RawProp::Absent,
                Some(v) => v
                    .as_str()
                    .map_or(RawProp::NotText, |s| RawProp::Text(s.to_string())),
            };
            decode_stored_provenance(
                &lire_evenement(&get)?.event_type,
                brut(PROVENANCE_ACTOR_KEY),
                brut(PROVENANCE_VISIBLE_TEXT_KEY),
            )
        };
        self.sur_les_evenements(session, <[Place]>::to_vec, lire)
            .await
    }

    /// `LIMIT 0` is no row, as on Neo4j (a negative limit too: see the module doc of `chat.rs`).
    pub(super) async fn evenements_apres(
        &self,
        session: Uuid,
        seq: i64,
        limite: i64,
    ) -> Result<Vec<ChatEventRecord>> {
        let limite = usize::try_from(limite).unwrap_or(0);
        self.evenements(session, move |places| {
            let premier = places.partition_point(|p| p.seq <= seq);
            places[premier..].iter().take(limite).copied().collect()
        })
        .await
    }

    pub(super) async fn page_d_evenements(
        &self,
        session: Uuid,
        depuis: i64,
        limite: i64,
    ) -> Result<Vec<ChatEventRecord>> {
        let [depuis, limite] = [depuis, limite].map(|n| usize::try_from(n).unwrap_or(0));
        self.evenements(session, move |places| {
            places.iter().skip(depuis).take(limite).copied().collect()
        })
        .await
    }

    pub(super) async fn nombre_d_evenements(&self, session: Uuid) -> Result<i64> {
        self.sur_les_evenements(session, |places| places.len() as i64, |_, n| Ok(n))
            .await
    }

    pub(super) async fn dernier_numero(&self, session: Uuid) -> Result<i64> {
        let dernier = |places: &[Place]| places.last().map_or(0, |p| p.seq);
        self.sur_les_evenements(session, dernier, |_, seq| Ok(seq))
            .await
    }

    /// The questions come without what they say.
    pub(super) async fn evenements_a_surveiller(
        &self,
        sessions: &[Uuid],
    ) -> Result<Vec<ChatEventRecord>> {
        let sessions: BTreeSet<Uuid> = sessions.iter().copied().collect();
        let mut vus = Vec::new();
        for session in sessions {
            let choisir = |places: &[Place]| {
                let voulus = |p: &&Place| matches!(p.genre, Genre::Question | Genre::Attente);
                places.iter().filter(voulus).copied().collect()
            };
            vus.extend(self.evenements(session, choisir).await?);
        }
        for question in vus.iter_mut().filter(|e| e.event_type == "user_message") {
            question.data = String::new();
        }
        Ok(vus)
    }

    pub(super) async fn fins_de_tour(&self, session: Uuid) -> Result<Vec<ChatEventRecord>> {
        let fins = |places: &[Place]| {
            let fin = |p: &&Place| p.genre == Genre::Fin;
            places.iter().filter(fin).copied().collect()
        };
        self.evenements(session, fins).await
    }

    /// The turns that they recorded leave the report first.
    pub(super) async fn supprimer_les_evenements(&self, session: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(porteur) = w.index()?.chat.noeud_de_session(session) else {
                    return Ok(());
                };
                ecritures(w, |w| {
                    w.etape()?;
                    w.db.remove_node_property(porteur, effort::TOURS);
                    effacer_les_evenements(w, porteur)
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.chat.places.oublier(session);
                if let Some(e) = etat.chat.sessions.get_mut(&session) {
                    e.tours = Some(Tours::default());
                }
                Ok(())
            },
        )
        .await
    }

    /// The title and the preview of a session, from the first thing that someone asked in it.
    pub(super) async fn titre_et_apercu(&self, session: Uuid) -> Result<Option<(String, String)>> {
        let premiere = |places: &[Place]| {
            let question = |p: &&Place| p.genre == Genre::Question;
            places.iter().find(question).copied().into_iter().collect()
        };
        let question = self.evenements(session, premiere).await?.pop();
        let dit = question.and_then(|e| serde_json::from_str::<serde_json::Value>(&e.data).ok());
        let dit = dit.as_ref().and_then(|dit| dit.get("content")?.as_str());
        Ok(dit.and_then(crate::chat::session_record::title_and_preview))
    }

    /// The sessions, the first created first.
    pub(in crate::obrain) fn sessions_dans_l_ordre(&self) -> Result<Vec<Uuid>> {
        self.lire(|_, etat| {
            let sessions = etat.chat.sessions.values();
            let mut sessions: Vec<_> = sessions
                .map(|e| (e.session.created_at, e.session.id))
                .collect();
            sessions.sort_unstable();
            Ok(sessions.into_iter().map(|(_, id)| id).collect())
        })
    }

    /// What was said in a session, in order.
    pub(in crate::obrain) async fn messages_de(&self, session: Uuid) -> Result<Vec<String>> {
        let choisir = |places: &[Place]| {
            let dits = |p: &&Place| matches!(p.genre, Genre::Question | Genre::Reponse);
            places.iter().filter(dits).copied().collect()
        };
        let messages = self.evenements(session, choisir).await?;
        Ok(messages.into_iter().map(|e| e.data).collect())
    }

    /// For a base copied from Neo4j: reads every event once, so that none is found unreadable later, and
    /// counts in each session the turns that its events recorded.
    pub async fn reprendre_les_conversations(&self) -> Result<Repris> {
        let mut lus = 0;
        for session in self.sessions_dans_l_ordre()? {
            let lire = |db: &ObrainDB, places: Vec<Place>| {
                let mut tours = Tours::default();
                for place in &places {
                    dire(db, place.noeud)?;
                    if place.genre == Genre::Fin {
                        let tour = lire_tour(&lecteur(db, place.noeud)?)?;
                        tour.iter().for_each(|tour| tours.ajouter(tour));
                    }
                }
                Ok((places.len(), tours))
            };
            let lue = self.sur_les_evenements(session, <[Place]>::to_vec, lire);
            let (siens, tours) = lue.await.with_context(|| format!("session {session}"))?;
            self.compter_les_tours(session, tours).await?;
            lus += siens;
        }
        let tous = self.lire(|db, _| Ok(etiquettes::noeuds(db, EVENEMENT).len()))?;
        Ok(Repris {
            lus,
            sans_conversation: tous.saturating_sub(lus),
        })
    }
}

/// What [`ObrainGraphStore::reprendre_les_conversations`] went through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Repris {
    /// The events read, each in its conversation.
    pub lus: usize,
    /// The events that no conversation holds: they were already so in the base this one is a copy of. They
    /// stay in the graph, and no history shows them.
    pub sans_conversation: usize,
}

/// Every event of a session goes, inside [`ecritures`].
pub(super) fn effacer_les_evenements(w: &mut Ecriture<'_>, session: NodeId) -> Result<()> {
    for (noeud, arete) in evenements_de(w.db, session) {
        w.etape()?;
        w.db.delete_node(noeud);
        w.etape()?;
        w.db.delete_edge(arete);
    }
    Ok(())
}
