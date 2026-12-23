//! The links that a propagation draws, on obrain: a note linked to something is linked to the files that
//! go with it. The methods belong to `NoteStore` (`note.rs`), which delegates here. Reference:
//! `src/neo4j/note.rs`.
//!
//! # What goes with what
//!
//! - With a file, those it imports, and those that change with it (`CO_CHANGED`), of the same project.
//! - With a feature graph, the files it includes.
//! - With a skill, the files that its member notes are linked to; with a protocol, those of its skill.
//! - With a file, the notes whose vectors are the nearest to its own, of any project; with a note, the
//!   nearest files of its project. These links say how near (`similarity_score`).
//!
//! # Rules
//!
//! - **Only a link that someone drew leads further**: those drawn here say so (`propagated`), and where
//!   they come from (`propagation_source`). A skill counts all the files of its members.
//! - **A note keeps the link that it has** to a file, as it is. It is among the nearest all the same: asked
//!   again, nothing more is drawn.
//! - **By sections**, each durable before the next: what a stop leaves is a set of whole links, and the
//!   next call draws the rest.
//! - A pass over the notes of a project refuses when a note could not be read at open, as the others.
//!
//! # Differences with the Neo4j adapter
//!
//! - A pass that fails says so; the Neo4j ones answer the links they drew until then, or 0.
//! - There, an archived note takes one of the places near a file, and a file of another project one of
//!   those near a note.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Bound;

use anyhow::Result;
use chrono::Utc;
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::ancres::{Lien, LIEN};
use super::vecteur::EmbeddingNote;
use super::{EntreeNote, IndexNotes};
use crate::notes::EntityType;
use crate::obrain::code::{plus_proches, CO_CHANGE, IMPORTE};
use crate::obrain::entites::{admettre, etiquette, identifiant_lu, noeud_de};
use crate::obrain::vues::voisins;
use crate::obrain::{featuregraph, synapse, trace, Ecriture, Etat, ObrainGraphStore};

/// How many files of a project a section starts from.
const PAR_SECTION: usize = 100;
/// How many notes a file may be near to, and how many files a note.
const NOTES_PROCHES: usize = 5;
const FICHIERS_PROCHES: usize = 3;

/// Why a file goes with a note, as the link says it.
type Motif = (&'static str, Value);

/// One link further than one that someone drew.
fn un_lien_plus_loin(fichiers: impl IntoIterator<Item = NodeId>) -> BTreeMap<NodeId, Motif> {
    let motif = || ("propagation_depth", Value::from(1_i64));
    fichiers.into_iter().map(|f| (f, motif())).collect()
}

/// The files that go with an entity, for a note linked to it.
fn fichiers_avec(
    db: &ObrainDB,
    etat: &Etat,
    genre: &EntityType,
    noeud: NodeId,
    id: Uuid,
    note: Uuid,
) -> BTreeSet<NodeId> {
    let skill = match genre {
        EntityType::FeatureGraph => {
            let inclus = voisins(db, noeud, Direction::Outgoing, featuregraph::INCLUT);
            let inclus = inclus.into_iter().map(|(inclus, _)| inclus);
            let est_un_fichier = |n: &NodeId| etiquette(db, *n).as_deref() == Some("File");
            return inclus.filter(est_un_fichier).collect();
        }
        EntityType::Protocol => etat.protocoles.skill_de(id),
        _ => Some(id),
    };
    let membres = skill.into_iter().flat_map(|s| etat.skills.notes_de(s));
    let autres = membres.filter(|membre| *membre != note);
    let membres = autres.filter_map(|membre| etat.notes.par_id.get(&membre));
    membres.flat_map(|m| m.fichiers(db)).collect()
}

/// Links the note to those of these files that it is not linked to. How many.
fn relier(
    w: &mut Ecriture<'_>,
    e: &mut EntreeNote,
    fichiers: BTreeMap<NodeId, Motif>,
    source: &'static str,
) -> Result<usize> {
    let tenus: HashSet<NodeId> = e.liens.iter().map(|l| l.cible).collect();
    let mut traces = 0;
    for (fichier, motif) in fichiers.into_iter().filter(|(f, _)| !tenus.contains(f)) {
        let last_verified = Utc::now();
        let proprietes = vec![
            ("propagated", Value::from(true)),
            ("propagation_source", Value::from(source)),
            motif,
            ("last_verified", Value::from(last_verified.to_rfc3339())),
        ];
        let arete = trace::tracer(w, e.noeud, fichier, LIEN, None, proprietes)?;
        e.liens.push(Lien::propage(
            EntityType::File,
            None,
            fichier,
            arete,
            last_verified,
        ));
        traces += 1;
    }
    Ok(traces)
}

/// Links each of these notes to these files. How many links it did not have.
fn relier_les_notes(
    w: &mut Ecriture<'_>,
    entrees: Vec<(EntreeNote, BTreeMap<NodeId, Motif>)>,
    source: &'static str,
) -> Result<usize> {
    let mut traces = 0;
    let mut liees = Vec::with_capacity(entrees.len());
    for (mut e, fichiers) in entrees {
        let traces_de_la_note = relier(w, &mut e, fichiers, source)?;
        if traces_de_la_note > 0 {
            traces += traces_de_la_note;
            liees.push(e);
        }
    }
    if traces > 0 {
        w.rendre_durable()?;
        let mut etat = w.index_mut()?;
        for e in liees {
            etat.notes.publier(e);
        }
    }
    Ok(traces)
}

impl IndexNotes {
    /// The notes in use whose vectors are the nearest to this one, of any project.
    fn les_plus_proches(&self, vecteur: &EmbeddingNote, limite: usize) -> Result<Vec<(Uuid, f64)>> {
        let mut scores = Vec::new();
        for (id, e) in self.par_id.iter().filter(|(_, e)| e.statut_vecteur_actif) {
            let score = e.vecteur.pour(*id)?.and_then(|sien| sien.score(vecteur));
            scores.extend(score.map(|score| (*id, score)));
        }
        Ok(plus_proches(scores, limite))
    }
}

impl ObrainGraphStore {
    /// From each file of a project to the notes whose vectors are the nearest to its own, more than
    /// `au_moins`.
    pub(super) async fn propager_par_les_vecteurs(
        &self,
        projet: Uuid,
        au_moins: f64,
    ) -> Result<usize> {
        const M: &str = "NoteStore::propagate_semantic_links";
        let (mut total, mut apres) = (0, Bound::Unbounded);
        loop {
            let lire = move |db: &ObrainDB, etat: &Etat| {
                synapse::refus_si_notes_en_quarantaine(etat, M)?;
                let chemins = etat.code.contenus_de(projet);
                let depuis = (apres.clone(), Bound::Unbounded);
                let mut proches: BTreeMap<Uuid, Vec<(String, f64)>> = BTreeMap::new();
                let mut dernier = None;
                for chemin in chemins.range::<String, _>(depuis).take(PAR_SECTION) {
                    dernier = Some(chemin.clone());
                    let Some(vecteur) = etat.code.vecteur_de(db, chemin)? else {
                        continue;
                    };
                    let notes = etat.notes.les_plus_proches(vecteur, NOTES_PROCHES)?;
                    for (note, score) in notes.into_iter().filter(|(_, s)| *s > au_moins) {
                        let siens = proches.entry(note).or_default();
                        siens.push((chemin.clone(), score));
                    }
                }
                Ok((proches, dernier))
            };
            let (proches, dernier) = self.lire_le_graphe_indexe(lire).await?;
            total += self.relier_aux_proches(proches, "semantic").await?;
            match dernier {
                Some(chemin) => apres = Bound::Excluded(chemin),
                None => return Ok(total),
            }
        }
    }

    /// From a note to the files of a project whose vectors are the nearest to its own, more than
    /// `au_moins`. None for a note without a vector.
    pub(super) async fn ancrer_par_les_vecteurs(
        &self,
        note: Uuid,
        projet: Uuid,
        au_moins: f64,
    ) -> Result<usize> {
        let proches = self
            .lire_le_graphe_indexe(move |db, etat| {
                let e = etat.notes.entree(note)?;
                let vecteur = e.map(|e| e.vecteur.pour(note)).transpose()?.flatten();
                let Some(vecteur) = vecteur else {
                    return Ok(Vec::new());
                };
                let projet = Some(projet);
                let code = &etat.code;
                let mut proches = code.fichiers_proches(db, vecteur, FICHIERS_PROCHES, projet)?;
                proches.retain(|(_, score)| *score > au_moins);
                Ok(proches)
            })
            .await?;
        let proches = BTreeMap::from([(note, proches)]);
        self.relier_aux_proches(proches, "semantic_creation").await
    }

    /// Links each of these notes to these files, each with how near it is.
    async fn relier_aux_proches(
        &self,
        proches: BTreeMap<Uuid, Vec<(String, f64)>>,
        source: &'static str,
    ) -> Result<usize> {
        if proches.values().all(Vec::is_empty) {
            return Ok(0);
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let entrees = {
                    let etat = w.index()?;
                    let entree = |(note, fichiers): (Uuid, Vec<(String, f64)>)| {
                        let motif = |score: f64| ("similarity_score", Value::from(score));
                        let fichiers = fichiers.into_iter();
                        let fichiers = fichiers
                            .filter_map(|(c, score)| Some((etat.code.noeud_de(&c)?, motif(score))));
                        Some((etat.notes.par_id.get(&note)?.clone(), fichiers.collect()))
                    };
                    proches.into_iter().filter_map(entree).collect()
                };
                relier_les_notes(w, entrees, source)
            },
        )
        .await
    }

    /// From the files of a project to those they import, then to those that change with them.
    pub(super) async fn propager_par_le_code(&self, projet: Uuid) -> Result<usize> {
        let relations = [
            (IMPORTE, Direction::Outgoing, "structural"),
            (CO_CHANGE, Direction::Both, "co_changed"),
        ];
        let mut total = 0;
        for (relation, sens, source) in relations {
            let mut apres = Bound::Unbounded;
            loop {
                let section = self.ecrire(
                    || (),
                    move |(), w: &mut Ecriture<'_>| {
                        propager_une_section(w, projet, apres, relation, sens, source)
                    },
                );
                let (traces, dernier) = section.await?;
                total += traces;
                match dernier {
                    Some(chemin) => apres = Bound::Excluded(chemin),
                    None => break,
                }
            }
        }
        Ok(total)
    }

    /// From the feature graphs of a project, then from the skills and the protocols that its notes are
    /// linked to.
    pub(super) async fn propager_par_les_ensembles(&self, projet: Uuid) -> Result<usize> {
        const M: &str = "NoteStore::propagate_high_level_links";
        let departs = self.lire(|db, etat| {
            synapse::refus_si_notes_en_quarantaine(etat, M)?;
            let mut departs: Vec<(EntityType, Uuid, String)> = Vec::new();
            for (id, noeud) in etat.graphes.du_projet(projet) {
                let liees = etat.notes.liees(noeud)?.map(|e| e.note.id);
                departs.extend(liees.map(|note| (EntityType::FeatureGraph, note, id.to_string())));
            }
            for genre in [EntityType::Skill, EntityType::Protocol] {
                for note in etat.notes.par_projet.get(&projet).into_iter().flatten() {
                    let e = etat.notes.par_id.get(note);
                    let ids = e.map(|e| e.liees_a(db, etat, &genre));
                    let ids = ids.into_iter().flatten();
                    departs.extend(ids.map(|id| (genre.clone(), *note, id)));
                }
            }
            Ok(departs)
        })?;
        let mut total = 0;
        for (genre, note, id) in departs {
            total += self.propager_la_note(note, genre, &id).await?;
        }
        Ok(total)
    }

    /// Links a note to the files that go with this entity. How many it was not linked to.
    pub(super) async fn propager_la_note(
        &self,
        note: Uuid,
        genre: EntityType,
        id: &str,
    ) -> Result<usize> {
        let (methode, source) = match genre {
            EntityType::FeatureGraph => (
                "NoteStore::propagate_note_via_feature_graph",
                "feature_graph",
            ),
            EntityType::Protocol => ("NoteStore::propagate_note_via_protocol", "protocol_skill"),
            _ => ("NoteStore::propagate_note_via_skill", "skill_member"),
        };
        admettre(methode, &genre, id)?;
        let id: Uuid = id.parse()?;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let entree = {
                    let etat = w.index()?;
                    let Some(e) = etat.notes.entree(note)?.cloned() else {
                        return Ok(0);
                    };
                    let Some(noeud) = noeud_de(w.db, &etat, &genre, &id.to_string())? else {
                        return Ok(0);
                    };
                    let fichiers = fichiers_avec(w.db, &etat, &genre, noeud, id, note);
                    (e, un_lien_plus_loin(fichiers))
                };
                relier_les_notes(w, vec![entree], source)
            },
        )
        .await
    }
}

/// From the next files of the project, along this relation. How many links, and the last of the files.
fn propager_une_section(
    w: &mut Ecriture<'_>,
    projet: Uuid,
    apres: Bound<String>,
    relation: &'static str,
    sens: Direction,
    source: &'static str,
) -> Result<(usize, Option<String>)> {
    let mut vises: BTreeMap<Uuid, BTreeSet<NodeId>> = BTreeMap::new();
    let mut dernier = None;
    let entrees: Vec<(EntreeNote, BTreeMap<NodeId, Motif>)> = {
        let etat = w.index()?;
        let chemins = etat.code.contenus_de(projet);
        let section = chemins.range((apres, Bound::Unbounded)).take(PAR_SECTION);
        for chemin in section {
            dernier = Some(chemin.clone());
            let Some(fichier) = etat.code.noeud_de(chemin) else {
                continue;
            };
            let liees = etat.notes.liees(fichier)?;
            let mut liees = liees
                .filter(|e| e.est_liee_par_quelqu_un(fichier))
                .peekable();
            if liees.peek().is_none() {
                continue;
            }
            let du_projet = |n: &NodeId| {
                let chemin = identifiant_lu(w.db, *n, &EntityType::File);
                *n != fichier && chemin.is_some_and(|c| chemins.contains(&c))
            };
            let avec = voisins(w.db, fichier, sens, relation).into_iter();
            let avec: Vec<NodeId> = avec.map(|(n, _)| n).filter(du_projet).collect();
            for e in liees {
                vises.entry(e.note.id).or_default().extend(&avec);
            }
        }
        let entree = |(id, fichiers)| {
            let e = etat.notes.par_id.get(&id)?.clone();
            Some((e, un_lien_plus_loin(fichiers)))
        };
        vises.into_iter().filter_map(entree).collect()
    };
    Ok((relier_les_notes(w, entrees, source)?, dernier))
}
