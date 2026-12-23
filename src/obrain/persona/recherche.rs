//! The personas that something concerns, on obrain: a file, a note, a decision, another persona. The
//! methods belong to `PersonaStore` (`persona.rs`), which delegates here. Reference:
//! `src/neo4j/persona.rs`.
//!
//! Each search starts from what it is asked about and follows the links that lead to a persona: it costs
//! what is linked, not what the base holds. A persona on the way that opening could not read refuses the
//! answer, which would miss it.
//!
//! # Differences with the Neo4j adapter
//!
//! - The personas adjacent to a file come by identifier; Neo4j states no order.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;
use obrain_common::types::NodeId;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::liens::poids;
use super::{EntreePersona, PORTEE, SAIT, UTILISE};
use crate::neo4j::models::{PersonaNode, PersonaStatus};
use crate::neo4j::persona::PersonaAffinityScore;
use crate::notes::EntityType;
use crate::obrain::code::IMPORTE;
use crate::obrain::decision::effets::AFFECTE;
use crate::obrain::entites::{etiquette, noeuds_de};
use crate::obrain::featuregraph::INCLUT;
use crate::obrain::synapse::{aretes_de, incidentes, SYNAPSE};
use crate::obrain::trigger::refus_reserve;
use crate::obrain::vues::{aretes_de_type, degre, texte, voisins};
use crate::obrain::{Etat, ObrainGraphStore};

/// What a scope is worth against a link to the file itself.
const POIDS_DE_LA_PORTEE: f64 = 0.3;
/// From this weight on, a link is knowledge, and not a guess (`src/neo4j/persona.rs`).
const EVIDENCE: f64 = 0.5;
/// A file that imports, or that is imported by, more files than this says nothing of its neighbours.
const VOISINS_AU_PLUS: usize = 20;

fn est_active(e: &EntreePersona) -> bool {
    e.persona.status == PersonaStatus::Active
}

fn est_presente(e: &EntreePersona) -> bool {
    e.persona.status != PersonaStatus::Archived
}

/// The personas of a project that this relation leads to, from a node, each with the weight of its link.
fn personas_vers<'a>(
    db: &ObrainDB,
    etat: &'a Etat,
    noeud: NodeId,
    relation: &str,
    projet: Uuid,
) -> Result<Vec<(&'a EntreePersona, Option<f64>)>> {
    let mut personas = Vec::new();
    for (persona, arete) in voisins(db, noeud, Direction::Incoming, relation) {
        let e = etat.personas.du_noeud(db, persona)?;
        if e.persona.project_id == Some(projet) {
            personas.push((e, poids(db, arete)));
        }
    }
    Ok(personas)
}

/// The files that a persona knows, each with the weight of its link.
pub(super) fn fichiers_sus(db: &ObrainDB, persona: NodeId) -> Vec<(NodeId, Option<f64>)> {
    let sus = voisins(db, persona, Direction::Outgoing, SAIT).into_iter();
    let est_un_fichier = |n: &NodeId| etiquette(db, *n).as_deref() == Some("File");
    let sus = sus.filter(|(n, _)| est_un_fichier(n));
    sus.map(|(n, arete)| (n, poids(db, arete))).collect()
}

/// The notes that a persona uses.
pub(super) fn notes_utilisees(db: &ObrainDB, persona: NodeId) -> BTreeSet<NodeId> {
    let utilisees = voisins(db, persona, Direction::Outgoing, UTILISE).into_iter();
    let est_une_note = |n: &NodeId| etiquette(db, *n).as_deref() == Some("Note");
    utilisees.map(|(n, _)| n).filter(est_une_note).collect()
}

/// The active personas of a project that know some of these files: those that know the most of them
/// first, then those that know them best, then the greatest identifier. Each with the mean weight of its
/// links to them.
fn qui_connaissent(
    db: &ObrainDB,
    etat: &Etat,
    fichiers: &BTreeSet<NodeId>,
    projet: Uuid,
) -> Result<Vec<(Uuid, f64)>> {
    let mut poids_de: BTreeMap<Uuid, Vec<Option<f64>>> = BTreeMap::new();
    for fichier in fichiers {
        for (e, poids) in personas_vers(db, etat, *fichier, SAIT, projet)? {
            if est_active(e) {
                poids_de.entry(e.persona.id).or_default().push(poids);
            }
        }
    }
    let resumer = |(id, poids): (Uuid, Vec<Option<f64>>)| {
        let connus: Vec<f64> = poids.iter().flatten().copied().collect();
        let moyen = match connus.len() {
            0 => 0.5,
            n => connus.iter().sum::<f64>() / n as f64,
        };
        (poids.len(), moyen, id)
    };
    let mut personas: Vec<(usize, f64, Uuid)> = poids_de.into_iter().map(resumer).collect();
    personas.sort_by(|a, b| {
        let par_poids = b.0.cmp(&a.0).then_with(|| b.1.total_cmp(&a.1));
        par_poids.then_with(|| b.2.cmp(&a.2))
    });
    Ok(personas
        .into_iter()
        .map(|(_, moyen, id)| (id, moyen))
        .collect())
}

/// How close two personas are: the part of their files that they share, and how many synapses lead from
/// a note of the first to one of the second, against how many there could be. Two personas of which one
/// knows no file have nothing to compare.
fn affinite(db: &ObrainDB, a: NodeId, b: NodeId) -> Result<(f64, f64)> {
    let fichiers = |persona| -> BTreeSet<NodeId> {
        let sus = fichiers_sus(db, persona).into_iter();
        sus.map(|(fichier, _)| fichier).collect()
    };
    let (de_a, de_b) = (fichiers(a), fichiers(b));
    if de_a.is_empty() || de_b.is_empty() {
        return Ok((0.0, 0.0));
    }
    let communs = de_a.intersection(&de_b).count();
    let jaccard = communs as f64 / (de_a.len() + de_b.len() - communs) as f64;
    let (notes_a, notes_b) = (notes_utilisees(db, a), notes_utilisees(db, b));
    let possibles = notes_a.len() * notes_b.len();
    let mut synapses = 0;
    for note in &notes_a {
        let vers_b = aretes_de(db, *note, Direction::Outgoing, SYNAPSE)?;
        synapses += vers_b.iter().filter(|s| notes_b.contains(&s.vers)).count();
    }
    let densite = match possibles {
        0 => 0.0,
        possibles => synapses as f64 / possibles as f64,
    };
    Ok((jaccard, densite))
}

impl ObrainGraphStore {
    /// The personas of a project that know a file, or whose scope includes it, each with the best weight
    /// it has for it: the heaviest first, then the greatest identifier.
    pub(super) async fn personas_du_fichier(
        &self,
        chemin: &str,
        projet: Uuid,
    ) -> Result<Vec<(PersonaNode, f64)>> {
        let chemin = chemin.to_string();
        self.lire_le_graphe_indexe(move |db, etat| {
            let mut poids_de: HashMap<Uuid, (&EntreePersona, f64)> = HashMap::new();
            let mut retenir = |e, poids: f64| {
                let e: &EntreePersona = e;
                if est_presente(e) {
                    let tenu = poids_de.entry(e.persona.id).or_insert((e, poids));
                    tenu.1 = tenu.1.max(poids);
                }
            };
            for (fichier, _) in noeuds_de(db, etat, &EntityType::File, &chemin, &[])? {
                for (e, poids) in personas_vers(db, etat, fichier, SAIT, projet)? {
                    retenir(e, poids.unwrap_or(1.0));
                }
                for (graphe, _) in voisins(db, fichier, Direction::Incoming, INCLUT) {
                    for (e, _) in personas_vers(db, etat, graphe, PORTEE, projet)? {
                        retenir(e, POIDS_DE_LA_PORTEE);
                    }
                }
            }
            let mut personas: Vec<(&EntreePersona, f64)> = poids_de.into_values().collect();
            personas.sort_by(|a, b| {
                let par_poids = b.1.total_cmp(&a.1);
                par_poids.then_with(|| b.0.persona.id.cmp(&a.0.persona.id))
            });
            let personas = personas.into_iter();
            Ok(personas
                .map(|(e, poids)| (e.persona.clone(), poids))
                .collect())
        })
        .await
    }

    /// All that the personas of a project know of its files: by name of persona, the heaviest link first,
    /// then the greatest persona, then the greatest path.
    pub(super) async fn tout_ce_qui_est_su(
        &self,
        projet: Uuid,
    ) -> Result<Vec<(PersonaNode, String, f64)>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let mut sus = Vec::new();
            for e in etat.personas.du_projet(projet).filter(|e| est_presente(e)) {
                for (fichier, poids) in fichiers_sus(db, e.noeud) {
                    let chemin = texte(db, fichier, "path").unwrap_or_default();
                    sus.push((e, chemin, poids.unwrap_or(1.0)));
                }
            }
            sus.sort_by(|a, b| {
                let par_nom = a.0.persona.name.cmp(&b.0.persona.name);
                let par_poids = par_nom.then_with(|| b.2.total_cmp(&a.2));
                par_poids.then_with(|| (b.0.persona.id, &b.1).cmp(&(a.0.persona.id, &a.1)))
            });
            let sus = sus.into_iter();
            Ok(sus
                .map(|(e, chemin, poids)| (e.persona.clone(), chemin, poids))
                .collect())
        })
        .await
    }

    /// The active personas of a project that know well another file of the directory of this one, or a file
    /// one import away from it.
    pub(super) async fn personas_voisines(
        &self,
        chemin: &str,
        projet: Uuid,
    ) -> Result<Vec<(Uuid, String)>> {
        let chemin = chemin.to_string();
        self.lire_le_graphe_indexe(move |db, etat| {
            let fichier = etat.code.noeud_de(&chemin);
            let mut voisins_du_fichier: BTreeSet<NodeId> =
                etat.code.du_meme_dossier(&chemin).into_iter().collect();
            if let Some(fichier) = fichier {
                if degre(db, fichier, Direction::Both, IMPORTE) <= VOISINS_AU_PLUS {
                    let importes = aretes_de_type(db, fichier, Direction::Both, IMPORTE);
                    voisins_du_fichier.extend(importes.into_iter().map(|(n, _)| n));
                }
            }
            let mut personas = BTreeMap::new();
            for voisin in voisins_du_fichier {
                for (e, poids) in personas_vers(db, etat, voisin, SAIT, projet)? {
                    if est_active(e) && poids.unwrap_or(1.0) >= EVIDENCE {
                        personas.insert(e.persona.id, e.persona.name.clone());
                    }
                }
            }
            Ok(personas.into_iter().collect())
        })
        .await
    }

    /// See [`qui_connaissent`], for the files that a note tells: each by its path or by the end of it.
    pub(super) async fn personas_de_la_note(
        &self,
        chemins: &[String],
        projet: Uuid,
    ) -> Result<Vec<(Uuid, f64)>> {
        let chemins = chemins.to_vec();
        self.lire_le_graphe_indexe(move |db, etat| {
            let mut fichiers = BTreeSet::new();
            for chemin in &chemins {
                // `/src/a.rs` may be a whole path, or the end of one, in a text.
                let relatif = chemin
                    .strip_prefix("./")
                    .or_else(|| chemin.strip_prefix('/'));
                let relatif = relatif.unwrap_or(chemin);
                let designes = noeuds_de(db, etat, &EntityType::File, relatif, &[])?;
                fichiers.extend(designes.into_iter().map(|(n, _)| n));
            }
            qui_connaissent(db, etat, &fichiers, projet)
        })
        .await
    }

    /// See [`qui_connaissent`], for the files that a decision affects, by themselves or by a function.
    pub(super) async fn personas_de_la_decision(
        &self,
        decision: Uuid,
        projet: Uuid,
    ) -> Result<Vec<(Uuid, f64)>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            if etat.decisions.est_reservee(decision) {
                return Err(refus_reserve(&format!("la décision {decision}")));
            }
            let noeud = etat.decisions.noeud_de(decision);
            let affectes = noeud.map(|n| voisins(db, n, Direction::Outgoing, AFFECTE));
            let mut fichiers = BTreeSet::new();
            for (affecte, _) in affectes.unwrap_or_default() {
                match etiquette(db, affecte).as_deref() {
                    Some("File") => {
                        fichiers.insert(affecte);
                    }
                    Some("Function") => {
                        let chemin = texte(db, affecte, "file_path").unwrap_or_default();
                        fichiers.extend(etat.code.noeud_de(&chemin));
                    }
                    _ => {}
                }
            }
            qui_connaissent(db, etat, &fichiers, projet)
        })
        .await
    }

    /// The personas that use notes that strong synapses link to those of this one, with the mean weight of
    /// these: the three strongest.
    pub(super) async fn personas_reliees_par_les_notes(
        &self,
        persona: Uuid,
    ) -> Result<Vec<(Uuid, String, f64)>> {
        const POIDS_AU_MOINS: f64 = 0.3;
        const SYNAPSES_AU_MOINS: usize = 2;
        const PERSONAS_AU_PLUS: usize = 3;
        self.lire_un_etat_du_graphe(0, move |interne| {
            let etat = crate::obrain::lire_l_etat(interne)?;
            let db = &interne.db;
            let Some(noeud) = etat.personas.noeud_de(persona) else {
                return Ok(Vec::new());
            };
            let mut poids_vers: BTreeMap<Uuid, Vec<f64>> = BTreeMap::new();
            for note in notes_utilisees(db, noeud) {
                for synapse in incidentes(db, note)? {
                    let autre = match synapse.de == note {
                        true => synapse.vers,
                        false => synapse.de,
                    };
                    if etiquette(db, autre).as_deref() != Some("Note") {
                        continue;
                    }
                    for (voisine, _) in voisins(db, autre, Direction::Incoming, UTILISE) {
                        let e = etat.personas.du_noeud(db, voisine)?;
                        if voisine != noeud && est_presente(e) {
                            let poids = poids_vers.entry(e.persona.id).or_default();
                            poids.push(synapse.poids()?);
                        }
                    }
                }
            }
            let mut reliees: Vec<(f64, Uuid)> = poids_vers
                .into_iter()
                .filter(|(_, poids)| poids.len() >= SYNAPSES_AU_MOINS)
                .map(|(id, poids)| (poids.iter().sum::<f64>() / poids.len() as f64, id))
                .filter(|(moyen, _)| *moyen >= POIDS_AU_MOINS)
                .collect();
            reliees.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            reliees.truncate(PERSONAS_AU_PLUS);
            let nommer = |(moyen, id): (f64, Uuid)| {
                let nom = etat.personas.par_id.get(&id)?.persona.name.clone();
                Some((id, nom, moyen))
            };
            Ok(reliees.into_iter().filter_map(nommer).collect())
        })
        .await
    }

    /// See [`affinite`]. A persona that is not there has nothing in common with any.
    pub(super) async fn affinite_des_personas(
        &self,
        a: Uuid,
        b: Uuid,
    ) -> Result<PersonaAffinityScore> {
        self.lire_un_etat_du_graphe(0, move |interne| {
            let etat = crate::obrain::lire_l_etat(interne)?;
            let db = &interne.db;
            let noeuds = (etat.personas.noeud_de(a), etat.personas.noeud_de(b));
            let (jaccard_files, synapse_density) = match noeuds {
                (Some(a), Some(b)) => affinite(db, a, b)?,
                _ => (0.0, 0.0),
            };
            Ok(PersonaAffinityScore {
                persona_a_id: a,
                persona_b_id: b,
                jaccard_files,
                synapse_density,
                combined: 0.6 * jaccard_files + 0.4 * synapse_density,
            })
        })
        .await
    }
}
