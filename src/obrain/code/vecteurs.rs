//! The vectors of the code, on obrain: what a file and a function are about, and what is near. The
//! methods belong to `AnalyticsStore` (`analytics.rs`), which delegates here; the notes near a file are in
//! `note/propagation.rs`. Reference: `src/neo4j/note.rs`.
//!
//! # Layout
//!
//! One property of the file or of the function ([`BLOC`]) holds its vector, the model and the date: see
//! `vecteur.rs`. Neo4j has `embedding`, `embedding_model` and `embedded_at`, which are read as well.
//!
//! # Rules
//!
//! - **A search compares every vector of its scope.**
//! - The vectors of the files are read by the first search that looks at them, then kept. Those of the
//!   functions stay in the engine, and each search reads them: nothing in production asks for one.
//! - One that does not read refuses, by name, the search that would miss it.
//! - A file or a function that is not there is given nothing, without a word, as Neo4j's `MATCH`.
//!
//! # Differences with the Neo4j adapter
//!
//! - There, a search takes the nearest of the whole base, then drops those of the other projects: it may
//!   find fewer than the project has.
//! - Of the functions of one name in a file, the first gets the vector; there, any of them.

use anyhow::{Context, Result};
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::lectures::{fonctions_de, Lu};
use super::IndexCode;
use crate::obrain::vecteur::{Embedding, VecteurStocke};
use crate::obrain::vues::texte;
use crate::obrain::{Ecriture, ObrainGraphStore};

const BLOC: &str = "_po_code_embedding_v1";

/// What is near a vector, each with how near it is: the nearest first, then the greatest.
pub(in crate::obrain) fn plus_proches<T: Ord>(
    mut scores: Vec<(T, f64)>,
    limite: usize,
) -> Vec<(T, f64)> {
    let ordre = |a: &(T, f64), b: &(T, f64)| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0));
    if limite < scores.len() {
        scores.select_nth_unstable_by(limite, ordre);
        scores.truncate(limite);
    }
    scores.sort_unstable_by(ordre);
    scores
}

impl IndexCode {
    /// The vector of a file, read once.
    pub(in crate::obrain) fn vecteur_de(
        &self,
        db: &ObrainDB,
        chemin: &str,
    ) -> Result<Option<&Embedding>> {
        let Some(fichier) = self.fichiers.get(chemin) else {
            return Ok(None);
        };
        let lire = || VecteurStocke::du_noeud(db, fichier.noeud, BLOC).0;
        fichier.vecteur.get_or_init(lire).lu(|| chemin.to_string())
    }

    /// The files of a project whose vectors are the nearest to this one; those of the base without a
    /// project.
    pub(in crate::obrain) fn fichiers_proches(
        &self,
        db: &ObrainDB,
        vecteur: &Embedding,
        limite: usize,
        projet: Option<Uuid>,
    ) -> Result<Vec<(String, f64)>> {
        let contenus = projet.map(|projet| self.contenus_de(projet));
        let chemins: Vec<&String> = match &contenus {
            Some(contenus) => contenus.iter().collect(),
            None => self.fichiers.keys().collect(),
        };
        let mut scores = Vec::new();
        for chemin in chemins {
            let sien = self.vecteur_de(db, chemin)?;
            let score = sien.and_then(|sien| sien.score(vecteur));
            scores.extend(score.map(|score| (chemin, score)));
        }
        let proches = plus_proches(scores, limite).into_iter();
        Ok(proches.map(|(c, score)| (c.clone(), score)).collect())
    }
}

impl ObrainGraphStore {
    pub(in crate::obrain) async fn donner_son_vecteur_au_fichier(
        &self,
        chemin: &str,
        vecteur: &[f32],
        modele: &str,
    ) -> Result<()> {
        let vecteur = Embedding::nouveau(vecteur.into()).with_context(|| chemin.to_string())?;
        let (chemin, bloc) = (chemin.to_string(), vecteur.bloc(modele.to_string()));
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let noeud = {
                const M: &str = "AnalyticsStore::set_file_embedding (quarantaine)";
                let etat = w.index()?;
                etat.code.refus_si_quarantaine(M, [&chemin])?;
                etat.code.noeud_de(&chemin)
            };
            let Some(noeud) = noeud else {
                return Ok(());
            };
            w.verifier_vivants(&[noeud], "vecteur d'un fichier")?;
            w.etape()?;
            w.poser(noeud, BLOC, bloc);
            w.rendre_durable()?;
            if let Some(fichier) = w.index_mut()?.code.fichiers.get_mut(&chemin) {
                fichier.vecteur = VecteurStocke::Present(vecteur).into();
            }
            Ok(())
        })
        .await
    }

    pub(in crate::obrain) async fn donner_son_vecteur_a_la_fonction(
        &self,
        nom: &str,
        chemin: &str,
        vecteur: &[f32],
        modele: &str,
    ) -> Result<()> {
        let vecteur = Embedding::nouveau(vecteur.into());
        let bloc = vecteur.with_context(|| format!("{nom}, de {chemin}"))?;
        let bloc = bloc.bloc(modele.to_string());
        let (nom, chemin) = (nom.to_string(), chemin.to_string());
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let fichier = {
                const M: &str = "AnalyticsStore::set_function_embedding (quarantaine)";
                let etat = w.index()?;
                etat.code.refus_si_quarantaine(M, [&chemin])?;
                etat.code.noeud_de(&chemin)
            };
            let siennes = fichier.into_iter().flat_map(|f| fonctions_de(w.db, f));
            let place = |noeud| {
                let lu = Lu::de(w.db, noeud);
                let place = (lu.entier("line_start"), lu.texte("id"));
                (lu.texte("name").as_deref() == Some(&nom)).then_some((place, noeud))
            };
            let Some((_, noeud)) = siennes.filter_map(place).min() else {
                return Ok(());
            };
            w.etape()?;
            w.poser(noeud, BLOC, bloc);
            Ok(())
        })
        .await
    }

    pub(in crate::obrain) async fn chercher_les_fichiers(
        &self,
        vecteur: &[f32],
        limite: usize,
        projet: Option<Uuid>,
    ) -> Result<Vec<(String, f64)>> {
        let vecteur = Embedding::nouveau(vecteur.into())?;
        self.lire_le_graphe_indexe(move |db, etat| {
            etat.code.fichiers_proches(db, &vecteur, limite, projet)
        })
        .await
    }

    /// The same for the functions: the name of each, the path of its file, how near it is.
    pub(in crate::obrain) async fn chercher_les_fonctions(
        &self,
        vecteur: &[f32],
        limite: usize,
        projet: Option<Uuid>,
    ) -> Result<Vec<(String, String, f64)>> {
        let vecteur = Embedding::nouveau(vecteur.into())?;
        self.lire_le_graphe(
            move |etat| {
                Ok(match projet {
                    Some(projet) => etat.code.fichiers_de(projet),
                    None => {
                        let tous = etat.code.fichiers.iter();
                        tous.map(|(c, f)| (c.clone(), f.noeud)).collect()
                    }
                })
            },
            move |db, fichiers| {
                let mut scores = Vec::new();
                for (chemin, fichier) in &fichiers {
                    for fonction in fonctions_de(db, *fichier) {
                        let id = || texte(db, fonction, "id").unwrap_or_default();
                        let sien = VecteurStocke::du_noeud(db, fonction, BLOC).0;
                        let sien = sien.lu(|| format!("la fonction {}", id()))?;
                        let score = sien.and_then(|sien| sien.score(&vecteur));
                        scores.extend(score.map(|score| ((id(), fonction, chemin), score)));
                    }
                }
                let proches = plus_proches(scores, limite).into_iter();
                let montrer = |((_, fonction, chemin), score): ((_, _, &String), f64)| {
                    let nom = texte(db, fonction, "name").unwrap_or_default();
                    (nom, chemin.clone(), score)
                };
                Ok(proches.map(montrer).collect())
            },
        )
        .await
    }
}
