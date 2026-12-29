//! What an assertion says of the code, and whether the graph holds it, on obrain. The methods belong to
//! `AnalyticsStore` (`analytics.rs`), which delegates here; what an assertion may say is in
//! `src/notes/beliefs.rs`. Reference: `src/neo4j/beliefs.rs`.
//!
//! # Rules
//!
//! - **What cannot be told is not refuted**: a kind that has no name, or a link that the graph does not
//!   draw between two kinds, answers `None`.
//! - A symbol is found by its name, a file by its path or by the end of it; in a project, or anywhere.

use anyhow::Result;
use obrain_common::types::NodeId;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::aretes::IMPLEMENTE;
use super::symboles::{Genre, POUR, REALISE};
use crate::notes::beliefs::{link_between, CodeLink};
use crate::obrain::vues::voisins;
use crate::obrain::{Etat, ObrainGraphStore};

/// The entities of this kind and of this name; `None` for a kind that has no name.
fn nommees(
    db: &ObrainDB,
    etat: &Etat,
    genre: &str,
    nom: &str,
    projet: Option<Uuid>,
) -> Option<Vec<NodeId>> {
    let genre = match genre {
        "file" => {
            let chemins = match nom.starts_with('/') {
                true => vec![nom.to_string()],
                false => etat.code.finissant_par(&format!("/{nom}")),
            };
            let siens = chemins.iter().filter(|chemin| {
                let des_projets = projet.map(|p| etat.code.est_d_un_de(&[p], chemin));
                des_projets.unwrap_or(true)
            });
            return Some(siens.filter_map(|c| etat.code.noeud_de(c)).collect());
        }
        "function" => Genre::Fonction,
        "struct" => Genre::Structure,
        "trait" => Genre::Trait,
        "enum" => Genre::Enumeration,
        _ => return None,
    };
    let projet = projet.map(|p| p.to_string());
    let trouvees = etat.code.noms.homonymes(db, nom).into_iter();
    let trouvees = trouvees.filter(|h| h.genre == genre);
    let trouvees = trouvees.filter(|h| projet.as_ref().is_none_or(|p| h.projet == *p));
    Some(trouvees.map(|h| h.noeud).collect())
}

impl ObrainGraphStore {
    pub(in crate::obrain) async fn entite_existe(
        &self,
        genre: &str,
        nom: &str,
        projet: Option<Uuid>,
    ) -> Result<Option<bool>> {
        let (genre, nom) = (genre.to_string(), nom.to_string());
        self.connaitre_les_noms().await?;
        self.lire_le_graphe_indexe(move |db, etat| {
            let trouvees = nommees(db, etat, &genre, &nom, projet);
            Ok(trouvees.map(|trouvees| !trouvees.is_empty()))
        })
        .await
    }

    /// Whether an entity of the first name is linked so to one of the second.
    pub(in crate::obrain) async fn entites_liees(
        &self,
        de: (&str, &str),
        lien: &str,
        vers: (&str, &str),
        projet: Option<Uuid>,
    ) -> Result<Option<bool>> {
        let Some(lien) = link_between(lien, de.0, vers.0) else {
            return Ok(None);
        };
        let [de, vers] = [de, vers].map(|(genre, nom)| (genre.to_string(), nom.to_string()));
        self.connaitre_les_noms().await?;
        self.lire_le_graphe_indexe(move |db, etat| {
            let trouver = |(genre, nom): &(String, String)| nommees(db, etat, genre, nom, projet);
            let (Some(de), Some(vers)) = (trouver(&de), trouver(&vers)) else {
                return Ok(None);
            };
            let mene = |noeud: NodeId| -> Vec<NodeId> {
                let suivre = |noeud, sens, relation| {
                    let suivants = voisins(db, noeud, sens, relation).into_iter();
                    suivants.map(|(autre, _)| autre).collect::<Vec<_>>()
                };
                match lien {
                    CodeLink::Edge(relation) => suivre(noeud, Direction::Outgoing, relation),
                    CodeLink::Implementation => {
                        let blocs = suivre(noeud, Direction::Incoming, POUR).into_iter();
                        let realises = blocs.flat_map(|b| suivre(b, Direction::Outgoing, REALISE));
                        let declares = suivre(noeud, Direction::Outgoing, IMPLEMENTE).into_iter();
                        declares.chain(realises).collect()
                    }
                }
            };
            let liees = de.into_iter().flat_map(mene).any(|n| vers.contains(&n));
            Ok(Some(liees))
        })
        .await
    }
}
