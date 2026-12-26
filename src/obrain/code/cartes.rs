//! The context card of a file, on obrain: what the analysis of the code says of it, in one read. The
//! methods belong to `AnalyticsStore` and to `CodeStore` (`analytics.rs`, `code.rs`), which delegate here.
//! Reference: `src/neo4j/analytics.rs`, `src/neo4j/code.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! Properties of the file, `cc_*`; the lists are texts, in JSON. `cc_version` is -1 on a card that a
//! change of the code put out of date, until the next analysis.
//!
//! # Rules
//!
//! - **A card is out of date from the first of its changes to the last**: a stop leaves one that says so.
//! - A file has a card once an analysis gave it one: a change of the code gives it none.
//!
//! # Differences with the Neo4j adapter
//!
//! - There, a change of the code gives an empty card, out of date, to a file that has none.
//! - It also marks two versions that nobody reads, those of the fingerprint and of the shape, up to two
//!   links away, and counts these files.

use std::collections::BTreeSet;

use anyhow::{anyhow, Result};
use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use uuid::Uuid;

use super::analyse::{est_finie, PAR_SECTION, PREDIT};
use super::aretes::IMPORTE;
use super::changements::{CO_CHANGE, CO_CHANGE_TRANSITIF};
use super::lectures::Lu;
use crate::graph::models::ContextCard;
use crate::obrain::task::ecritures;
use crate::obrain::vues::voisins;
use crate::obrain::{Ecriture, ObrainGraphStore};

const VERSION: &str = "cc_version";
const DATE: &str = "cc_computed_at";
/// The version of a card that is out of date.
const PERIMEE: i64 = -1;

/// All that a card says, but its version and its date.
fn contenu(carte: &ContextCard) -> Result<Vec<(&'static str, Value)>> {
    let compte = |compte: usize| Value::from(compte as i64);
    let contenu = vec![
        ("cc_pagerank", Value::from(carte.cc_pagerank)),
        ("cc_betweenness", Value::from(carte.cc_betweenness)),
        ("cc_clustering", Value::from(carte.cc_clustering)),
        (
            "cc_community_id",
            Value::from(i64::from(carte.cc_community_id)),
        ),
        (
            "cc_community_label",
            Value::from(carte.cc_community_label.clone()),
        ),
        ("cc_imports_out", compte(carte.cc_imports_out)),
        ("cc_imports_in", compte(carte.cc_imports_in)),
        ("cc_calls_out", compte(carte.cc_calls_out)),
        ("cc_calls_in", compte(carte.cc_calls_in)),
        ("cc_structural_dna", en_json(&carte.cc_structural_dna)?),
        ("cc_wl_hash", Value::from(carte.cc_wl_hash as i64)),
        ("cc_co_changers_top5", en_json(&carte.cc_co_changers_top5)?),
        ("cc_fingerprint", en_json(&carte.cc_fingerprint)?),
    ];
    let listes = carte.cc_structural_dna.iter().chain(&carte.cc_fingerprint);
    let finie = listes.copied().all(f64::is_finite) && contenu.iter().all(|(_, v)| est_finie(v));
    finie.then_some(contenu).ok_or_else(|| {
        anyhow!(
            "la carte de {} porte une mesure qui n'est pas un nombre : aucune carte n'est écrite",
            carte.path
        )
    })
}

fn en_json<T: serde::Serialize>(liste: &[T]) -> Result<Value> {
    Ok(Value::from(serde_json::to_string(liste)?))
}

fn de_json<T: serde::de::DeserializeOwned>(lu: &Lu, cle: &str) -> Result<Vec<T>> {
    let liste = lu.non_vide(cle);
    let liste = liste.as_deref().map(serde_json::from_str).transpose();
    let liste = liste.map_err(|e| anyhow!("carte de contexte : `{cle}` illisible : {e}"))?;
    Ok(liste.unwrap_or_default())
}

/// The card that a file has.
fn lire(lu: &Lu, path: String) -> Result<Option<ContextCard>> {
    let Some(version) = lu.entier(VERSION) else {
        return Ok(None);
    };
    let mesure = |cle| lu.mesure(cle).unwrap_or(0.0);
    let compte = |cle| lu.nombre(cle) as usize;
    Ok(Some(ContextCard {
        path,
        cc_pagerank: mesure("cc_pagerank"),
        cc_betweenness: mesure("cc_betweenness"),
        cc_clustering: mesure("cc_clustering"),
        cc_community_id: lu.nombre("cc_community_id"),
        cc_community_label: lu.texte("cc_community_label").unwrap_or_default(),
        cc_imports_out: compte("cc_imports_out"),
        cc_imports_in: compte("cc_imports_in"),
        cc_calls_out: compte("cc_calls_out"),
        cc_calls_in: compte("cc_calls_in"),
        cc_structural_dna: de_json(lu, "cc_structural_dna")?,
        cc_wl_hash: lu.entier("cc_wl_hash").unwrap_or(0) as u64,
        cc_fingerprint: de_json(lu, "cc_fingerprint")?,
        cc_co_changers_top5: de_json(lu, "cc_co_changers_top5")?,
        cc_version: version as i32,
        cc_computed_at: lu.texte(DATE).unwrap_or_default(),
    }))
}

impl ObrainGraphStore {
    pub(in crate::obrain) async fn ecrire_les_cartes(&self, cartes: &[ContextCard]) -> Result<()> {
        let decrire = |c: &ContextCard| {
            let version = Value::from(i64::from(c.cc_version));
            let fin = [
                (DATE, Value::from(c.cc_computed_at.clone())),
                (VERSION, version),
            ];
            Ok((c.path.clone(), contenu(c)?, fin))
        };
        let cartes = cartes.iter().map(decrire).collect::<Result<Vec<_>>>()?;
        for section in cartes.chunks(PAR_SECTION) {
            let section = section.to_vec();
            self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
                let mut a_poser = Vec::new();
                {
                    let etat = w.index()?;
                    for (chemin, contenu, fin) in section {
                        let noeud = etat.code.noeud_de(&chemin);
                        let Some((noeud, lu)) = noeud.and_then(|n| Some((n, w.db.get_node(n)?)))
                        else {
                            continue;
                        };
                        let change = |(cle, valeur): &(&'static str, Value)| {
                            lu.get_property(cle) != Some(valeur)
                        };
                        let contenu: Vec<_> = contenu.into_iter().filter(change).collect();
                        if contenu.is_empty() {
                            let fin = fin.into_iter().filter(change);
                            a_poser.extend(fin.map(|(cle, valeur)| (noeud, cle, valeur)));
                            continue;
                        }
                        let debut = [(VERSION, Value::from(PERIMEE))].into_iter();
                        let carte = debut.chain(contenu).chain(fin);
                        a_poser.extend(carte.map(|(cle, valeur)| (noeud, cle, valeur)));
                    }
                }
                ecritures(w, |w| {
                    for (noeud, cle, valeur) in a_poser {
                        w.etape()?;
                        w.poser(noeud, cle, valeur);
                    }
                    Ok(())
                })
            })
            .await?;
        }
        Ok(())
    }

    /// The cards of these files of a project, in their order; those that have none are passed over.
    pub(in crate::obrain) async fn cartes_de(
        &self,
        chemins: &[String],
        projet: &str,
    ) -> Result<Vec<ContextCard>> {
        let (projet, chemins): (Uuid, _) = (projet.parse()?, chemins.to_vec());
        self.lire_le_graphe_indexe(move |db, etat| {
            let contenus = etat.code.contenus_de(projet);
            let siens = chemins.iter().filter(|c| contenus.contains(*c));
            let siens = siens.filter_map(|c| Some((c.clone(), etat.code.noeud_de(c)?)));
            let cartes = siens.map(|(chemin, noeud)| lire(&Lu::de(db, noeud), chemin));
            cartes.filter_map(Result::transpose).collect()
        })
        .await
    }

    /// Whether a file of a project has a card that is not out of date.
    pub(in crate::obrain) async fn a_des_cartes(&self, projet: &str) -> Result<bool> {
        let projet: Uuid = projet.parse()?;
        self.lire_le_graphe_indexe(move |db, etat| {
            let (contenus, version) = (etat.code.contenus_de(projet), PropertyKey::new(VERSION));
            let a_jour = |chemin: &String| {
                let noeud = etat.code.noeud_de(chemin)?;
                db.store().get_node_property(noeud, &version)?.as_int64()
            };
            Ok(contenus
                .iter()
                .filter_map(a_jour)
                .any(|version| version > 0))
        })
        .await
    }

    /// These files changed: their cards are out of date, with those of the files that they import and that
    /// import them. How many.
    pub(in crate::obrain) async fn perimer_les_cartes(
        &self,
        chemins: &[String],
        projet: &str,
    ) -> Result<u64> {
        self.perimer(chemins, projet.parse()?, &[IMPORTE]).await
    }

    /// The same, with those of all the files that anything links them to.
    pub(super) async fn perimer_ce_qui_est_calcule(
        &self,
        chemins: &[String],
        projet: Uuid,
    ) -> Result<u64> {
        const LIENS: &[&str] = &[IMPORTE, CO_CHANGE, CO_CHANGE_TRANSITIF, PREDIT];
        self.perimer(chemins, projet, LIENS).await
    }

    async fn perimer(
        &self,
        chemins: &[String],
        projet: Uuid,
        liens: &'static [&'static str],
    ) -> Result<u64> {
        if chemins.is_empty() {
            return Ok(0);
        }
        let chemins = chemins.to_vec();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (db, version) = (w.db, PropertyKey::new(VERSION));
            let cartes: Vec<(NodeId, i64)> = {
                let etat = w.index()?;
                let contenus = etat.code.contenus_de(projet);
                let changes = chemins.iter().filter(|c| contenus.contains(*c));
                let changes: BTreeSet<NodeId> =
                    changes.filter_map(|c| etat.code.noeud_de(c)).collect();
                let autour = changes.iter().flat_map(|n| {
                    let relations = liens.iter();
                    relations.flat_map(|par| voisins(db, *n, Direction::Both, par))
                });
                let siens = |n: &NodeId| {
                    let chemin = crate::obrain::vues::texte(db, *n, "path");
                    chemin.is_some_and(|c| contenus.contains(&c))
                };
                let autour: BTreeSet<NodeId> = autour.map(|(n, _)| n).filter(siens).collect();
                let version = |n: &NodeId| db.store().get_node_property(*n, &version)?.as_int64();
                let tous = changes.union(&autour);
                tous.filter_map(|n| Some((*n, version(n)?))).collect()
            };
            let a_jour = cartes.iter().filter(|(_, version)| *version != PERIMEE);
            ecritures(w, |w| {
                for (noeud, _) in a_jour {
                    w.etape()?;
                    w.poser(*noeud, VERSION, Value::from(PERIMEE));
                }
                Ok(())
            })?;
            Ok(cartes.len() as u64)
        })
        .await
    }
}
