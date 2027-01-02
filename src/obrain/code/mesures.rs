//! The scores of the files, on obrain: what is counted of each (its commits, what is known of it), the
//! risk that follows, and what is read back of them and of the analysis. The methods belong to
//! `AnalyticsStore`, `CodeStore` and `PlanRunStore` (`analytics.rs`, `code.rs`, `planrun.rs`), which
//! delegate here. The rules are in `src/graph/scores.rs`, the layout in `analyse.rs`. Reference:
//! `src/neo4j/analytics.rs`, `src/neo4j/code.rs`.
//!
//! # Rules
//!
//! - **A score is that of the last analysis.** What was never analysed has none, and is not told.
//! - A list of a project is by its files: those that it contains.
//! - What opening could not read (the report of the opening names it) is not counted: a score stands for
//!   a whole, that one note more or less does not change.
//!
//! # Difference with the Neo4j adapter
//!
//! - A note that has no energy has all of it, as everywhere on this backend; half of it there.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::Result;
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::analyse::Mesures;
use super::aretes::{APPELLE, IMPORTE, TOUCHE};
use super::changements::{compte, CO_CHANGE};
use super::lectures::{fonctions_de, fonctions_nommees, Lu};
use crate::graph::models::IsomorphicGroup;
use crate::graph::scores::{self, History, Knowledge, RiskSignals, Signals};
use crate::neo4j::models::*;
use crate::notes::{Note, NoteStatus};
use crate::obrain::vues::{aretes_de_type, degre, nombre, texte, voisins};
use crate::obrain::{Etat, ObrainGraphStore};

/// How many central files a community is shown by.
const FICHIERS_CLES: usize = 3;
/// How many of the files that change with one are compared to it.
const VOISINS_DU_CHANGEMENT: usize = 10;
/// How many imports away two files are still near.
const PORTEE: u32 = 5;

/// The number that a commit gives of what it did to a file; 0 for one that does not say.
fn lignes(db: &ObrainDB, touches: &[(NodeId, EdgeId)]) -> i64 {
    let lire = |arete, cle: &str| {
        let lu = db.store().get_edge_property(arete, &PropertyKey::new(cle));
        lu.and_then(|v| v.as_int64()).unwrap_or(0)
    };
    let de = |(_, arete): &(NodeId, EdgeId)| lire(*arete, "additions") + lire(*arete, "deletions");
    touches.iter().map(de).sum()
}

/// How many current notes and decisions a file has.
fn su(db: &ObrainDB, etat: &Etat, fichier: NodeId) -> usize {
    let courante = |n: &&Note| matches!(n.status, NoteStatus::Active | NoteStatus::NeedsReview);
    let decisions = etat.decisions.lisibles(db, fichier).into_iter();
    let decisions = decisions.filter(|d| etat.decisions.est_courante(d.id));
    etat.notes.lisibles(fichier).filter(courante).count() + decisions.count()
}

/// The shape of the surroundings of a file, as a number that says it whole.
pub(in crate::obrain) fn forme(db: &ObrainDB, fichier: NodeId) -> Option<i64> {
    let forme = db
        .store()
        .get_node_property(fichier, &PropertyKey::new("cc_wl_hash"));
    forme?.as_int64().filter(|forme| *forme != 0)
}

impl ObrainGraphStore {
    // ------------------------------------------------------------------------
    // What is counted
    // ------------------------------------------------------------------------

    pub(in crate::obrain) async fn compter_les_changements(
        &self,
        projet: Uuid,
    ) -> Result<Vec<FileChurnScore>> {
        let histoire = |db: &ObrainDB, path: String, noeud: NodeId| {
            let touches = aretes_de_type(db, noeud, Direction::Incoming, TOUCHE);
            let commits: HashSet<NodeId> = touches.iter().map(|(commit, _)| *commit).collect();
            Some(History {
                path,
                commits: commits.len() as i64,
                lines: lignes(db, &touches),
                partners: voisins(db, noeud, Direction::Both, CO_CHANGE).len() as i64,
            })
        };
        let fichiers = self.des_fichiers_de(projet, histoire).await?;
        Ok(scores::churn(fichiers))
    }

    pub(in crate::obrain) async fn ecrire_les_changements(
        &self,
        scores: &[FileChurnScore],
    ) -> Result<()> {
        let mesures = |s: &FileChurnScore| {
            let mesures: Mesures = vec![
                ("churn_score", Value::from(s.churn_score)),
                ("commit_count", Value::from(s.commit_count)),
                ("co_change_count", Value::from(s.co_change_count)),
            ];
            (s.path.clone(), mesures)
        };
        self.mesurer_les_fichiers(scores.iter().map(mesures).collect())
            .await
    }

    pub(in crate::obrain) async fn compter_ce_qui_est_su(
        &self,
        projet: Uuid,
    ) -> Result<Vec<FileKnowledgeDensity>> {
        let fichiers = self
            .lire_le_graphe_indexe(move |db, etat| {
                let connu = |(path, fichier): (String, NodeId)| {
                    let notes = etat.notes.lisibles(fichier);
                    let notes = notes.filter(|n| n.status != NoteStatus::Obsolete);
                    let energies: Vec<f64> = notes.map(|n| n.energy).collect();
                    Knowledge {
                        path,
                        notes: energies.len() as i64,
                        decisions: etat.decisions.lisibles(db, fichier).len() as i64,
                        energy: energies.iter().sum(),
                    }
                };
                let fichiers = etat.code.fichiers_de(projet).into_iter();
                Ok(fichiers.map(connu).collect())
            })
            .await?;
        Ok(scores::knowledge(fichiers))
    }

    pub(in crate::obrain) async fn ecrire_ce_qui_est_su(
        &self,
        scores: &[FileKnowledgeDensity],
    ) -> Result<()> {
        let mesures = |s: &FileKnowledgeDensity| {
            let mesures: Mesures = vec![
                ("knowledge_density", Value::from(s.knowledge_density)),
                ("note_count", Value::from(s.note_count)),
                ("decision_count", Value::from(s.decision_count)),
            ];
            (s.path.clone(), mesures)
        };
        self.mesurer_les_fichiers(scores.iter().map(mesures).collect())
            .await
    }

    pub(in crate::obrain) async fn estimer_les_risques(
        &self,
        projet: Uuid,
    ) -> Result<Vec<FileRiskScore>> {
        let signaux = |db: &ObrainDB, path: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            let premiere =
                |cles: &[&str]| cles.iter().find_map(|cle| lu.mesure(cle)).unwrap_or(0.0);
            Some(RiskSignals {
                path,
                pagerank: premiere(&["fabric_pagerank", "pagerank"]),
                churn: premiere(&["churn_score"]),
                density: premiere(&["knowledge_density"]),
                betweenness: premiere(&["fabric_betweenness", "betweenness"]),
            })
        };
        let fichiers = self.des_fichiers_de(projet, signaux).await?;
        Ok(scores::risk(fichiers))
    }

    pub(in crate::obrain) async fn ecrire_les_risques(
        &self,
        scores: &[FileRiskScore],
    ) -> Result<()> {
        let mesures = |s: &FileRiskScore| {
            let mesures: Mesures = vec![
                ("risk_score", Value::from(s.risk_score)),
                ("risk_level", Value::from(s.risk_level.clone())),
            ];
            (s.path.clone(), mesures)
        };
        self.mesurer_les_fichiers(scores.iter().map(mesures).collect())
            .await
    }

    // ------------------------------------------------------------------------
    // What is read back
    // ------------------------------------------------------------------------

    /// The files that change the most: then the greatest path.
    pub(in crate::obrain) async fn plus_changeants(
        &self,
        projet: Uuid,
        limite: usize,
    ) -> Result<Vec<FileChurnScore>> {
        let lire = |db: &ObrainDB, path: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            Some(FileChurnScore {
                path,
                churn_score: lu.mesure("churn_score")?,
                commit_count: lu.entier("commit_count").unwrap_or(0),
                total_churn: 0,
                co_change_count: lu.entier("co_change_count").unwrap_or(0),
            })
        };
        let mut fichiers = self.des_fichiers_de(projet, lire).await?;
        fichiers.sort_by(|a, b| {
            let par_score = b.churn_score.total_cmp(&a.churn_score);
            par_score.then_with(|| b.path.cmp(&a.path))
        });
        fichiers.truncate(limite);
        Ok(fichiers)
    }

    /// The files of which the least is known: then the least path.
    pub(in crate::obrain) async fn moins_connus(
        &self,
        projet: Uuid,
        limite: usize,
    ) -> Result<Vec<FileKnowledgeDensity>> {
        let lire = |db: &ObrainDB, path: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            Some(FileKnowledgeDensity {
                path,
                knowledge_density: lu.mesure("knowledge_density")?,
                note_count: lu.entier("note_count").unwrap_or(0),
                decision_count: lu.entier("decision_count").unwrap_or(0),
            })
        };
        let mut fichiers = self.des_fichiers_de(projet, lire).await?;
        fichiers.sort_by(|a, b| {
            let par_score = a.knowledge_density.total_cmp(&b.knowledge_density);
            par_score.then_with(|| a.path.cmp(&b.path))
        });
        fichiers.truncate(limite);
        Ok(fichiers)
    }

    pub(in crate::obrain) async fn risques_en_chiffres(
        &self,
        projet: Uuid,
    ) -> Result<serde_json::Value> {
        let lire = |db: &ObrainDB, _, noeud| {
            let lu = Lu::de(db, noeud);
            Some((lu.mesure("risk_score")?, lu.texte("risk_level")))
        };
        let risques = self.des_fichiers_de(projet, lire).await?;
        Ok(scores::risk_summary(&risques))
    }

    /// A measure of the files of a project that have it, in ascending order.
    pub(in crate::obrain) async fn mesures_des_fichiers(
        &self,
        projet: Uuid,
        cle: &'static str,
    ) -> Result<Vec<f64>> {
        let lire = move |db: &ObrainDB, _, noeud| nombre(db, noeud, cle);
        let mut mesures = self.des_fichiers_de(projet, lire).await?;
        mesures.sort_by(f64::total_cmp);
        Ok(mesures)
    }

    /// The risks of each community of two files or more, in ascending order: by community.
    pub(in crate::obrain) async fn risques_par_communaute(
        &self,
        projet: Uuid,
    ) -> Result<Vec<Vec<f64>>> {
        let lire = |db: &ObrainDB, _, noeud| {
            let lu = Lu::de(db, noeud);
            Some((lu.entier("community_id")?, lu.mesure("risk_score")?))
        };
        let mut par_communaute: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for (communaute, risque) in self.des_fichiers_de(projet, lire).await? {
            par_communaute.entry(communaute).or_default().push(risque);
        }
        let mut risques: Vec<Vec<f64>> = par_communaute.into_values().collect();
        risques.retain(|r| r.len() >= 2);
        risques.iter_mut().for_each(|r| r.sort_by(f64::total_cmp));
        Ok(risques)
    }

    pub(super) async fn rangs_en_chiffres(
        &self,
        projet: Uuid,
        genre: &str,
    ) -> Result<ProjectPercentiles> {
        let des_fonctions = genre == "function";
        let lire = move |db: &ObrainDB, _, fichier| {
            let noeuds = match des_fonctions {
                true => fonctions_de(db, fichier),
                false => vec![fichier],
            };
            let rangs = noeuds.into_iter().filter_map(|noeud| {
                let lu = Lu::de(db, noeud);
                let traverse = lu.mesure("betweenness").unwrap_or(0.0);
                Some((lu.mesure("pagerank")?, traverse))
            });
            Some(rangs.collect::<Vec<_>>())
        };
        let rangs = self.des_fichiers_de(projet, lire).await?.concat();
        Ok(scores::percentiles(&rangs))
    }

    /// The files that most lead from one part of the code to another: then the greatest path.
    pub(super) async fn plus_traverses(
        &self,
        projet: Uuid,
        limite: usize,
    ) -> Result<Vec<BridgeFile>> {
        let lire = |db: &ObrainDB, path: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            Some(BridgeFile {
                path,
                betweenness: lu.mesure("betweenness")?,
                community_label: lu.texte("community_label"),
            })
        };
        let mut fichiers = self.des_fichiers_de(projet, lire).await?;
        fichiers.sort_by(|a, b| {
            let par_mesure = b.betweenness.total_cmp(&a.betweenness);
            par_mesure.then_with(|| b.path.cmp(&a.path))
        });
        fichiers.truncate(limite);
        Ok(fichiers)
    }

    /// The communities of a project, the largest first, then the greatest.
    pub(super) async fn communautes_du_projet(&self, projet: Uuid) -> Result<Vec<CommunityRow>> {
        struct Membre {
            rang: f64,
            chemin: String,
            etiquette: Option<String>,
            forme: Option<i64>,
        }
        let lire = |db: &ObrainDB, chemin: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            let membre = Membre {
                rang: lu.mesure("pagerank").unwrap_or(0.0),
                chemin,
                etiquette: lu.texte("community_label"),
                forme: lu.entier("cc_wl_hash").filter(|forme| *forme != 0),
            };
            Some((lu.entier("community_id")?, membre))
        };
        let mut communautes: BTreeMap<i64, Vec<Membre>> = BTreeMap::new();
        for (id, membre) in self.des_fichiers_de(projet, lire).await? {
            communautes.entry(id).or_default().push(membre);
        }
        let montrer = |(id, mut membres): (i64, Vec<Membre>)| {
            membres.sort_by(|a, b| {
                let par_rang = b.rang.total_cmp(&a.rang);
                par_rang.then_with(|| a.chemin.cmp(&b.chemin))
            });
            let etiquette = membres.iter().find_map(|m| m.etiquette.clone());
            let formes: BTreeSet<i64> = membres.iter().filter_map(|m| m.forme).collect();
            CommunityRow {
                community_id: id,
                community_label: etiquette.unwrap_or_else(|| format!("Community {id}")),
                file_count: membres.len(),
                unique_fingerprints: formes.len(),
                key_files: membres
                    .into_iter()
                    .take(FICHIERS_CLES)
                    .map(|m| m.chemin)
                    .collect(),
            }
        };
        let mut communautes: Vec<CommunityRow> = communautes.into_iter().map(montrer).collect();
        communautes.sort_by_key(|c| std::cmp::Reverse((c.file_count, c.community_id)));
        Ok(communautes)
    }

    /// What the communities of these files are called, each once.
    pub(super) async fn communautes_de(&self, chemins: &[String]) -> Result<Vec<String>> {
        let chemins = chemins.to_vec();
        self.lire_le_graphe_indexe(move |db, etat| {
            let noeuds = chemins.iter().filter_map(|c| etat.code.noeud_de(c));
            let etiquettes = noeuds.filter_map(|n| texte(db, n, "community_label"));
            Ok(etiquettes.collect::<BTreeSet<_>>().into_iter().collect())
        })
        .await
    }

    /// What the analysis says of a file, by its path, or of a function, by its name: of several, the most
    /// central, then the least identifier. `None` when there is none.
    pub(super) async fn analyse_du_noeud(
        &self,
        nom: &str,
        genre: &str,
    ) -> Result<Option<NodeAnalyticsRow>> {
        let (nom, est_une_fonction) = (nom.to_string(), genre == "function");
        self.connaitre_les_noms().await?;
        self.lire_le_graphe_indexe(move |db, etat| {
            let noms = &etat.code.noms;
            let noeud = match est_une_fonction {
                true => la_plus_centrale(db, fonctions_nommees(db, noms, &nom, &None)),
                false => etat.code.noeud_de(&nom),
            };
            Ok(noeud.map(|noeud| {
                let lu = Lu::de(db, noeud);
                NodeAnalyticsRow {
                    pagerank: lu.mesure("pagerank"),
                    betweenness: lu.mesure("betweenness"),
                    community_id: lu.entier("community_id"),
                    community_label: lu.texte("community_label"),
                }
            }))
        })
        .await
    }

    /// The same for a node of a project, with all that is measured of it and how many nodes of any kind
    /// lead to it and it leads to.
    pub(super) async fn mesures_du_noeud(
        &self,
        nom: &str,
        genre: &str,
        projet: Uuid,
    ) -> Result<Option<NodeGdsMetrics>> {
        let (nom, genre) = (nom.to_string(), genre.to_string());
        self.connaitre_les_noms().await?;
        self.lire_le_graphe_indexe(move |db, etat| {
            let (contenus, noms) = (etat.code.contenus_de(projet), &etat.code.noms);
            let noeud = match genre.as_str() {
                "function" => {
                    la_plus_centrale(db, fonctions_nommees(db, noms, &nom, &Some(contenus)))
                }
                _ => etat.code.noeud_de(&nom).filter(|_| contenus.contains(&nom)),
            };
            let lien = if genre == "function" {
                APPELLE
            } else {
                IMPORTE
            };
            let autres = |noeud, sens| voisins(db, noeud, sens, lien).len() as i64;
            Ok(noeud.map(|noeud| {
                let lu = Lu::de(db, noeud);
                NodeGdsMetrics {
                    pagerank: lu.mesure("pagerank"),
                    betweenness: lu.mesure("betweenness"),
                    clustering_coefficient: lu.mesure("clustering_coefficient"),
                    community_id: lu.entier("community_id"),
                    community_label: lu.texte("community_label"),
                    in_degree: autres(noeud, Direction::Incoming),
                    out_degree: autres(noeud, Direction::Outgoing),
                    fabric_pagerank: lu.mesure("fabric_pagerank"),
                    fabric_betweenness: lu.mesure("fabric_betweenness"),
                    fabric_community_id: lu.entier("fabric_community_id"),
                    fabric_community_label: lu.texte("fabric_community_label"),
                    node_path: nom.clone(),
                    node_type: genre.clone(),
                }
            }))
        })
        .await
    }

    // ------------------------------------------------------------------------
    // What a change may reach
    // ------------------------------------------------------------------------

    /// How much is known of a file of a project, against the one of which the most is; 0 for one that is
    /// not of the project.
    pub(in crate::obrain) async fn densite_du_fichier(
        &self,
        chemin: &str,
        projet: &str,
    ) -> Result<f64> {
        let (chemin, projet): (_, Uuid) = (chemin.to_string(), projet.parse()?);
        self.lire_le_graphe_indexe(move |db, etat| {
            let (mut sien, mut plus) = (0, 0);
            for (autre, fichier) in etat.code.fichiers_de(projet) {
                let su = su(db, etat, fichier);
                plus = plus.max(su);
                if autre == chemin {
                    sien = su;
                }
            }
            Ok(if plus > 0 {
                sien as f64 / plus as f64
            } else {
                0.0
            })
        })
        .await
    }

    /// The page rank of the context card of a file of a project; 0 without one.
    pub(in crate::obrain) async fn rang_du_fichier(
        &self,
        chemin: &str,
        projet: &str,
    ) -> Result<f64> {
        let (chemin, projet): (_, Uuid) = (chemin.to_string(), projet.parse()?);
        self.lire_le_graphe_indexe(move |db, etat| {
            let sien = etat.code.est_d_un_de(&[projet], &chemin);
            let noeud = etat.code.noeud_de(&chemin).filter(|_| sien);
            let rang = noeud.and_then(|n| nombre(db, n, "cc_pagerank"));
            Ok(rang.unwrap_or(0.0))
        })
        .await
    }

    /// The files of a project that change the most with this one, each with how near it is by the imports,
    /// in either direction: 1 for one import away, less further, 0 for one that is out of reach. The nearest
    /// first, then the least path.
    pub(in crate::obrain) async fn proximites(
        &self,
        chemin: &str,
        projet: &str,
    ) -> Result<Vec<(String, f64)>> {
        let (chemin, projet): (_, Uuid) = (chemin.to_string(), projet.parse()?);
        self.lire_le_graphe_indexe(move |db, etat| {
            let contenus = etat.code.contenus_de(projet);
            let depart = etat
                .code
                .noeud_de(&chemin)
                .filter(|_| contenus.contains(&chemin));
            let Some(depart) = depart else {
                return Ok(Vec::new());
            };
            let mut changent: Vec<(i64, String, NodeId)> = Vec::new();
            for (n, arete) in voisins(db, depart, Direction::Both, CO_CHANGE) {
                let chemin = texte(db, n, "path").filter(|c| n != depart && contenus.contains(c));
                if let Some(chemin) = chemin {
                    changent.push((compte(db, arete)?, chemin, n));
                }
            }
            changent.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            changent.truncate(VOISINS_DU_CHANGEMENT);

            let mut distances: HashMap<NodeId, u32> = HashMap::from([(depart, 0)]);
            let mut front = vec![depart];
            for distance in 1..=PORTEE {
                let suivants = front
                    .iter()
                    .flat_map(|n| voisins(db, *n, Direction::Both, IMPORTE));
                let suivants: BTreeSet<NodeId> = suivants.map(|(n, _)| n).collect();
                front = suivants
                    .into_iter()
                    .filter(|n| !distances.contains_key(n))
                    .collect();
                distances.extend(front.iter().map(|n| (*n, distance)));
            }
            let proximite =
                |noeud: NodeId| distances.get(&noeud).map_or(0.0, |d| 1.0 / f64::from(*d));
            let proches = changent
                .into_iter()
                .map(|(_, chemin, n)| (chemin, proximite(n)));
            let mut proches: Vec<(String, f64)> = proches.collect();
            proches.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            Ok(proches)
        })
        .await
    }

    pub(in crate::obrain) async fn score_des_plus_centraux(&self, projet: Uuid) -> Result<f64> {
        let lire = |db: &ObrainDB, path: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            let mesure = |cle| lu.mesure(cle).unwrap_or(0.0);
            let sens = [Direction::Outgoing, Direction::Incoming].into_iter();
            let importes = sens
                .map(|sens| degre(db, noeud, sens, IMPORTE))
                .sum::<usize>();
            let signaux = Signals {
                pagerank: lu.mesure("cc_pagerank")?,
                betweenness: mesure("cc_betweenness"),
                churn: mesure("churn_score"),
                knowledge: mesure("knowledge_density"),
                path: path.clone(),
            };
            Some((signaux, (path, importes)))
        };
        let lus = self.des_fichiers_de(projet, lire).await?.into_iter();
        let (signaux, importes): (Vec<Signals>, HashMap<String, usize>) = lus.unzip();
        let de = |chemin: &str| importes.get(chemin).copied().unwrap_or(0);
        Ok(scores::multi_signal(signaux, de))
    }

    /// The files of a project whose surroundings have the same shape, by groups of at least so many: the
    /// largest first, then the greatest shape; by path in a group.
    pub(in crate::obrain) async fn memes_formes(
        &self,
        projet: &str,
        au_moins: usize,
    ) -> Result<Vec<IsomorphicGroup>> {
        let lire = |db: &ObrainDB, chemin, noeud| Some((forme(db, noeud)?, chemin));
        let mut par_forme: BTreeMap<i64, Vec<String>> = BTreeMap::new();
        for (forme, chemin) in self.des_fichiers_de(projet.parse()?, lire).await? {
            par_forme.entry(forme).or_default().push(chemin);
        }
        let mut groupes: Vec<(i64, Vec<String>)> = par_forme.into_iter().collect();
        groupes.retain(|(_, membres)| membres.len() >= au_moins);
        groupes.sort_by_key(|(forme, membres)| std::cmp::Reverse((membres.len(), *forme)));
        let montrer = |(forme, members): (i64, Vec<String>)| IsomorphicGroup {
            wl_hash: forme as u64,
            size: members.len(),
            members,
        };
        Ok(groupes.into_iter().map(montrer).collect())
    }
}

/// The most central of these functions, then that of the least identifier.
fn la_plus_centrale(db: &ObrainDB, fonctions: Vec<NodeId>) -> Option<NodeId> {
    let place = |n: &NodeId| {
        let lu = Lu::de(db, *n);
        (lu.mesure("pagerank").unwrap_or(-1.0), lu.texte("id"))
    };
    let places = fonctions.into_iter().map(|n| (place(&n), n));
    let premiere = places.min_by(|((a, x), _), ((b, y), _)| b.total_cmp(a).then_with(|| x.cmp(y)));
    premiere.map(|(_, n)| n)
}
