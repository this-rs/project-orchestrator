//! What the commits and the tasks say of the files, on obrain: the files that a commit touched, the
//! history of a file, the files that change together, the files that a task modifies. The methods
//! belong to `CommitStore` (`commit.rs`), to `PlanStore` (`plan.rs`) and, for one, to `CodeStore`
//! (`code.rs`), which delegate here. Reference: `src/neo4j/commit.rs`, `src/neo4j/task.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! - `(:Commit)-[:TOUCHES {file_path, additions, deletions}]->(:File)`, `(:Task)-[:MODIFIES]->(:File)`:
//!   drawn by `aretes.rs`.
//! - `(:File)-[:CO_CHANGED {project_id, count, last_at}]->(:File)`: one per pair and per project, from
//!   the file whose path comes first. Neo4j draws it from either: every read looks both ways.
//! - `(:File)-[:CO_CHANGED_TRANSITIVE {project_id, score, depth, via, computed_at}]->(:File)`: the same.
//!
//! None of this is kept in memory. It is read from the engine, from the node that is asked for; a file
//! or a commit that goes takes its edges along.
//!
//! # Rules
//!
//! - **An absent end links nothing**, without a word, as Neo4j's `MATCH`: a commit touches files that
//!   no project indexes.
//! - **A count adds up**, so a computation is done once or not at all. All it is about to write goes
//!   first on the project, with the final values ([`CALCUL`]); opening finishes it. Its date
//!   (`last_co_change_computed_at`, from which the next one starts) is part of it.
//! - **The transitive pairs are computed from nothing each time**: cut, they are absent until the next
//!   computation ([`PARTIELS`]). A pair that says the same as before is left as it is.
//! - **Nothing partial.** A commit that opening could not read and that touches the file, or the
//!   project, that is asked for refuses by name.
//!
//! # Differences with the Neo4j adapter
//!
//! - **One edge per pair AND per project**, where Neo4j has one per pair and gives it to the last
//!   project that computed it. A read that names no project keeps, of the edges of one pair, the
//!   strongest.
//! - The co-changes of a project are those of the files that it contains; a project that is not in the
//!   base has none, and none is computed.
//! - `max_relations` applies before the writes: a pair that would not stay is not written. A negative
//!   one caps nothing: Neo4j's `SKIP -1` fails, and its caller goes on without the cap.
//! - The walk of the transitive pairs stays among the co-changes of the project. Neo4j's starts from a
//!   file of the project and follows those of any. Of several paths of the best score, the one whose
//!   files come first is kept; Neo4j keeps the files of any path.
//! - `additions` and `deletions` are recorded each on its own. Neo4j drops the `deletions` of a file
//!   whose `additions` is unknown.
//! - A negative `limit` answers nothing; Neo4j refuses it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{anyhow, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::aretes::{IMPORTE, MODIFIE, TOUCHE};
use super::lectures::{atteints, noeud_du_fichier, Lu};
use super::{cibles, Etat, CONTIENT};
use crate::neo4j::models::*;
use crate::obrain::commit::commit_du_moteur;
use crate::obrain::project::{poser_horodatage, CO_CHANGEMENTS_CALCULES};
use crate::obrain::task::ecritures;
use crate::obrain::vues::{aretes_de_type, voisins};
use crate::obrain::{etiquettes, Ecriture, ObrainGraphStore, RapportOuverture};

pub(in crate::obrain) const CO_CHANGE: &str = "CO_CHANGED";
pub(super) const CO_CHANGE_TRANSITIF: &str = "CO_CHANGED_TRANSITIVE";

/// On a project: the computation of its co-changes that is being written ([`Calcul`]).
const CALCUL: &str = "_co_changements";
/// On a project: its transitive pairs are being written.
const PARTIELS: &str = "_co_changements_transitifs";

/// A commit of more files than this says nothing of which go together (a renaming, a formatting).
const FICHIERS_MAX: usize = 50;

/// "Now", as Neo4j's `toString(datetime())` writes it.
pub(in crate::obrain) fn dire(date: DateTime<Utc>) -> String {
    date.to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

/// A property of an edge.
fn propriete(db: &ObrainDB, arete: EdgeId, cle: &str) -> Option<Value> {
    let valeur = db
        .store()
        .get_edge_property(arete, &PropertyKey::new(cle))?;
    (!matches!(valeur, Value::Null)).then_some(valeur)
}

fn entier(db: &ObrainDB, arete: EdgeId, cle: &str) -> Option<i64> {
    propriete(db, arete, cle)?.as_int64()
}

/// Whether an edge between two files belongs to this project.
fn est_du_projet(db: &ObrainDB, arete: EdgeId, projet: Uuid) -> bool {
    let sien = propriete(db, arete, "project_id");
    sien.and_then(|v| v.as_str()?.parse().ok()) == Some(projet)
}

// ============================================================================
// A pair
// ============================================================================

/// The files that a project contains, in path order: a file is a rank, a pair has the least first.
struct Fichiers {
    chemins: Vec<String>,
    noeuds: Vec<NodeId>,
    rangs: HashMap<NodeId, usize>,
}

/// Two files of a project, by rank.
type Paire = (usize, usize);

impl Fichiers {
    fn du_projet(etat: &Etat, projet: Uuid) -> Self {
        let contenus = etat.code.contenus.get(&projet).cloned().unwrap_or_default();
        let connus = contenus.iter().filter_map(|chemin| {
            let noeud = noeud_du_fichier(etat, chemin)?;
            Some((chemin.clone(), noeud))
        });
        let (chemins, noeuds): (Vec<String>, Vec<NodeId>) = connus.unzip();
        let rangs = noeuds.iter().enumerate().map(|(k, n)| (*n, k)).collect();
        Self {
            chemins,
            noeuds,
            rangs,
        }
    }

    /// The edges of this type between the files of the project that are its own, by pair.
    fn paires(&self, db: &ObrainDB, projet: Uuid, relation: &str) -> BTreeMap<Paire, Vec<EdgeId>> {
        let mut paires: BTreeMap<Paire, Vec<EdgeId>> = BTreeMap::new();
        for (de, noeud) in self.noeuds.iter().enumerate() {
            for (autre, arete) in aretes_de_type(db, *noeud, Direction::Outgoing, relation) {
                let Some(vers) = self.rangs.get(&autre).copied() else {
                    continue;
                };
                if est_du_projet(db, arete, projet) {
                    let paire = (de.min(vers), de.max(vers));
                    paires.entry(paire).or_default().push(arete);
                }
            }
        }
        paires
    }

    /// The co-changes of the project, with their count.
    fn co_changements(
        &self,
        db: &ObrainDB,
        projet: Uuid,
    ) -> Result<BTreeMap<Paire, (i64, EdgeId)>> {
        let paires = self.paires(db, projet, CO_CHANGE).into_iter();
        paires
            .map(|(paire, aretes)| {
                let comptes = aretes.into_iter().map(|a| Ok((compte(db, a)?, a)));
                let comptes = comptes.collect::<Result<Vec<_>>>()?;
                let fort = comptes.into_iter().max_by_key(|(compte, _)| *compte);
                Ok((paire, fort.expect("a pair has an edge")))
            })
            .collect()
    }
}

/// How many times two files changed together.
pub(super) fn compte(db: &ObrainDB, arete: EdgeId) -> Result<i64> {
    entier(db, arete, "count").ok_or_else(|| anyhow!("arête {CO_CHANGE} {arete:?} : sans `count`"))
}

/// When a pair was counted for the last time: a text here, a date on a base that Neo4j wrote.
fn vu_le(db: &ObrainDB, arete: EdgeId) -> Result<Option<String>> {
    let lire = |cle: &str| propriete(db, arete, cle);
    if let Some(texte) = lire("last_at").and_then(|v| v.as_str().map(str::to_string)) {
        return Ok(Some(texte));
    }
    Ok(crate::obrain::date_propriete(&lire, "last_at")?.map(dire))
}

fn limiter<T>(mut reponses: Vec<T>, limite: i64) -> Vec<T> {
    reponses.truncate(limite.max(0) as usize);
    reponses
}

/// Of the answers about one file, the first: a pair may have an edge in several projects.
fn un_par_fichier<T>(mut reponses: Vec<T>, fichier: fn(&T) -> &String) -> Vec<T> {
    let mut dits: HashSet<String> = HashSet::new();
    reponses.retain(|r| dits.insert(fichier(r).clone()));
    reponses
}

// ============================================================================
// The computation of the co-changes
// ============================================================================

/// What a computation writes, by engine identifiers, with the final values.
#[derive(Serialize, Deserialize)]
struct Calcul {
    projet: Uuid,
    le: DateTime<Utc>,
    /// `(file, file, count)`
    paires: Vec<(u64, u64, i64)>,
    /// The pairs that the cap leaves out: `(file, file)`.
    retirees: Vec<(u64, u64)>,
}

/// An engine write of [`Calcul::appliquer`].
enum Geste {
    /// An edge is about to be drawn or deleted.
    Arete,
    Propriete(EdgeId, &'static str, Value),
}

impl Calcul {
    /// Writes it. Done again, whatever a stop left of the first time, it gives the same.
    fn appliquer(&self, db: &ObrainDB, mut faire: impl FnMut(Geste) -> Result<()>) -> Result<()> {
        // Those of the project, and one that a stop left without its project.
        let tenues = |a: NodeId, b: NodeId| {
            let sienne = |arete: &EdgeId| {
                est_du_projet(db, *arete, self.projet)
                    || propriete(db, *arete, "project_id").is_none()
            };
            let aretes = aretes_de_type(db, a, Direction::Both, CO_CHANGE).into_iter();
            let entre_eux = aretes.filter(|(autre, _)| *autre == b).map(|(_, a)| a);
            entre_eux.filter(sienne).collect::<BTreeSet<EdgeId>>()
        };
        for (a, b, compte) in &self.paires {
            let (a, b) = (NodeId::new(*a), NodeId::new(*b));
            let mut aretes = tenues(a, b);
            if aretes.is_empty() {
                faire(Geste::Arete)?;
                aretes.insert(db.create_edge(a, b, CO_CHANGE));
            }
            for arete in aretes {
                let projet = Value::from(self.projet.to_string());
                faire(Geste::Propriete(arete, "project_id", projet))?;
                faire(Geste::Propriete(arete, "count", Value::from(*compte)))?;
                let le = Value::from(dire(self.le));
                faire(Geste::Propriete(arete, "last_at", le))?;
            }
        }
        for (a, b) in &self.retirees {
            for arete in tenues(NodeId::new(*a), NodeId::new(*b)) {
                faire(Geste::Arete)?;
                db.delete_edge(arete);
            }
        }
        Ok(())
    }
}

/// How many commits since `depuis` touched both files of each pair of the project.
fn co_occurrences(
    db: &ObrainDB,
    etat: &Etat,
    fichiers: &Fichiers,
    projet: Uuid,
    depuis: DateTime<Utc>,
) -> Result<BTreeMap<Paire, i64>> {
    // By the `project_id` of the file, as the Neo4j query.
    let du_projet = |rang: &usize| {
        let fichier = etat.code.fichiers.get(&fichiers.chemins[*rang]);
        fichier.is_some_and(|f| f.valeur.project_id == Some(projet))
    };
    let touches = |commit: NodeId| {
        let touches = voisins(db, commit, Direction::Outgoing, TOUCHE).into_iter();
        let rangs = touches.filter_map(|(n, _)| fichiers.rangs.get(&n).copied());
        rangs.filter(du_projet).collect::<BTreeSet<usize>>()
    };
    if let Some(commit) = etat.commits.ecartes().find(|c| !touches(*c).is_empty()) {
        return Err(anyhow!(
            "commit {commit:?} illisible à l'ouverture, en quarantaine : il touche des fichiers du \
             projet {projet}, et rien ne le compterait plus. Réparer la base, puis rouvrir"
        ));
    }
    let mut comptes: BTreeMap<Paire, i64> = BTreeMap::new();
    for commit in etat.commits.depuis(depuis) {
        let touches = touches(commit);
        if touches.len() > FICHIERS_MAX {
            continue;
        }
        for (k, a) in touches.iter().enumerate() {
            for b in touches.iter().skip(k + 1) {
                *comptes.entry((*a, *b)).or_default() += 1;
            }
        }
    }
    Ok(comptes)
}

impl ObrainGraphStore {
    /// Adds, to the co-changes of a project, what the commits since `depuis` say of its files: the
    /// pairs seen at least `compte_min` times, then the `paires_max` strongest of all. Answers how many
    /// pairs it counted.
    pub(in crate::obrain) async fn calculer_les_co_changements(
        &self,
        projet: Uuid,
        depuis: Option<DateTime<Utc>>,
        compte_min: i64,
        paires_max: i64,
    ) -> Result<i64> {
        let depuis = depuis.unwrap_or(DateTime::UNIX_EPOCH);
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, comptees, calcul) = {
                let etat = w.index()?;
                let Some(noeud) = etat.projets.noeud_de(projet) else {
                    return Ok(0);
                };
                let fichiers = Fichiers::du_projet(&etat, projet);
                let mut comptes = co_occurrences(w.db, &etat, &fichiers, projet, depuis)?;
                comptes.retain(|_, compte| *compte >= compte_min);
                let tenues = fichiers.co_changements(w.db, projet)?;
                let mut toutes: BTreeMap<Paire, i64> = comptes.clone();
                for (paire, (compte, _)) in &tenues {
                    *toutes.entry(*paire).or_default() += compte;
                }
                let mut rangees: Vec<(Paire, i64)> = toutes.into_iter().collect();
                rangees.sort_by_key(|(paire, compte)| (std::cmp::Reverse(*compte), *paire));
                let gardees = usize::try_from(paires_max).unwrap_or(rangees.len());
                let partantes = rangees.split_off(gardees.min(rangees.len()));
                let noeuds =
                    |(a, b): Paire| (fichiers.noeuds[a].as_u64(), fichiers.noeuds[b].as_u64());
                let changees = rangees.iter().filter(|(p, _)| comptes.contains_key(p));
                let paires = changees.map(|(paire, compte)| {
                    let (a, b) = noeuds(*paire);
                    (a, b, *compte)
                });
                let retirees = partantes.iter().filter(|(p, _)| tenues.contains_key(p));
                let calcul = Calcul {
                    projet,
                    le: Utc::now(),
                    paires: paires.collect(),
                    retirees: retirees.map(|(p, _)| noeuds(*p)).collect(),
                };
                (noeud, comptes.len() as i64, calcul)
            };
            let entier = serde_json::to_string(&calcul)?;
            let db = w.db;
            let horodatage = ecritures(w, |w| {
                w.etape()?;
                w.poser(noeud, CALCUL, Value::from(entier));
                calcul.appliquer(db, |geste| {
                    w.etape()?;
                    if let Geste::Propriete(arete, cle, valeur) = geste {
                        w.poser_arete(arete, cle, valeur);
                    }
                    Ok(())
                })?;
                w.etape()?;
                let horodatage = poser_horodatage(w, projet, CO_CHANGEMENTS_CALCULES, calcul.le)?;
                w.etape()?;
                w.db.remove_node_property(noeud, CALCUL);
                Ok(horodatage)
            })?;
            w.rendre_durable()?;
            if let Some(horodatage) = horodatage {
                horodatage.publier(&mut *w.index_mut()?);
            }
            Ok(comptees)
        })
        .await
    }

    /// Computes the pairs of files that the co-changes of a project link through one other file, or
    /// two when `pas` allows it. The score of a path is the product of its counts, each over the
    /// greatest of the project. Answers how many pairs have at least `score_min`.
    pub(in crate::obrain) async fn calculer_les_co_changements_transitifs(
        &self,
        projet: Uuid,
        pas: i64,
        score_min: f64,
    ) -> Result<i64> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, fichiers) = {
                let etat = w.index()?;
                let Some(noeud) = etat.projets.noeud_de(projet) else {
                    return Ok(0);
                };
                (noeud, Fichiers::du_projet(&etat, projet))
            };
            let directs = fichiers.co_changements(w.db, projet)?;
            let mut voulus = transitifs(&directs, fichiers.noeuds.len(), pas, score_min);
            let total = voulus.len() as i64;
            // What says the same as before stays.
            let mut perimees: Vec<EdgeId> = Vec::new();
            for (paire, aretes) in fichiers.paires(w.db, projet, CO_CHANGE_TRANSITIF) {
                for arete in aretes {
                    let tenu = Chaine::lire(w.db, arete);
                    let voulu = voulus.get(&paire).map(|c| c.nommee(&fichiers));
                    if voulu.is_some() && tenu == voulu {
                        voulus.remove(&paire);
                    } else {
                        perimees.push(arete);
                    }
                }
            }
            if voulus.is_empty() && perimees.is_empty() {
                return Ok(total);
            }
            let le = Value::from(dire(Utc::now()));
            ecritures(w, |w| {
                w.etape()?;
                w.poser(noeud, PARTIELS, Value::from(true));
                for arete in perimees {
                    w.etape()?;
                    w.db.delete_edge(arete);
                }
                for ((a, b), chaine) in voulus {
                    let Chaine { score, pas, via } = chaine.nommee(&fichiers);
                    let via: Vec<Value> = via.into_iter().map(Value::from).collect();
                    w.etape()?;
                    let (a, b) = (fichiers.noeuds[a], fichiers.noeuds[b]);
                    let arete = w.db.create_edge(a, b, CO_CHANGE_TRANSITIF);
                    for (cle, valeur) in [
                        ("project_id", Value::from(projet.to_string())),
                        ("score", Value::from(score)),
                        ("depth", Value::from(pas)),
                        ("via", Value::List(via.into())),
                        ("computed_at", le.clone()),
                    ] {
                        w.etape()?;
                        w.poser_arete(arete, cle, valeur);
                    }
                }
                w.etape()?;
                w.db.remove_node_property(noeud, PARTIELS);
                Ok(())
            })?;
            Ok(total)
        })
        .await
    }

    // ------------------------------------------------------------------------
    // The reads
    // ------------------------------------------------------------------------

    /// The files that a commit touched, in path order.
    pub(in crate::obrain) async fn fichiers_du_commit(
        &self,
        hash: &str,
    ) -> Result<Vec<CommitFileInfo>> {
        let hash = hash.to_string();
        self.lire_le_graphe(
            move |etat| etat.commits.noeud_de(&hash),
            |db, commit| {
                let touches = commit.map(|c| voisins(db, c, Direction::Outgoing, TOUCHE));
                let decrire = |(fichier, arete)| {
                    Ok(CommitFileInfo {
                        path: Lu::de(db, fichier).requis("path")?,
                        additions: entier(db, arete, "additions"),
                        deletions: entier(db, arete, "deletions"),
                    })
                };
                let touches = touches.into_iter().flatten().map(decrire);
                let mut touches = touches.collect::<Result<Vec<_>>>()?;
                touches.sort_by(|a, b| a.path.cmp(&b.path));
                Ok(touches)
            },
        )
        .await
    }

    /// The commits that touched a file, the latest first.
    pub(in crate::obrain) async fn historique_du_fichier(
        &self,
        chemin: &str,
        limite: i64,
    ) -> Result<Vec<FileHistoryEntry>> {
        let chemin = chemin.to_string();
        self.lire_le_graphe(
            move |etat| {
                etat.code.refus_si_quarantaine(
                    "CommitStore::get_file_history (quarantaine)",
                    [&chemin],
                )?;
                let ecartes: HashSet<NodeId> = etat.commits.ecartes().collect();
                Ok((noeud_du_fichier(etat, &chemin), ecartes))
            },
            move |db, (fichier, ecartes)| {
                let touches = fichier.map(|f| voisins(db, f, Direction::Incoming, TOUCHE));
                let decrire = |(noeud, arete)| {
                    if ecartes.contains(&noeud) {
                        return Err(anyhow!(
                            "commit {noeud:?} illisible à l'ouverture, en quarantaine : \
                             l'historique serait partiel"
                        ));
                    }
                    let commit = commit_du_moteur(db, noeud)?;
                    Ok(FileHistoryEntry {
                        hash: commit.hash,
                        message: commit.message,
                        author: commit.author,
                        timestamp: commit.timestamp,
                        additions: entier(db, arete, "additions"),
                        deletions: entier(db, arete, "deletions"),
                    })
                };
                let touches = touches.into_iter().flatten().map(decrire);
                let mut historique = touches.collect::<Result<Vec<_>>>()?;
                historique.sort_by(|a, b| (b.timestamp, &b.hash).cmp(&(a.timestamp, &a.hash)));
                Ok(limiter(historique, limite))
            },
        )
        .await
    }

    /// The pairs of a project counted at least `compte_min` times: the strongest first, then by paths.
    pub(in crate::obrain) async fn co_changements_du_projet(
        &self,
        projet: Uuid,
        compte_min: i64,
        limite: i64,
    ) -> Result<Vec<CoChangePair>> {
        self.lire_le_graphe(
            move |etat| Ok(Fichiers::du_projet(etat, projet)),
            move |db, fichiers| {
                let tenues = fichiers.co_changements(db, projet)?.into_iter();
                let mut fortes: Vec<_> = tenues.filter(|(_, (c, _))| *c >= compte_min).collect();
                // Stable: at equal counts, the order of the paths.
                fortes.sort_by_key(|(_, (compte, _))| std::cmp::Reverse(*compte));
                let decrire = |((a, b), (count, arete)): (Paire, (i64, EdgeId))| {
                    Ok(CoChangePair {
                        file_a: fichiers.chemins[a].clone(),
                        file_b: fichiers.chemins[b].clone(),
                        count,
                        last_at: vu_le(db, arete)?,
                    })
                };
                limiter(fortes, limite).into_iter().map(decrire).collect()
            },
        )
        .await
    }

    pub(super) async fn compter_les_co_changements(
        &self,
        projet: Uuid,
        compte_min: i64,
    ) -> Result<i64> {
        self.lire_le_graphe(
            move |etat| Ok(Fichiers::du_projet(etat, projet)),
            move |db, fichiers| {
                let tenues = fichiers.co_changements(db, projet)?;
                let fortes = tenues.values().filter(|(compte, _)| *compte >= compte_min);
                Ok(fortes.count() as i64)
            },
        )
        .await
    }

    /// The files that change with a file, `compte_min` times at least: the strongest first, then by
    /// path.
    pub(in crate::obrain) async fn co_changements_du_fichier(
        &self,
        chemin: &str,
        compte_min: i64,
        limite: i64,
    ) -> Result<Vec<CoChanger>> {
        const M: &str = "CommitStore::get_file_co_changers (quarantaine)";
        let lies = self.lies_au_fichier(chemin, M, CO_CHANGE, |db, path, arete| {
            Ok(CoChanger {
                path,
                count: compte(db, arete)?,
                last_at: vu_le(db, arete)?,
            })
        });
        let mut lies = lies.await?;
        lies.retain(|c| c.count >= compte_min);
        lies.sort_by(|a, b| (b.count, &a.path, &b.last_at).cmp(&(a.count, &b.path, &a.last_at)));
        Ok(limiter(un_par_fichier(lies, |c| &c.path), limite))
    }

    /// The files that co-changes lead to from a file: the best score first, then by path.
    pub(in crate::obrain) async fn co_changements_transitifs_du_fichier(
        &self,
        chemin: &str,
        score_min: f64,
        limite: i64,
    ) -> Result<Vec<TransitiveCoChanger>> {
        const M: &str = "CommitStore::get_file_transitive_co_changers (quarantaine)";
        let lies = self.lies_au_fichier(chemin, M, CO_CHANGE_TRANSITIF, |db, path, arete| {
            let Chaine { score, pas, via } = Chaine::lire(db, arete).ok_or_else(|| {
                anyhow!("arête {CO_CHANGE_TRANSITIF} {arete:?} : sans `score`, `depth` ou `via`")
            })?;
            Ok(TransitiveCoChanger {
                path,
                score,
                depth: pas,
                via,
            })
        });
        let mut lies = lies.await?;
        lies.retain(|c| c.score >= score_min);
        lies.sort_by(|a, b| {
            let score = b.score.total_cmp(&a.score);
            score.then_with(|| (&a.path, &a.via).cmp(&(&b.path, &b.via)))
        });
        Ok(limiter(un_par_fichier(lies, |c| &c.path), limite))
    }

    /// What the edges of this type say of the files at their other end.
    async fn lies_au_fichier<T: Send + 'static>(
        &self,
        chemin: &str,
        methode: &'static str,
        relation: &'static str,
        decrire: fn(&ObrainDB, String, EdgeId) -> Result<T>,
    ) -> Result<Vec<T>> {
        let chemin = chemin.to_string();
        self.lire_le_graphe(
            move |etat| {
                etat.code.refus_si_quarantaine(methode, [&chemin])?;
                Ok(noeud_du_fichier(etat, &chemin))
            },
            move |db, fichier| {
                let lies = fichier.map(|f| aretes_de_type(db, f, Direction::Both, relation));
                let lies = lies.into_iter().flatten();
                lies.map(|(autre, arete)| decrire(db, Lu::de(db, autre).requis("path")?, arete))
                    .collect()
            },
        )
        .await
    }

    /// The files that a task modifies, in path order.
    pub(in crate::obrain) async fn fichiers_de_la_tache(&self, tache: Uuid) -> Result<Vec<String>> {
        self.fichiers_par_la_tache(tache, 0).await
    }

    /// With the files that import them, directly or not, within three steps.
    pub(in crate::obrain) async fn impact_de_la_tache(&self, tache: Uuid) -> Result<Vec<String>> {
        self.fichiers_par_la_tache(tache, 3).await
    }

    async fn fichiers_par_la_tache(&self, tache: Uuid, pas: u32) -> Result<Vec<String>> {
        self.lire_le_graphe(
            move |etat| Ok(etat.taches.tache(tache)?.map(|e| e.noeud)),
            move |db, tache| {
                let modifies = tache.map(|t| voisins(db, t, Direction::Outgoing, MODIFIE));
                let modifies: Vec<NodeId> =
                    modifies.into_iter().flatten().map(|(n, _)| n).collect();
                let par_import = atteints(db, &modifies, Direction::Incoming, IMPORTE, pas);
                let noeuds = modifies.into_iter().chain(par_import);
                let chemins = noeuds.map(|n| Lu::de(db, n).requis("path"));
                let chemins = chemins.collect::<Result<BTreeSet<String>>>()?;
                Ok(chemins.into_iter().collect())
            },
        )
        .await
    }
}

/// The files that change with one of these, `compte_min` times at least: how many times with the one they
/// change the most with, and when for the last time. The strongest first, then the greatest path.
pub(in crate::obrain) fn changent_avec(
    db: &ObrainDB,
    fichiers: &BTreeSet<NodeId>,
    compte_min: i64,
    limite: i64,
) -> Result<Vec<CoChanger>> {
    let mut forts: BTreeMap<NodeId, (i64, Option<String>)> = BTreeMap::new();
    for fichier in fichiers {
        for (autre, arete) in aretes_de_type(db, *fichier, Direction::Both, CO_CHANGE) {
            let compte = compte(db, arete)?;
            if compte >= compte_min {
                let (fois, quand) = forts.entry(autre).or_default();
                *fois = compte.max(*fois);
                *quand = vu_le(db, arete)?.max(quand.take());
            }
        }
    }
    let dire = |(noeud, (count, last_at))| {
        Ok(CoChanger {
            path: Lu::de(db, noeud).requis("path")?,
            count,
            last_at,
        })
    };
    let mut forts = forts.into_iter().map(dire).collect::<Result<Vec<_>>>()?;
    forts.sort_by(|a, b| (b.count, &b.path).cmp(&(a.count, &a.path)));
    Ok(limiter(forts, limite))
}

// ============================================================================
// The transitive pairs
// ============================================================================

/// The path of co-changes between two files: `via`, the files it passes by, from the first to the last.
#[derive(Clone, PartialEq)]
struct Chaine<F> {
    score: f64,
    pas: i64,
    via: Vec<F>,
}

impl Chaine<usize> {
    fn nommee(&self, fichiers: &Fichiers) -> Chaine<String> {
        let nommer = |k: &usize| fichiers.chemins[*k].clone();
        Chaine {
            score: self.score,
            pas: self.pas,
            via: self.via.iter().map(nommer).collect(),
        }
    }
}

impl Chaine<String> {
    /// `None` for an edge that lacks one of these.
    fn lire(db: &ObrainDB, arete: EdgeId) -> Option<Self> {
        let via = propriete(db, arete, "via")?;
        let texte = |v: &Value| v.as_str().map(str::to_string);
        Some(Self {
            score: propriete(db, arete, "score")?.as_float64()?,
            pas: entier(db, arete, "depth")?,
            via: via.as_list()?.iter().map(texte).collect::<Option<_>>()?,
        })
    }
}

/// The pairs, among `n` files, that these co-changes link in two steps; then in three, when `pas`
/// allows it, for those that two do not link. Of several paths, the best score, then the first files.
fn transitifs(
    directs: &BTreeMap<Paire, (i64, EdgeId)>,
    n: usize,
    pas: i64,
    score_min: f64,
) -> BTreeMap<Paire, Chaine<usize>> {
    let fort = directs.values().map(|(compte, _)| *compte).max();
    let Some(fort) = fort.filter(|fort| *fort > 0) else {
        return BTreeMap::new();
    };
    let mut voisins: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for ((a, b), (compte, _)) in directs {
        let poids = *compte as f64 / fort as f64;
        voisins[*a].push((*b, poids));
        voisins[*b].push((*a, poids));
    }
    let mut trouves: BTreeMap<Paire, Chaine<usize>> = BTreeMap::new();
    let mut retenir = |a: usize, b: usize, score: f64, via: Vec<usize>| {
        if score < score_min || directs.contains_key(&(a, b)) {
            return;
        }
        let pas = via.len() as i64 + 1;
        let chaine = Chaine { score, pas, via };
        // The paths come in the order of their files: at equal scores, the first one stays.
        let meilleure = |tenue: &Chaine<usize>| pas == tenue.pas && score > tenue.score;
        match trouves.get(&(a, b)) {
            Some(tenue) if !meilleure(tenue) => {}
            _ => {
                trouves.insert((a, b), chaine);
            }
        }
    };
    // From the first file of the pair: each path is walked once.
    for a in 0..n {
        for (x, ax) in &voisins[a] {
            for (b, xb) in voisins[*x].iter().filter(|(b, _)| *b > a) {
                retenir(a, *b, ax * xb, vec![*x]);
            }
        }
    }
    if pas >= 3 {
        for a in 0..n {
            for (x, ax) in &voisins[a] {
                for (y, xy) in voisins[*x].iter().filter(|(y, _)| *y != a) {
                    for (b, yb) in voisins[*y].iter().filter(|(b, _)| *b > a && b != x) {
                        retenir(a, *b, ax * xy * yb, vec![*x, *y]);
                    }
                }
            }
        }
    }
    trouves
}

// ============================================================================
// At open
// ============================================================================

/// Before the projects are read: finishes the computations that a stop cut.
pub(in crate::obrain) fn achever(db: &ObrainDB, rapport: &mut RapportOuverture) {
    for projet in etiquettes::noeuds(db, "Project") {
        let Some(lu) = db.get_node(projet) else {
            continue;
        };
        if let Some(calcul) = lu.get_property(CALCUL).and_then(|v| v.as_str()) {
            let Ok(calcul) = serde_json::from_str::<Calcul>(calcul) else {
                rapport.en_quarantaine.push(format!(
                    "projet {projet:?} : `{CALCUL}` illisible, le calcul des co-changements \
                     commencé reste tel quel"
                ));
                continue;
            };
            let applique = calcul.appliquer(db, |geste| {
                if let Geste::Propriete(arete, cle, valeur) = geste {
                    // hors-poser: at open, before any write; opening makes it durable
                    db.set_edge_property(arete, cle, valeur);
                }
                Ok(())
            });
            if let Err(e) = applique {
                rapport.en_quarantaine.push(format!(
                    "projet {projet:?} : calcul des co-changements inachevé : {e:#}"
                ));
                continue;
            }
            let le = Value::from(calcul.le.to_rfc3339());
            // hors-poser: at open, before any write; opening makes it durable
            db.set_node_property(projet, CO_CHANGEMENTS_CALCULES, le);
            db.remove_node_property(projet, CALCUL);
            rapport.mises_a_jour_achevees += 1;
        }
        if lu.get_property(PARTIELS).is_some() {
            let id = lu.get_property("id").and_then(|v| v.as_str()?.parse().ok());
            for fichier in cibles(db, projet, CONTIENT) {
                let paires = aretes_de_type(db, fichier, Direction::Outgoing, CO_CHANGE_TRANSITIF);
                for (_, arete) in paires {
                    // Those of the project, and the one that the stop left without it.
                    let sienne = id.is_none_or(|id| est_du_projet(db, arete, id));
                    if sienne || propriete(db, arete, "project_id").is_none() {
                        db.delete_edge(arete);
                    }
                }
            }
            db.remove_node_property(projet, PARTIELS);
            rapport.suppressions_achevees += 1;
        }
    }
}
