//! `CommitStore` on obrain — the commits, and their links with a plan and with a task. What they say of
//! the files, and what the calls and the imports lead to, is read from the code graph
//! (`code/changements.rs`, `code/lectures.rs`), to which the methods of this trait delegate.
//!
//! Reference: `src/neo4j/commit.rs`, `src/neo4j/code.rs`.
//!
//! # Divergences from Neo4j, named
//!
//! - A commit whose `hash`/`message`/`author`/`timestamp` is missing, or whose
//!   `timestamp` does not parse, is quarantined at open; Neo4j reads a bad
//!   timestamp back as "now". Its hash stays RESERVED (as in `note.rs`): a
//!   second node of a hash quarantines the hash too, and `get_commit`,
//!   `create_commit`, `delete_commit` and `link_commit_to_plan` of a reserved
//!   hash refuse with its name — never "absent", never a duplicate node, never
//!   a deletion that leaves the quarantined node behind. The commits of a plan or
//!   of a task that a quarantined one is linked to refuse too: the list would be
//!   partial. So do the history of a file that it touched, and the co-changes of its
//!   project. `create_commit` is a MERGE on `hash` as Neo4j's is,
//!   so a commit registered twice is rewritten, never refused and never
//!   duplicated (`tests/store_conformance.rs::check_commit_upsert_on_hash`).
//!
//! # Storage, reads, atomicity
//!
//! A commit is one `Commit` node (`hash`, `message`, `author`, `timestamp`), with
//! the draft marker `_brouillon` written first and removed last, as in
//! `project.rs`; a creation killed half-way is deleted at open. A REWRITE of an
//! existing commit has no marker: each property is its own engine write, so a
//! crash in the middle may leave some of the new values next to some of the
//! old ones (each value whole). The commit still reads, and the next
//! registration of the same history rewrites it.
//!
//! `RESULTED_IN` and `RESOLVED_BY` are engine edges without a marker: an
//! interruption can leave a subset of them (as in `note.rs`), and the next call
//! re-runs. `RESOLVED_BY` carries who linked the commit (`source`), written after
//! the edge: cut between the two, the link is there and does not say, as the links
//! drawn before that property existed. The deletion of a commit has one,
//! `_suppression`, set first: opening finishes it, with every edge of the commit.
//!
//! The commits, and the `plan → commits` and `task → commits` maps, are served from
//! an in-memory index — never from the engine directly, which shows a write before it
//! is durable — decoded from the base at open and published after each durable write.
//! The history of a file reads the commits it needs from the engine, under the rule of
//! the code graph (`ObrainGraphStore::lire_le_graphe`): so a commit is written as the
//! code graph is.

use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::code::Demande;
use super::liens::{Coupe, Lie};
use super::project::CO_CHANGEMENTS_CALCULES;
use super::vues::voisins;
use super::{etiquettes, task, trace, Ecriture, Etat, ObrainGraphStore, RapportOuverture};
use crate::neo4j::models::*;
use crate::neo4j::traits::CommitStore;

const LABEL: &str = "Commit";
pub(super) const RESULTAT: &str = "RESULTED_IN";
pub(super) const RESOUT: &str = "RESOLVED_BY";
const BROUILLON: &str = "_brouillon";

/// The refusal of a hash reserved by a quarantined node (see `IndexCommits::reserves`).
fn refus_reserve<T>(methode: &'static str, hash: &str) -> Result<T> {
    // Not `NonPorte`: the method IS ported; this hash is what it refuses.
    Err(anyhow!(
        "{methode} : le hash {hash} est réservé : un nœud Commit de ce hash est sur disque, en quarantaine \
         depuis l'ouverture (illisible, ou second nœud du même hash). Il n'est ni lu, ni repris, \
         ni écrasé, ni supprimé : réparer la base à la main"
    ))
}

/// The domain value of a `Commit` node from a property lookup.
fn lire_commit(get: &dyn Fn(&str) -> Option<Value>) -> Result<CommitNode> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let hash = chaine("hash").ok_or_else(|| anyhow!("nœud Commit sans propriété `hash`"))?;
    let requise =
        |cle: &str| chaine(cle).ok_or_else(|| anyhow!("commit {hash} sans propriété `{cle}`"));
    let message = requise("message")?;
    let author = requise("author")?;
    let timestamp = super::date_propriete(get, "timestamp")?
        .ok_or_else(|| anyhow!("commit {hash} sans propriété `timestamp`"))?;
    Ok(CommitNode {
        hash,
        message,
        author,
        timestamp,
    })
}

/// A commit, read from the engine.
pub(super) fn commit_du_moteur(db: &ObrainDB, noeud: NodeId) -> Result<CommitNode> {
    Ok(EntreeCommit::decoder(db, noeud)?.commit)
}

/// One commit: where it lives in the base, and its decoded value.
pub(super) struct EntreeCommit {
    noeud: NodeId,
    commit: CommitNode,
}

impl EntreeCommit {
    fn decoder(db: &ObrainDB, noeud: NodeId) -> Result<Self> {
        let n = db
            .get_node(noeud)
            .ok_or_else(|| anyhow!("nœud Commit {noeud:?} indexé mais absent de la base"))?;
        let get = |cle: &str| {
            n.get_property(cle)
                .filter(|v| !matches!(v, Value::Null))
                .cloned()
        };
        Ok(Self {
            noeud,
            commit: lire_commit(&get)?,
        })
    }
}

/// In-memory indexes of the commit domain, rebuilt at open.
#[derive(Default)]
pub(super) struct IndexCommits {
    par_hash: HashMap<String, EntreeCommit>,
    /// The reverse map: engine node → hash.
    par_noeud: HashMap<NodeId, String>,
    /// `RESULTED_IN`: plan node → the hashes of its commits.
    resultats: HashMap<NodeId, HashSet<String>>,
    /// `RESOLVED_BY`: task node → the hashes of its commits → the edges (one, unless the
    /// base was written elsewhere).
    resolutions: HashMap<NodeId, HashMap<String, Vec<EdgeId>>>,
    /// The plan and task nodes linked to a commit in quarantine, with why.
    incomplets: HashMap<NodeId, Vec<String>>,
    /// The hashes of the `Commit` nodes quarantined at open (unreadable, or a
    /// second node of a hash): RESERVED. `get_commit`, `create_commit` and
    /// `delete_commit` of such a hash refuse by name — never "absent", never a
    /// second node, never a deletion that leaves the quarantined node behind —
    /// until the base is repaired by hand. As `note.rs` and `chat.rs`.
    reserves: HashSet<String>,
    /// The `Commit` nodes that are not served: those of `reserves`, and those without a hash.
    ecartes: Vec<NodeId>,
}

impl IndexCommits {
    /// The node of a commit; `None` when the base holds none of this hash. `Err` when the hash
    /// is reserved by a quarantined node.
    pub(super) fn noeud_de(&self, hash: &str) -> Result<Option<NodeId>> {
        if self.reserves.contains(hash) {
            return refus_reserve("liens", hash);
        }
        Ok(self.par_hash.get(hash).map(|e| e.noeud))
    }

    /// The commit at this node, if this index serves it.
    pub(super) fn hash_du_noeud(&self, noeud: NodeId) -> Option<String> {
        self.par_noeud.get(&noeud).cloned()
    }

    pub(super) fn commit(&self, hash: &str) -> Option<&CommitNode> {
        self.par_hash.get(hash).map(|e| &e.commit)
    }

    /// The nodes that opening quarantined: what stands on a commit must not answer without them.
    pub(super) fn ecartes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.ecartes.iter().copied()
    }

    /// The commits later than this date.
    pub(super) fn depuis(&self, date: DateTime<Utc>) -> impl Iterator<Item = NodeId> + '_ {
        let commits = self.par_hash.values();
        commits
            .filter(move |e| e.commit.timestamp > date)
            .map(|e| e.noeud)
    }

    /// The commits of the plan or of the task at `source`, the latest first. `Err` when it is
    /// linked to one that opening quarantined.
    pub(super) fn de(&self, source: NodeId) -> Result<Vec<CommitNode>> {
        if let Some(raisons) = self.incomplets.get(&source) {
            return Err(anyhow!(
                "commit(s) en quarantaine, non lu(s) à l'ouverture ({}) ; la liste serait \
                 partielle, elle est refusée",
                raisons.join(" ; ")
            ));
        }
        let du_plan = self.resultats.get(&source).into_iter().flatten();
        let de_la_tache = self.resolutions.get(&source).into_iter();
        let hashes = du_plan.chain(de_la_tache.flat_map(HashMap::keys));
        let mut commits: Vec<CommitNode> = hashes.filter_map(|h| self.commit(h).cloned()).collect();
        commits.sort_by(|a, b| (b.timestamp, b.hash.as_str()).cmp(&(a.timestamp, a.hash.as_str())));
        Ok(commits)
    }

    /// A deleted task or plan is gone, with its links.
    pub(super) fn oublier_source(&mut self, noeud: NodeId) {
        self.resultats.remove(&noeud);
        self.resolutions.remove(&noeud);
        self.incomplets.remove(&noeud);
    }

    /// Rebuild the index from the persisted nodes and edges at open.
    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Result<Self> {
        let store = db.store();
        let mut index = Self::default();

        // Commits.
        for noeud in etiquettes::noeuds(db, LABEL) {
            let Some(n) = db.get_node(noeud) else {
                rapport
                    .en_quarantaine
                    .push(format!("nœud Commit {noeud:?} : illisible"));
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            if get(BROUILLON).is_some() || (n.properties.is_empty() && store.out_degree(noeud) == 0)
            {
                for (_, arete) in store.edges_from(noeud, Direction::Outgoing) {
                    db.delete_edge(arete);
                }
                for (_, arete) in store.edges_from(noeud, Direction::Incoming) {
                    db.delete_edge(arete);
                }
                db.delete_node(noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            }
            if get(trace::COMMENCE).is_some() {
                // A link to a file that a stop cut (`code/aretes.rs`).
                trace::achever(db, noeud, rapport);
            }
            let commit = match lire_commit(&get) {
                Ok(c) => c,
                Err(e) => {
                    rapport
                        .en_quarantaine
                        .push(format!("nœud Commit {noeud:?} : {e}"));
                    if let Some(hash) = get("hash").and_then(|v| v.as_str().map(str::to_string)) {
                        index.reserves.insert(hash);
                    }
                    continue;
                }
            };
            if index.par_hash.contains_key(&commit.hash) {
                rapport.en_quarantaine.push(format!(
                    "nœud Commit {noeud:?} : hash {} déjà pris",
                    commit.hash
                ));
                index.reserves.insert(commit.hash.clone());
                continue;
            }
            for (source, arete) in store.edges_from(noeud, Direction::Incoming) {
                let hash = commit.hash.clone();
                match db.get_edge(arete).map(|e| e.edge_type.to_string()) {
                    Some(t) if t == RESULTAT => {
                        index.resultats.entry(source).or_default().insert(hash);
                    }
                    Some(t) if t == RESOUT => index
                        .resolutions
                        .entry(source)
                        .or_default()
                        .entry(hash)
                        .or_default()
                        .push(arete),
                    _ => {}
                }
            }
            index.par_noeud.insert(noeud, commit.hash.clone());
            index
                .par_hash
                .insert(commit.hash.clone(), EntreeCommit { noeud, commit });
        }

        // A reserved hash is not served, even when one of its nodes decoded: two
        // nodes of one hash are ambiguous, and a quarantined one must not be
        // shadowed by a readable twin.
        for hash in &index.reserves {
            if let Some(e) = index.par_hash.remove(hash) {
                index.par_noeud.remove(&e.noeud);
            }
            for hashes in index.resultats.values_mut() {
                hashes.remove(hash);
            }
            for hashes in index.resolutions.values_mut() {
                hashes.remove(hash);
            }
        }
        // What is linked to a node that is not served would miss it.
        for noeud in etiquettes::noeuds(db, LABEL) {
            if index.par_noeud.contains_key(&noeud) {
                continue;
            }
            index.ecartes.push(noeud);
            for (source, arete) in store.edges_from(noeud, Direction::Incoming) {
                let lien = db
                    .get_edge(arete)
                    .map(|e| e.edge_type.to_string())
                    .filter(|t| t == RESULTAT || t == RESOUT);
                if let Some(t) = lien {
                    index
                        .incomplets
                        .entry(source)
                        .or_default()
                        .push(format!("{t} vers le nœud Commit {noeud:?}"));
                }
            }
        }

        Ok(index)
    }
}

/// How many commits a section deletes.
const PAR_SECTION: usize = 500;

impl ObrainGraphStore {
    /// Deletes these commits with their links, by sections. The marker goes first on each: a deletion that a
    /// stop cut is finished at open, it never leaves a release or a plan without a commit that is there.
    pub(super) async fn supprimer_les_commits(&self, hashes: Vec<String>) -> Result<()> {
        for section in hashes.chunks(PAR_SECTION) {
            let section = section.to_vec();
            self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
                let mut commits = Vec::new();
                {
                    let etat = w.index()?;
                    for hash in section {
                        if etat.commits.reserves.contains(&hash) {
                            return refus_reserve("CommitStore::delete_commit", &hash);
                        }
                        let commit = etat.commits.par_hash.get(&hash);
                        commits.extend(commit.map(|e| (hash, e.noeud)));
                    }
                }
                let noeuds: Vec<NodeId> = commits.iter().map(|(_, noeud)| *noeud).collect();
                w.verifier_vivants(&noeuds, "suppression de commits")?;
                let db = w.db;
                let sources = |noeud: &NodeId| -> Vec<NodeId> {
                    let entrant = |lien| voisins(db, *noeud, Direction::Incoming, lien);
                    let liens = [RESULTAT, RESOUT].into_iter().flat_map(entrant);
                    liens.map(|(source, _)| source).collect()
                };
                let sources: Vec<Vec<NodeId>> = noeuds.iter().map(sources).collect();
                task::ecritures(w, |w| {
                    for noeud in noeuds {
                        w.etape()?;
                        w.poser(noeud, task::SUPPRESSION, Value::from(true));
                        task::detacher(w, noeud)?;
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for ((hash, noeud), sources) in commits.into_iter().zip(sources) {
                    let idx = &mut etat.commits;
                    idx.par_hash.remove(&hash);
                    idx.par_noeud.remove(&noeud);
                    for source in sources {
                        if let Some(siens) = idx.resultats.get_mut(&source) {
                            siens.remove(&hash);
                        }
                        if let Some(siens) = idx.resolutions.get_mut(&source) {
                            siens.remove(&hash);
                        }
                    }
                    etat.liens.oublier(&Lie::Commit(hash));
                }
                Ok(())
            })
            .await?;
        }
        Ok(())
    }
}

impl ObrainGraphStore {
    /// A commit is linked to few things: the link is looked for from it.
    pub(super) async fn delier_tache_commit(&self, tache: Uuid, hash: &str) -> Result<bool> {
        let (cherche, oublie) = (hash.to_string(), hash.to_string());
        let trouver = move |etat: &Etat| {
            let tache = etat.taches.tache(tache)?.map(|e| e.noeud);
            let ends = etat.commits.noeud_de(&cherche)?.zip(tache);
            Ok(ends.map(|(pres, loin)| Coupe {
                pres,
                sens: Direction::Incoming,
                relation: RESOUT,
                loin: Some(loin),
            }))
        };
        self.couper(trouver, move |etat| {
            let noeud = etat.taches.tache(tache).ok().flatten().map(|e| e.noeud);
            let siens = noeud.and_then(|noeud| etat.commits.resolutions.get_mut(&noeud));
            if let Some(siens) = siens {
                siens.remove(&oublie);
            }
        })
        .await
    }

    pub(super) async fn delier_plan_commit(&self, plan: Uuid, hash: &str) -> Result<bool> {
        let (cherche, oublie) = (hash.to_string(), hash.to_string());
        let trouver = move |etat: &Etat| {
            let ends = etat.commits.noeud_de(&cherche)?;
            let ends = ends.zip(etat.plans.noeud_de(plan));
            Ok(ends.map(|(pres, loin)| Coupe {
                pres,
                sens: Direction::Incoming,
                relation: RESULTAT,
                loin: Some(loin),
            }))
        };
        self.couper(trouver, move |etat| {
            let noeud = etat.plans.noeud_de(plan);
            let siens = noeud.and_then(|noeud| etat.commits.resultats.get_mut(&noeud));
            if let Some(siens) = siens {
                siens.remove(&oublie);
            }
        })
        .await
    }
}

#[async_trait]
impl CommitStore for ObrainGraphStore {
    async fn find_dependent_files(
        &self,
        file_path: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<String>> {
        self.fichiers_dependants(file_path, depth, project_id).await
    }

    async fn find_impacted_files(
        &self,
        file_path: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<String>> {
        self.fichiers_atteints(file_path, depth, project_id).await
    }

    async fn link_task_to_files(&self, task_id: Uuid, file_paths: &[String]) -> Result<()> {
        let modifie = |chemin: &String| Demande::Modification {
            tache: task_id,
            fichier: chemin.clone(),
        };
        self.lier_le_code(file_paths.iter().map(modifie).collect())
            .await
    }

    async fn create_commit(&self, commit: &CommitNode) -> Result<()> {
        let c = commit.clone();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let proprietes = vec![
                ("hash", Value::from(c.hash.clone())),
                ("message", Value::from(c.message.clone())),
                ("author", Value::from(c.author.clone())),
                ("timestamp", Value::from(c.timestamp.to_rfc3339())),
            ];
            // `create_commit` is a MERGE on `hash`, as Neo4j's (`MERGE
            // (c:Commit {hash}) SET ...`) and the mock's `insert`: re-registering
            // a commit that is already there rewrites its three values. It must
            // not fail — a re-sync of the same history stops on the first commit
            // it meets twice — and it must not make a second node, or
            // `get_commit` answers whichever one it meets first.
            let existant = {
                let etat = w.index()?;
                if etat.commits.reserves.contains(&c.hash) {
                    return refus_reserve("CommitStore::create_commit", &c.hash);
                }
                etat.commits.par_hash.get(&c.hash).map(|e| e.noeud)
            };
            if let Some(noeud) = existant {
                // A rewrite has no draft marker to lean on, and the properties
                // are separate engine writes: a crash between them can leave
                // some new values next to some old ones (each whole). The
                // commit still reads; the next registration rewrites it.
                for (cle, valeur) in proprietes {
                    w.poser(noeud, cle, valeur);
                }
                w.rendre_durable()?;
                let entree = w.apres_ecriture(EntreeCommit::decoder(w.db, noeud))?;
                w.index_mut()?
                    .commits
                    .par_hash
                    .insert(c.hash.clone(), entree);
                return Ok(());
            }
            let noeud = etiquettes::nouveau(w, LABEL);
            w.poser(noeud, BROUILLON, Value::from(true));
            for (cle, valeur) in proprietes {
                w.poser(noeud, cle, valeur);
            }
            w.etape()?;
            w.db.remove_node_property(noeud, BROUILLON);
            let entree = w.apres_ecriture(EntreeCommit::decoder(w.db, noeud))?;
            w.rendre_durable()?;
            let hash = c.hash.clone();
            w.index_mut()?.commits.par_noeud.insert(noeud, hash.clone());
            w.index_mut()?.commits.par_hash.insert(hash, entree);
            Ok(())
        })
        .await
    }

    async fn get_commit(&self, hash: &str) -> Result<Option<CommitNode>> {
        self.lire(|_, etat| {
            if etat.commits.reserves.contains(hash) {
                return refus_reserve("CommitStore::get_commit", hash);
            }
            Ok(etat.commits.par_hash.get(hash).map(|e| e.commit.clone()))
        })
    }

    async fn link_commit_to_task(&self, commit_hash: &str, task_id: Uuid) -> Result<()> {
        self.link_commit_to_task_from(commit_hash, task_id, "declared")
            .await
    }

    async fn link_commit_to_task_from(
        &self,
        commit_hash: &str,
        task_id: Uuid,
        source: &str,
    ) -> Result<()> {
        let (hash, source) = (commit_hash.to_string(), source.to_string());
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (tache, commit, mut aretes) = {
                    let etat = w.index()?;
                    // Neo4j's `MATCH`: an absent end links nothing.
                    let Some(t) = etat.taches.tache(task_id)?.map(|e| e.noeud) else {
                        return Ok(());
                    };
                    let Some(c) = etat.commits.noeud_de(&hash)? else {
                        return Ok(());
                    };
                    let liens = etat.commits.resolutions.get(&t);
                    (t, c, liens.and_then(|m| m.get(&hash)).cloned())
                };
                task::ecritures(w, |w| {
                    if aretes.is_none() {
                        w.etape()?;
                        aretes = Some(vec![w.db.create_edge(tache, commit, RESOUT)]);
                    }
                    for arete in aretes.iter().flatten() {
                        w.etape()?;
                        w.poser_arete(*arete, "source", Value::from(source.clone()));
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                w.index_mut()?
                    .commits
                    .resolutions
                    .entry(tache)
                    .or_default()
                    .insert(hash, aretes.unwrap_or_default());
                Ok(())
            },
        )
        .await
    }

    async fn link_commit_to_plan(&self, commit_hash: &str, plan_id: Uuid) -> Result<()> {
        let hash = commit_hash.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (plan_noeud, commit_noeud) = {
                    let etat = w.index()?;
                    let Some(pn) = etat.plans.noeud_de(plan_id) else {
                        return Ok(());
                    };
                    if etat.commits.reserves.contains(&hash) {
                        return refus_reserve("CommitStore::link_commit_to_plan", &hash);
                    }
                    let Some(cn) = etat.commits.par_hash.get(&hash).map(|e| e.noeud) else {
                        return Ok(());
                    };
                    // MERGE is idempotent: an existing RESULTED_IN edge is kept.
                    if etat
                        .commits
                        .resultats
                        .get(&pn)
                        .is_some_and(|h| h.contains(&hash))
                    {
                        return Ok(());
                    }
                    (pn, cn)
                };
                w.db.create_edge(plan_noeud, commit_noeud, RESULTAT);
                w.rendre_durable()?;
                w.index_mut()?
                    .commits
                    .resultats
                    .entry(plan_noeud)
                    .or_default()
                    .insert(hash);
                Ok(())
            },
        )
        .await
    }

    async fn get_task_commits(&self, task_id: Uuid) -> Result<Vec<CommitNode>> {
        self.lire(|_, etat| match etat.taches.tache(task_id)? {
            Some(tache) => etat.commits.de(tache.noeud),
            None => Ok(Vec::new()),
        })
    }

    async fn get_plan_commits(&self, plan_id: Uuid) -> Result<Vec<CommitNode>> {
        self.lire(|_, etat| match etat.plans.noeud_de(plan_id) {
            Some(plan) => etat.commits.de(plan),
            None => Ok(Vec::new()),
        })
    }

    async fn delete_commit(&self, hash: &str) -> Result<()> {
        self.supprimer_les_commits(vec![hash.to_string()]).await
    }

    async fn create_commit_touches(
        &self,
        commit_hash: &str,
        files: &[FileChangedInfo],
    ) -> Result<()> {
        let touche = |fichier: &FileChangedInfo| Demande::Touche {
            commit: commit_hash.to_string(),
            fichier: fichier.clone(),
        };
        self.lier_le_code(files.iter().map(touche).collect()).await
    }

    async fn get_commit_files(&self, commit_hash: &str) -> Result<Vec<CommitFileInfo>> {
        self.fichiers_du_commit(commit_hash).await
    }

    async fn get_file_history(
        &self,
        file_path: &str,
        limit: Option<i64>,
    ) -> Result<Vec<FileHistoryEntry>> {
        self.historique_du_fichier(file_path, limit.unwrap_or(50))
            .await
    }

    async fn ping_freshness_for_files(&self, file_paths: &[String]) -> Result<usize> {
        self.dater_les_notes_des_fichiers(file_paths).await
    }

    async fn compute_co_changed(
        &self,
        project_id: Uuid,
        since: Option<DateTime<Utc>>,
        min_count: i64,
        max_relations: i64,
    ) -> Result<i64> {
        self.calculer_les_co_changements(project_id, since, min_count, max_relations)
            .await
    }

    async fn update_project_co_change_timestamp(&self, id: Uuid) -> Result<()> {
        self.horodater(id, CO_CHANGEMENTS_CALCULES).await
    }

    async fn get_co_change_graph(
        &self,
        project_id: Uuid,
        min_count: i64,
        limit: i64,
    ) -> Result<Vec<CoChangePair>> {
        self.co_changements_du_projet(project_id, min_count, limit)
            .await
    }

    async fn get_file_co_changers(
        &self,
        file_path: &str,
        min_count: i64,
        limit: i64,
    ) -> Result<Vec<CoChanger>> {
        self.co_changements_du_fichier(file_path, min_count, limit)
            .await
    }

    async fn compute_co_changed_transitive(
        &self,
        project_id: Uuid,
        max_depth: i64,
        min_score: f64,
    ) -> Result<i64> {
        self.calculer_les_co_changements_transitifs(project_id, max_depth, min_score)
            .await
    }

    async fn get_file_transitive_co_changers(
        &self,
        file_path: &str,
        min_score: f64,
        limit: i64,
    ) -> Result<Vec<TransitiveCoChanger>> {
        self.co_changements_transitifs_du_fichier(file_path, min_score, limit)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::models::{PlanNode, PlanStatus};
    use crate::neo4j::traits::PlanStore;

    fn un_commit(hash: &str, decalage: i64) -> CommitNode {
        CommitNode {
            hash: hash.to_string(),
            message: format!("message {hash}"),
            author: "test".to_string(),
            timestamp: chrono::TimeZone::timestamp_opt(&Utc, 1_700_000_000 + decalage, 0).unwrap(),
        }
    }

    fn un_plan(project_id: Option<Uuid>) -> PlanNode {
        PlanNode {
            id: Uuid::new_v4(),
            title: "plan".to_string(),
            description: "description".to_string(),
            status: PlanStatus::Draft,
            created_at: Utc::now(),
            created_by: "test".to_string(),
            priority: 1,
            project_id,
            execution_context: None,
            persona: None,
        }
    }

    #[tokio::test]
    async fn cycle_de_vie_d_un_commit() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let c = un_commit("abc", 0);
        store.create_commit(&c).await.unwrap();
        assert_eq!(
            store.get_commit("abc").await.unwrap().unwrap().message,
            "message abc"
        );
        assert!(store.get_commit("absent").await.unwrap().is_none());
        store.delete_commit("abc").await.unwrap();
        assert!(store.get_commit("abc").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn commit_lie_a_un_plan() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let plan = un_plan(None);
        store.create_plan(&plan).await.unwrap();
        let c = un_commit("def", 0);
        store.create_commit(&c).await.unwrap();
        store.link_commit_to_plan("def", plan.id).await.unwrap();
        // idempotent: a MERGE. Counted in the ENGINE — the index is a set, it
        // would hide a second edge.
        store.link_commit_to_plan("def", plan.id).await.unwrap();
        let commits = store.get_plan_commits(plan.id).await.unwrap();
        assert_eq!(commits.len(), 1);
        assert_eq!(commits[0].hash, "def");
        assert_eq!(
            aretes_resultat(&store, "def"),
            1,
            "une seule arête RESULTED_IN"
        );
    }

    /// The RESULTED_IN edges of the commit `hash`, counted in the engine.
    fn aretes_resultat(store: &ObrainGraphStore, hash: &str) -> usize {
        let noeud = store
            .interne
            .etat
            .read()
            .unwrap()
            .commits
            .par_hash
            .get(hash)
            .unwrap()
            .noeud;
        let db = &store.interne.db;
        db.store()
            .edges_from(noeud, Direction::Incoming)
            .into_iter()
            .filter(|(_, a)| {
                db.get_edge(*a)
                    .is_some_and(|e| e.edge_type.as_str() == RESULTAT)
            })
            .count()
    }

    /// A `Commit` node quarantined at open (here: an unreadable `timestamp`)
    /// keeps its hash RESERVED: `get_commit` / `create_commit` / `delete_commit`
    /// of that hash refuse by name, and none of them makes a second node of the
    /// hash or answers as if it were absent.
    #[tokio::test]
    async fn le_hash_d_un_commit_en_quarantaine_reste_reserve() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        {
            let store = ouvrir(&chemin, true);
            store
                .ecrire(
                    || (),
                    |(), w: &mut Ecriture<'_>| {
                        let n = etiquettes::nouveau(w, LABEL);
                        for (cle, valeur) in [
                            ("hash", "q"),
                            ("message", "m"),
                            ("author", "a"),
                            ("timestamp", "pas une date"),
                        ] {
                            w.poser(n, cle, Value::from(valeur));
                        }
                        w.rendre_durable()
                    },
                )
                .await
                .unwrap();
            store.close().await.unwrap();
        }
        let store = ouvrir(&chemin, false);
        assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
        let erreur = store
            .get_commit("q")
            .await
            .expect_err("get d'un hash réservé");
        assert!(format!("{erreur:#}").contains("réservé"), "{erreur:#}");
        let erreur = store
            .create_commit(&un_commit("q", 0))
            .await
            .expect_err("create d'un hash réservé");
        assert!(format!("{erreur:#}").contains("réservé"), "{erreur:#}");
        let erreur = store
            .delete_commit("q")
            .await
            .expect_err("delete d'un hash réservé");
        assert!(format!("{erreur:#}").contains("réservé"), "{erreur:#}");
        let plan = un_plan(None);
        store.create_plan(&plan).await.unwrap();
        let erreur = store
            .link_commit_to_plan("q", plan.id)
            .await
            .expect_err("lien d'un hash réservé");
        assert!(format!("{erreur:#}").contains("réservé"), "{erreur:#}");
        assert_eq!(
            etiquettes::noeuds(&store.interne.db, LABEL).len(),
            1,
            "aucun second nœud Commit pour le hash réservé"
        );
        // Another hash is served as usual.
        store.create_commit(&un_commit("r", 0)).await.unwrap();
        assert!(store.get_commit("r").await.unwrap().is_some());
    }

    /// `create_commit` is a MERGE on `hash`, as Neo4j's and the mock's: a commit
    /// registered twice is rewritten, not refused and not duplicated — a second
    /// node would be caught at the next open as "hash déjà pris".
    #[tokio::test]
    async fn deux_creations_du_meme_commit_le_reecrivent_sans_le_dupliquer() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().to_path_buf();
        let premier = un_commit("merge", 0);
        let mut second = premier.clone();
        second.message = "message réécrit".to_string();
        second.author = "quelqu'un d'autre".to_string();
        second.timestamp = premier.timestamp + chrono::Duration::seconds(60);
        {
            let store = ObrainGraphStore::ouvrir(
                chemin.clone(),
                crate::obrain::Durabilite::Wal,
                true,
                None,
            )
            .unwrap();
            store.create_commit(&premier).await.unwrap();
            store.create_commit(&second).await.unwrap();
            assert_eq!(
                store.get_commit("merge").await.unwrap().unwrap().message,
                "message réécrit",
                "la seconde création réécrit le nœud existant"
            );
            store.close().await.unwrap();
        }
        let store =
            ObrainGraphStore::ouvrir(chemin, crate::obrain::Durabilite::Wal, false, None).unwrap();
        let rapport = store.rapport_d_ouverture().clone();
        assert!(
            rapport.en_quarantaine.is_empty(),
            "un second nœud Commit pour le même hash serait mis en quarantaine : {rapport:?}"
        );
        let relu = store.get_commit("merge").await.unwrap().unwrap();
        assert_eq!(
            (relu.message.as_str(), relu.author.as_str(), relu.timestamp),
            ("message réécrit", "quelqu'un d'autre", second.timestamp),
            "et les trois valeurs ont survécu à la fermeture"
        );
    }

    fn ouvrir(chemin: &std::path::Path, creer: bool) -> ObrainGraphStore {
        let durabilite = crate::obrain::Durabilite::Wal;
        ObrainGraphStore::ouvrir(chemin.to_path_buf(), durabilite, creer, None).unwrap()
    }

    /// The reads are served from the index published AFTER the durability step,
    /// never from the engine, which shows a write as soon as it is made: while a
    /// write is between its engine writes and its fsync, a reader sees the state
    /// before it.
    #[tokio::test]
    async fn les_lectures_ne_voient_pas_une_ecriture_pas_encore_durable() {
        let store = std::sync::Arc::new(ObrainGraphStore::open_temporary().unwrap());
        let plan = un_plan(None);
        store.create_plan(&plan).await.unwrap();
        store.create_commit(&un_commit("lent", 0)).await.unwrap();

        let (arrivee, attente) = tokio::sync::oneshot::channel();
        let (reprendre, reprise) = std::sync::mpsc::channel();
        *store.interne.pause_durabilite.lock().unwrap() = Some((arrivee, reprise));
        let ecrivain = {
            let s = store.clone();
            let plan_id = plan.id;
            tokio::spawn(async move { s.link_commit_to_plan("lent", plan_id).await })
        };
        tokio::time::timeout(std::time::Duration::from_secs(30), attente)
            .await
            .unwrap()
            .unwrap();
        // A regression could hold the index lock over the durability step.
        // Read on the blocking pool so the timeout can still release the writer.
        let lecture = {
            let s = store.clone();
            let plan_id = plan.id;
            let runtime = tokio::runtime::Handle::current();
            tokio::task::spawn_blocking(move || runtime.block_on(s.get_plan_commits(plan_id)))
        };
        let lu = tokio::time::timeout(std::time::Duration::from_secs(30), lecture).await;
        let reprise = reprendre.send(());
        let ecrit = tokio::time::timeout(std::time::Duration::from_secs(30), ecrivain).await;
        assert!(
            lu.expect("RESULTED_IN : lecture bloquée pendant la durabilité")
                .unwrap()
                .unwrap()
                .is_empty(),
            "RESULTED_IN lu avant d'être durable"
        );
        reprise.unwrap();
        ecrit
            .expect("RESULTED_IN : écriture bloquée après la reprise")
            .unwrap()
            .unwrap();
        assert_eq!(store.get_plan_commits(plan.id).await.unwrap().len(), 1);
    }

    // ------------------------------------------------------------------
    // Values above the blob threshold: the write that carries them (or
    // replaces one) pays the FULL flush. Observed without `close()`, through
    // the engine's own fsync counter: a full flush runs more of them than the
    // WAL fsync alone (as `tests/obrain_backend.rs`).
    // ------------------------------------------------------------------

    fn fsyncs(store: &ObrainGraphStore) -> u64 {
        store.fsyncs_du_wal().expect("une base persistante")
    }

    /// The commit message: 256 bytes is the WAL fsync, 257 the full flush, on
    /// creation; and a rewrite that REPLACES a long message by a short one pays
    /// it too (the old slot is cleared).
    #[tokio::test]
    async fn un_message_long_ne_paie_pas_de_flush_complet() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let mut court = un_commit("court", 0);
        court.message = "x".repeat(256);
        let t = fsyncs(&store);
        store.create_commit(&court).await.unwrap();
        let cout_court = fsyncs(&store) - t;
        let mut long = un_commit("long", 0);
        long.message = "x".repeat(257);
        let t = fsyncs(&store);
        store.create_commit(&long).await.unwrap();
        let cout_long = fsyncs(&store) - t;
        assert_eq!(cout_long, cout_court, "{cout_long} contre {cout_court}");
        long.message = "court désormais".to_string();
        let t = fsyncs(&store);
        store.create_commit(&long).await.unwrap();
        let cout_remplacement = fsyncs(&store) - t;
        let t = fsyncs(&store);
        store.create_commit(&court).await.unwrap(); // short over short
        let cout_court_sur_court = fsyncs(&store) - t;
        assert_eq!(
            cout_remplacement, cout_court_sur_court,
            "l'ancienne valeur longue compte : {cout_remplacement} contre {cout_court_sur_court}"
        );
    }
}
