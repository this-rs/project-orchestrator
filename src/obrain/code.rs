//! `CodeStore` on obrain — the code graph: the files, their symbols, what links them, and the three
//! project switches the contract keeps here.
//!
//! Reference: `src/neo4j/code.rs`. The files and what they belong to are below; the symbols are in
//! `code/symboles.rs`, the calls, imports and inheritance in `code/aretes.rs`, the reads of all this in
//! `code/lectures.rs`, the deletions and the cleanings in `code/nettoyage.rs`, and what the commits and
//! the tasks say of the files (`CommitStore`, `PlanStore`) in `code/changements.rs`. What the analysis of
//! the code takes and writes is in `code/analyse.rs`, the scores in `code/mesures.rs`, the context cards
//! in `code/cartes.rs`, the processes in `code/processus.rs`.
//!
//! # A sync that stops
//!
//! The sync (`src/orchestrator/runner.rs`) writes a file with an empty hash, then its symbols and what
//! links them, then the file again with its hash. A sync cut anywhere leaves a file that the next one
//! reads again: that hash is what says that a file is done. Opening keeps that promise
//! (`symboles.rs`): a file whose symbols were being written loses its hash.
//!
//! # Storage
//!
//! A file is one `File` node (`path`, `language`, `hash`, `last_parsed`, `project_id`).
//! Its membership of a project is a real `Project -[:CONTAINS]-> File` edge, as in
//! Neo4j: `list_project_files`, `count_project_files` and `delete_stale_files` read it,
//! while the `project_id` PROPERTY (what `get_file`, `find_files_by_path_suffix` and the
//! per-project language statistics read) can differ from it, exactly as in Neo4j
//! (`link_file_to_project` adds an edge and leaves the property alone). The reads of the files are
//! served from an in-memory index (path → file, project → paths) rebuilt at open by one
//! scan of the `File` label and one read of each project's `CONTAINS` edges. The symbols are not in
//! it: they are read from the engine. What finds one by its name is in `code/noms.rs`.
//!
//! Writes follow the pattern of the other domains: one writer, the draft marker
//! `_brouillon` removed last (a creation killed half-way is deleted at open, with its
//! edge), one WAL fsync per section (a value the WAL does not recover is flushed by
//! `Ecriture::poser`, see `mod.rs`), publication to the index only after durability. A batch of files
//! is ONE writer section and ONE fsync.
//!
//! # Differences with the Neo4j adapter (`src/neo4j/code.rs`), all named
//!
//! - **Identity is the path.** Neo4j keys a file on `uid` = `PathPolicy::uid(project,
//!   relative path)` and adopts a node already at that path. Here there is no `uid`: the
//!   path is the key, which is what Neo4j's own `file_path` uniqueness constraint
//!   amounts to. Two projects upserting the same path therefore share ONE node whose
//!   `project_id` is the last writer's, and both projects `CONTAIN` it (as in Neo4j
//!   after adoption). The uid-based re-mounting of a repository (same relative path
//!   under another root) is NOT reproduced: it is a decision about the identity of files,
//!   not a port.
//! - **A stored node that does not decode is quarantined** (`last_parsed` unreadable, a
//!   missing property) instead of being read with "now" as its date, and so is a second
//!   node at a path already taken. It then counts in no read. Its PATH (when it has a
//!   readable one) stays known to the index. Writing the file again repairs a node that did not decode:
//!   it is given every property, and served. A DUPLICATE is not repaired by a write: every write and
//!   every deletion that touches its path refuses by name (`CodeStore::<method> (quarantaine)`), before
//!   writing anything, for deleting the node that is served would let the
//!   duplicate come back as the file at the next open. So does a deletion of a path that did not
//!   decode, and `delete_stale_files` when the project CONTAINS one that it would have to delete. The
//!   quarantine of a duplicate is lifted by repairing the base by hand, then reopening.
//! - **A deletion the engine refuses leaves the store indeterminate**, as everywhere in this backend:
//!   obrain's `delete_node` detaches the node's edges BEFORE it deletes the node. The
//!   store then refuses everything until a restart rebuilds the index from the base.
//! - **A batch is not atomic against a crash.** Neo4j runs a chunk in one transaction;
//!   here the nodes are written one by one then made durable once. A creation killed
//!   half-way is deleted at open (draft marker), but an UPDATE killed half-way may leave a
//!   file with its new `hash` and its old `last_parsed`. The next sync rewrites it.
//! - **Order.** `find_files_by_path_suffix`, `get_project_file_paths` and the stale paths
//!   are sorted by path (Neo4j leaves them unordered); `list_project_files` is sorted by
//!   path as the query says; the statistics are sorted by count descending then language.
//!
//! Costs: a get is a hash lookup; `list_project_files` is O(k) in the project's files; a file is found
//! by the end of its path among those of its name (among the names, when that end has no `/`); the
//! global statistics scan the index, as the Neo4j query scans the label; a batch of n files is O(n)
//! engine writes and one fsync. Open adds one scan of the `File` label, and none of the symbols. A
//! symbol is found among those of its file, or by its name (`noms.rs`): the first search by name after a
//! start reads the names that the base has.

mod affirmations;
mod analyse;
mod aretes;
mod cartes;
pub(super) mod changements;
mod fonctionnalite;
mod lectures;
mod mesures;
mod nettoyage;
mod noms;
mod processus;
mod symboles;
mod topologie;
mod vecteurs;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use serde_json::json;
use uuid::Uuid;

pub(super) use self::aretes::{Demande, APPELLE, IMPORTE, MODIFIE, RELATIONS_DU_CODE, TOUCHE};
pub(super) use self::changements::CO_CHANGE;
pub(super) use self::fonctionnalite::{autour_de, Etendue};
pub(super) use self::lectures::{document_du_fichier, est_orphelin, fonctions_de, Lu};
pub(super) use self::mesures::forme;
pub(super) use self::vecteurs::plus_proches;

use self::aretes::Portee;
use self::nettoyage::SUPPRESSION;
pub(super) use self::noms::{Noms, NOM};
use self::processus::IndexProcessus;
use self::symboles::{Symbole, EN_COURS};
use super::project::IndexProjets;
use super::vecteur::VecteurStocke;
use super::{etiquettes, trace, Ecriture, Etat, NonPorte, ObrainGraphStore, RapportOuverture};
use crate::neo4j::models::*;
use crate::neo4j::traits::CodeStore;
use crate::parser::FunctionCall;

const ETIQUETTE_FICHIER: &str = "File";
/// The labels this domain writes.
#[cfg(any(test, feature = "mock-store"))]
pub(super) const LABELS: &[&str] = &[
    ETIQUETTE_FICHIER,
    "Function",
    "Struct",
    "Trait",
    "Enum",
    "Impl",
    "Import",
];
/// The edge from a project to a file it contains, and from a file to a symbol.
const CONTIENT: &str = "CONTAINS";
/// The draft marker: present from the first record of a creation to the last.
const BROUILLON: &str = "_brouillon";

/// A property lookup over one node: `None` for an absent or null property.
type Lecture<'a> = &'a dyn Fn(&str) -> Option<Value>;

// ============================================================================
// Index
// ============================================================================

/// One file held in the index: where it lives, and what it decodes to.
struct Fichier {
    noeud: NodeId,
    valeur: FileNode,
    /// Read by the first search that looks at it (`vecteurs.rs`).
    vecteur: OnceLock<VecteurStocke>,
}

impl Fichier {
    fn nouveau(noeud: NodeId, valeur: FileNode) -> Self {
        Self {
            noeud,
            valeur,
            vecteur: OnceLock::new(),
        }
    }
}

/// The files of the base, rebuilt at open.
#[derive(Default)]
pub(super) struct IndexCode {
    /// `path → file`: the files of a directory follow one another.
    fichiers: BTreeMap<String, Fichier>,
    /// `project → paths it CONTAINS` (sorted: the order of `list_project_files`). Shared with the reads
    /// of the graph, which keep it while they walk the engine.
    contenus: HashMap<Uuid, Arc<BTreeSet<String>>>,
    /// `project → paths of the files that name it`: their `project_id`, whatever contains them.
    nommes: HashMap<Uuid, BTreeSet<String>>,
    /// `name of a file → paths of the files that have it`: a path is found by its end.
    par_nom: HashMap<String, BTreeSet<String>>,
    /// The paths of the quarantined nodes (a duplicate, or a node that does not
    /// decode but has a readable path). Every deletion on them refuses, and every write on a duplicate.
    quarantaine: HashSet<String>,
    /// Among them, those of ONE node, which does not decode: writing the file repairs it.
    reparables: HashMap<String, NodeId>,
    /// `project → quarantined paths it CONTAINS` (what `delete_stale_files` cannot
    /// see in `contenus` and must not silently leave behind).
    quarantaine_contenue: HashMap<Uuid, BTreeSet<String>>,
    processus: IndexProcessus,
    pub(super) noms: Arc<Noms>,
}

impl IndexCode {
    /// Refuse by name when one of `paths` is in quarantine: nothing is written.
    fn refus_si_quarantaine<'a>(
        &self,
        methode: &'static str,
        paths: impl IntoIterator<Item = &'a String>,
    ) -> Result<()> {
        if let Some(p) = paths.into_iter().find(|p| self.quarantaine.contains(*p)) {
            return Err(anyhow::Error::new(NonPorte(methode)).context(format!(
                "le chemin {p} a un nœud File en quarantaine (doublon ou nœud illisible) : \
                 y écrire créerait un second File, y supprimer laisserait le doublon revenir \
                 à la prochaine ouverture. Réparer la base, puis rouvrir"
            )));
        }
        Ok(())
    }

    /// A deleted project contains no file.
    pub(super) fn oublier_le_projet(&mut self, projet: Uuid) {
        self.contenus.remove(&projet);
        self.nommes.remove(&projet);
    }

    /// Refuses, by name, when a file that this project contains is in quarantine.
    pub(super) fn refuser_les_illisibles_de(&self, projet: Uuid) -> Result<()> {
        let siens = self.quarantaine_contenue.get(&projet);
        let siens = siens.into_iter().flatten();
        self.refus_si_quarantaine("ProjectStore::delete_project (quarantaine)", siens)
    }

    /// The files of each project that contains this one.
    fn projets_du_fichier(&self, chemin: &str) -> Vec<Arc<BTreeSet<String>>> {
        let contenus = self.contenus.values().filter(|c| c.contains(chemin));
        contenus.cloned().collect()
    }

    /// Publishes a file, in the place of what was at its path.
    fn inscrire(&mut self, fichier: Fichier) {
        let (chemin, projet) = (fichier.valeur.path.clone(), fichier.valeur.project_id);
        self.desinscrire(&chemin);
        self.fichiers.insert(chemin.clone(), fichier);
        let du_nom = self.par_nom.entry(nom_du_chemin(&chemin).to_string());
        du_nom.or_default().insert(chemin.clone());
        if let Some(projet) = projet {
            self.nommes.entry(projet).or_default().insert(chemin);
        }
    }

    fn desinscrire(&mut self, chemin: &str) {
        let Some(fichier) = self.fichiers.remove(chemin) else {
            return;
        };
        let nom = nom_du_chemin(chemin);
        if let Some(du_nom) = self.par_nom.get_mut(nom) {
            du_nom.remove(chemin);
            if du_nom.is_empty() {
                self.par_nom.remove(nom);
            }
        }
        let projet = fichier.valeur.project_id;
        if let Some(nommes) = projet.and_then(|p| self.nommes.get_mut(&p)) {
            nommes.remove(chemin);
        }
    }

    pub(super) fn processus_de(&self, id: &str) -> Option<NodeId> {
        self.processus.noeud_de(id)
    }

    /// The paths that end with this, in order. Those of one name of file, when there is a `/` in it.
    pub(super) fn finissant_par(&self, fin: &str) -> Vec<String> {
        let mut trouves: Vec<&String> = match fin.contains('/') {
            true => {
                let du_nom = self.par_nom.get(nom_du_chemin(fin));
                du_nom.into_iter().flatten().collect()
            }
            false => {
                let noms = self.par_nom.iter().filter(|(nom, _)| nom.ends_with(fin));
                noms.flat_map(|(_, chemins)| chemins).collect()
            }
        };
        trouves.retain(|chemin| chemin.ends_with(fin));
        trouves.sort_unstable();
        trouves.into_iter().cloned().collect()
    }

    /// Whether one of these projects contains this file.
    pub(super) fn est_d_un_de(&self, projets: &[Uuid], chemin: &str) -> bool {
        let mut contenus = projets.iter().filter_map(|p| self.contenus.get(p));
        contenus.any(|c| c.contains(chemin))
    }

    pub(super) fn noeud_de(&self, chemin: &str) -> Option<NodeId> {
        self.fichiers.get(chemin).map(|f| f.noeud)
    }

    /// The project that a file names.
    pub(super) fn projet_de(&self, chemin: &str) -> Option<Uuid> {
        self.fichiers.get(chemin)?.valeur.project_id
    }

    /// The other files of the directory of this path, those of its subdirectories apart.
    pub(super) fn du_meme_dossier(&self, chemin: &str) -> Vec<NodeId> {
        let Some((dossier, _)) = chemin.rsplit_once('/') else {
            return Vec::new();
        };
        let dossier = format!("{dossier}/");
        let mut trouves = Vec::new();
        let mut suite = dossier.clone();
        while let Some((autre, fichier)) = self.fichiers.range(suite..).next() {
            let Some(reste) = autre.strip_prefix(&dossier) else {
                break;
            };
            suite = match reste.split_once('/') {
                // Past all the subdirectory at once: `0` comes right after `/`.
                Some((sous_dossier, _)) => format!("{dossier}{sous_dossier}0"),
                None => {
                    trouves.extend((autre != chemin).then_some(fichier.noeud));
                    format!("{autre}\0")
                }
            };
        }
        trouves
    }

    /// A path in quarantine that ends with this.
    pub(super) fn ecarte_finissant_par(&self, fin: &str) -> Option<&String> {
        self.quarantaine.iter().find(|c| c.ends_with(fin))
    }

    /// Whether a node of this path is in quarantine.
    pub(super) fn est_ecarte(&self, chemin: &str) -> bool {
        self.quarantaine.contains(chemin)
    }

    /// The files that this project contains.
    pub(super) fn contenus_de(&self, projet: Uuid) -> Arc<BTreeSet<String>> {
        self.contenus.get(&projet).cloned().unwrap_or_default()
    }

    /// The same with their nodes, by path.
    pub(super) fn fichiers_de(&self, projet: Uuid) -> Vec<(String, NodeId)> {
        let chemins = self
            .contenus
            .get(&projet)
            .into_iter()
            .flat_map(|c| c.iter());
        let fichiers = chemins.filter_map(|c| Some((c.clone(), self.noeud_de(c)?)));
        fichiers.collect()
    }

    /// All the files, in path order.
    pub(super) fn tous(&self) -> impl Iterator<Item = &FileNode> {
        self.fichiers.values().map(|f| &f.valeur)
    }

    /// The files that name this project, in path order.
    fn du_projet(&self, projet: Uuid) -> impl Iterator<Item = &Fichier> {
        let chemins = self.nommes.get(&projet).into_iter().flatten();
        chemins.filter_map(|chemin| self.fichiers.get(chemin))
    }

    fn contient(&mut self, projet: Uuid, chemin: String) {
        Arc::make_mut(self.contenus.entry(projet).or_default()).insert(chemin);
    }

    /// These paths have no quarantined node any more: repaired, or deleted.
    fn oublier_les_ecartes(&mut self, chemins: &[String]) {
        for chemin in chemins {
            self.quarantaine.remove(chemin);
            self.reparables.remove(chemin);
            for contenus in self.quarantaine_contenue.values_mut() {
                contenus.remove(chemin);
            }
        }
    }
}

impl IndexCode {
    /// Rebuild the index: a scan of the `File` label (drafts deleted, what a stop cut finished, what
    /// does not decode quarantined), then each project's `CONTAINS` edges.
    pub(super) fn reconstruire(
        db: &ObrainDB,
        projets: &IndexProjets,
        rapport: &mut RapportOuverture,
    ) -> Self {
        Self::reprendre(db, rapport);
        let mut idx = Self {
            processus: IndexProcessus::reconstruire(db, rapport),
            ..Self::default()
        };
        let mut chemin_de: HashMap<NodeId, String> = HashMap::new();
        let mut chemin_en_quarantaine: HashMap<NodeId, String> = HashMap::new();
        for noeud in etiquettes::noeuds(db, ETIQUETTE_FICHIER) {
            let Some(n) = db.get_node(noeud) else {
                rapport
                    .en_quarantaine
                    .push(format!("nœud File {noeud:?} : illisible"));
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            if get(BROUILLON).is_some() {
                // `reprendre` could not delete it: it is still there, and it is not a file.
                rapport.en_quarantaine.push(format!(
                    "nœud File {noeud:?} : brouillon que le moteur refuse de supprimer"
                ));
                continue;
            }
            match lire_fichier(&get) {
                Ok(valeur) if idx.fichiers.contains_key(&valeur.path) => {
                    rapport.en_quarantaine.push(format!(
                        "nœud File {noeud:?} : chemin {} déjà pris",
                        valeur.path
                    ));
                    idx.quarantaine.insert(valeur.path.clone());
                    chemin_en_quarantaine.insert(noeud, valeur.path);
                }
                Ok(valeur) => {
                    chemin_de.insert(noeud, valeur.path.clone());
                    idx.inscrire(Fichier::nouveau(noeud, valeur));
                }
                Err(e) => {
                    rapport
                        .en_quarantaine
                        .push(format!("nœud File {noeud:?} : {e}"));
                    if let Some(path) = chaine(&get, "path") {
                        // Two nodes that do not decode at one path: neither is the one to repair.
                        if idx.quarantaine.insert(path.clone()) {
                            idx.reparables.insert(path.clone(), noeud);
                        } else {
                            idx.reparables.remove(&path);
                        }
                        chemin_en_quarantaine.insert(noeud, path);
                    }
                }
            }
        }
        // Nor is it when a file is served at that path.
        let servis = &idx.fichiers;
        idx.reparables.retain(|path, _| !servis.contains_key(path));
        for (projet, noeud_projet) in projets.entrees() {
            for cible in cibles(db, noeud_projet, CONTIENT) {
                if let Some(chemin) = chemin_de.get(&cible) {
                    idx.contient(projet, chemin.clone());
                } else if let Some(chemin) = chemin_en_quarantaine.get(&cible) {
                    idx.quarantaine_contenue
                        .entry(projet)
                        .or_default()
                        .insert(chemin.clone());
                }
            }
        }
        idx
    }

    /// Deletes the drafts, and finishes what a stop cut in the files and their symbols.
    fn reprendre(db: &ObrainDB, rapport: &mut RapportOuverture) {
        let store = db.store();
        let (mut en_cours, mut supprimes) = (Vec::new(), Vec::new());
        for noeud in etiquettes::noeuds(db, ETIQUETTE_FICHIER) {
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let porte = |cle: &str| {
                n.get_property(cle)
                    .is_some_and(|v| !matches!(v, Value::Null))
            };
            if porte(BROUILLON) || (n.properties.is_empty() && store.out_degree(noeud) == 0) {
                if db.delete_node(noeud) {
                    rapport.brouillons_supprimes += 1;
                }
                continue;
            }
            if porte(trace::COMMENCE) {
                trace::achever(db, noeud, rapport);
            }
            if porte(SUPPRESSION) {
                supprimes.push(noeud);
            } else if porte(EN_COURS) {
                en_cours.push(noeud);
            }
        }
        let touches: Vec<NodeId> = en_cours.iter().chain(&supprimes).copied().collect();
        symboles::reprendre(db, &touches, rapport);
        nettoyage::achever(db, &supprimes, rapport);
        for fichier in en_cours {
            // Some of its symbols may be new, and others not yet: the next sync reads it again.
            // hors-poser: at open, before any write; opening makes it durable
            db.set_node_property(fichier, "hash", Value::from(""));
            db.remove_node_property(fichier, EN_COURS);
            rapport.fichiers_a_relire += 1;
        }
    }
}

fn nom_du_chemin(chemin: &str) -> &str {
    chemin.rsplit('/').next().unwrap_or(chemin)
}

/// Where the edges of this type that leave a node lead.
fn cibles(db: &ObrainDB, noeud: NodeId, relation: &str) -> Vec<NodeId> {
    let store = db.store();
    store
        .edges_from(noeud, Direction::Outgoing)
        .into_iter()
        .filter(|(_, arete)| store.edge_type(*arete).as_deref() == Some(relation))
        .map(|(cible, _)| cible)
        .collect()
}

// ============================================================================
// Decoding and encoding
// ============================================================================

fn chaine(get: Lecture<'_>, cle: &str) -> Option<String> {
    get(cle).and_then(|v| v.as_str().map(str::to_string))
}

fn texte_requis(get: Lecture<'_>, cle: &str) -> Result<String> {
    chaine(get, cle).ok_or_else(|| anyhow!("File sans propriété `{cle}`"))
}

fn lire_fichier(get: Lecture<'_>) -> Result<FileNode> {
    let path = texte_requis(get, "path")?;
    let last_parsed = super::date_propriete(get, "last_parsed")?
        .ok_or_else(|| anyhow!("File {path} sans propriété `last_parsed`"))?;
    Ok(FileNode {
        language: texte_requis(get, "language")?,
        hash: texte_requis(get, "hash")?,
        last_parsed,
        // `""` is a file with no project, as the Neo4j writer stores it.
        project_id: chaine(get, "project_id").and_then(|s| s.parse().ok()),
        path,
    })
}

fn props_fichier(f: &FileNode) -> Vec<(&'static str, Value)> {
    vec![
        ("path", Value::from(f.path.clone())),
        ("language", Value::from(f.language.clone())),
        ("hash", Value::from(f.hash.clone())),
        ("last_parsed", Value::from(f.last_parsed.to_rfc3339())),
        (
            "project_id",
            Value::from(f.project_id.map(|p| p.to_string()).unwrap_or_default()),
        ),
    ]
}

/// Decode a node once it has been written (the index is then published from this).
fn relire(db: &ObrainDB, noeud: NodeId) -> Result<FileNode> {
    let n = db
        .get_node(noeud)
        .ok_or_else(|| anyhow!("nœud {noeud:?} absent juste après son écriture"))?;
    let get = move |cle: &str| {
        n.get_property(cle)
            .filter(|v| !matches!(v, Value::Null))
            .cloned()
    };
    lire_fichier(&get)
}

// ============================================================================
// The store
// ============================================================================

impl ObrainGraphStore {
    /// Create or update `files` (last one wins on a repeated path), link each to its
    /// project when that project exists, and make it all durable ONCE.
    ///
    /// Each engine write is preceded by a crash point (`Interruption::AvantEtape`).
    async fn ecrire_fichiers(
        &self,
        en_quarantaine: &'static str,
        files: Vec<FileNode>,
    ) -> Result<()> {
        if files.is_empty() {
            return Ok(());
        }
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            // What the index says now: the existing nodes, the project nodes, the
            // memberships already there.
            let (existants, projets, membres) = {
                let etat = w.index()?;
                // A quarantined path would get a SECOND File beside the one held
                // back: refused before anything is written. The write repairs the one that is alone
                // there, and that did not decode.
                let reparables = &etat.code.reparables;
                let bloques = files.iter().map(|f| &f.path);
                etat.code.refus_si_quarantaine(
                    en_quarantaine,
                    bloques.filter(|p| !reparables.contains_key(*p)),
                )?;
                let mut existants: HashMap<String, NodeId> = HashMap::new();
                let mut projets: HashMap<Uuid, NodeId> = HashMap::new();
                let mut membres: HashSet<(Uuid, String)> = HashSet::new();
                for f in &files {
                    let servi = etat.code.fichiers.get(&f.path).map(|e| e.noeud);
                    if let Some(noeud) = servi.or_else(|| reparables.get(&f.path).copied()) {
                        existants.insert(f.path.clone(), noeud);
                    }
                    if let Some(p) = f.project_id {
                        if let Some(n) = etat.projets.noeud_de(p) {
                            projets.insert(p, n);
                        }
                        let tenu = |c: Option<bool>| c.unwrap_or(false);
                        let code = &etat.code;
                        if tenu(code.contenus.get(&p).map(|s| s.contains(&f.path)))
                            || tenu(
                                code.quarantaine_contenue
                                    .get(&p)
                                    .map(|s| s.contains(&f.path)),
                            )
                        {
                            membres.insert((p, f.path.clone()));
                        }
                    }
                }
                (existants, projets, membres)
            };

            let mut noeuds: HashMap<String, NodeId> = HashMap::new();
            let mut crees: Vec<NodeId> = Vec::new();
            let mut ajoutes: Vec<(Uuid, String)> = Vec::new();
            let mut dernier: HashMap<String, FileNode> = HashMap::new();
            for f in &files {
                let noeud = match noeuds.get(&f.path).copied() {
                    Some(n) => n,
                    None => match existants.get(&f.path) {
                        Some(n) => *n,
                        None => {
                            w.etape()?;
                            let n = etiquettes::nouveau(w, ETIQUETTE_FICHIER);
                            w.etape()?;
                            w.poser(n, BROUILLON, Value::from(true));
                            crees.push(n);
                            n
                        }
                    },
                };
                for (cle, valeur) in props_fichier(f) {
                    w.etape()?;
                    w.poser(noeud, cle, valeur);
                }
                noeuds.insert(f.path.clone(), noeud);
                if let Some(p) = f.project_id {
                    let cle = (p, f.path.clone());
                    if let Some(pn) = projets.get(&p) {
                        if !membres.contains(&cle) && !ajoutes.contains(&cle) {
                            // MERGE: a membership is not written twice.
                            w.etape()?;
                            let _ = w.db.create_edge(*pn, noeud, CONTIENT);
                            ajoutes.push(cle);
                        }
                    }
                }
                dernier.insert(f.path.clone(), f.clone());
            }
            for n in &crees {
                w.etape()?;
                w.db.remove_node_property(*n, BROUILLON);
            }
            let mut publies: Vec<(String, Fichier)> = Vec::with_capacity(dernier.len());
            for path in dernier.keys() {
                let noeud = noeuds[path];
                let valeur = w.apres_ecriture(relire(w.db, noeud))?;
                publies.push((path.clone(), Fichier::nouveau(noeud, valeur)));
            }
            w.rendre_durable()?;
            let mut etat = w.index_mut()?;
            for (path, f) in publies {
                // Repaired: it was contained already, and out of sight.
                if etat.code.reparables.contains_key(&path) {
                    let contenue = etat.code.quarantaine_contenue.iter();
                    let contenue: Vec<Uuid> = contenue
                        .filter(|(_, c)| c.contains(&path))
                        .map(|(p, _)| *p)
                        .collect();
                    for projet in contenue {
                        etat.code.contient(projet, path.clone());
                    }
                    etat.code.oublier_les_ecartes(std::slice::from_ref(&path));
                }
                etat.code.inscrire(f);
            }
            for (p, path) in ajoutes {
                etat.code.contient(p, path);
            }
            Ok(())
        })
        .await
    }
}

#[cfg(any(test, feature = "mock-store"))]
impl ObrainGraphStore {
    /// Outgoing edges of a project's node as the ENGINE counts them (a draft deleted
    /// at open must take its `CONTAINS` edge with it). Test builds only.
    #[doc(hidden)]
    pub fn aretes_sortantes_du_projet_pour_essai(&self, id: Uuid) -> Option<usize> {
        let noeud = self.interne.etat.read().ok()?.projets.noeud_de(id)?;
        Some(self.interne.db.store().out_degree(noeud))
    }

    /// Delete a file's node in the ENGINE behind the index: an index that disagrees with the base.
    /// Test builds only.
    #[doc(hidden)]
    pub fn retirer_du_moteur_pour_essai(&self, path: &str) -> bool {
        let Some(noeud) = self
            .interne
            .etat
            .read()
            .ok()
            .and_then(|e| e.code.fichiers.get(path).map(|f| f.noeud))
        else {
            return false;
        };
        self.interne.db.delete_node(noeud)
    }

    /// Everything the engine holds of the code graph, in words: a node per line with its properties, an
    /// edge per line with its own, those from the projects, the commits and the tasks included. Two bases
    /// that say the same hold the same. Test builds only.
    ///
    /// Panics when the count that the engine keeps of the edges of a node, by type, is not what the walk
    /// of its edges gives: the reads trust it (`vues::aretes_de_type`).
    #[doc(hidden)]
    pub fn graphe_de_code_pour_essai(&self) -> Vec<String> {
        let db = &self.interne.db;
        let store = db.store();
        let du_code = |etiquette: &&str| LABELS.contains(etiquette);
        let autour = ["Project", "Commit", "Task"];
        let mut noms: HashMap<NodeId, String> = HashMap::new();
        let mut lignes = Vec::new();
        for etiquette in LABELS.iter().copied().chain(autour) {
            for noeud in etiquettes::noeuds(db, etiquette) {
                let lu = db.get_node(noeud);
                let texte = |cle: &str| {
                    let valeur = lu.as_ref()?.get_property(cle)?;
                    valeur.as_str().map(str::to_string)
                };
                let nom = texte("id").or_else(|| texte("path").or_else(|| texte("hash")));
                let nom = format!("{etiquette} {}", nom.unwrap_or_else(|| "?".to_string()));
                if du_code(&etiquette) {
                    let proprietes = lu.iter().flat_map(|n| n.properties.iter());
                    let mut proprietes: Vec<String> = proprietes
                        .filter(|(_, v)| !matches!(v, Value::Null))
                        .map(|(c, v)| format!("{}={v:?}", c.as_str()))
                        .collect();
                    proprietes.sort();
                    lignes.push(format!("({nom}) {}", proprietes.join(" ")));
                }
                noms.insert(noeud, nom);
            }
        }
        for (noeud, nom) in &noms {
            for sens in [Direction::Outgoing, Direction::Incoming] {
                let mut comptes: HashMap<String, usize> = HashMap::new();
                for (_, arete) in store.edges_from(*noeud, sens) {
                    let relation = store.edge_type(arete).unwrap_or_default();
                    *comptes.entry(relation.to_string()).or_default() += 1;
                }
                for (relation, compte) in comptes {
                    let lues = super::vues::aretes_de_type(db, *noeud, sens, &relation).len();
                    assert_eq!(lues, compte, "{nom} : arêtes {relation} ({sens:?})");
                }
            }
            for (cible, arete) in store.edges_from(*noeud, Direction::Outgoing) {
                let Some(cible) = noms.get(&cible) else {
                    continue;
                };
                let lue = db.get_edge(arete);
                let relation = store.edge_type(arete).unwrap_or_default();
                let proprietes = lue.iter().flat_map(|a| a.properties.iter());
                let mut proprietes: Vec<String> = proprietes
                    .map(|(c, v)| format!("{}={v:?}", c.as_str()))
                    .collect();
                proprietes.sort();
                lignes.push(format!(
                    "({nom})-[{relation} {}]->({cible})",
                    proprietes.join(" ")
                ));
            }
        }
        lignes.sort();
        lignes
    }
}

/// The symbols of a batch, as they are written.
fn chacun<T>(lot: &[T], symbole: fn(&T) -> Symbole) -> Vec<Symbole> {
    lot.iter().map(symbole).collect()
}

#[async_trait]
impl CodeStore for ObrainGraphStore {
    // ------------------------------------------------------------------------
    // Files
    // ------------------------------------------------------------------------

    async fn get_project_file_paths(&self, project_id: Uuid) -> Result<Vec<String>> {
        self.lire(|_, etat| {
            if !etat.projets.contient(project_id) {
                return Ok(Vec::new());
            }
            Ok(etat
                .code
                .contenus
                .get(&project_id)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default())
        })
    }

    async fn delete_file(&self, path: &str) -> Result<()> {
        self.supprimer_un_fichier(path).await
    }

    async fn delete_stale_files(
        &self,
        project_id: Uuid,
        valid_paths: &[String],
    ) -> Result<(usize, usize, Vec<String>)> {
        self.supprimer_les_perimes(project_id, valid_paths.iter().cloned().collect())
            .await
    }

    async fn link_file_to_project(&self, file_path: &str, project_id: Uuid) -> Result<()> {
        let path = file_path.to_string();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (fichier, projet) = {
                let etat = w.index()?;
                etat.code.refus_si_quarantaine(
                    "CodeStore::link_file_to_project (quarantaine)",
                    [&path],
                )?;
                let (Some(f), Some(p)) = (
                    etat.code.fichiers.get(&path).map(|f| f.noeud),
                    etat.projets.noeud_de(project_id),
                ) else {
                    return Ok(());
                };
                let contenus = etat.code.contenus.get(&project_id);
                if contenus.is_some_and(|s| s.contains(&path)) {
                    return Ok(());
                }
                (f, p)
            };
            w.etape()?;
            let _ = w.db.create_edge(projet, fichier, CONTIENT);
            w.rendre_durable()?;
            w.index_mut()?.code.contient(project_id, path);
            Ok(())
        })
        .await
    }

    async fn upsert_file(&self, file: &FileNode) -> Result<()> {
        self.ecrire_fichiers("CodeStore::upsert_file (quarantaine)", vec![file.clone()])
            .await
    }

    async fn batch_upsert_files(&self, files: &[FileNode]) -> Result<()> {
        self.ecrire_fichiers(
            "CodeStore::batch_upsert_files (quarantaine)",
            files.to_vec(),
        )
        .await
    }

    async fn get_file(&self, path: &str) -> Result<Option<FileNode>> {
        self.lire(|_, etat| Ok(etat.code.fichiers.get(path).map(|f| f.valeur.clone())))
    }

    async fn find_files_by_path_suffix(
        &self,
        suffix: &str,
        limit: usize,
    ) -> Result<Vec<(String, Option<Uuid>)>> {
        self.lire(|_, etat| {
            let trouves = etat.code.finissant_par(suffix).into_iter().take(limit);
            let projet = |chemin: &String| etat.code.fichiers.get(chemin)?.valeur.project_id;
            Ok(trouves.map(|c| (c.clone(), projet(&c))).collect())
        })
    }

    async fn find_project_files_by_path_suffix(
        &self,
        project_id: Uuid,
        suffix: &str,
        limit: usize,
    ) -> Result<Vec<String>> {
        // Membership is the CONTAINS edge (`contenus`), never the `project_id`
        // property of the file, and the project filter comes before the limit
        // (#1189): the same rule as Neo4j and the mock.
        self.lire(|_, etat| {
            if !etat.projets.contient(project_id) {
                return Ok(Vec::new());
            }
            let trouves = etat.code.finissant_par(suffix).into_iter();
            let du_projet = trouves.filter(|c| etat.code.est_d_un_de(&[project_id], c));
            Ok(du_projet.take(limit).collect())
        })
    }

    async fn project_contains_file(&self, project_id: Uuid, path: &str) -> Result<bool> {
        self.lire(|_, etat| {
            if !etat.projets.contient(project_id) {
                return Ok(false);
            }
            Ok(etat
                .code
                .contenus
                .get(&project_id)
                .is_some_and(|s| s.contains(path)))
        })
    }

    async fn list_project_files(&self, project_id: Uuid) -> Result<Vec<FileNode>> {
        self.lire(|_, etat| {
            if !etat.projets.contient(project_id) {
                return Ok(Vec::new());
            }
            let contenus = etat.code.contenus.get(&project_id);
            Ok(contenus
                .iter()
                .flat_map(|s| s.iter())
                .filter_map(|p| etat.code.fichiers.get(p))
                .map(|f| FileNode {
                    // The query returns the project it was asked for, not the property.
                    project_id: Some(project_id),
                    ..f.valeur.clone()
                })
                .collect())
        })
    }

    async fn count_project_files(&self, project_id: Uuid) -> Result<i64> {
        self.lire(|_, etat| {
            if !etat.projets.contient(project_id) {
                return Ok(0);
            }
            let contenus = etat.code.contenus.get(&project_id);
            Ok(contenus.map_or(0, |s| s.len() as i64))
        })
    }

    async fn get_file_language(&self, path: &str) -> Result<Option<String>> {
        self.lire(|_, etat| {
            let fichier = etat.code.fichiers.get(path);
            Ok(fichier.map(|f| f.valeur.language.clone()))
        })
    }

    async fn describe_files(&self, project_id: Option<Uuid>) -> Result<Vec<FileShapeNode>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let fichiers: Vec<&Fichier> = match project_id {
                Some(projet) => etat.code.du_projet(projet).collect(),
                None => etat.code.fichiers.values().collect(),
            };
            let fichiers = fichiers.into_iter();
            let mut decrits: Vec<_> = fichiers
                .map(|f| lectures::decrire(db, f.noeud, &f.valeur))
                .collect();
            decrits.sort_by(|a, b| a.path.cmp(&b.path));
            Ok(decrits)
        })
        .await
    }

    async fn find_functions(
        &self,
        name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Vec<FunctionPlaceNode>> {
        let nom = name.to_string();
        self.lire_le_graphe_indexe(move |db, etat| {
            let contenus = project_id.map(|projet| etat.code.contenus_de(projet));
            let trouvees = lectures::fonctions_nommees(db, &etat.code.noms, &nom, &contenus);
            Ok(lectures::places(db, &trouvees))
        })
        .await
    }

    async fn get_language_stats(&self) -> Result<Vec<LanguageStatsNode>> {
        self.lire(|_, etat| Ok(stats_de(etat.code.fichiers.values().map(|f| &f.valeur))))
    }

    async fn get_language_stats_for_project(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<LanguageStatsNode>> {
        self.lire(|_, etat| {
            // By the `project_id` PROPERTY, as the query does (not by the edge).
            Ok(stats_de(etat.code.du_projet(project_id).map(|f| &f.valeur)))
        })
    }

    async fn count_orphan_files(&self, project_id: Uuid) -> Result<i64> {
        self.compter_les_orphelins(project_id).await
    }

    async fn get_most_connected_files(&self, limit: usize) -> Result<Vec<String>> {
        self.plus_importes(limit).await
    }

    async fn get_most_connected_files_detailed(
        &self,
        limit: usize,
    ) -> Result<Vec<ConnectedFileNode>> {
        self.plus_connectes(None, limit).await
    }

    async fn get_most_connected_files_for_project(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<ConnectedFileNode>> {
        self.plus_connectes(Some(project_id), limit).await
    }

    async fn get_circular_dependencies(&self, project_id: Uuid) -> Result<Vec<Vec<String>>> {
        self.cycles_d_imports(project_id).await
    }

    // ------------------------------------------------------------------------
    // Project switches (a property of the `Project` node)
    // ------------------------------------------------------------------------

    async fn set_scaffolding_override(&self, project_id: Uuid, level: Option<u8>) -> Result<()> {
        self.modifier_propriete_projet(
            project_id,
            "scaffolding_override",
            level.map(|l| Value::from(i64::from(l.min(4)))),
        )
        .await
    }

    async fn set_watch_enabled(&self, project_id: Uuid, enabled: bool) -> Result<()> {
        self.modifier_propriete_projet(project_id, "watch_enabled", Some(Value::from(enabled)))
            .await
    }

    async fn set_default_note_energy(&self, project_id: Uuid, energy: Option<f64>) -> Result<()> {
        self.modifier_propriete_projet(
            project_id,
            "default_note_energy",
            energy.map(|e| Value::from(e.clamp(0.0, 1.0))),
        )
        .await
    }

    async fn count_protocol_states_transitions(&self, project_id: Uuid) -> Result<(i64, i64)> {
        self.lire(|_, etat| etat.protocoles.etats_et_transitions_du_projet(project_id))
    }

    // ------------------------------------------------------------------------
    // Symbols
    // ------------------------------------------------------------------------

    async fn upsert_function(&self, func: &FunctionNode) -> Result<()> {
        self.ecrire_symboles("CodeStore::upsert_function", vec![Symbole::fonction(func)?])
            .await
    }

    async fn upsert_struct(&self, s: &StructNode) -> Result<()> {
        self.ecrire_symboles("CodeStore::upsert_struct", vec![Symbole::structure(s)])
            .await
    }

    async fn upsert_trait(&self, t: &TraitNode) -> Result<()> {
        self.ecrire_symboles("CodeStore::upsert_trait", vec![Symbole::un_trait(t)])
            .await
    }

    async fn upsert_enum(&self, e: &EnumNode) -> Result<()> {
        self.ecrire_symboles("CodeStore::upsert_enum", vec![Symbole::enumeration(e)])
            .await
    }

    async fn upsert_impl(&self, impl_node: &ImplNode) -> Result<()> {
        self.ecrire_symboles(
            "CodeStore::upsert_impl",
            vec![Symbole::bloc_impl(impl_node)],
        )
        .await
    }

    async fn upsert_import(&self, import: &ImportNode) -> Result<()> {
        self.ecrire_symboles("CodeStore::upsert_import", vec![Symbole::import(import)])
            .await
    }

    async fn batch_upsert_functions(&self, functions: &[FunctionNode]) -> Result<()> {
        let functions = functions.iter().map(Symbole::fonction);
        let functions = functions.collect::<Result<Vec<_>>>()?;
        self.ecrire_symboles("CodeStore::batch_upsert_functions", functions)
            .await
    }

    async fn batch_upsert_structs(&self, structs: &[StructNode]) -> Result<()> {
        self.ecrire_symboles(
            "CodeStore::batch_upsert_structs",
            chacun(structs, Symbole::structure),
        )
        .await
    }

    async fn batch_upsert_traits(&self, traits: &[TraitNode]) -> Result<()> {
        self.ecrire_symboles(
            "CodeStore::batch_upsert_traits",
            chacun(traits, Symbole::un_trait),
        )
        .await
    }

    async fn batch_upsert_enums(&self, enums: &[EnumNode]) -> Result<()> {
        self.ecrire_symboles(
            "CodeStore::batch_upsert_enums",
            chacun(enums, Symbole::enumeration),
        )
        .await
    }

    async fn batch_upsert_impls(&self, impls: &[ImplNode]) -> Result<()> {
        self.ecrire_symboles(
            "CodeStore::batch_upsert_impls",
            chacun(impls, Symbole::bloc_impl),
        )
        .await
    }

    async fn batch_upsert_imports(&self, imports: &[ImportNode]) -> Result<()> {
        self.ecrire_symboles(
            "CodeStore::batch_upsert_imports",
            chacun(imports, Symbole::import),
        )
        .await
    }

    // ------------------------------------------------------------------------
    // What links them
    // ------------------------------------------------------------------------

    async fn create_import_relationship(
        &self,
        from_file: &str,
        to_file: &str,
        import_path: &str,
    ) -> Result<()> {
        self.batch_create_import_relationships(&[(
            from_file.to_string(),
            to_file.to_string(),
            import_path.to_string(),
        )])
        .await
    }

    async fn batch_create_import_relationships(
        &self,
        relationships: &[(String, String, String)],
    ) -> Result<()> {
        let demandes = relationships
            .iter()
            .map(|(de, vers, chemin)| Demande::Import {
                de: de.clone(),
                vers: vers.clone(),
                chemin: chemin.clone(),
            });
        self.lier_le_code(demandes.collect()).await
    }

    async fn create_imports_symbol_relationship(
        &self,
        import_id: &str,
        symbol_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<()> {
        self.lier_le_code(vec![Demande::SymboleImporte {
            import: import_id.to_string(),
            nom: symbol_name.to_string(),
            portee: project_id.map_or(Portee::Partout, Portee::FichiersDe),
        }])
        .await
    }

    async fn batch_create_imports_symbol_relationships(
        &self,
        relationships: &[(String, String, Option<Uuid>)],
    ) -> Result<()> {
        let demandes = relationships
            .iter()
            .map(|(import, nom, projet)| Demande::SymboleImporte {
                import: import.clone(),
                nom: nom.clone(),
                portee: projet.map_or(Portee::Partout, Portee::Projet),
            });
        self.lier_le_code(demandes.collect()).await
    }

    async fn create_call_relationship(
        &self,
        caller_id: &str,
        callee_name: &str,
        project_id: Option<Uuid>,
        confidence: f64,
        reason: &str,
    ) -> Result<()> {
        self.lier_le_code(vec![Demande::Appel {
            appelant: caller_id.to_string(),
            appelee: callee_name.to_string(),
            portee: project_id.map_or(Portee::Partout, Portee::FichiersDe),
            confiance: confidence,
            raison: reason.to_string(),
        }])
        .await
    }

    async fn batch_create_call_relationships(
        &self,
        calls: &[FunctionCall],
        project_id: Option<Uuid>,
    ) -> Result<()> {
        let demandes = calls.iter().map(|a| Demande::appel(a, project_id));
        self.lier_le_code(demandes.collect()).await
    }

    async fn batch_create_extends_relationships(
        &self,
        rels: &[(String, String, String, String)],
    ) -> Result<()> {
        let demandes = rels
            .iter()
            .map(|(classe, fichier, parente, projet)| Demande::Heritage {
                classe: classe.clone(),
                fichier: fichier.clone(),
                parente: parente.clone(),
                projet: projet.clone(),
            });
        self.lier_le_code(demandes.collect()).await
    }

    async fn batch_create_implements_relationships(
        &self,
        rels: &[(String, String, String, String)],
    ) -> Result<()> {
        let demandes =
            rels.iter().map(
                |(classe, fichier, interface, projet)| Demande::Implementation {
                    classe: classe.clone(),
                    fichier: fichier.clone(),
                    interface: interface.clone(),
                    projet: projet.clone(),
                },
            );
        self.lier_le_code(demandes.collect()).await
    }

    async fn create_uses_type_relationship(
        &self,
        function_id: &str,
        type_name: &str,
    ) -> Result<()> {
        self.lier_le_code(vec![Demande::TypeUtilise {
            fonction: function_id.to_string(),
            nom: type_name.to_string(),
        }])
        .await
    }

    // ------------------------------------------------------------------------
    // Cleanings
    // ------------------------------------------------------------------------

    async fn cleanup_cross_project_calls(&self) -> Result<i64> {
        self.supprimer_les_appels_entre_projets().await
    }

    async fn cleanup_builtin_calls(&self) -> Result<i64> {
        self.supprimer_les_appels_du_langage().await
    }

    async fn migrate_calls_confidence(&self) -> Result<i64> {
        self.donner_une_confiance_aux_appels().await
    }

    async fn cleanup_sync_data(&self) -> Result<i64> {
        self.tout_supprimer().await
    }

    // ------------------------------------------------------------------------
    // Reads
    // ------------------------------------------------------------------------

    async fn get_file_symbol_names(&self, path: &str) -> Result<FileSymbolNamesNode> {
        self.noms_du_fichier(path).await
    }

    async fn get_file_functions_summary(&self, path: &str) -> Result<Vec<FunctionSummaryNode>> {
        self.fonctions_du_fichier(path).await
    }

    async fn get_file_structs_summary(&self, path: &str) -> Result<Vec<StructSummaryNode>> {
        self.structures_du_fichier(path).await
    }

    async fn get_file_import_paths_list(&self, path: &str) -> Result<Vec<String>> {
        self.imports_du_fichier(path).await
    }

    async fn get_file_direct_imports(&self, path: &str) -> Result<Vec<FileImportNode>> {
        self.fichiers_importes(path).await
    }

    async fn get_callees(&self, function_id: &str, depth: u32) -> Result<Vec<FunctionNode>> {
        self.appelees(function_id, depth).await
    }

    async fn get_function_callers_by_name(
        &self,
        function_name: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String)>> {
        self.appels_par_nom(function_name, Direction::Incoming, depth, project_id)
            .await
    }

    async fn get_function_callees_by_name(
        &self,
        function_name: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String)>> {
        self.appels_par_nom(function_name, Direction::Outgoing, depth, project_id)
            .await
    }

    async fn get_callers_with_confidence(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String, f64, String)>> {
        self.appels_directs(function_name, Direction::Incoming, project_id)
            .await
    }

    async fn get_callees_with_confidence(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String, f64, String)>> {
        self.appels_directs(function_name, Direction::Outgoing, project_id)
            .await
    }

    async fn get_function_caller_count(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<i64> {
        self.compter_les_appelants(function_name, project_id).await
    }

    async fn get_entry_points(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        self.points_d_entree(project_id, limit).await
    }

    async fn find_symbol_references(
        &self,
        symbol: &str,
        limit: usize,
        project_id: Option<Uuid>,
    ) -> Result<Vec<SymbolReferenceNode>> {
        self.references(symbol, limit, project_id).await
    }

    async fn find_trait_by_name(&self, name: &str) -> Result<Option<String>> {
        Ok(self.un_trait_nomme(name).await?.map(|(id, _)| id))
    }

    async fn get_trait_info(&self, trait_name: &str) -> Result<Option<TraitInfoNode>> {
        Ok(self.un_trait_nomme(trait_name).await?.map(|(_, dit)| dit))
    }

    async fn find_trait_implementors(&self, trait_name: &str) -> Result<Vec<String>> {
        let blocs = self.implementeurs(trait_name).await?;
        let types: BTreeSet<String> = blocs.into_iter().map(|b| b.type_name).collect();
        Ok(types.into_iter().collect())
    }

    async fn get_trait_implementors_detailed(
        &self,
        trait_name: &str,
    ) -> Result<Vec<TraitImplementorNode>> {
        self.implementeurs(trait_name).await
    }

    async fn get_type_traits(&self, type_name: &str) -> Result<Vec<String>> {
        self.traits_du_type(type_name).await
    }

    async fn get_type_trait_implementations(
        &self,
        type_name: &str,
    ) -> Result<Vec<TypeTraitInfoNode>> {
        self.traits_du_type_en_detail(type_name).await
    }

    async fn get_impl_blocks(&self, type_name: &str) -> Result<Vec<serde_json::Value>> {
        self.blocs_impl(type_name).await
    }

    async fn get_type_impl_blocks_detailed(
        &self,
        type_name: &str,
    ) -> Result<Vec<ImplBlockDetailNode>> {
        self.blocs_impl_en_detail(type_name).await
    }

    async fn get_class_hierarchy(
        &self,
        type_name: &str,
        max_depth: u32,
    ) -> Result<serde_json::Value> {
        let parents = self.lignee_du_type(type_name, Direction::Outgoing, max_depth);
        let parents = dire_la_lignee(parents.await?);
        let children = self.lignee_du_type(type_name, Direction::Incoming, max_depth);
        let children = dire_la_lignee(children.await?);
        Ok(json!({"type_name": type_name, "parents": parents, "children": children}))
    }

    async fn find_subclasses(&self, class_name: &str) -> Result<Vec<serde_json::Value>> {
        let lignee = self
            .lignee_du_type(class_name, Direction::Incoming, 10)
            .await?;
        // By distance, then by name.
        let mut lignee: Vec<_> = lignee.into_iter().map(|(d, f, n)| (d, n, f)).collect();
        lignee.sort_unstable();
        let dire = |(distance, nom, fichier): (u32, String, String)| json!({"name": nom, "path": fichier, "depth": distance, "direct": distance == 1});
        Ok(lignee.into_iter().map(dire).collect())
    }

    async fn find_interface_implementors(
        &self,
        interface_name: &str,
    ) -> Result<Vec<serde_json::Value>> {
        let types = self.implementeurs_de_l_interface(interface_name).await?;
        let dire = |(nom, fichier)| json!({"name": nom, "path": fichier});
        Ok(types.into_iter().map(dire).collect())
    }

    // ------------------------------------------------------------------------
    // What the analysis says
    // ------------------------------------------------------------------------

    async fn count_co_change_pairs(&self, project_id: Uuid, min_count: i64) -> Result<i64> {
        self.compter_les_co_changements(project_id, min_count).await
    }

    async fn invalidate_computed_properties(
        &self,
        project_id: Uuid,
        paths: &[String],
    ) -> Result<u64> {
        self.perimer_ce_qui_est_calcule(paths, project_id).await
    }

    async fn list_processes(&self, project_id: Uuid) -> Result<Vec<serde_json::Value>> {
        self.processus_du_projet(project_id).await
    }

    async fn get_process_detail(&self, process_id: &str) -> Result<Option<serde_json::Value>> {
        self.detail_du_processus(process_id).await
    }

    async fn get_project_communities(&self, project_id: Uuid) -> Result<Vec<CommunityRow>> {
        self.communautes_du_projet(project_id).await
    }

    async fn get_node_analytics(
        &self,
        identifier: &str,
        node_type: &str,
    ) -> Result<Option<NodeAnalyticsRow>> {
        self.analyse_du_noeud(identifier, node_type).await
    }

    async fn get_affected_communities(&self, file_paths: &[String]) -> Result<Vec<String>> {
        self.communautes_de(file_paths).await
    }

    async fn get_code_health_report(
        &self,
        project_id: Uuid,
        god_function_threshold: usize,
    ) -> Result<CodeHealthReport> {
        self.sante_du_code(project_id, god_function_threshold).await
    }

    async fn compute_maintenance_snapshot(&self, project_id: Uuid) -> Result<MaintenanceSnapshot> {
        self.etat_avant_maintenance(project_id).await
    }

    async fn compute_scaffolding_level(
        &self,
        project_id: Uuid,
        scaffolding_override: Option<u8>,
    ) -> Result<ScaffoldingLevel> {
        self.niveau_d_aide(project_id, scaffolding_override).await
    }

    async fn detect_global_stagnation(&self, project_id: Uuid) -> Result<StagnationReport> {
        self.stagnation_du_projet(project_id).await
    }

    async fn get_node_gds_metrics(
        &self,
        node_path: &str,
        node_type: &str,
        project_id: Uuid,
    ) -> Result<Option<NodeGdsMetrics>> {
        self.mesures_du_noeud(node_path, node_type, project_id)
            .await
    }

    async fn get_project_percentiles(
        &self,
        project_id: Uuid,
        node_type: &str,
    ) -> Result<ProjectPercentiles> {
        self.rangs_en_chiffres(project_id, node_type).await
    }

    async fn get_top_bridges_by_betweenness(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<BridgeFile>> {
        self.plus_traverses(project_id, limit).await
    }
}

fn dire_la_lignee(lignee: BTreeSet<(u32, String, String)>) -> Vec<serde_json::Value> {
    let dire = |(distance, fichier, nom)| json!({"name": nom, "path": fichier, "depth": distance});
    lignee.into_iter().map(dire).collect()
}

/// Files per language, most numerous first then by language (the query's order).
fn stats_de<'a>(files: impl Iterator<Item = &'a FileNode>) -> Vec<LanguageStatsNode> {
    let mut par_langue: HashMap<&str, usize> = HashMap::new();
    for f in files {
        *par_langue.entry(f.language.as_str()).or_default() += 1;
    }
    let mut v: Vec<LanguageStatsNode> = par_langue
        .into_iter()
        .map(|(language, file_count)| LanguageStatsNode {
            language: language.to_string(),
            file_count,
        })
        .collect();
    v.sort_by(|a, b| {
        b.file_count
            .cmp(&a.file_count)
            .then_with(|| a.language.cmp(&b.language))
    });
    v
}
