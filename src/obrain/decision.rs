//! `DecisionStore` on obrain — the decision NODE, the task or the project it is
//! attached to, and its supersession, with the Neo4j semantics of
//! `src/neo4j/decision.rs`:
//! - `create_decision` (a decision of a task), `create_decision_global`,
//!   `get_decision`, `update_decision`, `delete_decision`;
//! - `get_decision_project_id` and `get_decision_project_ids`: the project that
//!   holds the decision (`HAS_DECISION`) or the plan of its task (`HAS_PLAN`), the
//!   smallest id when there are several;
//! - `supersede_decision`, the `SUPERSEDES` edge between two decisions;
//! - the lists: `list_decisions_by_status`, `list_every_decision`,
//!   `get_decision_timeline`;
//! - embedding writes, raw reads, backfill selection and exact vector search;
//! - what a decision affects, and the decisions of an entity: `decision/effets.rs`.
//!
//! # Layout
//!
//! A decision is one node labelled `Decision`, with the properties Neo4j writes
//! in `create_decision_global`: `id`, `description`, `rationale`,
//! `alternatives` (a list), `chosen_option` (the empty string for `None`),
//! `decided_by`, `decided_at` (RFC 3339 string), `status` (the lowercase
//! variant, as `DecisionStatus::to_string`), `sharing_consent`. What a decision
//! is attached to is NOT a property (Neo4j stores none): it is the incoming
//! `HAS_DECISION` edge from a `Project` and the incoming `INFORMED_BY` edge from
//! a `Task`, read at open into the index.
//!
//! # What opening could not read
//!
//! A decision in quarantine, or attached to a task in quarantine: the status list
//! refuses when it would have to show it, as the lists of `liens.rs` do. Its status
//! and its scope are compared as far as they can be read, down to the edges on disk
//! for the projects of a quarantined task: another project's list still answers. The
//! timeline and `list_every_decision` leave it out and log it, as Neo4j
//! does with a node that does not decode. A project reached through a task in
//! quarantine is missing from the decision's projects: that GRANTS nothing.
//!
//! # Divergences, all on the strict side or named
//!
//! - a creation whose `id` is already taken is refused (Neo4j would create a
//!   second node with the same id);
//! - `create_decision_global` with a `project_id` whose project this backend
//!   does not hold is refused (Neo4j errors too, with its own message);
//! - an embedding write saves the raw vector, model and timestamp as one
//!   journaled value. Both formats of imported embeddings are read at open;
//! - `decided_at` is stored as an RFC 3339 **string**; Neo4j stores a `datetime`.
//!   Both read back the instant that was written (the driver gives a `datetime`
//!   asked for as a string in RFC 3339). Every order and every bound here compares
//!   the PARSED value, never the string;
//! - the dates that bound the timeline: RFC 3339, without an offset (UTC), or a
//!   date alone (midnight). The other spellings of Cypher's `datetime()` are
//!   refused;
//! - `update_decision`, `delete_decision` and `supersede_decision` on an id that
//!   is RESERVED (a node of that id is on disk but quarantined at open) refuse,
//!   named, rather than answer `Ok` without touching it: Neo4j would act on
//!   that node. An id that is neither held nor reserved stays the silent no-op
//!   of Neo4j's `MATCH`;
//! - a decision attached to a project that opening QUARANTINED (unreadable, so
//!   absent from the project index) reads as having no project: Neo4j, which
//!   has no quarantine, would return that project's id. The decision itself is
//!   still served; only its project is not, because it cannot be verified;
//! - `supersede_decision` draws the `SUPERSEDES` edge once, and only then sets
//!   `created_at` on it (RFC 3339 string); a retry after a crash between the two
//!   writes it;
//! - a decision node whose `status` does not parse decodes as `Accepted`, as
//!   `Neo4jClient::node_to_decision` does (the model's own default is
//!   `Proposed`); raw embeddings are loaded by the dedicated getter, and `scar_intensity`
//!   reads 0.0 for nodes created here (it is not written by
//!   `create_decision_global`, in Neo4j either).
//!
//! # Atomicity
//!
//! A creation follows the draft-marker protocol of `project.rs`: the node, its
//! properties and its `HAS_DECISION` edge are written under the marker
//! `_brouillon`, the marker is removed last (the commit point), and opening
//! deletes any draft with its edges. A value above `SEUIL_COLONNE_BLOB` — a
//! long `description` or `rationale` — makes the creation pay the FULL flush
//! before the marker goes.
//!
//! A multi-property update is not atomic. `update_decision` writes each given
//! property as its own engine write, and `supersede_decision` writes the
//! status, then the edge, then the edge's `created_at`: a crash in between
//! leaves some of them written and the others not, which opening does not
//! repair (each state reads as a valid decision). A retry of the same call
//! converges: the writes are idempotent, the edge is drawn once, and an edge
//! found without its `created_at` gets it.
//!
//! Durability of long values: a value above `SEUIL_COLONNE_BLOB` is not
//! recovered by the WAL alone, so every write that puts one — or REPLACES one
//! that sat there — pays the full flush: the creation (any property, list
//! elements included), and `update_decision` for `description`, `rationale`
//! and `chosen_option`, old and new value (as `note.rs` and `plan.rs`). A test
//! counts the fsyncs without any `close()`. The interruption tests stop a write
//! with an error and then close cleanly: they check the order of the writes
//! (the marker protocol), not what a `kill -9` leaves in the WAL.
//!
//! `delete_decision` sets the draft marker on the node BEFORE it removes the
//! node's edges: a crash in the middle leaves a draft, which opening deletes
//! with its remaining edges. The deletion is thus finished at open, never left
//! as a decision stripped of some of its edges.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use chrono::Utc;
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::liens::Portee;
use super::task::projet_de_la_tache;
use super::vecteur::{Embedding, VecteurStocke};
use super::vues::voisins;
#[cfg(any(test, feature = "mock-store"))]
use super::Interruption;
use super::{
    etiquettes, plan, project, synapse, task, trace, Ecriture, Etat, ObrainGraphStore,
    RapportOuverture,
};
use crate::episodes::distill_models::SharingConsent;
use crate::meilisearch::indexes::DecisionDocument;
use crate::neo4j::models::{
    AffectsRelation, DecisionListItem, DecisionNode, DecisionStatus, DecisionTimelineEntry,
};
use crate::neo4j::traits::DecisionStore;

pub(super) mod effets;

const LABEL: &str = "Decision";
const BROUILLON: &str = "_brouillon";
pub(super) const APPARTIENT: &str = "HAS_DECISION";
pub(super) const ECLAIRE: &str = "INFORMED_BY";
const SUCCEDE: &str = "SUPERSEDES";
const BLOC_EMBEDDING: &str = "_po_decision_embedding_v1";

/// The properties a creation writes, as Neo4j names them; the values are Neo4j's,
/// except `decided_at`, a string here and a `datetime` there.
fn proprietes_de_creation(d: &DecisionNode) -> Vec<(&'static str, Value)> {
    vec![
        ("id", Value::from(d.id.to_string())),
        ("description", Value::from(d.description.clone())),
        ("rationale", Value::from(d.rationale.clone())),
        (
            "alternatives",
            Value::List(
                d.alternatives
                    .iter()
                    .map(|a| Value::from(a.clone()))
                    .collect::<Vec<_>>()
                    .into(),
            ),
        ),
        (
            "chosen_option",
            Value::from(d.chosen_option.clone().unwrap_or_default()),
        ),
        ("decided_by", Value::from(d.decided_by.clone())),
        ("decided_at", Value::from(d.decided_at.to_rfc3339())),
        ("status", Value::from(d.status.to_string())),
        (
            "sharing_consent",
            Value::from(d.sharing_consent.as_db_str()),
        ),
    ]
}

/// The domain value of a `Decision` node from a property lookup: the counterpart
/// of `Neo4jClient::node_to_decision`.
fn lire_decision(get: &dyn Fn(&str) -> Option<Value>) -> Result<DecisionNode> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud Decision sans propriété `id` lisible"))?;
    let description = chaine("description")
        .ok_or_else(|| anyhow!("décision {id} sans propriété `description`"))?;
    let rationale =
        chaine("rationale").ok_or_else(|| anyhow!("décision {id} sans propriété `rationale`"))?;
    let alternatives = get("alternatives")
        .and_then(|v| {
            v.as_list().map(|l| {
                l.iter()
                    .filter_map(|e| e.as_str().map(str::to_string))
                    .collect()
            })
        })
        .unwrap_or_default();
    let chosen_option = chaine("chosen_option").filter(|s| !s.is_empty());
    let decided_by = chaine("decided_by").unwrap_or_default();
    // ABSENT keeps Neo4j's own default; PRESENT-but-unreadable is an error, so
    // the decision is quarantined by name instead of being dated with the time
    // of the read. The migrator wrote `ZonedDatetime`, which `as_str()` — the
    // shape this used — could not see at all.
    let decided_at = match super::date_propriete(get, "decided_at")? {
        Some(d) => d,
        None => Utc::now(),
    };
    // Neo4j's `node_to_decision` defaults a missing status to `Accepted`.
    let status = chaine("status")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DecisionStatus::Accepted);
    let embedding_model = chaine("embedding_model");
    let scar_intensity = get("scar_intensity")
        .and_then(|v| v.as_float64())
        .unwrap_or(0.0);
    let sharing_consent = chaine("sharing_consent")
        .map(|s| SharingConsent::from_db_str(&s))
        .unwrap_or_default();
    Ok(DecisionNode {
        id,
        description,
        rationale,
        alternatives,
        chosen_option,
        decided_by,
        decided_at,
        status,
        embedding: None,
        embedding_model,
        scar_intensity,
        sharing_consent,
    })
}

/// What a decision is attached to: the projects that hold it (`HAS_DECISION`) and the
/// tasks it informed (`INFORMED_BY`), as the indexes serve them.
#[derive(Clone, Default)]
struct Attaches {
    projets: BTreeSet<Uuid>,
    taches: BTreeSet<Uuid>,
    /// Its links to a task that opening quarantined: which, and the projects of that task as
    /// the edges on disk say.
    illisibles: Vec<(String, BTreeSet<Uuid>)>,
}

impl Attaches {
    /// Reads the incoming edges of the node, at open. A project that opening quarantined is
    /// missing from it (module doc).
    fn lire(
        db: &ObrainDB,
        projets: &project::IndexProjets,
        taches: &HashMap<NodeId, Uuid>,
        noeud: NodeId,
    ) -> Self {
        let mut a = Self::default();
        for (source, arete) in db.store().edges_from(noeud, Direction::Incoming) {
            let Some(e) = db.get_edge(arete) else {
                continue;
            };
            match &*e.edge_type {
                APPARTIENT => {
                    let id = db.get_node(source).and_then(|n| {
                        n.get_property("id")
                            .and_then(|v| v.as_str().and_then(|t| t.parse::<Uuid>().ok()))
                    });
                    a.projets
                        .extend(id.filter(|id| projets.noeud_de(*id) == Some(source)));
                }
                ECLAIRE => match taches.get(&source) {
                    Some(id) => {
                        a.taches.insert(*id);
                    }
                    None => a.illisibles.push((
                        format!("{ECLAIRE} depuis {source:?}, que l'index des tâches ne tient pas"),
                        Self::projets_sur_disque(db, projets, source),
                    )),
                },
                _ => {}
            }
        }
        a
    }

    /// The projects of a task the index does not hold: those of the plans that hold it.
    fn projets_sur_disque(
        db: &ObrainDB,
        projets: &project::IndexProjets,
        tache: NodeId,
    ) -> BTreeSet<Uuid> {
        let store = db.store();
        store
            .edges_from(tache, Direction::Incoming)
            .into_iter()
            .filter(|(_, a)| {
                db.get_edge(*a)
                    .is_some_and(|e| &*e.edge_type == task::A_TACHE)
            })
            .flat_map(|(plan, _)| plan::projets_sur_disque(db, projets, plan))
            .collect()
    }

    /// The projects of the plan of a task.
    fn projets_de_la_tache(etat: &Etat, tache: Uuid) -> BTreeSet<Uuid> {
        let e = etat.taches.taches.get(&tache);
        e.and_then(|e| etat.plans.par_id.get(&e.plan))
            .map(|p| p.projets())
            .unwrap_or_default()
    }

    /// Every project of the decision: those that hold it, those of the plans of its tasks
    /// (Neo4j's `DECISION_PROJECT_PATH`).
    fn tous_les_projets(&self, etat: &Etat) -> BTreeSet<Uuid> {
        let mut projets = self.projets.clone();
        for tache in &self.taches {
            projets.extend(Self::projets_de_la_tache(etat, *tache));
        }
        projets
    }

    /// The projects a list could show it under: one, unless a link could not be read.
    fn projets_possibles(&self, etat: &Etat) -> BTreeSet<Uuid> {
        if self.illisibles.is_empty() {
            return self.provenance(etat).1.into_iter().collect();
        }
        let des_illisibles = self.illisibles.iter().flat_map(|(_, projets)| projets);
        let mut projets = self.tous_les_projets(etat);
        projets.extend(des_illisibles);
        projets
    }

    /// The task and the project a list shows: the task that recorded it with its plan's
    /// project, else the project that holds it. A decision has one task; a base written
    /// elsewhere may give it several, and the smallest id counts (Neo4j: any of them).
    fn provenance(&self, etat: &Etat) -> (Option<Uuid>, Option<Uuid>) {
        let tache = self.taches.first().copied();
        let projet = tache
            .and_then(|t| Self::projets_de_la_tache(etat, t).pop_first())
            .or_else(|| self.projets.first().copied());
        (tache, projet)
    }
}

/// One decision: where it lives in the base, what the base says about it (decoded
/// once), and what it is attached to.
#[derive(Clone)]
pub(super) struct EntreeDecision {
    noeud: NodeId,
    decision: DecisionNode,
    /// The status as stored: what the list by status compares, as Neo4j. An archived
    /// decision decodes as `Accepted`, and is not listed among the accepted ones.
    statut: Option<String>,
    attaches: Attaches,
    vecteur: VecteurStocke,
}

fn statut_brut(get: &dyn Fn(&str) -> Option<Value>) -> Option<String> {
    get("status").and_then(|v| v.as_str().map(str::to_string))
}

impl EntreeDecision {
    fn depuis_lecteur(
        noeud: NodeId,
        attaches: Attaches,
        get: &dyn Fn(&str) -> Option<Value>,
    ) -> Result<Self> {
        let mut decision = lire_decision(get)?;
        let (vecteur, modele) = VecteurStocke::lire(BLOC_EMBEDDING, get);
        if let Some(modele) = modele {
            decision.embedding_model = Some(modele.to_string());
        }
        Ok(Self {
            noeud,
            decision,
            statut: statut_brut(get),
            attaches,
            vecteur,
        })
    }

    /// Decode the node (one hydration) into an entry with these attachments.
    fn decoder(db: &ObrainDB, noeud: NodeId, attaches: Attaches) -> Result<Self> {
        let n = db
            .get_node(noeud)
            .ok_or_else(|| anyhow!("nœud Decision {noeud:?} indexé mais absent de la base"))?;
        let get = |cle: &str| {
            n.get_property(cle)
                .filter(|v| !matches!(v, Value::Null))
                .cloned()
        };
        Self::depuis_lecteur(noeud, attaches, &get)
    }
}

/// A `Decision` node that opening could not read (or whose id is taken), with what can be
/// said of it: enough for a list to know that it would miss it.
struct Illisible {
    raison: String,
    statut: Option<String>,
    attaches: Attaches,
}

/// The index of the decisions.
#[derive(Default)]
pub(super) struct IndexDecisions {
    par_id: HashMap<Uuid, EntreeDecision>,
    /// The decisions of a task.
    par_tache: HashMap<Uuid, BTreeSet<Uuid>>,
    /// Ids of nodes that are on disk but could not be read at open (quarantined):
    /// reserved, so a later creation refuses rather than overwrites what is there.
    reserves: HashSet<Uuid>,
    quarantaine: Vec<Illisible>,
    /// `SUPERSEDES`: a decision → those it supersedes.
    remplacees: HashMap<Uuid, BTreeSet<Uuid>>,
}

/// `ORDER BY d.decided_at DESC, d.id DESC`.
fn plus_recente(a: &EntreeDecision, b: &EntreeDecision) -> Ordering {
    let cle = |e: &EntreeDecision| (e.decision.decided_at, e.decision.id);
    cle(b).cmp(&cle(a))
}

impl IndexDecisions {
    /// The node of a decision this backend holds.
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
    }

    /// Whether a decision still holds: proposed or accepted, accepted when it does not say.
    pub(super) fn est_courante(&self, id: Uuid) -> bool {
        self.par_id.get(&id).is_some_and(|e| {
            let statut = e.statut.as_deref().unwrap_or("accepted");
            ["proposed", "accepted"].contains(&statut)
        })
    }

    /// Whether a node of this id is on disk but was quarantined at open.
    pub(super) fn est_reservee(&self, id: Uuid) -> bool {
        self.reserves.contains(&id)
    }

    /// How many `Decision` nodes were quarantined at open.
    pub(super) fn en_quarantaine(&self) -> usize {
        self.reserves.len()
    }

    /// Every decision this backend holds, with its node.
    pub(super) fn toutes_avec_noeud(&self) -> impl Iterator<Item = (&DecisionNode, NodeId)> + '_ {
        self.par_id.values().map(|e| (&e.decision, e.noeud))
    }

    /// Those that have a vector, one that does not read included, with their node.
    pub(super) fn avec_vecteur(&self) -> impl Iterator<Item = (&DecisionNode, NodeId)> + '_ {
        let dotees = self.par_id.values();
        let dotees = dotees.filter(|e| !matches!(e.vecteur, VecteurStocke::Absent));
        dotees.map(|e| (&e.decision, e.noeud))
    }

    /// The decision `id`, as the index holds it.
    pub(super) fn decision(&self, id: Uuid) -> Option<&DecisionNode> {
        self.par_id.get(&id).map(|e| &e.decision)
    }

    /// What is searched of a decision, with its first task when it has one.
    pub(super) fn document(&self, etat: &Etat, id: Uuid) -> Result<Option<DecisionDocument>> {
        let Some(e) = self.par_id.get(&id) else {
            return Ok(None);
        };
        let tache = e.attaches.taches.first().copied();
        let projet = match tache {
            Some(tache) => projet_de_la_tache(etat, tache)?,
            None => {
                let projet = e.attaches.projets.first();
                projet.and_then(|projet| etat.projets.projet(*projet))
            }
        };
        Ok(Some(DecisionDocument::of(&e.decision, tache, projet)))
    }

    /// Publish an entry returned by [`poser_proprietes_de_decision`], AFTER the
    /// durability step of the write that made it.
    pub(super) fn publier_entree(&mut self, e: EntreeDecision) {
        self.desinscrire(e.decision.id);
        for tache in &e.attaches.taches {
            let siennes = self.par_tache.entry(*tache).or_default();
            siennes.insert(e.decision.id);
        }
        self.par_id.insert(e.decision.id, e);
    }

    fn desinscrire(&mut self, id: Uuid) {
        let taches = self.par_id.remove(&id).map(|e| e.attaches.taches);
        for tache in taches.into_iter().flatten() {
            if let Some(siennes) = self.par_tache.get_mut(&tache) {
                siennes.remove(&id);
                if siennes.is_empty() {
                    self.par_tache.remove(&tache);
                }
            }
        }
    }

    /// A deleted decision is gone, with its links.
    fn oublier(&mut self, id: Uuid) {
        self.desinscrire(id);
        self.remplacees.remove(&id);
        for anciennes in self.remplacees.values_mut() {
            anciennes.remove(&id);
        }
    }

    /// The projects that hold a decision, as the indexes serve them: directly (`HAS_DECISION`),
    /// and through the plan of each of its tasks (`INFORMED_BY`, `HAS_TASK`, `HAS_PLAN`), as
    /// Neo4j's `decision_projects`. What is in quarantine is missing from it: this GRANTS a
    /// scope, it is never what excludes from one (`epistemique.rs`). Empty for a decision this
    /// backend does not hold.
    pub(super) fn projets_rattaches(&self, etat: &Etat, id: Uuid) -> BTreeSet<Uuid> {
        self.par_id
            .get(&id)
            .map(|e| e.attaches.tous_les_projets(etat))
            .unwrap_or_default()
    }

    /// The decisions of a project, directly or through its tasks, with their node.
    pub(super) fn siennes<'a>(
        &'a self,
        etat: &'a Etat,
        projet: Uuid,
    ) -> impl Iterator<Item = (&'a DecisionNode, NodeId)> {
        let dedans = move |e: &&EntreeDecision| e.attaches.tous_les_projets(etat).contains(&projet);
        let siennes = self.par_id.values().filter(dedans);
        siennes.map(|e| (&e.decision, e.noeud))
    }

    /// [`Self::siennes`], in `(decided_at, id)` order (a total order: Neo4j states none). For the project's graph.
    pub(super) fn du_projet(&self, etat: &Etat, projet: Uuid) -> Vec<(DecisionNode, NodeId)> {
        let mut v: Vec<_> = self.siennes(etat, projet).collect();
        v.sort_by_key(|(d, _)| (d.decided_at, d.id));
        v.into_iter().map(|(d, noeud)| (d.clone(), noeud)).collect()
    }

    /// The decisions that a project holds itself (`HAS_DECISION`), not through a task.
    pub(super) fn tenues_par(&self, projet: Uuid) -> Vec<Uuid> {
        let siennes = self.par_id.iter();
        let siennes = siennes.filter(|(_, e)| e.attaches.projets.contains(&projet));
        siennes.map(|(id, _)| *id).collect()
    }

    /// What [`Self::du_projet`] misses, and why: the quarantined decisions of `projet`, and
    /// those that are in it only by a task that could not be read.
    pub(super) fn quarantaine_du_projet(&self, etat: &Etat, projet: Uuid) -> Vec<&str> {
        let dedans = |a: &Attaches| a.tous_les_projets(etat).contains(&projet);
        let par_un_illisible = |a: &Attaches| a.illisibles.iter().any(|(_, p)| p.contains(&projet));
        let mut raisons = Vec::new();
        for q in &self.quarantaine {
            if dedans(&q.attaches) || par_un_illisible(&q.attaches) {
                raisons.push(q.raison.as_str());
            }
        }
        for e in self.par_id.values() {
            if par_un_illisible(&e.attaches) && !dedans(&e.attaches) {
                raisons.extend(e.attaches.illisibles.iter().map(|(r, _)| r.as_str()));
            }
        }
        raisons
    }

    /// The decisions of a task, the first one first; `Err` when one of them could not be read.
    pub(super) fn de_la_tache(&self, tache: Uuid) -> Result<Vec<DecisionNode>> {
        let siennes = self.entrees_de_la_tache(tache)?;
        Ok(siennes.into_iter().map(|e| e.decision.clone()).collect())
    }

    /// The tasks of a decision (none for one this backend does not hold); `Err` when it, or one
    /// of them, could not be read.
    pub(super) fn taches_de(&self, id: Uuid) -> Result<Vec<Uuid>> {
        let lien_illisible = self
            .par_id
            .get(&id)
            .is_some_and(|e| !e.attaches.illisibles.is_empty());
        if lien_illisible || self.reserves.contains(&id) {
            bail!(
                "la décision {id}, ou une de ses tâches, est en quarantaine (illisible à \
                 l'ouverture) : ses tâches ne peuvent pas être lues"
            );
        }
        let e = self.par_id.get(&id);
        Ok(e.map(|e| e.attaches.taches.iter().copied().collect())
            .unwrap_or_default())
    }

    /// What deleting these tasks does to their decisions. `Err` when one of the decisions, or a
    /// project they are to be left to, could not be read.
    pub(super) fn detachement(
        &self,
        db: &ObrainDB,
        etat: &Etat,
        taches: &HashSet<Uuid>,
    ) -> Result<Detachement> {
        let mut detachement = Detachement::default();
        for e in self.entrees_des_taches(taches)? {
            let siennes = e.attaches.taches.iter().filter(|t| taches.contains(t));
            let projets: BTreeSet<Uuid> = siennes
                .flat_map(|t| Attaches::projets_de_la_tache(etat, *t))
                .collect();
            let id = e.decision.id;
            let projets = plan::projets_existants(db, &etat.projets, &projets)
                .with_context(|| format!("la décision {id} serait à laisser à son projet"))?;
            let (projets, noeuds): (BTreeSet<Uuid>, Vec<NodeId>) = projets.into_iter().unzip();
            let manquants = projets_a_rattacher(db, e.noeud, &noeuds);
            let aretes = manquants.into_iter().map(|p| (p, e.noeud));
            detachement.aretes.extend(aretes);
            detachement.decisions.push((id, projets));
        }
        Ok(detachement)
    }

    /// The tasks are gone, their decisions are not ([`Detachement`]).
    pub(super) fn oublier_taches(&mut self, taches: &HashSet<Uuid>, d: &Detachement) {
        for tache in taches {
            self.par_tache.remove(tache);
        }
        for (id, projets) in &d.decisions {
            if let Some(e) = self.par_id.get_mut(id) {
                e.attaches.taches.retain(|t| !taches.contains(t));
                e.attaches.projets.extend(projets);
            }
        }
    }

    fn entrees_de_la_tache(&self, tache: Uuid) -> Result<Vec<&EntreeDecision>> {
        self.entrees_des_taches(&HashSet::from([tache]))
    }

    /// How many decisions each of these tasks has; `Err` when one of them could not be read.
    pub(super) fn compter_par_tache(&self, taches: &HashSet<Uuid>) -> Result<HashMap<Uuid, usize>> {
        let mut comptes = HashMap::new();
        for e in self.entrees_des_taches(taches)? {
            for tache in e.attaches.taches.iter().filter(|t| taches.contains(*t)) {
                *comptes.entry(*tache).or_insert(0) += 1;
            }
        }
        Ok(comptes)
    }

    /// The decisions of these tasks, each one once, the first one first; `Err` when one of them
    /// could not be read.
    fn entrees_des_taches(&self, taches: &HashSet<Uuid>) -> Result<Vec<&EntreeDecision>> {
        let de_l_une = |a: &Attaches| a.taches.iter().any(|t| taches.contains(t));
        let illisibles = self.quarantaine.iter().filter(|q| de_l_une(&q.attaches));
        let raisons: Vec<&str> = illisibles.map(|q| q.raison.as_str()).collect();
        if !raisons.is_empty() {
            let taches: Vec<String> = taches.iter().map(Uuid::to_string).collect();
            bail!(
                "tâche(s) {} : décision(s) en quarantaine, non lue(s) à l'ouverture ({}) ; la \
                 réponse serait partielle, elle est refusée",
                taches.join(", "),
                raisons.join(" ; ")
            );
        }
        let mut v: Vec<&EntreeDecision> = self.lisibles_des_taches(taches).collect();
        v.sort_by(|a, b| plus_recente(b, a));
        Ok(v)
    }

    /// The decisions of these tasks, each one once, among those that opening could read.
    fn lisibles_des_taches(&self, taches: &HashSet<Uuid>) -> impl Iterator<Item = &EntreeDecision> {
        let ids = taches.iter().filter_map(|t| self.par_tache.get(t));
        let ids: BTreeSet<&Uuid> = ids.flatten().collect();
        ids.into_iter().filter_map(|id| self.par_id.get(id))
    }

    /// The same, for what is counted, not listed.
    pub(super) fn comptees(&self, taches: &HashSet<Uuid>) -> Vec<&DecisionNode> {
        let siennes = self.lisibles_des_taches(taches);
        siennes.map(|e| &e.decision).collect()
    }

    /// A list that leaves out what opening could not read says so in the log, as Neo4j does
    /// for a node that does not decode.
    fn signaler_les_illisibles(&self, liste: &str) {
        for q in &self.quarantaine {
            tracing::warn!(raison = %q.raison, "{liste} : décision laissée de côté, illisible");
        }
    }

    /// Names a node that opening could not read, and keeps what can be said of it.
    fn ecarter(
        &mut self,
        raison: String,
        statut: Option<String>,
        attaches: Attaches,
        rapport: &mut RapportOuverture,
    ) {
        rapport.en_quarantaine.push(raison.clone());
        self.quarantaine.push(Illisible {
            raison,
            statut,
            attaches,
        });
    }

    /// The latest first; one that opening could not read, last.
    fn trier_par_date(&self, ids: &mut [Uuid]) {
        let date = |id: &Uuid| self.par_id.get(id).map(|e| e.decision.decided_at);
        ids.sort_by_key(|id| Reverse((date(id), *id)));
    }

    /// What `id` supersedes, then what those superseded, and so on: the nearest first, then
    /// the latest, each one once and never itself.
    fn chaine_de(&self, id: Uuid) -> Vec<Uuid> {
        let mut chaine: Vec<Uuid> = Vec::new();
        let mut niveau = vec![id];
        while !niveau.is_empty() {
            let suivantes: BTreeSet<Uuid> = niveau
                .iter()
                .filter_map(|d| self.remplacees.get(d))
                .flatten()
                .copied()
                .filter(|d| *d != id && !chaine.contains(d))
                .collect();
            niveau = suivantes.into_iter().collect();
            self.trier_par_date(&mut niveau);
            chaine.extend(&niveau);
        }
        chaine
    }

    /// Rebuilds the index at open. After the projects and the tasks: the other end of the
    /// links is resolved against them.
    pub(super) fn reconstruire(
        db: &ObrainDB,
        projets: &project::IndexProjets,
        taches: &task::IndexTaches,
        rapport: &mut RapportOuverture,
    ) -> Result<Self> {
        let store = db.store();
        let taches: HashMap<NodeId, Uuid> =
            taches.taches.iter().map(|(id, e)| (e.noeud, *id)).collect();
        let mut index = Self::default();
        for noeud in etiquettes::noeuds(db, LABEL) {
            trace::achever(db, noeud, rapport);
            let Some(n) = db.get_node(noeud) else {
                let raison = format!("nœud Decision {noeud:?} : illisible");
                let attaches = Attaches::lire(db, projets, &taches, noeud);
                index.ecarter(raison, None, attaches, rapport);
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
            let attaches = Attaches::lire(db, projets, &taches, noeud);
            let entree = match EntreeDecision::depuis_lecteur(noeud, attaches.clone(), &get) {
                Ok(e) => e,
                Err(e) => {
                    let id =
                        get("id").and_then(|v| v.as_str().and_then(|t| t.parse::<Uuid>().ok()));
                    index.reserves.extend(id);
                    let raison = format!("nœud Decision {noeud:?} : {e}");
                    index.ecarter(raison, statut_brut(&get), attaches, rapport);
                    continue;
                }
            };
            let id = entree.decision.id;
            if index.par_id.contains_key(&id) {
                // The id is on disk twice: the second node is quarantined, and the
                // id stays reserved even once the first is deleted, so a later
                // creation never lands next to the node left in quarantine.
                index.reserves.insert(id);
                let raison = format!("nœud Decision {noeud:?} : id {id} déjà pris");
                index.ecarter(raison, statut_brut(&get), attaches, rapport);
                continue;
            }
            synapse::supprimer_creations_coupees(db, noeud, rapport);
            index.publier_entree(entree);
        }
        let de_noeud: HashMap<NodeId, Uuid> =
            index.par_id.iter().map(|(id, e)| (e.noeud, *id)).collect();
        for (noeud, id) in &de_noeud {
            for (cible, arete) in store.edges_from(*noeud, Direction::Outgoing) {
                if db.get_edge(arete).is_none_or(|e| &*e.edge_type != SUCCEDE) {
                    continue;
                }
                // One that opening could not read keeps its place in the chain, by its id.
                let ancienne = de_noeud.get(&cible).copied().or_else(|| {
                    let n = db.get_node(cible)?;
                    n.get_property("id")?.as_str()?.parse().ok()
                });
                index.remplacees.entry(*id).or_default().extend(ancienne);
            }
        }
        Ok(index)
    }
}

/// The decisions of deleted tasks survive them, held by the projects of their plans, as in Neo4j.
#[derive(Default)]
pub(super) struct Detachement {
    /// Each decision, and the projects it is left to.
    decisions: Vec<(Uuid, BTreeSet<Uuid>)>,
    /// The `HAS_DECISION` edges that are missing: (project, decision).
    aretes: Vec<(NodeId, NodeId)>,
}

impl Detachement {
    pub(super) fn ids(&self) -> Vec<Uuid> {
        self.decisions.iter().map(|(id, _)| *id).collect()
    }

    /// Draws the missing edges. Call it before any edge of a task goes.
    pub(super) fn ecrire(&self, w: &mut Ecriture<'_>) -> Result<()> {
        for (projet, decision) in &self.aretes {
            w.etape()?;
            w.db.create_edge(*projet, *decision, APPARTIENT);
        }
        Ok(())
    }
}

/// Among these projects, those that do not hold the decision.
pub(super) fn projets_a_rattacher(
    db: &ObrainDB,
    decision: NodeId,
    projets: &[NodeId],
) -> Vec<NodeId> {
    let store = db.store();
    let tenants: Vec<NodeId> = store
        .edges_from(decision, Direction::Incoming)
        .into_iter()
        .filter(|(_, a)| db.get_edge(*a).is_some_and(|e| &*e.edge_type == APPARTIENT))
        .map(|(source, _)| source)
        .collect();
    let manque = |p: &NodeId| !tenants.contains(p);
    projets.iter().copied().filter(manque).collect()
}

/// What a new decision is attached to.
#[derive(Clone, Copy)]
enum Attache {
    Rien,
    Projet(Uuid),
    Tache(Uuid),
}

impl ObrainGraphStore {
    /// The decision entry of `id`, from the indexes, as a clone (the write
    /// closures work on a copy and publish a new state).
    fn entree_decision(w: &Ecriture<'_>, id: Uuid) -> Result<Option<EntreeDecision>> {
        Ok(w.index()?.decisions.par_id.get(&id).cloned())
    }

    /// A refusal for a write on a RESERVED id (on disk, quarantined at open): it
    /// is neither touched nor answered `Ok` as if absent (module doc).
    fn refuser_si_reserve(w: &Ecriture<'_>, id: Uuid, operation: &str) -> Result<()> {
        if w.index()?.decisions.reserves.contains(&id) {
            bail!(
                "{operation} de la décision {id} refusé : un nœud Decision de cet id est sur \
                 disque, illisible ou en double à l'ouverture (quarantaine, voir le rapport \
                 d'ouverture). Il n'est ni modifié ni ignoré en silence"
            );
        }
        Ok(())
    }

    /// The two creations: the node, its properties and the edge that attaches it, under the
    /// draft marker.
    async fn creer_decision(&self, decision: &DecisionNode, attache: Attache) -> Result<()> {
        let d = decision.clone();
        self.ecrire(
            move || d,
            move |d, w: &mut Ecriture<'_>| {
                let (source, attaches) = {
                    let etat = w.index()?;
                    if etat.decisions.par_id.contains_key(&d.id) {
                        bail!("une décision d'id {} existe déjà", d.id);
                    }
                    if etat.decisions.reserves.contains(&d.id) {
                        bail!(
                            "l'id {} est réservé : un nœud Decision de cet id est sur disque, \
                             illisible à l'ouverture (quarantaine). Il n'est ni repris ni écrasé",
                            d.id
                        );
                    }
                    let mut attaches = Attaches::default();
                    let source = match attache {
                        Attache::Rien => None,
                        Attache::Projet(p) => {
                            let Some(n) = etat.projets.noeud_de(p) else {
                                bail!(
                                    "création d'une décision rattachée au projet {p} : projet \
                                     inconnu de ce backend ; rien n'est créé"
                                );
                            };
                            attaches.projets.insert(p);
                            Some((n, APPARTIENT))
                        }
                        Attache::Tache(t) => {
                            let Some(e) = etat.taches.tache(t)? else {
                                // The words of the reference: the route reads them (404).
                                bail!("Failed to create decision: Task {t} not found in Neo4j");
                            };
                            attaches.taches.insert(t);
                            Some((e.noeud, ECLAIRE))
                        }
                    };
                    (source, attaches)
                };
                let noeud = etiquettes::nouveau(w, LABEL);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeNoeud)?;
                w.etape()?;
                w.poser(noeud, BROUILLON, Value::from(true));
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeMarqueur)?;
                for (_k, (cle, valeur)) in proprietes_de_creation(&d).into_iter().enumerate() {
                    w.etape()?;
                    w.poser(noeud, cle, valeur);
                    #[cfg(any(test, feature = "mock-store"))]
                    w.point(Interruption::ApresLaPropriete(_k + 1))?;
                }
                if let Some((source, type_arete)) = source {
                    w.etape()?;
                    let _ = w.db.create_edge(source, noeud, type_arete);
                }
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::AvantLeRetraitDuMarqueur)?;
                w.etape()?;
                w.db.remove_node_property(noeud, BROUILLON);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeRetraitDuMarqueur)?;
                let entree = EntreeDecision::decoder(w.db, noeud, attaches).and_then(|e| {
                    if e.decision.id == d.id {
                        Ok(e)
                    } else {
                        bail!("la décision relue n'a pas l'id écrit")
                    }
                });
                let entree = w.apres_ecriture(entree)?;
                w.rendre_durable()?;
                w.index_mut()?.decisions.publier_entree(entree);
                Ok(())
            },
        )
        .await
    }

    /// The decoded state of a decision, read back from the engine after a write.
    fn relire_decision(w: &Ecriture<'_>, e: &EntreeDecision) -> Result<EntreeDecision> {
        w.apres_ecriture(EntreeDecision::decoder(w.db, e.noeud, e.attaches.clone()))
    }

    /// Archives the decisions that a project holds, and takes them from it, by sections; one that another
    /// project has too is only taken from this one. What takes one from the project is written last: a stop
    /// leaves it there, for the next call.
    pub(super) async fn archiver_les_decisions(&self, projet: Uuid, nom: &str) -> Result<()> {
        let siennes = self.lire(|_, etat| Ok(etat.decisions.tenues_par(projet)))?;
        for section in siennes.chunks(PAR_SECTION) {
            let (section, nom) = (section.to_vec(), nom.to_string());
            self.ecrire(
                || (),
                move |(), w: &mut Ecriture<'_>| {
                    let (source, siennes) = {
                        let etat = w.index()?;
                        let siennes = section.iter();
                        let siennes = siennes.filter_map(|id| etat.decisions.par_id.get(id));
                        let siennes = siennes.map(|e| {
                            let mut projets = e.attaches.tous_les_projets(&etat).into_iter();
                            let ailleurs = projets.any(|p| p != projet && etat.projets.contient(p));
                            (e.clone(), ailleurs)
                        });
                        let siennes: Vec<(EntreeDecision, bool)> = siennes.collect();
                        (etat.projets.noeud_de(projet), siennes)
                    };
                    task::ecritures(w, |w| {
                        for (decision, ailleurs) in &siennes {
                            let dites = archivage(&nom).into_iter();
                            for (cle, valeur) in dites.filter(|_| !ailleurs) {
                                w.etape()?;
                                w.poser(decision.noeud, cle, valeur);
                            }
                            let porteurs =
                                voisins(w.db, decision.noeud, Direction::Incoming, APPARTIENT);
                            for (porteur, arete) in porteurs {
                                if Some(porteur) == source {
                                    w.etape()?;
                                    w.db.delete_edge(arete);
                                }
                            }
                        }
                        Ok(())
                    })?;
                    let mut entrees = Vec::with_capacity(siennes.len());
                    for (mut decision, _) in siennes {
                        decision.attaches.projets.remove(&projet);
                        entrees.push(Self::relire_decision(w, &decision)?);
                    }
                    w.rendre_durable()?;
                    let mut etat = w.index_mut()?;
                    for entree in entrees {
                        etat.decisions.publier_entree(entree);
                    }
                    Ok(())
                },
            )
            .await?;
        }
        Ok(())
    }
}

/// How many notes or decisions a section archives.
pub(super) const PAR_SECTION: usize = 200;

/// What the notes and the decisions of a project that is deleted say from then on.
pub(super) fn archivage(projet: &str) -> [(&'static str, Value); 3] {
    [
        ("archived_from_project", Value::from(projet.to_string())),
        ("archived_at", Value::from(Utc::now().to_rfc3339())),
        ("status", Value::from("archived")),
    ]
}

/// Set properties on a decision node (one engine write each, in order) and re-decode it,
/// WITHOUT making it durable or publishing it (the caller does both once its whole write is
/// done). `Ok(None)`: no such decision, nothing written; a RESERVED id (quarantined at
/// open) is refused.
pub(super) fn poser_proprietes_de_decision(
    w: &mut Ecriture<'_>,
    id: Uuid,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<Option<EntreeDecision>> {
    ObrainGraphStore::refuser_si_reserve(w, id, "écriture d'une propriété")?;
    let Some(ancienne) = ObrainGraphStore::entree_decision(w, id)? else {
        return Ok(None);
    };
    for (cle, valeur) in proprietes {
        w.etape()?;
        w.poser(ancienne.noeud, cle, valeur);
    }
    Ok(Some(ObrainGraphStore::relire_decision(w, &ancienne)?))
}

/// The ported half of `DecisionStore`. The name of the trait method is the name
/// of its refusal, so a refusal is findable by grepping the contract.
#[async_trait]
impl DecisionStore for ObrainGraphStore {
    async fn create_decision(&self, task_id: Uuid, decision: &DecisionNode) -> Result<()> {
        self.creer_decision(decision, Attache::Tache(task_id)).await
    }

    async fn create_decision_global(
        &self,
        decision: &DecisionNode,
        project_id: Option<Uuid>,
    ) -> Result<()> {
        let attache = project_id.map_or(Attache::Rien, Attache::Projet);
        self.creer_decision(decision, attache).await
    }

    async fn get_decision(&self, decision_id: Uuid) -> Result<Option<DecisionNode>> {
        self.lire(|_, etat| {
            Ok(etat
                .decisions
                .par_id
                .get(&decision_id)
                .map(|e| e.decision.clone()))
        })
    }

    async fn get_decision_project_id(&self, decision_id: Uuid) -> Result<Option<String>> {
        let projets = self.get_decision_project_ids(&[decision_id]).await?;
        Ok(projets.get(&decision_id).map(Uuid::to_string))
    }

    async fn get_decision_project_ids(&self, decision_ids: &[Uuid]) -> Result<HashMap<Uuid, Uuid>> {
        self.lire(|_, etat| {
            let projet = |id: &Uuid| {
                let projets = etat.decisions.projets_rattaches(etat, *id);
                Some((*id, *projets.first()?))
            };
            Ok(decision_ids.iter().filter_map(projet).collect())
        })
    }

    async fn update_decision(
        &self,
        decision_id: Uuid,
        description: Option<String>,
        rationale: Option<String>,
        chosen_option: Option<String>,
        status: Option<DecisionStatus>,
    ) -> Result<()> {
        if description.is_none()
            && rationale.is_none()
            && chosen_option.is_none()
            && status.is_none()
        {
            return Ok(());
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                Self::refuser_si_reserve(w, decision_id, "update_decision")?;
                let Some(ancienne) = Self::entree_decision(w, decision_id)? else {
                    // Neo4j's MATCH on an unknown id is a silent no-op.
                    return Ok(());
                };
                // The OLD value too: replacing a value that sat in a blob column clears
                // that slot, which the WAL does not recover (as in note.rs).
                let noeud = ancienne.noeud;
                if let Some(c) = &description {
                    w.etape()?;
                    w.poser(noeud, "description", Value::from(c.clone()));
                }
                if let Some(c) = &rationale {
                    w.etape()?;
                    w.poser(noeud, "rationale", Value::from(c.clone()));
                }
                if let Some(c) = &chosen_option {
                    w.etape()?;
                    w.poser(noeud, "chosen_option", Value::from(c.clone()));
                }
                if let Some(s) = status {
                    w.etape()?;
                    w.poser(noeud, "status", Value::from(s.to_string()));
                }
                let entree = Self::relire_decision(w, &ancienne)?;
                w.rendre_durable()?;
                w.index_mut()?.decisions.publier_entree(entree);
                Ok(())
            },
        )
        .await
    }

    async fn delete_decision(&self, decision_id: Uuid) -> Result<()> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            Self::refuser_si_reserve(w, decision_id, "delete_decision")?;
            let Some(e) = Self::entree_decision(w, decision_id)? else {
                // Neo4j's DETACH DELETE on an unknown id is a silent no-op.
                return Ok(());
            };
            let noeud = e.noeud;
            // The draft marker first: from here a crash leaves a draft, which
            // opening deletes with whatever edges remain (see the module doc).
            w.etape()?;
            w.poser(noeud, BROUILLON, Value::from(true));
            // DETACH DELETE: every edge of the decision goes with it, both ways.
            let aretes: Vec<EdgeId> =
                w.db.store()
                    .edges_from(noeud, Direction::Outgoing)
                    .into_iter()
                    .chain(w.db.store().edges_from(noeud, Direction::Incoming))
                    .map(|(_, a)| a)
                    .collect();
            for a in aretes {
                w.etape()?;
                w.db.delete_edge(a);
            }
            w.etape()?;
            if !w.db.delete_node(noeud) {
                w.interne
                    .indetermine
                    .store(true, std::sync::atomic::Ordering::Release);
                bail!(
                    "obrain a refusé la suppression du nœud {noeud:?} (décision \
                         {decision_id}) APRÈS la suppression de ses arêtes : base indéterminée, \
                         redémarrer"
                );
            }
            #[cfg(any(test, feature = "mock-store"))]
            w.point(Interruption::ApresLaSuppression)?;
            w.rendre_durable()?;
            w.index_mut()?.decisions.oublier(decision_id);
            Ok(())
        })
        .await
    }

    async fn get_decisions_for_entity(
        &self,
        entity_type: &str,
        entity_id: &str,
        limit: u32,
    ) -> Result<Vec<DecisionNode>> {
        self.decisions_de_l_entite(entity_type, entity_id, limit)
            .await
    }

    async fn set_decision_embedding(
        &self,
        decision_id: Uuid,
        embedding: &[f32],
        model: &str,
    ) -> Result<()> {
        let valeurs = Arc::from(embedding);
        let modele = model.to_owned();
        self.ecrire(
            move || Embedding::nouveau(valeurs).with_context(|| format!("décision {decision_id}")),
            move |embedding, w: &mut Ecriture<'_>| {
                Self::refuser_si_reserve(w, decision_id, "écriture de l'embedding")?;
                let Some(mut entree) = Self::entree_decision(w, decision_id)? else {
                    return Ok(());
                };
                let embedding = embedding?;
                let bloc = embedding.bloc(modele.clone());
                w.etape()?;
                w.poser(entree.noeud, BLOC_EMBEDDING, bloc.clone());
                let relu =
                    w.db.get_node(entree.noeud)
                        .and_then(|node| node.get_property(BLOC_EMBEDDING).cloned());
                w.apres_ecriture(if relu == Some(bloc) {
                    Ok(())
                } else {
                    Err(anyhow!(
                        "embedding de la décision {decision_id} différent après écriture"
                    ))
                })?;
                w.rendre_durable()?;
                entree.decision.embedding_model = Some(modele);
                entree.vecteur = VecteurStocke::Present(embedding);
                w.index_mut()?.decisions.publier_entree(entree);
                Ok(())
            },
        )
        .await
    }

    async fn get_decision_embedding(&self, decision_id: Uuid) -> Result<Option<Vec<f32>>> {
        self.lire(
            |_, etat| match etat.decisions.par_id.get(&decision_id).map(|e| &e.vecteur) {
                Some(VecteurStocke::Present(embedding)) => Ok(Some(embedding.valeurs.to_vec())),
                Some(VecteurStocke::Illisible(erreur)) => {
                    bail!("embedding de la décision {decision_id} illisible : {erreur}")
                }
                Some(VecteurStocke::Absent) | None => Ok(None),
            },
        )
    }

    async fn list_every_decision(&self) -> Result<Vec<(DecisionNode, Option<Uuid>)>> {
        self.lire(|_, etat| {
            let idx = &etat.decisions;
            idx.signaler_les_illisibles("list_every_decision");
            let mut decisions: Vec<&EntreeDecision> = idx.par_id.values().collect();
            decisions.sort_by(|a, b| plus_recente(a, b));
            let decrire = |e: &EntreeDecision| {
                let tache = e.attaches.taches.iter().min().copied();
                (e.decision.clone(), tache)
            };
            Ok(decisions.into_iter().map(decrire).collect())
        })
    }

    async fn get_decisions_without_embedding(&self) -> Result<Vec<(Uuid, String, String)>> {
        self.lire(|_, etat| {
            let mut decisions: Vec<_> = etat
                .decisions
                .par_id
                .values()
                .filter(|e| {
                    !etat.decisions.reserves.contains(&e.decision.id)
                        && matches!(e.vecteur, VecteurStocke::Absent)
                })
                .map(|e| {
                    let d = &e.decision;
                    (d.id, d.description.clone(), d.rationale.clone())
                })
                .collect();
            decisions.sort_unstable_by_key(|d| d.0);
            Ok(decisions)
        })
    }

    async fn search_decisions_by_vector(
        &self,
        query_embedding: &[f32],
        limit: usize,
        project_id: Option<&str>,
    ) -> Result<Vec<(DecisionNode, f64)>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let projet = match project_id {
            Some(id) => match id.parse::<Uuid>() {
                Ok(projet) if projet.to_string() == id => Some(projet),
                _ => return Ok(Vec::new()),
            },
            None => None,
        };
        let store = Self {
            interne: self.interne.clone(),
        };
        let valeurs = Arc::from(query_embedding);
        tokio::task::spawn_blocking(move || {
            let requete = Embedding::nouveau(valeurs)?;
            store.lire(|_, etat| {
                if projet.is_some_and(|p| etat.projets.noeud_de(p).is_none()) {
                    return Ok(Vec::new());
                }
                let mut candidats: Vec<_> = etat
                    .decisions
                    .par_id
                    .values()
                    .filter(|e| {
                        !etat.decisions.reserves.contains(&e.decision.id)
                            && projet.is_none_or(|p| e.attaches.tous_les_projets(etat).contains(&p))
                    })
                    .filter_map(|e| match &e.vecteur {
                        VecteurStocke::Present(v) => v.score(&requete).map(|s| (&e.decision, s)),
                        _ => None,
                    })
                    .collect();
                let par_score = |a: &(&DecisionNode, f64), b: &(&DecisionNode, f64)| {
                    b.1.total_cmp(&a.1).then_with(|| b.0.id.cmp(&a.0.id))
                };
                if candidats.len() > limit {
                    candidats.select_nth_unstable_by(limit, par_score);
                    candidats.truncate(limit);
                }
                candidats.sort_unstable_by(par_score);
                Ok(candidats.into_iter().map(|(d, s)| (d.clone(), s)).collect())
            })
        })
        .await?
    }

    async fn get_decisions_affecting(
        &self,
        entity_type: &str,
        entity_id: &str,
        status_filter: Option<&str>,
    ) -> Result<Vec<DecisionNode>> {
        self.decisions_qui_affectent(entity_type, entity_id, status_filter)
            .await
    }

    async fn add_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        impact_description: Option<&str>,
    ) -> Result<()> {
        self.affecter(decision_id, entity_type, entity_id, impact_description)
            .await
    }

    async fn remove_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> Result<()> {
        self.ne_plus_affecter(decision_id, entity_type, entity_id)
            .await
    }

    async fn list_decision_affects(&self, decision_id: Uuid) -> Result<Vec<AffectsRelation>> {
        self.effets_de_la_decision(decision_id).await
    }

    async fn supersede_decision(&self, new_decision_id: Uuid, old_decision_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                Self::refuser_si_reserve(w, new_decision_id, "supersede_decision")?;
                Self::refuser_si_reserve(w, old_decision_id, "supersede_decision")?;
                let Some(nouvelle) = Self::entree_decision(w, new_decision_id)? else {
                    // Neo4j's MATCH on an unknown id is a silent no-op.
                    return Ok(());
                };
                let Some(ancienne) = Self::entree_decision(w, old_decision_id)? else {
                    return Ok(());
                };
                w.etape()?;
                w.poser(
                    ancienne.noeud,
                    "status",
                    Value::from(DecisionStatus::Superseded.to_string()),
                );
                // MERGE: the edge is drawn once (see the module doc for Neo4j's).
                let deja: Option<(EdgeId, bool)> =
                    w.db.store()
                        .edges_from(nouvelle.noeud, Direction::Outgoing)
                        .into_iter()
                        .filter(|(cible, _)| *cible == ancienne.noeud)
                        .find_map(|(_, a)| {
                            let e = w.db.get_edge(a)?;
                            (&*e.edge_type == SUCCEDE).then(|| {
                                let date = e
                                    .get_property("created_at")
                                    .is_some_and(|v| !matches!(v, Value::Null));
                                (a, date)
                            })
                        });
                let arete = match deja {
                    Some((a, _)) => a,
                    None => {
                        w.etape()?;
                        w.db.create_edge(nouvelle.noeud, ancienne.noeud, SUCCEDE)
                    }
                };
                // Also when the edge is there WITHOUT its date: a call cut between the
                // edge and its `created_at` is finished by the retry.
                if !deja.is_some_and(|(_, date)| date) {
                    w.etape()?;
                    w.poser_arete(arete, "created_at", Value::from(Utc::now().to_rfc3339()));
                }
                let entree = Self::relire_decision(w, &ancienne)?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.decisions.publier_entree(entree);
                etat.decisions
                    .remplacees
                    .entry(new_decision_id)
                    .or_default()
                    .insert(old_decision_id);
                Ok(())
            },
        )
        .await
    }

    async fn get_decision_timeline(
        &self,
        task_id: Option<Uuid>,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<Vec<DecisionTimelineEntry>> {
        let from = from.map(crate::utils::parse_cypher_datetime).transpose()?;
        let to = to.map(crate::utils::parse_cypher_datetime).transpose()?;
        self.lire(|_, etat| {
            if let Some(tache) = task_id {
                etat.taches.tache(tache)?;
            }
            let idx = &etat.decisions;
            idx.signaler_les_illisibles("get_decision_timeline");
            let mut entrees: Vec<&EntreeDecision> = idx
                .par_id
                .values()
                .filter(|e| {
                    let date = e.decision.decided_at;
                    task_id.is_none_or(|t| e.attaches.taches.contains(&t))
                        && from.is_none_or(|f| date >= f)
                        && to.is_none_or(|t| date <= t)
                })
                .collect();
            entrees.sort_by(|a, b| plus_recente(a, b));
            let mut remplacantes: HashMap<Uuid, Vec<Uuid>> = HashMap::new();
            for (nouvelle, anciennes) in &idx.remplacees {
                for ancienne in anciennes {
                    remplacantes.entry(*ancienne).or_default().push(*nouvelle);
                }
            }
            for nouvelles in remplacantes.values_mut() {
                idx.trier_par_date(nouvelles);
            }
            let entree = |e: &EntreeDecision| DecisionTimelineEntry {
                decision: e.decision.clone(),
                supersedes_chain: idx.chaine_de(e.decision.id),
                superseded_by: remplacantes.get(&e.decision.id).map(|n| n[0]),
            };
            Ok(entrees.into_iter().map(entree).collect())
        })
    }

    async fn list_decisions_by_status(
        &self,
        status: DecisionStatus,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<DecisionListItem>, usize)> {
        let portee = Portee::de(None, project_id, workspace_slug);
        let statut = status.to_string();
        self.lire(|db, etat| {
            let projets = portee.projets(db, etat)?;
            let dedans = |projet: Option<Uuid>| {
                let tous = projets.as_ref();
                tous.is_none_or(|tous| projet.is_some_and(|p| tous.contains(&p)))
            };
            let dans_la_portee = |a: &Attaches| {
                let possibles = a.projets_possibles(etat);
                projets.is_none() || possibles.into_iter().any(|p| dedans(Some(p)))
            };
            let idx = &etat.decisions;
            let mut illisibles: Vec<&str> = Vec::new();
            for q in &idx.quarantaine {
                let du_statut = q.statut.as_ref().is_none_or(|s| *s == statut);
                if du_statut && dans_la_portee(&q.attaches) {
                    illisibles.push(&q.raison);
                }
            }
            let mut lignes = Vec::new();
            for e in idx.par_id.values() {
                if e.statut.as_ref() != Some(&statut) {
                    continue;
                }
                let raisons = &e.attaches.illisibles;
                if !raisons.is_empty() && dans_la_portee(&e.attaches) {
                    illisibles.extend(raisons.iter().map(|(raison, _)| raison.as_str()));
                }
                let (tache, projet) = e.attaches.provenance(etat);
                if dedans(projet) {
                    lignes.push((e, tache, projet));
                }
            }
            if !illisibles.is_empty() {
                bail!(
                    "décision(s) que l'ouverture n'a pas pu lire en entier ({}) ; la liste \
                     serait partielle, elle est refusée",
                    illisibles.join(" ; ")
                );
            }
            lignes.sort_by(|a, b| plus_recente(a.0, b.0));
            let total = lignes.len();
            let page = lignes.into_iter().skip(offset).take(limit);
            let ligne = |(e, task_id, project_id): (&EntreeDecision, _, _)| DecisionListItem {
                decision: e.decision.clone(),
                task_id,
                project_id,
            };
            Ok((page.map(ligne).collect(), total))
        })
    }
}
