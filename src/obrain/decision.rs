//! `DecisionStore` on obrain — the decision NODE, its direct project attachment,
//! and its supersession. A PARTIAL port: each method is either written here or
//! refused by name (`NonPorte`) with the reason in its context. Nothing is
//! answered with an empty or default value in place of a refusal.
//!
//! PORTED here, with the Neo4j semantics of `src/neo4j/decision.rs`:
//! - `create_decision_global`, `get_decision`, `update_decision`,
//!   `delete_decision`;
//! - `get_decision_project_id` and `get_decision_project_ids`, through the
//!   direct `(:Project)-[:HAS_DECISION]->(:Decision)` edge only;
//! - `supersede_decision`, the `SUPERSEDES` edge between two decisions.
//! - embedding writes, raw reads, backfill selection and exact vector search
//!   over the projects reached by direct or imported task links.
//!
//! REFUSED by name: everything that reads or writes a `Task` (the task-bound
//! `create_decision`, the `INFORMED_BY` traversals of the project id, the
//! timeline filter, the status list's task column, `get_decisions_for_entity`),
//! the `AFFECTS` edges whose targets are code entities (`File`, `Function`,
//! `Struct`, … — the code domain is not ported).
//!
//! # Layout
//!
//! A decision is one node labelled `Decision`, with the properties Neo4j writes
//! in `create_decision_global`: `id`, `description`, `rationale`,
//! `alternatives` (a list), `chosen_option` (the empty string for `None`),
//! `decided_by`, `decided_at` (RFC 3339 string), `status` (the lowercase
//! variant, as `DecisionStatus::to_string`), `sharing_consent`. The project of
//! a decision is NOT a property (Neo4j stores none): it is the incoming
//! `HAS_DECISION` edge from the `Project`, read at open into the index.
//!
//! # Divergences, all on the strict side or named
//!
//! - a creation whose `id` is already taken is refused (Neo4j would create a
//!   second node with the same id);
//! - `create_decision_global` with a `project_id` whose project this backend
//!   does not hold is refused (Neo4j errors too, with its own message);
//! - `get_decision_project_id` / `get_decision_project_ids` resolve only the
//!   direct `HAS_DECISION` edge. Vector search also uses the task links already
//!   present in imported data;
//! - an embedding write saves the raw vector, model and timestamp as one
//!   journaled value. Both formats of imported embeddings are read at open;
//! - `decided_at` is stored as an RFC 3339 **string**; Neo4j stores a `datetime`
//!   (`datetime($decided_at)`). A DIVERGENCE in favour of this backend: here the
//!   instant written is the instant read back; `Neo4jClient::node_to_decision`
//!   reads it with `get::<String>`, which a `datetime` does not convert to
//!   (`vendor/neo4rs/src/convert.rs`, `TryFrom<BoltType> for String` accepts
//!   only `BoltType::String`), so Neo4j falls back to `Utc::now()` — the time of
//!   the READ. (A migration reading Neo4j through `node_to_decision` would lose
//!   every date.) The string sorts chronologically only for the format written
//!   here (`DateTime<Utc>::to_rfc3339`: always `+00:00`, a fraction of 0/3/6/9
//!   digits, a 4-digit year); a mixed format (a `Z` suffix, another offset)
//!   would be read without error and sorted wrong. No ported method sorts or
//!   filters on `decided_at`; the future port of the timeline must sort on the
//!   PARSED value (or normalise the writes);
//! - `update_decision`, `delete_decision` and `supersede_decision` on an id that
//!   is RESERVED (a node of that id is on disk but quarantined at open) refuse,
//!   named, rather than answer `Ok` without touching it: Neo4j would act on
//!   that node. An id that is neither held nor reserved stays the silent no-op
//!   of Neo4j's `MATCH`;
//! - a decision attached to a project that opening QUARANTINED (unreadable, so
//!   absent from the project index) reads as having no project: Neo4j, which
//!   has no quarantine, would return that project's id. The decision itself is
//!   still served; only its project is not, because it cannot be verified;
//! - `supersede_decision` draws the `SUPERSEDES` edge ONCE, and only then sets
//!   `created_at` on it (RFC 3339 string). Neo4j writes
//!   `MERGE (new)-[:SUPERSEDES {created_at: datetime()}]->(old)`: the `MERGE`
//!   pattern carries a fresh `datetime()`, so it never matches an earlier edge
//!   and a repeated call draws a second one. Here a repeated call converges to
//!   the single edge the `MERGE` intends (a retry after a crash must, too);
//! - `ProjectStore::delete_project` refuses (`NonPorte`, cascade) as soon as the
//!   base holds a decision, attached to that project or not: its check counts
//!   every live node against the projects and plans it addresses, and the Neo4j
//!   cascade would have to reach the decisions (it archives them). Writing a
//!   decision therefore makes every project of the base undeletable here, until
//!   the cascade is ported;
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

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use chrono::Utc;
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::vecteur::{Embedding, VecteurStocke};
#[cfg(any(test, feature = "mock-store"))]
use super::Interruption;
use super::{project, synapse, Ecriture, Etat, NonPorte, ObrainGraphStore, RapportOuverture};
use crate::episodes::distill_models::SharingConsent;
use crate::neo4j::models::{
    AffectsRelation, DecisionListItem, DecisionNode, DecisionStatus, DecisionTimelineEntry,
};
use crate::neo4j::traits::DecisionStore;

const LABEL: &str = "Decision";
const BROUILLON: &str = "_brouillon";
const APPARTIENT: &str = "HAS_DECISION";
const ECLAIRE: &str = "INFORMED_BY";
const SUCCEDE: &str = "SUPERSEDES";
const BLOC_EMBEDDING: &str = "_po_decision_embedding_v1";

/// The methods of `DecisionStore` refused on every call, by name. Listed here so
/// the accounting of `tests/obrain_backend.rs` and `methodes_qui_servent` can
/// tell a refusal from a port.
pub const REFUSEES: &[&str] = &[
    // Reads or writes a `Task` (the `INFORMED_BY` edge): the task domain is not ported.
    "DecisionStore::create_decision",
    "DecisionStore::get_all_decisions_with_task_id",
    "DecisionStore::get_decision_timeline",
    "DecisionStore::list_decisions_by_status",
    // Reads `Task.affected_files` (indirect path) and AFFECTS edges to code entities.
    "DecisionStore::get_decisions_for_entity",
    // AFFECTS edges: their targets (File/Function/Struct/… and Task) are not ported,
    // so an edge could not be written without a phantom target, nor read back.
    "DecisionStore::get_decisions_affecting",
    "DecisionStore::add_decision_affects",
    "DecisionStore::remove_decision_affects",
    "DecisionStore::list_decision_affects",
];

/// A refusal, by name, with the reason it is not ported.
fn refus<T>(methode: &'static str, raison: &'static str) -> Result<T> {
    Err(anyhow::Error::new(NonPorte(methode)).context(raison))
}

/// The properties `create_decision_global` writes, as Neo4j names them; the
/// values are Neo4j's, except `decided_at`, a string here and a `datetime` there.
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
    // of the read. The migrator writes `ZonedDatetime`, which `as_str()` — the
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

/// One decision: where it lives in the base, what the base says about it
/// (decoded once), with the direct and imported task attachments.
#[derive(Clone)]
pub(super) struct EntreeDecision {
    noeud: NodeId,
    decision: DecisionNode,
    projets: BTreeSet<Uuid>,
    taches: Vec<(Uuid, NodeId)>,
    vecteur: VecteurStocke,
}

impl EntreeDecision {
    fn depuis_lecteur(
        noeud: NodeId,
        projet: Option<Uuid>,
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
            projets: projet.into_iter().collect(),
            taches: Vec::new(),
            vecteur,
        })
    }

    /// Decode the node (one hydration) into an entry with the given project.
    fn decoder(db: &ObrainDB, noeud: NodeId, projet: Option<Uuid>) -> Result<Self> {
        let n = db
            .get_node(noeud)
            .ok_or_else(|| anyhow!("nœud Decision {noeud:?} indexé mais absent de la base"))?;
        let get = |cle: &str| {
            n.get_property(cle)
                .filter(|v| !matches!(v, Value::Null))
                .cloned()
        };
        Self::depuis_lecteur(noeud, projet, &get)
    }

    fn projet_direct(&self) -> Option<Uuid> {
        self.projets.first().copied()
    }

    fn visible_dans(&self, etat: &Etat, projet: Uuid) -> bool {
        self.projets.contains(&projet)
            || self.taches.iter().any(|(id, noeud)| {
                etat.taches.tache(*id).ok().flatten().is_some_and(|tache| {
                    tache.noeud == *noeud
                        && etat
                            .plans
                            .par_id
                            .get(&tache.plan)
                            .is_some_and(|plan| plan.lies.contains(&projet))
                })
            })
    }
}

/// The index of the decisions.
#[derive(Default)]
pub(super) struct IndexDecisions {
    par_id: HashMap<Uuid, EntreeDecision>,
    /// Ids of nodes that are on disk but could not be read at open (quarantined):
    /// reserved, so a later creation refuses rather than overwrites what is there.
    reserves: HashSet<Uuid>,
    /// The quarantined decisions of each project (the project of the incoming
    /// `HAS_DECISION` edge), with their reason. `vue_decisions` refuses by name
    /// rather than drop them in silence: Neo4j serves every decision it reaches.
    quarantaine_par_projet: HashMap<Uuid, Vec<String>>,
}

/// Read the incoming links at open. An imported task link keeps the source
/// node identity so a quarantined or replaced task cannot grant its scope.
fn liens_du_noeud(
    db: &ObrainDB,
    projets: &project::IndexProjets,
    noeud: NodeId,
) -> (BTreeSet<Uuid>, Vec<(Uuid, NodeId)>) {
    let mut directs = BTreeSet::new();
    let mut taches = Vec::new();
    for (source, arete) in db.store().edges_from(noeud, Direction::Incoming) {
        let Some(e) = db.get_edge(arete) else {
            continue;
        };
        if !matches!(&*e.edge_type, APPARTIENT | ECLAIRE) {
            continue;
        }
        let id = db.get_node(source).and_then(|n| {
            n.get_property("id")
                .and_then(|v| v.as_str().and_then(|t| t.parse::<Uuid>().ok()))
        });
        let Some(id) = id else { continue };
        match &*e.edge_type {
            APPARTIENT if projets.noeud_de(id) == Some(source) => {
                directs.insert(id);
            }
            ECLAIRE => taches.push((id, source)),
            _ => {}
        }
    }
    (directs, taches)
}

impl IndexDecisions {
    /// The node of a decision this backend holds.
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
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

    /// The decision `id`, as the index holds it.
    pub(super) fn decision(&self, id: Uuid) -> Option<&DecisionNode> {
        self.par_id.get(&id).map(|e| &e.decision)
    }

    /// Publish an entry returned by [`poser_proprietes_de_decision`], AFTER the
    /// durability step of the write that made it.
    pub(super) fn publier_entree(&mut self, e: EntreeDecision) {
        self.publier(e);
    }

    fn inscrire(&mut self, e: EntreeDecision) {
        self.par_id.insert(e.decision.id, e);
    }

    fn desinscrire(&mut self, id: Uuid) -> Option<EntreeDecision> {
        self.par_id.remove(&id)
    }

    fn publier(&mut self, e: EntreeDecision) {
        self.inscrire(e);
    }

    /// Every project a decision is attached to: directly (`HAS_DECISION`), and through the
    /// plan of each of its tasks (`INFORMED_BY`, `HAS_TASK`, `HAS_PLAN`), as Neo4j's
    /// `decision_projects`. `false`: a task of it is on disk and could not be read, so its
    /// projects may be missing. Empty for a decision this backend does not hold.
    pub(super) fn projets_rattaches(&self, etat: &Etat, id: Uuid) -> (BTreeSet<Uuid>, bool) {
        let Some(e) = self.par_id.get(&id) else {
            return (BTreeSet::new(), true);
        };
        let mut projets = e.projets.clone();
        let mut complets = true;
        for (tache, noeud) in &e.taches {
            match etat.taches.tache(*tache) {
                Err(_) => complets = false,
                // A task replaced since the open does not grant its projects (`visible_dans`).
                Ok(Some(t)) if t.noeud == *noeud => {
                    if let Some(plan) = etat.plans.par_id.get(&t.plan) {
                        projets.extend(plan.lies.iter().copied());
                    }
                }
                Ok(_) => {}
            }
        }
        (projets, complets)
    }

    /// The decisions attached DIRECTLY to a project (`HAS_DECISION`), with their node,
    /// in `(decided_at, id)` order (a total order: Neo4j states none). For the graph
    /// read of `agent.rs`.
    pub(super) fn du_projet(&self, projet: Uuid) -> Vec<(DecisionNode, NodeId)> {
        let mut v: Vec<(DecisionNode, NodeId)> = self
            .par_id
            .values()
            .filter(|e| e.projet_direct() == Some(projet))
            .map(|e| (e.decision.clone(), e.noeud))
            .collect();
        v.sort_by(|a, b| {
            a.0.decided_at
                .cmp(&b.0.decided_at)
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        v
    }

    /// The quarantined decisions attached to `projet`, with their reasons:
    /// `vue_decisions` refuses by name when this is non-empty.
    pub(super) fn quarantaine_du_projet(&self, projet: Uuid) -> Option<&Vec<String>> {
        self.quarantaine_par_projet.get(&projet)
    }

    pub(super) fn reconstruire(
        db: &ObrainDB,
        projets: &project::IndexProjets,
        rapport: &mut RapportOuverture,
    ) -> Result<Self> {
        let store = db.store();
        let mut index = Self::default();
        let mut vus: Vec<(NodeId, Uuid)> = Vec::new();
        let mut en_quarantaine: Vec<(NodeId, String)> = Vec::new();
        for noeud in store.nodes_by_label(LABEL) {
            let Some(n) = db.get_node(noeud) else {
                let raison = format!("nœud Decision {noeud:?} : illisible");
                rapport.en_quarantaine.push(raison.clone());
                en_quarantaine.push((noeud, raison));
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
            let entree = match EntreeDecision::depuis_lecteur(noeud, None, &get) {
                Ok(v) => v,
                Err(e) => {
                    if let Some(id) =
                        get("id").and_then(|v| v.as_str().and_then(|t| t.parse::<Uuid>().ok()))
                    {
                        index.reserves.insert(id);
                    }
                    let raison = format!("nœud Decision {noeud:?} : {e}");
                    rapport.en_quarantaine.push(raison.clone());
                    en_quarantaine.push((noeud, raison));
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
                rapport.en_quarantaine.push(raison.clone());
                en_quarantaine.push((noeud, raison));
                continue;
            }
            index.inscrire(entree);
            vus.push((noeud, id));
        }

        // The project: the incoming `HAS_DECISION` edge of every indexed decision.
        // A decision attached to a project absent from the project index (a node
        // with a non-canonical id, or one quarantined at open) reads as having no
        // project: it cannot be verified. A DIVERGENCE, named in the module doc:
        // Neo4j has no quarantine and would return that project's id.
        for (noeud, id) in vus {
            let (projets, taches) = liens_du_noeud(db, projets, noeud);
            synapse::supprimer_creations_coupees(db, noeud, rapport);
            let entree = index.par_id.get_mut(&id).expect("décision indexée");
            entree.projets = projets;
            entree.taches = taches;
        }
        // A quarantined decision keeps its `HAS_DECISION` edge on disk: record it
        // under that project, so `vue_decisions` refuses by name instead of
        // silently dropping a decision Neo4j would serve.
        for (noeud, raison) in en_quarantaine {
            let (directs, _) = liens_du_noeud(db, projets, noeud);
            if let Some(p) = directs.first().copied() {
                index
                    .quarantaine_par_projet
                    .entry(p)
                    .or_default()
                    .push(raison);
            }
        }
        Ok(index)
    }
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

    /// The decoded state of a decision, read back from the engine after a write.
    fn relire_decision(w: &Ecriture<'_>, e: &EntreeDecision) -> Result<EntreeDecision> {
        let mut relue = w.apres_ecriture(EntreeDecision::decoder(w.db, e.noeud, None))?;
        relue.projets.clone_from(&e.projets);
        relue.taches.clone_from(&e.taches);
        Ok(relue)
    }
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
    async fn create_decision(&self, _task_id: Uuid, _decision: &DecisionNode) -> Result<()> {
        refus(
            "DecisionStore::create_decision",
            "écrit l'arête `(Task)-[:INFORMED_BY]->(Decision)` : domaine Task non porté",
        )
    }

    async fn create_decision_global(
        &self,
        decision: &DecisionNode,
        project_id: Option<Uuid>,
    ) -> Result<()> {
        let d = decision.clone();
        self.ecrire(
            move || d,
            move |d, w: &mut Ecriture<'_>| {
                let (projet_noeud, proprietes) = {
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
                    let projet = match project_id {
                        Some(p) => {
                            let n = etat.projets.noeud_de(p);
                            if n.is_none() {
                                bail!(
                                    "création d'une décision rattachée au projet {p} : projet \
                                     inconnu de ce backend ; rien n'est créé"
                                );
                            }
                            n
                        }
                        None => None,
                    };
                    (projet, proprietes_de_creation(&d))
                };
                let noeud = w.db.create_node(&[LABEL]);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeNoeud)?;
                w.etape()?;
                w.poser(noeud, BROUILLON, Value::from(true));
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeMarqueur)?;
                for (_k, (cle, valeur)) in proprietes.into_iter().enumerate() {
                    w.etape()?;
                    w.poser(noeud, cle, valeur);
                    #[cfg(any(test, feature = "mock-store"))]
                    w.point(Interruption::ApresLaPropriete(_k + 1))?;
                }
                if let Some(projet) = projet_noeud {
                    let _ = w.db.create_edge(projet, noeud, APPARTIENT);
                }
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::AvantLeRetraitDuMarqueur)?;
                w.etape()?;
                w.db.remove_node_property(noeud, BROUILLON);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeRetraitDuMarqueur)?;
                let entree = EntreeDecision::decoder(w.db, noeud, project_id).and_then(|e| {
                    if e.decision.id == d.id {
                        Ok(e)
                    } else {
                        bail!("la décision relue n'a pas l'id écrit")
                    }
                });
                let entree = w.apres_ecriture(entree)?;
                w.rendre_durable()?;
                w.index_mut()?.decisions.publier(entree);
                Ok(())
            },
        )
        .await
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
        self.lire(|_, etat| {
            Ok(etat
                .decisions
                .par_id
                .get(&decision_id)
                .and_then(EntreeDecision::projet_direct)
                .map(|p| p.to_string()))
        })
    }

    async fn get_decision_project_ids(&self, decision_ids: &[Uuid]) -> Result<HashMap<Uuid, Uuid>> {
        self.lire(|_, etat| {
            let mut out = HashMap::new();
            for id in decision_ids {
                if let Some(e) = etat.decisions.par_id.get(id) {
                    if let Some(p) = e.projet_direct() {
                        out.insert(*id, p);
                    }
                }
            }
            Ok(out)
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
                w.index_mut()?.decisions.publier(entree);
                Ok(())
            },
        )
        .await
    }

    async fn delete_decision(&self, decision_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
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
                w.index_mut()?.decisions.desinscrire(decision_id);
                Ok(())
            },
        )
        .await
    }

    async fn get_decisions_for_entity(
        &self,
        _entity_type: &str,
        _entity_id: &str,
        _limit: u32,
    ) -> Result<Vec<DecisionNode>> {
        refus(
            "DecisionStore::get_decisions_for_entity",
            "parcourt `Task.affected_files` (INFORMED_BY) et les arêtes AFFECTS vers des \
             entités de code : domaines non portés",
        )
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
                w.index_mut()?.decisions.publier(entree);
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

    async fn get_all_decisions_with_task_id(&self) -> Result<Vec<(DecisionNode, Uuid)>> {
        refus(
            "DecisionStore::get_all_decisions_with_task_id",
            "lit l'arête `(Task)-[:INFORMED_BY]->(Decision)` : domaine Task non porté",
        )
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
                            && projet.is_none_or(|p| e.visible_dans(etat, p))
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
        _entity_type: &str,
        _entity_id: &str,
        _status_filter: Option<&str>,
    ) -> Result<Vec<DecisionNode>> {
        refus(
            "DecisionStore::get_decisions_affecting",
            "lit les arêtes AFFECTS vers des entités de code (File/Function/… et Task) : \
             domaines non portés",
        )
    }

    async fn add_decision_affects(
        &self,
        _decision_id: Uuid,
        _entity_type: &str,
        _entity_id: &str,
        _impact_description: Option<&str>,
    ) -> Result<()> {
        refus(
            "DecisionStore::add_decision_affects",
            "écrit une arête AFFECTS vers une entité de code (File/Function/… et Task) : \
             domaines non portés, l'arête ne pourrait pas être écrite sans cible fantôme",
        )
    }

    async fn remove_decision_affects(
        &self,
        _decision_id: Uuid,
        _entity_type: &str,
        _entity_id: &str,
    ) -> Result<()> {
        refus(
            "DecisionStore::remove_decision_affects",
            "retire une arête AFFECTS vers une entité de code (File/Function/… et Task) : \
             domaines non portés",
        )
    }

    async fn list_decision_affects(&self, _decision_id: Uuid) -> Result<Vec<AffectsRelation>> {
        refus(
            "DecisionStore::list_decision_affects",
            "lit les arêtes AFFECTS vers des entités de code (File/Function/… et Task) : \
             domaines non portés",
        )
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
                w.index_mut()?.decisions.publier(entree);
                Ok(())
            },
        )
        .await
    }

    async fn get_decision_timeline(
        &self,
        _task_id: Option<Uuid>,
        _from: Option<&str>,
        _to: Option<&str>,
    ) -> Result<Vec<DecisionTimelineEntry>> {
        refus(
            "DecisionStore::get_decision_timeline",
            "filtre par tâche (`(Task)-[:INFORMED_BY]->(Decision)`) : domaine Task non porté",
        )
    }

    async fn list_decisions_by_status(
        &self,
        _status: DecisionStatus,
        _project_id: Option<Uuid>,
        _workspace_slug: Option<&str>,
        _limit: usize,
        _offset: usize,
    ) -> Result<(Vec<DecisionListItem>, usize)> {
        refus(
            "DecisionStore::list_decisions_by_status",
            "lit la tâche (INFORMED_BY) et le périmètre workspace (BELONGS_TO_WORKSPACE) : \
             domaines non portés",
        )
    }
}
