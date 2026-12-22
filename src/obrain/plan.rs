//! `PlanStore` on obrain: the core of the plan domain (lot O-PLAN-1).
//!
//! PORTED here, with the Neo4j semantics of `src/neo4j/plan.rs`:
//! - `create_plan`, `get_plan`, `list_active_plans`, `list_project_plans`,
//!   `count_project_plans`, `list_plans_for_project`;
//! - `update_plan`, `update_plan_status`;
//! - `delete_plan`, with the tasks, steps and constraints of the plan (see below).
//!
//! PORTED in `constraint.rs` (this `impl` calls it): the constraints of a plan,
//! and the HAS_PLAN links of a plan to its projects (`link_plan_to_project`,
//! `unlink_plan_from_project`, `list_plan_project_slugs`).
//!
//! Tasks, dependencies, graphs, waves and the day plan are served by `task.rs`,
//! steps by `step.rs`: the methods here delegate to them.
//!
//! REFUSED by name (`NonPorte`), not answered empty: the four task methods of
//! `task::REFUS`, with their cause.
//!
//! # Layout
//!
//! A plan is one node labelled `Plan`, with the properties Neo4j writes:
//! `id`, `title`, `description`, `status` (the Rust variant name, as Neo4j
//! does: `Draft`, `InProgress`…), `created_at` (RFC 3339 string), `created_by`,
//! `priority`, `project_id` (the empty string for none).
//!
//! The status is read as Neo4j reads it, in two ways: DECODED through
//! `pascal_to_snake_case` (`InProgress` and `in_progress` are both
//! `InProgress`, an unknown value is `Draft`), and FILTERED on the stored
//! string (`list_active_plans` and the project lists keep `Draft`, `Approved`,
//! `InProgress` as stored; `list_plans_for_project` compares the stored string
//! with `plan_status_values`). A migrated `in_progress` therefore decodes as
//! `InProgress` and is not active, exactly as on Neo4j.
//!
//! Membership in a project is the `project_id` property PLUS the incoming
//! `HAS_PLAN` edges from the project NODES the index addresses
//! ([`Entree::appartient_a`], `constraint.rs`); the project lists also require
//! the project to exist (Neo4j's `MATCH (project:Project {id})`). Neo4j stores
//! the membership as `HAS_PLAN` edges and keeps the property in step with the
//! LAST project linked (`link_plan_to_project` overwrites it, keeps the previous
//! edges; `unlink_plan_from_project` empties both). `create_plan` here writes the
//! property alone, which stands for the edge Neo4j's `create_plan` draws;
//! `link_plan_to_project` draws the edges. A migrated plan linked to A then to B
//! (`project_id = B`, two edges) is therefore served under A and B, as on Neo4j.
//!
//! # Divergences, all on the strict side
//!
//! - `create_plan` with a `project_id` whose project does not exist is REFUSED.
//!   Neo4j's `MATCH` on the project silently creates a plan with no link.
//! - `delete_plan` takes the tasks of the plan, their steps and its constraints, and leaves
//!   the decisions of the tasks to the projects of the plan, as Neo4j. It refuses, and
//!   deletes nothing, when one of these could not be read at open, or when the plan, a task
//!   or a step has an edge of a domain that is not ported: Neo4j deletes them all the same.
//!   The marker `_suppression` goes on the plan first; from there, opening finishes the
//!   whole deletion ([`achever_les_suppressions`]). The runs and the triggers of the plan
//!   stay, as in Neo4j.
//! - A plan whose `created_at` does not parse, or that lacks `title`,
//!   `description`, `created_by`, `status` or `priority`, is quarantined at open
//!   (as projects are). Neo4j fails the read of such a node, except for an
//!   unparsable `created_at`, which it replaces with "now".
//! - The ids of the plans quarantined at open are RESERVED: `create_plan` with
//!   one of them is refused, as Neo4j's uniqueness constraint would refuse it.
//! - A migrated plan with a `project_id` and NO `HAS_PLAN` edge (Neo4j writes the
//!   property before the `MATCH (project) MERGE (project)-[:HAS_PLAN]->(p)`, so a
//!   plan created while its project did not exist has the property alone) is
//!   listed and counted under that project here, and not on Neo4j. It cannot be
//!   told from a plan this backend wrote, which has no edge either; it also keeps
//!   `delete_project` of that project refused.
//! - Deleting a plan that a migrated note links (`LINKED_TO`) does not update the
//!   note's unresolved anchors (`note.rs`): `get_note_anchors` of that note keeps
//!   refusing until a restart, then answers. Strict side, transient.
//! - An update writes its properties one by one (one WAL record each; obrain has
//!   no multi-property write): a crash in the middle of `update_plan` can reopen
//!   with the new title and the old description. Each state is a valid plan;
//!   Neo4j's single `SET` is atomic. Same limit as `project.rs`.
//!
//! # Order and atomicity
//!
//! Lists sort by `ORDER BY p.priority DESC, p.created_at DESC, p.id DESC`, a
//! total order (the id breaks every tie). A creation follows the draft-marker
//! protocol of `project.rs`: the marker is set first and removed last, and
//! opening deletes what still carries it (the interruption points are those of
//! `create_project`, and `tests/store_conformance.rs` stops a creation at each
//! of them). Reads come from the in-memory index, which a write publishes only
//! once durable.

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::conversations::Cible;
use super::project::IndexProjets;
use super::task::SuppressionDeTaches;
#[cfg(any(test, feature = "mock-store"))]
use super::Interruption;
use super::{commit, constraint, decision, liens, task, Ecriture, NonPorte, ObrainGraphStore};
use crate::neo4j::client::pascal_to_snake_case;
use crate::neo4j::models::*;
use crate::neo4j::plan::plan_status_values;
use crate::neo4j::traits::{PlanStore, TriTaches};
use crate::plan::models::{TaskDetails, UpdatePlanRequest, UpdateStepRequest, UpdateTaskRequest};

const LABEL: &str = "Plan";
/// The draft marker: present from the first record of a creation to the last.
const BROUILLON: &str = "_brouillon";

/// The PLAN-level methods of `PlanStore` refused on every call, as
/// `PlanStore::<method>`. The task-and-step refusals are not repeated here:
/// they are declared with their cause in `task::REFUS`, and `refusees_plan()`
/// composes the two (a hand-kept duplicate is what emptied this account while
/// four methods still refused).
pub const REFUSEES: &[&str] = &[];

/// The Neo4j spelling of a status: the Rust variant name.
fn nom_statut(s: &PlanStatus) -> &'static str {
    match s {
        PlanStatus::Draft => "Draft",
        PlanStatus::Approved => "Approved",
        PlanStatus::InProgress => "InProgress",
        PlanStatus::Completed => "Completed",
        PlanStatus::Cancelled => "Cancelled",
    }
}

/// Decodes a stored status as `Neo4jClient::node_to_plan` does: through
/// `pascal_to_snake_case`, so `InProgress` and `in_progress` are both
/// `InProgress`; an unknown value reads as `Draft`.
fn statut_depuis(s: &str) -> PlanStatus {
    serde_json::from_str(&format!("\"{}\"", pascal_to_snake_case(s))).unwrap_or(PlanStatus::Draft)
}

/// Active statuses, on the STORED string: Neo4j's
/// `WHERE p.status IN ['Draft', 'Approved', 'InProgress']`.
fn est_actif(stocke: &str) -> bool {
    matches!(stocke, "Draft" | "Approved" | "InProgress")
}

/// `ORDER BY priority DESC, created_at DESC, id DESC`.
fn ordre_de_liste(a: &PlanNode, b: &PlanNode) -> std::cmp::Ordering {
    b.priority
        .cmp(&a.priority)
        .then_with(|| b.created_at.cmp(&a.created_at))
        .then_with(|| b.id.cmp(&a.id))
}

/// The properties a creation writes, in the order it writes them.
fn proprietes_de_creation(p: &PlanNode) -> Vec<(&'static str, Value)> {
    vec![
        ("id", Value::from(p.id.to_string())),
        ("title", Value::from(p.title.clone())),
        ("description", Value::from(p.description.clone())),
        ("status", Value::from(nom_statut(&p.status))),
        ("created_at", Value::from(p.created_at.to_rfc3339())),
        ("created_by", Value::from(p.created_by.clone())),
        ("priority", Value::from(p.priority as i64)),
        (
            "project_id",
            Value::from(p.project_id.map(|id| id.to_string()).unwrap_or_default()),
        ),
    ]
}

/// The domain value of a `Plan` node from a property lookup, with its stored
/// status. A missing `title`, `description`, `status`, `created_by`, `priority`
/// or `created_at` is an error, as in `Neo4jClient::node_to_plan`.
fn lire_plan(get: &dyn Fn(&str) -> Option<Value>) -> Result<(PlanNode, String)> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud Plan sans propriété `id` lisible"))?;
    let requise =
        |cle: &str| chaine(cle).ok_or_else(|| anyhow!("plan {id} sans propriété `{cle}`"));
    // Required, in the three stored shapes: the migrator writes `ZonedDatetime`,
    // which a string-only read took for an ABSENT property (G6: 1 154 plans, then
    // their 6 623 tasks, quarantined at open).
    let created_at: DateTime<Utc> = super::date_propriete(get, "created_at")
        .map_err(|e| anyhow!("plan {id} : {e}"))?
        .ok_or_else(|| anyhow!("plan {id} sans propriété `created_at`"))?;
    let statut = requise("status")?;
    let plan = PlanNode {
        id,
        title: requise("title")?,
        description: requise("description")?,
        status: statut_depuis(&statut),
        created_at,
        created_by: requise("created_by")?,
        priority: get("priority")
            .and_then(|v| v.as_int64())
            .ok_or_else(|| anyhow!("plan {id} sans propriété `priority`"))?
            as i32,
        project_id: chaine("project_id")
            .filter(|s| !s.is_empty())
            .and_then(|s| s.parse().ok()),
        execution_context: chaine("execution_context").filter(|s| !s.is_empty()),
        persona: chaine("persona").filter(|s| !s.is_empty()),
    };
    Ok((plan, statut))
}

/// One plan: where it lives in the base, its decoded value, its status as
/// stored (what the filters compare, as Neo4j's `WHERE p.status IN …`), and the
/// projects its `HAS_PLAN` edges come from.
pub(super) struct Entree {
    pub(super) noeud: NodeId,
    pub(super) plan: PlanNode,
    statut: String,
    pub(super) lies: BTreeSet<Uuid>,
}

impl Entree {
    /// The status as stored: what the filters compare.
    pub(super) fn statut(&self) -> &str {
        &self.statut
    }

    /// Is the plan in this project: its `project_id`, or a `HAS_PLAN` edge.
    pub(super) fn appartient_a(&self, projet: Uuid) -> bool {
        self.plan.project_id == Some(projet) || self.lies.contains(&projet)
    }

    /// Every project the plan belongs to.
    pub(super) fn projets(&self) -> BTreeSet<Uuid> {
        self.lies
            .iter()
            .copied()
            .chain(self.plan.project_id)
            .collect()
    }

    /// Re-reads the node after a write, under the read lock of the indexes
    /// (released before returning).
    pub(super) fn relire(w: &Ecriture<'_>, noeud: NodeId) -> Result<Self> {
        let etat = w.index()?;
        Self::decoder(w.db, noeud, &etat.projets)
    }

    /// Reads the node (one hydration) and its `HAS_PLAN` edges from the projects
    /// of `projets`, and decodes it.
    pub(super) fn decoder(db: &ObrainDB, noeud: NodeId, projets: &IndexProjets) -> Result<Self> {
        let n = db
            .get_node(noeud)
            .ok_or_else(|| anyhow!("nœud Plan {noeud:?} indexé mais absent de la base"))?;
        let get = |cle: &str| {
            n.get_property(cle)
                .filter(|v| !matches!(v, Value::Null))
                .cloned()
        };
        let (plan, statut) = lire_plan(&get)?;
        Ok(Self {
            noeud,
            plan,
            statut,
            lies: constraint::projets_lies(db, noeud, projets),
        })
    }
}

/// `Uuid → plan`, rebuilt from the `Plan` nodes at every open.
#[derive(Default)]
pub(super) struct IndexPlans {
    pub(super) par_id: HashMap<Uuid, Entree>,
    /// The ids of the plans quarantined at open: not served, but taken. A
    /// creation with one of them is refused (Neo4j's uniqueness constraint on
    /// `Plan.id`), as `note.rs` and `chat.rs` do.
    reserves: std::collections::HashSet<Uuid>,
    /// Why each plan quarantined at open was, for the lists over the whole base.
    quarantaine: Vec<String>,
    /// The quarantined plans of each project (its `project_id` or a `HAS_PLAN`
    /// edge), with their reason. `vue_pm` refuses by name rather than drop them
    /// in silence.
    quarantaine_par_projet: HashMap<Uuid, Vec<String>>,
}

/// The projects a quarantined plan still belongs to: its raw `project_id` and
/// its `HAS_PLAN` edges (the same membership a decoded plan has,
/// [`Entree::appartient_a`]).
pub(super) fn projets_sur_disque(
    db: &ObrainDB,
    projets: &IndexProjets,
    noeud: NodeId,
) -> BTreeSet<Uuid> {
    let mut appartenances = constraint::projets_lies(db, noeud, projets);
    if let Some(pid) = db
        .get_node(noeud)
        .and_then(|n| {
            n.get_property("project_id")
                .and_then(|v| v.as_str().map(str::to_string))
        })
        .and_then(|s| (!s.is_empty()).then(|| s.parse::<Uuid>().ok()).flatten())
    {
        appartenances.insert(pid);
    }
    appartenances
}

/// At open, once the projects are read: finishes the deletion of each plan that carries the
/// marker, with what hangs on it. Answers how many. A plan whose project does not read stays when
/// decisions hang on its tasks: [`IndexPlans::reconstruire`] quarantines it.
pub(super) fn achever_les_suppressions(db: &ObrainDB, projets: &IndexProjets) -> usize {
    let store = db.store();
    let vers = |de: NodeId, type_: &str, etiquette: &str| -> Vec<NodeId> {
        let aretes = store.edges_from(de, Direction::Outgoing).into_iter();
        let bonne = |(cible, a): &(NodeId, EdgeId)| {
            db.get_edge(*a).is_some_and(|e| &*e.edge_type == type_)
                && db
                    .get_node_labels(*cible)
                    .is_some_and(|l| l.iter().any(|l| &**l == etiquette))
        };
        aretes.filter(bonne).map(|(cible, _)| cible).collect()
    };
    let mut achevees = 0;
    for plan in store.nodes_by_label(LABEL) {
        if !marque(db, plan) {
            continue;
        }
        let taches = vers(plan, task::A_TACHE, "Task");
        let decisions = taches
            .iter()
            .flat_map(|t| vers(*t, decision::ECLAIRE, "Decision"));
        let decisions: BTreeSet<NodeId> = decisions.collect();
        if !decisions.is_empty() {
            let siens = projets_sur_disque(db, projets, plan);
            let Ok(siens) = projets_existants(db, projets, &siens) else {
                continue;
            };
            let siens: Vec<NodeId> = siens.into_iter().map(|(_, noeud)| noeud).collect();
            for d in decisions {
                for projet in decision::projets_a_rattacher(db, d, &siens) {
                    db.create_edge(projet, d, decision::APPARTIENT);
                }
            }
        }
        for tache in taches {
            for etape in vers(tache, task::A_ETAPE, "Step") {
                task::supprimer_a_l_ouverture(db, etape);
            }
            task::supprimer_a_l_ouverture(db, tache);
        }
        for contrainte in vers(plan, constraint::CONTRAINT_PAR, "Constraint") {
            task::supprimer_a_l_ouverture(db, contrainte);
        }
        task::supprimer_a_l_ouverture(db, plan);
        achevees += 1;
    }
    achevees
}

/// Whether the node carries the marker of a deletion under way.
fn marque(db: &ObrainDB, noeud: NodeId) -> bool {
    let n = db.get_node(noeud);
    n.is_some_and(|n| {
        n.get_property(task::SUPPRESSION)
            .is_some_and(|v| !matches!(v, Value::Null))
    })
}

/// The projects of this set that exist, with their node. `Err` when one of them is on disk and
/// could not be read: what is to be left to it would be lost.
pub(super) fn projets_existants(
    db: &ObrainDB,
    projets: &IndexProjets,
    ids: &BTreeSet<Uuid>,
) -> Result<Vec<(Uuid, NodeId)>> {
    let mut existants = Vec::new();
    for id in ids {
        match projets.noeud_de(*id) {
            Some(noeud) => existants.push((*id, noeud)),
            None if constraint::projet_en_quarantaine(db, *id) => {
                bail!("le projet {id} est illisible à l'ouverture (quarantaine)")
            }
            None => {}
        }
    }
    Ok(existants)
}

impl IndexPlans {
    /// The engine node of a plan this backend addresses (read by `commit.rs`
    /// to link a commit to a plan, or to list a plan's commits).
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
    }

    /// The plan `id` for a read: `Err` when its id is reserved by a quarantined node,
    /// `Ok(None)` when the base holds no such plan.
    pub(super) fn plan(&self, id: Uuid) -> Result<Option<&Entree>> {
        let plan = self.par_id.get(&id);
        if plan.is_none() && self.reserves.contains(&id) {
            bail!(
                "le plan {id} est en quarantaine (nœud illisible à l'ouverture) : le backend obrain \
                 ne répond pas pour lui"
            );
        }
        Ok(plan)
    }

    /// Every plan quarantined at open, with its reason.
    pub(super) fn quarantaine(&self) -> &[String] {
        &self.quarantaine
    }

    /// The quarantined plans of a project, with their reasons: `vue_pm` refuses
    /// by name when this is non-empty.
    pub(super) fn quarantaine_du_projet(&self, projet: Uuid) -> Option<&Vec<String>> {
        self.quarantaine_par_projet.get(&projet)
    }

    /// Rebuilds the index. Returns it with the number of drafts deleted and the
    /// nodes quarantined (named, left untouched). `projets` is read for the
    /// `HAS_PLAN` edges (module doc).
    pub(super) fn reconstruire(
        db: &ObrainDB,
        projets: &IndexProjets,
    ) -> Result<(Self, usize, Vec<String>)> {
        let store = db.store();
        let mut index = Self::default();
        let mut brouillons = 0;
        let mut quarantaine = Vec::new();
        let mut en_quarantaine: Vec<(NodeId, String)> = Vec::new();
        for noeud in store.nodes_by_label(LABEL) {
            let Some(n) = db.get_node(noeud) else {
                let raison = format!("nœud Plan {noeud:?} : illisible");
                quarantaine.push(raison.clone());
                en_quarantaine.push((noeud, raison));
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            // A creation that never reached its commit point (module doc).
            if get(BROUILLON).is_some() || (n.properties.is_empty() && store.out_degree(noeud) == 0)
            {
                db.delete_node(noeud);
                brouillons += 1;
                continue;
            }
            // Left by `achever_les_suppressions`: it says why.
            let a_supprimer = || {
                anyhow!(
                    "suppression commencée ; les décisions de ses tâches sont à laisser à son \
                     projet, illisible à l'ouverture (quarantaine)"
                )
            };
            let lu = if marque(db, noeud) {
                Err(a_supprimer())
            } else {
                lire_plan(&get)
            };
            let (plan, statut) = match lu {
                Ok(lu) => lu,
                Err(e) => {
                    let raison = format!("nœud Plan {noeud:?} : {e}");
                    quarantaine.push(raison.clone());
                    en_quarantaine.push((noeud, raison));
                    if let Some(id) = get("id")
                        .and_then(|v| v.as_str().map(str::to_string))
                        .and_then(|s| s.parse::<Uuid>().ok())
                    {
                        index.reserves.insert(id);
                    }
                    continue;
                }
            };
            if index.par_id.contains_key(&plan.id) {
                let raison = format!("nœud Plan {noeud:?} : id {} déjà pris", plan.id);
                quarantaine.push(raison.clone());
                en_quarantaine.push((noeud, raison));
                continue;
            }
            let lies = constraint::projets_lies(db, noeud, projets);
            index.par_id.insert(
                plan.id,
                Entree {
                    noeud,
                    plan,
                    statut,
                    lies,
                },
            );
        }
        // A quarantined plan keeps its membership on disk (`project_id` or a
        // `HAS_PLAN` edge): record it under each project, so `vue_pm` refuses by
        // name instead of silently dropping a plan Neo4j would serve.
        for (noeud, raison) in en_quarantaine {
            for p in projets_sur_disque(db, projets, noeud) {
                index
                    .quarantaine_par_projet
                    .entry(p)
                    .or_default()
                    .push(raison.clone());
            }
            index.quarantaine.push(raison);
        }
        Ok((index, brouillons, quarantaine))
    }
}

// The refusals keep their parameters' names for the reader; they are unused by design.
#[allow(unused_variables)]
#[async_trait]
impl PlanStore for ObrainGraphStore {
    async fn create_plan(&self, plan: &PlanNode) -> Result<()> {
        let p = plan.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let proprietes = proprietes_de_creation(&p);
                // Validate first: nothing is written when one of these refuses.
                {
                    let etat = w.index()?;
                    if etat.plans.par_id.contains_key(&p.id) {
                        bail!("un plan d'id {} existe déjà (unicité de Plan.id)", p.id);
                    }
                    if etat.plans.reserves.contains(&p.id) {
                        bail!(
                            "l'id {} est celui d'un plan en quarantaine (nœud illisible ou id \
                             en double) : réservé, la création est refusée (unicité de Plan.id)",
                            p.id
                        );
                    }
                    if let Some(projet) = p.project_id {
                        if !etat.projets.contient(projet) {
                            bail!(
                                "le projet {projet} n'existe pas : le plan {} ne peut pas y être \
                                 rattaché (le backend obrain ne crée pas de plan orphelin)",
                                p.id
                            );
                        }
                    }
                }
                let noeud = w.db.create_node(&[LABEL]);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeNoeud)?;
                w.poser(noeud, BROUILLON, Value::from(true));
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeMarqueur)?;
                for (n, (cle, valeur)) in proprietes.into_iter().enumerate() {
                    w.poser(noeud, cle, valeur);
                    #[cfg(any(test, feature = "mock-store"))]
                    w.point(Interruption::ApresLaPropriete(n + 1))?;
                }
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::AvantLeRetraitDuMarqueur)?;
                // The commit point.
                w.db.remove_node_property(noeud, BROUILLON);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeRetraitDuMarqueur)?;
                let entree = w.apres_ecriture(Entree::relire(w, noeud))?;
                w.rendre_durable()?;
                w.index_mut()?.plans.par_id.insert(p.id, entree);
                Ok(())
            },
        )
        .await
    }

    async fn get_plan(&self, id: Uuid) -> Result<Option<PlanNode>> {
        self.lire(|_, etat| Ok(etat.plans.par_id.get(&id).map(|e| e.plan.clone())))
    }

    async fn list_active_plans(&self) -> Result<Vec<PlanNode>> {
        self.lire(|_, etat| {
            let mut plans: Vec<PlanNode> = etat
                .plans
                .par_id
                .values()
                .filter(|e| est_actif(&e.statut))
                .map(|e| e.plan.clone())
                .collect();
            plans.sort_by(ordre_de_liste);
            Ok(plans)
        })
    }

    async fn list_project_plans(&self, project_id: Uuid) -> Result<Vec<PlanNode>> {
        self.lire(|_, etat| {
            // `MATCH (project:Project {id})-[:HAS_PLAN]->(p)`: no project, no plan.
            if !etat.projets.contient(project_id) {
                return Ok(Vec::new());
            }
            let mut plans: Vec<PlanNode> = etat
                .plans
                .par_id
                .values()
                .filter(|e| e.appartient_a(project_id) && est_actif(&e.statut))
                .map(|e| e.plan.clone())
                .collect();
            plans.sort_by(ordre_de_liste);
            Ok(plans)
        })
    }

    async fn count_project_plans(&self, project_id: Uuid) -> Result<i64> {
        self.lire(|_, etat| {
            if !etat.projets.contient(project_id) {
                return Ok(0);
            }
            let n = etat
                .plans
                .par_id
                .values()
                .filter(|e| e.appartient_a(project_id) && est_actif(&e.statut))
                .count();
            Ok(n as i64)
        })
    }

    async fn list_plans_for_project(
        &self,
        project_id: Uuid,
        status_filter: Option<Vec<String>>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<PlanNode>, usize)> {
        self.lire(|_, etat| {
            if !etat.projets.contient(project_id) {
                return Ok((Vec::new(), 0));
            }
            // Neo4j's normalisation of the filter, then `p.status IN $statuses` on
            // the stored string.
            let filtre = plan_status_values(status_filter.as_deref());
            let mut plans: Vec<PlanNode> = etat
                .plans
                .par_id
                .values()
                .filter(|e| {
                    e.appartient_a(project_id)
                        && filtre.as_ref().is_none_or(|f| f.contains(&e.statut))
                })
                .map(|e| e.plan.clone())
                .collect();
            plans.sort_by(ordre_de_liste);
            let total = plans.len();
            Ok((plans.into_iter().skip(offset).take(limit).collect(), total))
        })
    }

    async fn update_plan(&self, id: Uuid, updates: &UpdatePlanRequest) -> Result<()> {
        // A closed or indeterminate base refuses, even an empty update.
        self.garde()?;
        // Nothing to set: nothing is written (Neo4j answers the same).
        if updates.title.is_none() && updates.description.is_none() && updates.priority.is_none() {
            return Ok(());
        }
        let u = updates.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let noeud = {
                    let etat = w.index()?;
                    // A missing plan is a silent no-op, as in Neo4j.
                    let Some(e) = etat.plans.par_id.get(&id) else {
                        return Ok(());
                    };
                    e.noeud
                };
                if let Some(titre) = u.title {
                    w.poser(noeud, "title", Value::from(titre));
                }
                if let Some(description) = u.description {
                    w.poser(noeud, "description", Value::from(description));
                }
                if let Some(priorite) = u.priority {
                    w.poser(noeud, "priority", Value::from(priorite as i64));
                }
                let entree = w.apres_ecriture(Entree::relire(w, noeud))?;
                w.rendre_durable()?;
                w.index_mut()?.plans.par_id.insert(id, entree);
                Ok(())
            },
        )
        .await
    }

    async fn update_plan_status(&self, id: Uuid, status: PlanStatus) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                // A missing plan is a silent no-op, as in Neo4j.
                let Some(noeud) = w.index()?.plans.par_id.get(&id).map(|e| e.noeud) else {
                    return Ok(());
                };
                w.poser(noeud, "status", Value::from(nom_statut(&status)));
                let entree = w.apres_ecriture(Entree::relire(w, noeud))?;
                w.rendre_durable()?;
                w.index_mut()?.plans.par_id.insert(id, entree);
                Ok(())
            },
        )
        .await
    }

    async fn delete_plan(&self, plan_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                const METHODE: &str = "PlanStore::delete_plan (cascade)";
                let (noeud, taches, contraintes) = {
                    let etat = w.index()?;
                    let Some(noeud) = etat.plans.plan(plan_id)?.map(|e| e.noeud) else {
                        return Ok(());
                    };
                    let ids = etat.taches.ids_du_plan(plan_id)?.collect();
                    let taches = SuppressionDeTaches::preparer(w.db, &etat, ids, METHODE)?;
                    let contraintes = etat.contraintes.noeuds_du_plan(plan_id)?;
                    // Neo4j's cascade follows two types of edges, and `DETACH DELETE` drops the
                    // others. One of another type is of a domain this backend does not know, and
                    // a task or a constraint that the index does not hold would be left behind.
                    let prises: HashSet<NodeId> =
                        taches.noeuds().chain(contraintes.iter().copied()).collect();
                    let hors = |(cible, a): (NodeId, EdgeId)| {
                        let type_ = w.db.get_edge(a)?.edge_type.to_string();
                        let connue = match type_.as_str() {
                            task::A_TACHE | constraint::CONTRAINT_PAR => prises.contains(&cible),
                            liens::VISE | commit::RESULTAT => true,
                            _ => false,
                        };
                        (!connue).then_some(type_)
                    };
                    let sortantes = w.db.store().edges_from(noeud, Direction::Outgoing);
                    let hors: BTreeSet<String> = sortantes.into_iter().filter_map(hors).collect();
                    if !hors.is_empty() {
                        let hors: Vec<String> = hors.into_iter().collect();
                        return Err(anyhow::Error::new(NonPorte(METHODE)).context(format!(
                            "le plan {plan_id} porte des arêtes ({}) vers ce que ce backend ne \
                             sert pas : la suppression en cascade ne peut pas l'atteindre ici",
                            hors.join(", ")
                        )));
                    }
                    (noeud, taches, contraintes)
                };
                w.verifier_vivants(&[noeud], &format!("suppression du plan {plan_id}"))?;
                // The marker of the plan first: from there, opening finishes the whole deletion
                // ([`achever_les_suppressions`]). What it holds is marked in turn before losing an
                // edge: once its edge from the plan is gone, only its own marker says it is to go.
                task::ecritures(w, |w| {
                    w.etape()?;
                    w.poser(noeud, task::SUPPRESSION, Value::from(true));
                    taches.ecrire(w)?;
                    for contrainte in &contraintes {
                        w.etape()?;
                        w.poser(*contrainte, task::SUPPRESSION, Value::from(true));
                        task::detacher(w, *contrainte)?;
                    }
                    task::detacher(w, noeud)
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                taches.oublier(&mut etat);
                etat.contraintes.oublier_plan(plan_id);
                etat.plans.par_id.remove(&plan_id);
                etat.liens.oublier(&liens::Lie::Plan(plan_id));
                etat.conversations.oublier(Cible::Plan(plan_id));
                etat.commits.oublier_source(noeud);
                etat.executions.oublier_plan(plan_id);
                Ok(())
            },
        )
        .await
    }

    async fn link_plan_to_project(&self, plan_id: Uuid, project_id: Uuid) -> Result<()> {
        self.lier_plan_au_projet(plan_id, project_id).await
    }

    async fn list_plan_project_slugs(&self, plan_id: Uuid) -> Result<Vec<String>> {
        self.slugs_des_projets_du_plan(plan_id)
    }

    async fn unlink_plan_from_project(&self, plan_id: Uuid) -> Result<()> {
        self.delier_plan(plan_id).await
    }

    async fn create_task(&self, plan_id: Uuid, task: &TaskNode) -> Result<()> {
        self.tache_creer(plan_id, task).await
    }

    async fn get_plan_tasks(&self, plan_id: Uuid) -> Result<Vec<TaskNode>> {
        self.taches_du_plan(plan_id).await
    }

    /// La lecture scopée : projet **attesté** et plan, depuis l'index publié en UNE seule
    /// `lire` (même snapshot). `None` = portée invisible ; `Some((page, total))` = page
    /// triée et total fiable. Ne réutilise pas `taches_du_plan` async (qui clone tout) :
    /// il appelle `IndexTaches::page_taches_du_plan`, qui clone seulement la page.
    async fn list_plan_tasks_scoped(
        &self,
        projet_atteste: Uuid,
        plan_id: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> Result<Option<(Vec<TaskNode>, usize)>> {
        self.lire(|_, etat| {
            if !etat.projets.contient(projet_atteste) {
                return Ok(None); // projet absent → invisible
            }
            let Some(entree) = etat.plans.par_id.get(&plan_id) else {
                return Ok(None); // plan absent → invisible
            };
            if !entree.appartient_a(projet_atteste) {
                return Ok(None); // plan hors projet (ou sans projet) → invisible
            }
            let (page, total) = etat
                .taches
                .page_taches_du_plan(plan_id, &tri, limite, decalage)?;
            Ok(Some((page, total)))
        })
    }

    async fn get_task_with_full_details(&self, task_id: Uuid) -> Result<Option<TaskDetails>> {
        self.tache_details(task_id).await
    }

    async fn analyze_task_impact(&self, task_id: Uuid) -> Result<Vec<String>> {
        task::refus("PlanStore::analyze_task_impact")
    }

    async fn find_blocked_tasks(&self, plan_id: Uuid) -> Result<Vec<(TaskNode, Vec<TaskNode>)>> {
        self.taches_bloquees(plan_id).await
    }

    async fn update_task_status(&self, task_id: Uuid, status: TaskStatus) -> Result<()> {
        self.tache_statut(task_id, status).await
    }

    async fn interrupt_task(&self, task_id: Uuid, reason: &str) -> Result<bool> {
        self.tache_interrompre(task_id, reason).await
    }

    async fn assign_task(&self, task_id: Uuid, agent_id: &str) -> Result<()> {
        task::refus("PlanStore::assign_task")
    }

    async fn add_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()> {
        self.dependance_ajouter(task_id, depends_on_id).await
    }

    async fn remove_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()> {
        self.dependance_retirer(task_id, depends_on_id).await
    }

    async fn get_task_blockers(&self, task_id: Uuid) -> Result<Vec<TaskNode>> {
        self.bloqueurs_de(task_id).await
    }

    async fn get_tasks_blocked_by(&self, task_id: Uuid) -> Result<Vec<TaskNode>> {
        self.bloquees_par(task_id).await
    }

    async fn get_task_dependencies(&self, task_id: Uuid) -> Result<Vec<TaskNode>> {
        self.dependances_de(task_id).await
    }

    async fn get_plan_dependency_graph(
        &self,
        plan_id: Uuid,
    ) -> Result<(Vec<TaskNode>, Vec<(Uuid, Uuid)>)> {
        self.graphe_du_plan(plan_id).await
    }

    async fn get_task_enrichment_counts(
        &self,
        task_ids: &[String],
    ) -> Result<std::collections::HashMap<String, crate::neo4j::plan::TaskEnrichmentCounts>> {
        task::refus("PlanStore::get_task_enrichment_counts")
    }

    async fn get_task_enrichment_data(
        &self,
        task_ids: &[String],
    ) -> Result<std::collections::HashMap<String, crate::neo4j::plan::TaskEnrichmentData>> {
        task::refus("PlanStore::get_task_enrichment_data")
    }

    async fn get_plan_critical_path(&self, plan_id: Uuid) -> Result<Vec<TaskNode>> {
        self.chemin_critique(plan_id).await
    }

    async fn compute_waves(
        &self,
        plan_id: Uuid,
    ) -> Result<crate::neo4j::plan::WaveComputationResult> {
        self.vagues(plan_id).await
    }

    async fn get_next_available_task(&self, plan_id: Uuid) -> Result<Option<TaskNode>> {
        self.tache_suivante(plan_id).await
    }

    async fn get_task(&self, task_id: Uuid) -> Result<Option<TaskNode>> {
        self.tache_lire(task_id).await
    }

    async fn update_task(&self, task_id: Uuid, updates: &UpdateTaskRequest) -> Result<()> {
        self.tache_maj(task_id, updates).await
    }

    async fn update_task_enrichment(
        &self,
        task_id: Uuid,
        execution_context: Option<&str>,
        persona: Option<&str>,
        prompt_cache: Option<&str>,
    ) -> Result<()> {
        self.tache_enrichissement(task_id, execution_context, persona, prompt_cache)
            .await
    }

    async fn delete_task(&self, task_id: Uuid) -> Result<TaskDeletion> {
        self.tache_supprimer(task_id).await
    }

    async fn get_project_for_task(&self, task_id: Uuid) -> Result<Option<ProjectNode>> {
        self.tache_projet(task_id).await
    }

    async fn get_plan_id_for_task(&self, task_id: Uuid) -> Result<Option<Uuid>> {
        self.tache_plan(task_id).await
    }

    async fn get_day_plan(&self, user_id: Uuid, date: &str) -> Result<Vec<(Uuid, u32)>> {
        self.jour_lire(user_id, date).await
    }

    async fn set_day_plan(&self, user_id: Uuid, date: &str, ids: &[Uuid]) -> Result<()> {
        self.jour_fixer(user_id, date, ids).await
    }

    async fn add_to_day(&self, user_id: Uuid, date: &str, task_id: Uuid) -> Result<()> {
        self.jour_ajouter(user_id, date, task_id).await
    }

    async fn remove_from_day(&self, user_id: Uuid, date: &str, task_id: Uuid) -> Result<()> {
        self.jour_retirer(user_id, date, task_id).await
    }

    async fn create_step(&self, task_id: Uuid, step: &StepNode) -> Result<()> {
        self.etape_creer(task_id, step).await
    }

    async fn get_task_steps(&self, task_id: Uuid) -> Result<Vec<StepNode>> {
        self.etapes_de(task_id).await
    }

    async fn update_step(&self, step_id: Uuid, updates: &UpdateStepRequest) -> Result<()> {
        self.etape_maj(step_id, updates).await
    }

    async fn update_step_status(&self, step_id: Uuid, status: StepStatus) -> Result<()> {
        self.etape_statut(step_id, status).await
    }

    async fn get_task_step_progress(&self, task_id: Uuid) -> Result<(u32, u32)> {
        self.etapes_progression(task_id).await
    }

    async fn get_step(&self, step_id: Uuid) -> Result<Option<StepNode>> {
        self.etape_lire(step_id).await
    }

    async fn delete_step(&self, step_id: Uuid) -> Result<()> {
        self.etape_supprimer(step_id).await
    }

    async fn complete_pending_steps_for_task(&self, task_id: Uuid) -> Result<u32> {
        self.etapes_completer(task_id).await
    }

    async fn create_constraint(&self, plan_id: Uuid, constraint: &ConstraintNode) -> Result<()> {
        self.creer_contrainte(plan_id, constraint).await
    }

    async fn get_plan_constraints(&self, plan_id: Uuid) -> Result<Vec<ConstraintNode>> {
        self.contraintes_du_plan(plan_id)
    }

    async fn get_constraint(&self, constraint_id: Uuid) -> Result<Option<ConstraintNode>> {
        self.contrainte_par_id(constraint_id)
    }

    async fn update_constraint(
        &self,
        constraint_id: Uuid,
        description: Option<String>,
        constraint_type: Option<ConstraintType>,
        enforced_by: Option<String>,
    ) -> Result<()> {
        self.modifier_contrainte(constraint_id, description, constraint_type, enforced_by)
            .await
    }

    async fn delete_constraint(&self, constraint_id: Uuid) -> Result<()> {
        self.supprimer_contrainte(constraint_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obrain::Creation;
    use chrono::TimeZone;

    fn plan(titre: &str, priorite: i32, statut: PlanStatus, decalage: i64) -> PlanNode {
        PlanNode {
            id: Uuid::new_v4(),
            title: titre.to_string(),
            description: "description".to_string(),
            status: statut,
            created_at: Utc.timestamp_opt(1_700_000_000 + decalage, 0).unwrap(),
            created_by: "test".to_string(),
            priority: priorite,
            project_id: None,
            execution_context: None,
            persona: None,
        }
    }

    #[tokio::test]
    async fn cycle_de_vie_ordre_et_filtre() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let a = plan("a", 1, PlanStatus::Draft, 0);
        let b = plan("b", 5, PlanStatus::InProgress, 0);
        let c = plan("c", 5, PlanStatus::Completed, 10);
        for p in [&a, &b, &c] {
            store.create_plan(p).await.unwrap();
        }
        assert_eq!(store.get_plan(a.id).await.unwrap().unwrap().title, "a");
        // priorité décroissante, puis created_at décroissant ; terminé exclu
        let actifs: Vec<String> = store
            .list_active_plans()
            .await
            .unwrap()
            .into_iter()
            .map(|p| p.title)
            .collect();
        assert_eq!(actifs, vec!["b", "a"]);
        store
            .update_plan_status(a.id, PlanStatus::Completed)
            .await
            .unwrap();
        assert_eq!(store.list_active_plans().await.unwrap().len(), 1);
        store
            .update_plan(
                b.id,
                &UpdatePlanRequest {
                    title: Some("b2".into()),
                    description: None,
                    priority: Some(0),
                },
            )
            .await
            .unwrap();
        let got = store.get_plan(b.id).await.unwrap().unwrap();
        assert_eq!((got.title.as_str(), got.priority), ("b2", 0));
        store.delete_plan(c.id).await.unwrap();
        assert!(store.get_plan(c.id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn rattachement_a_un_projet_absent_est_refuse() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let mut p = plan("orphelin", 0, PlanStatus::Draft, 0);
        p.project_id = Some(Uuid::new_v4());
        let e = store.create_plan(&p).await.unwrap_err();
        assert!(
            format!("{e:#}").contains("n'existe pas"),
            "the refusal names the missing project, not another failure: {e:#}"
        );
        assert!(store.get_plan(p.id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn plan_survit_a_la_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = plan("durable", 2, PlanStatus::Approved, 0);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_plan(&p).await.unwrap();
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        let relu = store.get_plan(p.id).await.unwrap().unwrap();
        assert_eq!(relu.title, "durable");
        assert_eq!(relu.status, PlanStatus::Approved);
    }
}
