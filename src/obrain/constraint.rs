//! The constraints of a plan, and the `HAS_PLAN` links of a plan to its
//! projects, on obrain — two parts of [`PlanStore`](crate::neo4j::traits::PlanStore)
//! (`plan.rs` holds the trait `impl`; its methods for these two parts call the
//! functions written here).
//!
//! PORTED, with the Neo4j semantics of `src/neo4j/constraint.rs` and
//! `src/neo4j/plan.rs`: `create_constraint`, `get_constraint`,
//! `get_plan_constraints`, `update_constraint`, `delete_constraint`,
//! `link_plan_to_project`, `unlink_plan_from_project`, `list_plan_project_slugs`.
//!
//! # Layout
//!
//! - A constraint is one node labelled `Constraint` with the properties Neo4j
//!   writes: `id`, `constraint_type` (the `Display` spelling, `performance`…),
//!   `description`, `enforced_by` (the empty string for none, read back as
//!   `None`, as Neo4j does). Its plan holds it by the edge
//!   `(:Plan)-[:CONSTRAINED_BY]->(:Constraint)`.
//! - A plan belongs to a project by the edge `(:Project)-[:HAS_PLAN]->(:Plan)`
//!   AND by its `project_id` property, as in Neo4j. `create_plan` on this backend
//!   writes only the property (`plan.rs`): its implicit link is the property.
//!   The projects of a plan are therefore the sources of its `HAS_PLAN` edges
//!   PLUS its `project_id` — exactly the set Neo4j has for a plan created by
//!   `create_plan` (whose `MERGE` draws the edge). Every read scoped to a project
//!   (`list_project_plans`, `count_project_plans`, `list_plans_for_project`) and
//!   `delete_project` read that set (`plan::Entree::appartient_a`).
//!
//! # Semantics kept from Neo4j
//!
//! - `link_plan_to_project` on a missing plan or project is a silent no-op
//!   (`MATCH`); otherwise it OVERWRITES `project_id` and `MERGE`s the edge: the
//!   previous links stay (it is not a move), and linking twice draws ONE edge.
//! - `unlink_plan_from_project` removes EVERY `HAS_PLAN` of the plan and clears
//!   `project_id`; a plan with no project is left as it is.
//! - `list_plan_project_slugs`: the slugs of the plan's projects, sorted and
//!   without duplicates; empty for a missing plan.
//! - `create_constraint` on a missing plan is refused (as Neo4j does); an id
//!   already taken is refused (Neo4j has a uniqueness constraint on
//!   `Constraint.id`). `update_constraint` / `delete_constraint` on a missing
//!   constraint are silent no-ops; `update_constraint` with nothing to set
//!   writes nothing. `delete_constraint` is a `DETACH DELETE`.
//! - `get_plan_constraints`: by type then by description, as Neo4j.
//!
//! # Divergences, on the strict side
//!
//! - A constraint whose `id`, `constraint_type` or `description` is unreadable
//!   is quarantined at open (named in the report, left untouched, its id
//!   reserved so that no creation takes it); Neo4j would fail the read.
//! - A constraint whose plan this backend does not address (quarantined plan)
//!   is still served by `get_constraint`, and by no `get_plan_constraints`. A
//!   constraint, or a `HAS_PLAN` edge, counts only from the very node the index
//!   addresses, never from a quarantined node that shares its id.
//! - `link_plan_to_project` towards a plan or a project that the base holds but
//!   this backend quarantined is REFUSED (an error naming the quarantine), where
//!   Neo4j's `MATCH` would find the node and link it. An id the base does not
//!   hold at all stays a silent no-op, as in Neo4j.
//! - `unlink_plan_from_project` clears a plan whose only link is its
//!   `project_id` (no edge). Neo4j's `MATCH` on `HAS_PLAN` would leave such a
//!   plan alone, but on Neo4j it cannot arise from the API (its `create_plan`
//!   draws the edge), while on obrain it is the normal state of a plan created
//!   in a project, whose property stands for that edge: the outcome is the same.
//!
//! # Atomicity, built by ordering
//!
//! - **create_constraint**: the draft marker `_brouillon` is set first, the
//!   properties and the `CONSTRAINED_BY` edge follow, the marker is removed last
//!   (the commit point). Opening deletes a draft with its edges.
//! - **link_plan_to_project**: no marker is needed, the order makes every
//!   prefix equivalent to "before" or "after". (1) the previous `project_id`, if
//!   it had no edge, gets one (the membership does not change); (2) `project_id`
//!   is overwritten (the membership is now the final one, through the property);
//!   (3) the edge of the new project is drawn if it is missing (redundant with
//!   the property, so nothing changes for a reader).
//! - **unlink_plan_from_project**: the marker `_deliaison` is set first; the
//!   edges go, `project_id` is cleared, the marker goes last. Opening FINISHES an
//!   unlink that still carries the marker (`achever_les_deliaisons`): once
//!   requested, it is carried out, never left half-way.
//! - **update_constraint**: the properties are written one by one with no marker
//!   (as `update_plan` and the notes' updates): a crash in between leaves some of
//!   them written.
//! - **delete_constraint**: its edges go, then the node. A crash in between
//!   leaves a constraint with no plan; the retry deletes it.
//!
//! Every write is published to the index only after its durability step, and a
//! failure after a first engine write makes the store indeterminate.
//!
//! A value longer than `SEUIL_COLONNE_BLOB` (a long `description` or
//! `enforced_by`) goes to a blob column that the WAL does not recover (see
//! `mod.rs`): `create_constraint` then pays the full flush BEFORE the marker is
//! removed, and `update_constraint` pays it when the new value or the value it
//! replaces is that long, as `plan.rs` and `note.rs` do.

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::{etiquettes, plan, project, task, Ecriture, ObrainGraphStore, RapportOuverture};
use crate::neo4j::models::{ConstraintNode, ConstraintType};
use crate::neo4j::Missing;

const LABEL: &str = "Constraint";
const LABEL_PLAN: &str = "Plan";
const LABEL_PROJET: &str = "Project";
/// The draft marker of a creation.
const BROUILLON: &str = "_brouillon";
/// The marker of an unlink in progress, on the `Plan` node.
const DELIAISON: &str = "_deliaison";
pub(super) const CONTRAINT_PAR: &str = "CONSTRAINED_BY";
pub(super) const A_LE_PLAN: &str = "HAS_PLAN";

/// The Neo4j reading of a stored type: lowercased, an unknown value is `Other`.
fn type_depuis(s: &str) -> ConstraintType {
    match s.to_lowercase().as_str() {
        "performance" => ConstraintType::Performance,
        "compatibility" => ConstraintType::Compatibility,
        "security" => ConstraintType::Security,
        "style" => ConstraintType::Style,
        "testing" => ConstraintType::Testing,
        _ => ConstraintType::Other,
    }
}

/// The domain value of a `Constraint` node. `id`, `constraint_type` and
/// `description` are required, as in Neo4j's `node.get(..)?`.
fn lire_contrainte(get: &dyn Fn(&str) -> Option<Value>) -> Result<ConstraintNode> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud Constraint sans propriété `id` lisible"))?;
    let requise =
        |cle: &str| chaine(cle).ok_or_else(|| anyhow!("contrainte {id} sans propriété `{cle}`"));
    Ok(ConstraintNode {
        id,
        constraint_type: type_depuis(&requise("constraint_type")?),
        description: requise("description")?,
        enforced_by: chaine("enforced_by").filter(|s| !s.is_empty()),
    })
}

/// The edges of type `type_arete` arriving at `noeud`, with their source.
fn aretes_entrantes(db: &ObrainDB, noeud: NodeId, type_arete: &str) -> Vec<(EdgeId, NodeId)> {
    db.store()
        .edges_from(noeud, Direction::Incoming)
        .into_iter()
        .filter_map(|(_, a)| {
            let e = db.get_edge(a)?;
            (&*e.edge_type == type_arete && e.dst == noeud).then_some((a, e.src))
        })
        .collect()
}

/// Every edge of `noeud`, both directions (what a `DETACH DELETE` removes).
fn toutes_les_aretes(db: &ObrainDB, noeud: NodeId) -> Vec<EdgeId> {
    let store = db.store();
    let mut aretes: Vec<EdgeId> = store
        .edges_from(noeud, Direction::Outgoing)
        .into_iter()
        .chain(store.edges_from(noeud, Direction::Incoming))
        .map(|(_, a)| a)
        .collect();
    aretes.sort_unstable();
    aretes.dedup();
    aretes
}

/// The `id` of a node carrying `label`, if readable.
fn id_du_noeud(db: &ObrainDB, noeud: NodeId, label: &str) -> Option<Uuid> {
    if !etiquettes::porte(db, noeud, label) {
        return None;
    }
    db.get_node(noeud)?
        .get_property("id")
        .and_then(|v| v.as_str().and_then(|s| s.parse().ok()))
}

/// The projects a plan node is linked to by a `HAS_PLAN` edge (its
/// `project_id` aside). Read by `plan::Entree` at each decoding. Only an edge
/// from the very NODE `projets` indexes counts: a quarantined `Project` node
/// that shares the id of an indexed one links nothing.
pub(super) fn projets_lies(
    db: &ObrainDB,
    noeud_plan: NodeId,
    projets: &project::IndexProjets,
) -> BTreeSet<Uuid> {
    aretes_entrantes(db, noeud_plan, A_LE_PLAN)
        .into_iter()
        .filter_map(|(_, src)| {
            let id = id_du_noeud(db, src, LABEL_PROJET)?;
            (projets.noeud_de(id) == Some(src)).then_some(id)
        })
        .collect()
}

/// Is there, in the base, a node `label` of this id that the indexes do not
/// address (a quarantined one)? A scan of that label: paid only on the miss
/// path of a link.
fn en_quarantaine(db: &ObrainDB, label: &str, id: Uuid) -> bool {
    etiquettes::noeuds(db, label)
        .into_iter()
        .any(|n| id_du_noeud(db, n, label) == Some(id))
}

/// Whether a project of this id is on disk and not served ([`en_quarantaine`]).
pub(super) fn projet_en_quarantaine(db: &ObrainDB, id: Uuid) -> bool {
    en_quarantaine(db, LABEL_PROJET, id)
}

/// Opening: finishes every unlink interrupted after its marker (module doc).
/// Runs BEFORE the plan index is rebuilt, so the plans decode finished.
pub(super) fn achever_les_deliaisons(db: &ObrainDB, rapport: &mut RapportOuverture) {
    for noeud in etiquettes::noeuds(db, LABEL_PLAN) {
        let marque = db
            .get_node(noeud)
            .and_then(|n| n.get_property(DELIAISON).cloned())
            .is_some_and(|v| !matches!(v, Value::Null));
        if !marque {
            continue;
        }
        for (a, _) in aretes_entrantes(db, noeud, A_LE_PLAN) {
            db.delete_edge(a);
        }
        // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
        db.set_node_property(noeud, "project_id", Value::from(""));
        db.remove_node_property(noeud, DELIAISON);
        rapport.deliaisons_achevees += 1;
    }
}

/// One constraint: its node, its value, its plan (if this backend addresses it).
pub(super) struct EntreeContrainte {
    noeud: NodeId,
    contrainte: ConstraintNode,
    plan: Option<Uuid>,
}

impl EntreeContrainte {
    fn decoder(db: &ObrainDB, noeud: NodeId, plan: Option<Uuid>) -> Result<Self> {
        let n = db
            .get_node(noeud)
            .ok_or_else(|| anyhow!("nœud Constraint {noeud:?} indexé mais absent de la base"))?;
        let get = |cle: &str| {
            n.get_property(cle)
                .filter(|v| !matches!(v, Value::Null))
                .cloned()
        };
        Ok(Self {
            noeud,
            contrainte: lire_contrainte(&get)?,
            plan,
        })
    }
}

/// `Uuid → constraint`, rebuilt from the `Constraint` nodes at every open.
#[derive(Default)]
pub(super) struct IndexContraintes {
    par_id: HashMap<Uuid, EntreeContrainte>,
    /// Ids of quarantined nodes: no creation may take them.
    reserves: HashSet<Uuid>,
    /// The quarantined constraints of each plan (its `CONSTRAINED_BY` edge), with
    /// their reason. `vue_contraintes` refuses by name rather than drop them in
    /// silence.
    quarantaine_par_plan: HashMap<Uuid, Vec<String>>,
}

/// The indexed plan a constraint node hangs from by a `CONSTRAINED_BY` edge,
/// read as the decoded constraints are (an edge from the very NODE `plans`
/// indexes counts: a quarantined plan of the same id is not it).
fn plan_du_noeud(db: &ObrainDB, plans: &plan::IndexPlans, noeud: NodeId) -> Option<Uuid> {
    aretes_entrantes(db, noeud, CONTRAINT_PAR)
        .into_iter()
        .find_map(|(_, src)| {
            let id = id_du_noeud(db, src, LABEL_PLAN)?;
            (plans.par_id.get(&id).map(|e| e.noeud) == Some(src)).then_some(id)
        })
}

impl IndexContraintes {
    /// The constraints of these plans (`CONSTRAINED_BY`), each with its plan.
    pub(super) fn des_plans<'a>(
        &'a self,
        plans: &'a BTreeSet<Uuid>,
    ) -> impl Iterator<Item = (&'a ConstraintNode, Uuid)> + 'a {
        let avec_plan = |e: &'a EntreeContrainte| Some((&e.contrainte, e.plan?));
        let toutes = self.par_id.values().filter_map(avec_plan);
        toutes.filter(|(_, plan)| plans.contains(plan))
    }

    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
    }

    /// The plan of a constraint: `None` when there is no such constraint, `Err` when its id is
    /// that of a quarantined node.
    pub(super) fn plan_de(&self, id: Uuid) -> Result<Option<Uuid>> {
        if self.reserves.contains(&id) {
            bail!(
                "la contrainte {id} est en quarantaine (nœud illisible à l'ouverture) : son plan \
                 ne peut pas être lu"
            );
        }
        Ok(self.par_id.get(&id).and_then(|e| e.plan))
    }

    /// The nodes of the constraints of a plan; `Err` when one of them could not be read: the
    /// deletion of the plan would leave it hanging from nothing.
    pub(super) fn noeuds_du_plan(&self, plan: Uuid) -> Result<Vec<NodeId>> {
        if let Some(raisons) = self.quarantaine_du_plan(plan) {
            bail!(
                "le plan {plan} a des contraintes que l'ouverture n'a pas pu lire ({}) : elles \
                 n'en seraient plus rattachées à rien",
                raisons.join(" ; ")
            );
        }
        let siennes = self.par_id.values().filter(|e| e.plan == Some(plan));
        let mut noeuds: Vec<NodeId> = siennes.map(|e| e.noeud).collect();
        noeuds.sort_unstable();
        Ok(noeuds)
    }

    /// A deleted plan is gone, with its constraints.
    pub(super) fn oublier_plan(&mut self, plan: Uuid) {
        self.par_id.retain(|_, e| e.plan != Some(plan));
    }

    /// The quarantined constraints of a plan, with their reasons:
    /// `vue_contraintes` refuses by name when this is non-empty.
    pub(super) fn quarantaine_du_plan(&self, plan: Uuid) -> Option<&Vec<String>> {
        self.quarantaine_par_plan.get(&plan)
    }

    /// Rebuilds the index, after the plans: drafts are deleted with their edges,
    /// unreadable nodes quarantined (their id reserved), duplicates quarantined.
    pub(super) fn reconstruire(
        db: &ObrainDB,
        plans: &plan::IndexPlans,
        rapport: &mut RapportOuverture,
    ) -> Self {
        let mut index = Self::default();
        let mut en_quarantaine: Vec<(NodeId, String)> = Vec::new();
        for noeud in etiquettes::noeuds(db, LABEL) {
            let Some(n) = db.get_node(noeud) else {
                let raison = format!("nœud Constraint {noeud:?} : illisible");
                rapport.en_quarantaine.push(raison.clone());
                en_quarantaine.push((noeud, raison));
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            if get(BROUILLON).is_some() || n.properties.is_empty() {
                for a in toutes_les_aretes(db, noeud) {
                    db.delete_edge(a);
                }
                db.delete_node(noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            }
            let contrainte = match lire_contrainte(&get) {
                Ok(c) => c,
                Err(e) => {
                    if let Some(id) =
                        get("id").and_then(|v| v.as_str().and_then(|s| s.parse().ok()))
                    {
                        index.reserves.insert(id);
                    }
                    let raison = format!("nœud Constraint {noeud:?} : {e}");
                    rapport.en_quarantaine.push(raison.clone());
                    en_quarantaine.push((noeud, raison));
                    continue;
                }
            };
            if index.par_id.contains_key(&contrainte.id) {
                // Reserved too: once the indexed one is deleted, a new creation of
                // this id would lose to this older node at the next open.
                index.reserves.insert(contrainte.id);
                let raison = format!("nœud Constraint {noeud:?} : id {} déjà pris", contrainte.id);
                rapport.en_quarantaine.push(raison.clone());
                en_quarantaine.push((noeud, raison));
                continue;
            }
            // Held by the indexed plan NODE, not by a quarantined one of the same id.
            let plan = plan_du_noeud(db, plans, noeud);
            index.par_id.insert(
                contrainte.id,
                EntreeContrainte {
                    noeud,
                    contrainte,
                    plan,
                },
            );
        }
        // A quarantined constraint keeps its `CONSTRAINED_BY` edge on disk: record
        // it under its plan, so `vue_contraintes` refuses by name instead of
        // silently dropping a constraint Neo4j would serve.
        for (noeud, raison) in en_quarantaine {
            if let Some(plan) = plan_du_noeud(db, plans, noeud) {
                index
                    .quarantaine_par_plan
                    .entry(plan)
                    .or_default()
                    .push(raison);
            }
        }
        index
    }
}

impl ObrainGraphStore {
    pub(super) async fn creer_contrainte(
        &self,
        plan_id: Uuid,
        contrainte: &ConstraintNode,
    ) -> Result<()> {
        let c = contrainte.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                // Validate first: nothing is written when one of these refuses.
                let noeud_plan = {
                    let etat = w.index()?;
                    let Some(p) = etat.plans.par_id.get(&plan_id) else {
                        bail!(Missing::new("Plan", plan_id));
                    };
                    if etat.contraintes.par_id.contains_key(&c.id)
                        || etat.contraintes.reserves.contains(&c.id)
                    {
                        bail!(
                            "une contrainte d'id {} existe déjà (unicité de Constraint.id)",
                            c.id
                        );
                    }
                    p.noeud
                };
                let proprietes = [
                    ("id", Value::from(c.id.to_string())),
                    (
                        "constraint_type",
                        Value::from(c.constraint_type.to_string()),
                    ),
                    ("description", Value::from(c.description.clone())),
                    (
                        "enforced_by",
                        Value::from(c.enforced_by.clone().unwrap_or_default()),
                    ),
                ];
                // A value past the blob threshold is not recovered by the WAL: the
                // full flush runs before the marker goes (as in plan.rs / note.rs).
                let noeud = etiquettes::nouveau(w, LABEL);
                w.etape()?;
                w.poser(noeud, BROUILLON, Value::from(true));
                w.etape()?;
                for (cle, valeur) in proprietes {
                    w.poser(noeud, cle, valeur);
                    w.etape()?;
                }
                w.db.create_edge(noeud_plan, noeud, CONTRAINT_PAR);
                w.etape()?;
                // The commit point.
                w.db.remove_node_property(noeud, BROUILLON);
                let entree = w.apres_ecriture(
                    EntreeContrainte::decoder(w.db, noeud, Some(plan_id)).and_then(|e| {
                        if e.contrainte.id == c.id {
                            Ok(e)
                        } else {
                            Err(anyhow!("la contrainte relue n'a pas l'id écrit"))
                        }
                    }),
                )?;
                w.rendre_durable()?;
                w.index_mut()?.contraintes.par_id.insert(c.id, entree);
                Ok(())
            },
        )
        .await
    }

    pub(super) fn contrainte_par_id(&self, id: Uuid) -> Result<Option<ConstraintNode>> {
        self.lire(|_, etat| {
            Ok(etat
                .contraintes
                .par_id
                .get(&id)
                .map(|e| e.contrainte.clone()))
        })
    }

    pub(super) fn contraintes_du_plan(&self, plan_id: Uuid) -> Result<Vec<ConstraintNode>> {
        self.lire(|_, etat| {
            let entrees = etat.contraintes.par_id.values();
            let siennes = entrees.filter(|e| e.plan == Some(plan_id));
            let mut siennes: Vec<_> = siennes.map(|e| e.contrainte.clone()).collect();
            siennes.sort_by_cached_key(ConstraintNode::rank);
            Ok(siennes)
        })
    }

    pub(super) async fn modifier_contrainte(
        &self,
        id: Uuid,
        description: Option<String>,
        constraint_type: Option<ConstraintType>,
        enforced_by: Option<String>,
    ) -> Result<()> {
        // Nothing to set: nothing is written (Neo4j answers the same).
        if description.is_none() && constraint_type.is_none() && enforced_by.is_none() {
            return Ok(());
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                // A missing constraint is a silent no-op, as in Neo4j.
                let Some((noeud, plan)) = w
                    .index()?
                    .contraintes
                    .par_id
                    .get(&id)
                    .map(|e| (e.noeud, e.plan))
                else {
                    return Ok(());
                };
                if let Some(d) = description {
                    w.poser(noeud, "description", Value::from(d));
                    w.etape()?;
                }
                if let Some(t) = constraint_type {
                    w.poser(noeud, "constraint_type", Value::from(t.to_string()));
                    w.etape()?;
                }
                if let Some(e) = enforced_by {
                    w.poser(noeud, "enforced_by", Value::from(e));
                    w.etape()?;
                }
                let entree = w.apres_ecriture(EntreeContrainte::decoder(w.db, noeud, plan))?;
                w.rendre_durable()?;
                w.index_mut()?.contraintes.par_id.insert(id, entree);
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn supprimer_contrainte(&self, id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = w.index()?.contraintes.par_id.get(&id).map(|e| e.noeud) else {
                    return Ok(());
                };
                // DETACH DELETE, under the marker: cut before the node goes, opening finishes.
                w.verifier_vivants(&[noeud], &format!("suppression de la contrainte {id}"))?;
                task::ecritures(w, |w| {
                    w.etape()?;
                    w.poser(noeud, task::SUPPRESSION, Value::from(true));
                    task::detacher(w, noeud)
                })?;
                w.rendre_durable()?;
                w.index_mut()?.contraintes.par_id.remove(&id);
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn lier_plan_au_projet(&self, plan_id: Uuid, projet: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (noeud_plan, noeud_projet, ancien) = {
                    let etat = w.index()?;
                    // `MATCH` on both: one absent from the BASE is a silent no-op, as
                    // in Neo4j. One the base holds but this backend quarantined is
                    // refused: Neo4j would find it and link it.
                    let (Some(p), Some(n)) = (
                        etat.plans.par_id.get(&plan_id),
                        etat.projets.noeud_de(projet),
                    ) else {
                        let plan_absent = !etat.plans.par_id.contains_key(&plan_id);
                        let projet_absent = !etat.projets.contient(projet);
                        if plan_absent && en_quarantaine(w.db, LABEL_PLAN, plan_id) {
                            bail!(
                                "link_plan_to_project : le plan {plan_id} est dans la base mais \
                                 en quarantaine sur ce backend (nœud illisible ou id en double, \
                                 voir le rapport d'ouverture) : refusé plutôt qu'ignoré"
                            );
                        }
                        if projet_absent && en_quarantaine(w.db, LABEL_PROJET, projet) {
                            bail!(
                                "link_plan_to_project : le projet {projet} est dans la base mais \
                                 en quarantaine sur ce backend (nœud illisible ou id en double, \
                                 voir le rapport d'ouverture) : refusé plutôt qu'ignoré"
                            );
                        }
                        return Ok(());
                    };
                    let ancien = p
                        .plan
                        .project_id
                        .filter(|q| *q != projet && !p.lies.contains(q))
                        .and_then(|q| etat.projets.noeud_de(q));
                    (p.noeud, n, ancien)
                };
                let sources: HashSet<NodeId> = aretes_entrantes(w.db, noeud_plan, A_LE_PLAN)
                    .into_iter()
                    .map(|(_, s)| s)
                    .collect();
                let mut ecrit = false;
                // (1) The previous project, held only by the property, gets its edge.
                if let Some(q) = ancien.filter(|q| !sources.contains(q)) {
                    w.db.create_edge(q, noeud_plan, A_LE_PLAN);
                    w.etape()?;
                    ecrit = true;
                }
                // (2) `SET plan.project_id`.
                let actuel =
                    w.db.get_node(noeud_plan)
                        .and_then(|n| n.get_property("project_id").cloned())
                        .and_then(|v| v.as_str().map(str::to_string));
                if actuel.as_deref() != Some(projet.to_string().as_str()) {
                    w.poser(noeud_plan, "project_id", Value::from(projet.to_string()));
                    w.etape()?;
                    ecrit = true;
                }
                // (3) `MERGE (project)-[:HAS_PLAN]->(plan)`: never a second edge.
                if !sources.contains(&noeud_projet) {
                    w.db.create_edge(noeud_projet, noeud_plan, A_LE_PLAN);
                    w.etape()?;
                    ecrit = true;
                }
                if !ecrit {
                    return Ok(());
                }
                let entree = w.apres_ecriture(plan::Entree::relire(w, noeud_plan))?;
                w.rendre_durable()?;
                w.index_mut()?.plans.par_id.insert(plan_id, entree);
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn delier_plan(&self, plan_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let noeud_plan = {
                    let etat = w.index()?;
                    let Some(p) = etat.plans.par_id.get(&plan_id) else {
                        return Ok(());
                    };
                    // Neo4j reaches the `SET` only when a `HAS_PLAN` matched.
                    if p.lies.is_empty() && p.plan.project_id.is_none() {
                        return Ok(());
                    }
                    p.noeud
                };
                w.poser(noeud_plan, DELIAISON, Value::from(true));
                w.etape()?;
                for (a, _) in aretes_entrantes(w.db, noeud_plan, A_LE_PLAN) {
                    w.db.delete_edge(a);
                    w.etape()?;
                }
                w.poser(noeud_plan, "project_id", Value::from(""));
                w.etape()?;
                w.db.remove_node_property(noeud_plan, DELIAISON);
                w.etape()?;
                let entree = w.apres_ecriture(plan::Entree::relire(w, noeud_plan))?;
                w.rendre_durable()?;
                w.index_mut()?.plans.par_id.insert(plan_id, entree);
                Ok(())
            },
        )
        .await
    }

    /// A plan that another project has too is no longer of this one. Its `project_id` goes to the other
    /// first: a stop between the two leaves it in both.
    pub(super) async fn retirer_le_plan_du_projet(
        &self,
        plan_id: Uuid,
        projet: Uuid,
    ) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let lu = {
                    let etat = w.index()?;
                    let plan = etat.plans.par_id.get(&plan_id);
                    let plan = plan.filter(|p| p.appartient_a(projet));
                    plan.map(|p| {
                        // Those whose edge it has: they are there.
                        let autre = p.projets().into_iter().find(|p| *p != projet);
                        let sien = p.plan.project_id == Some(projet);
                        (
                            p.noeud,
                            etat.projets.noeud_de(projet),
                            autre.filter(|_| sien),
                        )
                    })
                };
                let Some((noeud, projet, autre)) = lu else {
                    return Ok(());
                };
                task::ecritures(w, |w| {
                    if let Some(autre) = autre {
                        w.etape()?;
                        w.poser(noeud, "project_id", Value::from(autre.to_string()));
                    }
                    for (arete, source) in aretes_entrantes(w.db, noeud, A_LE_PLAN) {
                        if Some(source) == projet {
                            w.etape()?;
                            w.db.delete_edge(arete);
                        }
                    }
                    Ok(())
                })?;
                let entree = w.apres_ecriture(plan::Entree::relire(w, noeud))?;
                w.rendre_durable()?;
                w.index_mut()?.plans.par_id.insert(plan_id, entree);
                Ok(())
            },
        )
        .await
    }

    pub(super) fn slugs_des_projets_du_plan(&self, plan_id: Uuid) -> Result<Vec<String>> {
        self.lire(|_, etat| {
            let Some(p) = etat.plans.par_id.get(&plan_id) else {
                return Ok(Vec::new());
            };
            let mut slugs: Vec<String> = p
                .projets()
                .into_iter()
                .filter_map(|id| etat.projets.projet(id).map(|x| x.slug.clone()))
                .collect();
            slugs.sort();
            slugs.dedup();
            Ok(slugs)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::models::{PlanNode, PlanStatus, ProjectNode};
    use crate::neo4j::traits::{PlanStore, ProjectStore};
    use crate::obrain::{Creation, Interruption};
    use chrono::Utc;

    fn projet(nom: &str) -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: format!("{nom} {id}"),
            slug: format!("{nom}-{id}"),
            root_path: String::new(),
            description: None,
            created_at: Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: false,
            profile: Default::default(),
        }
    }

    fn un_plan(projet: Option<Uuid>) -> PlanNode {
        PlanNode {
            id: Uuid::new_v4(),
            title: "plan".into(),
            description: "d".into(),
            status: PlanStatus::Draft,
            created_at: Utc::now(),
            created_by: "test".into(),
            priority: 1,
            project_id: projet,
            execution_context: None,
            persona: None,
        }
    }

    fn contrainte(desc: &str) -> ConstraintNode {
        ConstraintNode {
            id: Uuid::new_v4(),
            constraint_type: ConstraintType::Security,
            description: desc.into(),
            enforced_by: Some("clippy".into()),
        }
    }

    /// The `HAS_PLAN` edges of a plan in the engine, whatever the index says.
    fn aretes_has_plan(store: &ObrainGraphStore, plan_id: Uuid) -> usize {
        let noeud = store.interne.etat.read().unwrap().plans.par_id[&plan_id].noeud;
        aretes_entrantes(&store.interne.db, noeud, A_LE_PLAN).len()
    }

    #[tokio::test]
    async fn contraintes_cycle_de_vie_et_reouverture_apres_close() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = un_plan(None);
        let (a, b) = (contrainte("a"), contrainte("b"));
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_plan(&p).await.unwrap();
            store.create_constraint(p.id, &a).await.unwrap();
            store.create_constraint(p.id, &b).await.unwrap();
            // Id taken: refused; missing plan: refused.
            assert!(store.create_constraint(p.id, &a).await.is_err());
            assert!(store
                .create_constraint(Uuid::new_v4(), &contrainte("x"))
                .await
                .is_err());
            store
                .update_constraint(
                    a.id,
                    Some("a2".into()),
                    Some(ConstraintType::Performance),
                    Some(String::new()),
                )
                .await
                .unwrap();
            // Missing: silent no-ops.
            store
                .update_constraint(Uuid::new_v4(), Some("z".into()), None, None)
                .await
                .unwrap();
            store.delete_constraint(Uuid::new_v4()).await.unwrap();
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture(), &RapportOuverture::default());
        let lues = store.get_plan_constraints(p.id).await.unwrap();
        assert_eq!(
            lues.iter().map(|c| c.id).collect::<Vec<_>>(),
            vec![a.id, b.id]
        );
        let a2 = store.get_constraint(a.id).await.unwrap().unwrap();
        assert_eq!(a2.description, "a2");
        assert_eq!(a2.constraint_type, ConstraintType::Performance);
        assert_eq!(a2.enforced_by, None, "an empty enforced_by reads None");
        assert_eq!(
            store
                .get_constraint(b.id)
                .await
                .unwrap()
                .unwrap()
                .enforced_by,
            Some("clippy".into())
        );
        store.delete_constraint(a.id).await.unwrap();
        assert!(store.get_constraint(a.id).await.unwrap().is_none());
        assert_eq!(store.get_plan_constraints(p.id).await.unwrap().len(), 1);
        store.close().await.unwrap();
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(store.get_constraint(a.id).await.unwrap().is_none());
        assert_eq!(store.get_plan_constraints(p.id).await.unwrap().len(), 1);
    }

    /// Reopen acknowledged form writes without a graceful close. Exercise the
    /// short/long WAL boundary, clearing, and deletion. This does not simulate
    /// an interrupted multi-field operation before acknowledgement.
    #[tokio::test]
    async fn formulaire_contrainte_acquitte_sans_close() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = un_plan(None);
        let c = contrainte("forme");
        let long = "é".repeat(257);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_plan(&p).await.unwrap();
            store.create_constraint(p.id, &c).await.unwrap();
            store
                .update_constraint(c.id, Some(long.clone()), None, Some(long.clone()))
                .await
                .unwrap();
        }
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
            assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
            let got = store.get_constraint(c.id).await.unwrap().unwrap();
            assert_eq!(got.description, long);
            assert_eq!(got.enforced_by.as_deref(), Some(long.as_str()));
            assert_eq!(store.get_plan_constraints(p.id).await.unwrap().len(), 1);
            store
                .update_constraint(c.id, None, None, Some(String::new()))
                .await
                .unwrap();
        }
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
            let got = store.get_constraint(c.id).await.unwrap().unwrap();
            assert_eq!(got.description, long);
            assert_eq!(got.enforced_by, None);
            store.delete_constraint(c.id).await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(store.get_constraint(c.id).await.unwrap().is_none());
        assert!(store.get_plan_constraints(p.id).await.unwrap().is_empty());
        store.close().await.unwrap();
    }

    /// A creation interrupted at each of its engine writes, the store dropped
    /// WITHOUT close: the reopen deletes the draft (nothing half-made is served),
    /// and the creation can be made again.
    #[tokio::test]
    async fn creation_interrompue_sans_close_est_un_brouillon_supprime() {
        let dir = tempfile::tempdir().unwrap();
        let mut atteints = 0;
        for k in 1..=10 {
            let chemin = dir.path().join(format!("base-{k}"));
            let p = un_plan(None);
            let c = contrainte("c");
            {
                let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
                store.create_plan(&p).await.unwrap();
                store.interrompre_au_prochain(Interruption::AvantEtape(k));
                if store.create_constraint(p.id, &c).await.is_ok() {
                    break;
                }
                atteints += 1;
                assert!(store.get_constraint(c.id).await.unwrap().is_none());
                // No close.
            }
            let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
            assert_eq!(store.rapport_d_ouverture().brouillons_supprimes, 1, "k={k}");
            assert!(store.get_constraint(c.id).await.unwrap().is_none(), "k={k}");
            store.create_constraint(p.id, &c).await.unwrap();
            assert_eq!(store.get_plan_constraints(p.id).await.unwrap().len(), 1);
            store.close().await.unwrap();
        }
        assert_eq!(atteints, 7, "node, marker, 4 properties, edge");
    }

    /// A constraint node with no readable `description` is quarantined, its id
    /// reserved.
    #[tokio::test]
    async fn contrainte_illisible_en_quarantaine_et_id_reserve() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = un_plan(None);
        let c = contrainte("c");
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_plan(&p).await.unwrap();
            store.create_constraint(p.id, &c).await.unwrap();
            let noeud = store.interne.etat.read().unwrap().contraintes.par_id[&c.id].noeud;
            store.interne.db.remove_node_property(noeud, "description");
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
        assert!(store.get_constraint(c.id).await.unwrap().is_none());
        assert!(store.get_plan_constraints(p.id).await.unwrap().is_empty());
        let err = store.create_constraint(p.id, &c).await.unwrap_err();
        assert!(format!("{err:#}").contains("existe déjà"), "{err:#}");
    }

    #[tokio::test]
    async fn double_liaison_une_seule_arete_et_portee_des_lectures() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let (a, b) = (projet("a"), projet("b"));
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let p = un_plan(Some(a.id));
        store.create_plan(&p).await.unwrap();
        assert_eq!(
            aretes_has_plan(&store, p.id),
            0,
            "create_plan: the property"
        );

        store.link_plan_to_project(p.id, b.id).await.unwrap();
        store.link_plan_to_project(p.id, b.id).await.unwrap();
        // a (materialized from the property) + b, once.
        assert_eq!(aretes_has_plan(&store, p.id), 2);
        store.link_plan_to_project(p.id, a.id).await.unwrap();
        assert_eq!(aretes_has_plan(&store, p.id), 2, "MERGE: no second edge");
        assert_eq!(
            store.get_plan(p.id).await.unwrap().unwrap().project_id,
            Some(a.id)
        );
        // Missing plan or project: no-op.
        store
            .link_plan_to_project(Uuid::new_v4(), a.id)
            .await
            .unwrap();
        store
            .link_plan_to_project(p.id, Uuid::new_v4())
            .await
            .unwrap();
        assert_eq!(aretes_has_plan(&store, p.id), 2);

        // Both projects see the plan in their scoped reads.
        for proj in [a.id, b.id] {
            assert_eq!(store.count_project_plans(proj).await.unwrap(), 1);
            assert_eq!(store.list_project_plans(proj).await.unwrap().len(), 1);
            assert_eq!(
                store
                    .list_plans_for_project(proj, None, 10, 0)
                    .await
                    .unwrap()
                    .1,
                1
            );
        }
        let mut attendus = vec![a.slug.clone(), b.slug.clone()];
        attendus.sort();
        assert_eq!(store.list_plan_project_slugs(p.id).await.unwrap(), attendus);
        assert!(store
            .list_plan_project_slugs(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());

        store.unlink_plan_from_project(p.id).await.unwrap();
        assert_eq!(aretes_has_plan(&store, p.id), 0);
        assert_eq!(
            store.get_plan(p.id).await.unwrap().unwrap().project_id,
            None
        );
        assert!(store
            .list_plan_project_slugs(p.id)
            .await
            .unwrap()
            .is_empty());
        for proj in [a.id, b.id] {
            assert_eq!(store.count_project_plans(proj).await.unwrap(), 0);
        }
        // Unlinking an unlinked plan: nothing.
        store.unlink_plan_from_project(p.id).await.unwrap();
        // Now the projects go.
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();
    }

    #[tokio::test]
    async fn liens_survivent_a_la_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let (a, b) = (projet("a"), projet("b"));
        let p = un_plan(Some(a.id));
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&a).await.unwrap();
            store.create_project(&b).await.unwrap();
            store.create_plan(&p).await.unwrap();
            store.link_plan_to_project(p.id, b.id).await.unwrap();
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(aretes_has_plan(&store, p.id), 2);
        assert_eq!(store.list_plan_project_slugs(p.id).await.unwrap().len(), 2);
        assert_eq!(store.count_project_plans(a.id).await.unwrap(), 1);
        assert_eq!(
            store.get_plan(p.id).await.unwrap().unwrap().project_id,
            Some(b.id)
        );
    }

    /// A link interrupted after each of its three writes, dropped WITHOUT close.
    /// The plan was created in `a` (property only, no edge); linking it to `b`
    /// writes (1) the edge of `a`, (2) `project_id = b`, (3) the edge of `b`.
    /// Each surviving prefix is checked exactly: it reads as "before" (k=1) or
    /// as "after" (k=2, 3), never as a third state. Then the link is replayed and
    /// MERGE leaves exactly two edges.
    #[tokio::test]
    async fn liaison_interrompue_avant_ou_apres() {
        let dir = tempfile::tempdir().unwrap();
        for k in 1..=3 {
            let chemin = dir.path().join(format!("base-{k}"));
            let (a, b) = (projet("a"), projet("b"));
            let p = un_plan(Some(a.id));
            {
                let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
                store.create_project(&a).await.unwrap();
                store.create_project(&b).await.unwrap();
                store.create_plan(&p).await.unwrap();
                store.interrompre_au_prochain(Interruption::AvantEtape(k));
                let issue = store.link_plan_to_project(p.id, b.id).await;
                assert!(issue.is_err(), "k={k}: the hook must have fired");
                assert!(format!("{:#}", issue.unwrap_err()).contains("interruption injectée"));
            }
            let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
            let lu = store.get_plan(p.id).await.unwrap().unwrap();
            let slugs = store.list_plan_project_slugs(p.id).await.unwrap();
            let mut les_deux = vec![a.slug.clone(), b.slug.clone()];
            les_deux.sort();
            let (aretes, project_id, attendus) = match k {
                // (1) only: the edge of `a`, same membership as before.
                1 => (1, Some(a.id), vec![a.slug.clone()]),
                // (2): `project_id = b`, the membership is the final one.
                2 => (1, Some(b.id), les_deux.clone()),
                // (3): everything written, only the acknowledgement missing.
                _ => (2, Some(b.id), les_deux.clone()),
            };
            assert_eq!(aretes_has_plan(&store, p.id), aretes, "k={k}");
            assert_eq!(lu.project_id, project_id, "k={k}");
            assert_eq!(slugs, attendus, "k={k}");
            assert_eq!(
                store.count_project_plans(b.id).await.unwrap(),
                i64::from(k >= 2),
                "k={k}"
            );
            store.link_plan_to_project(p.id, b.id).await.unwrap();
            assert_eq!(aretes_has_plan(&store, p.id), 2, "k={k}");
            assert_eq!(store.list_plan_project_slugs(p.id).await.unwrap(), les_deux);
            store.close().await.unwrap();
        }
    }

    /// An unlink interrupted after its marker, dropped WITHOUT close: opening
    /// finishes it.
    #[tokio::test]
    async fn deliaison_interrompue_est_achevee_a_l_ouverture() {
        let dir = tempfile::tempdir().unwrap();
        for k in 1..=4 {
            let chemin = dir.path().join(format!("base-{k}"));
            let (a, b) = (projet("a"), projet("b"));
            let p = un_plan(Some(a.id));
            {
                let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
                store.create_project(&a).await.unwrap();
                store.create_project(&b).await.unwrap();
                store.create_plan(&p).await.unwrap();
                store.link_plan_to_project(p.id, b.id).await.unwrap();
                store.interrompre_au_prochain(Interruption::AvantEtape(k));
                assert!(store.unlink_plan_from_project(p.id).await.is_err(), "k={k}");
            }
            let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
            assert_eq!(store.rapport_d_ouverture().deliaisons_achevees, 1, "k={k}");
            assert!(store
                .list_plan_project_slugs(p.id)
                .await
                .unwrap()
                .is_empty());
            assert_eq!(aretes_has_plan(&store, p.id), 0, "k={k}");
            assert_eq!(
                store.get_plan(p.id).await.unwrap().unwrap().project_id,
                None
            );
            store.close().await.unwrap();
            // The repair was durable: a second open finds nothing to do.
            let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
            assert_eq!(store.rapport_d_ouverture().deliaisons_achevees, 0, "k={k}");
            store.close().await.unwrap();
        }
    }

    /// Copies a node, its labels and every property, as a base written by
    /// someone else could hold it (two nodes with one id). Raw engine writes.
    fn dupliquer(store: &ObrainGraphStore, noeud: NodeId, label: &str) -> NodeId {
        let db = &store.interne.db;
        let n = db.get_node(noeud).unwrap();
        let copie = etiquettes::creer(db, label);
        for (k, v) in n.properties.iter() {
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(copie, k.as_ref(), v.clone());
        }
        copie
    }

    fn noeud_projet(store: &ObrainGraphStore, id: Uuid) -> NodeId {
        store
            .interne
            .etat
            .read()
            .unwrap()
            .projets
            .noeud_de(id)
            .unwrap()
    }

    /// Review #1210, point 1: a constraint hangs from a plan NODE. Two `Plan`
    /// nodes share an id, the second is quarantined: a constraint drawn from the
    /// quarantined one is not served as the indexed plan's.
    #[tokio::test]
    async fn contrainte_d_un_plan_en_quarantaine_n_est_pas_celle_du_plan_indexe() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = un_plan(None);
        let c = contrainte("du double");
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_plan(&p).await.unwrap();
            let original = store.interne.etat.read().unwrap().plans.par_id[&p.id].noeud;
            let double = dupliquer(&store, original, LABEL_PLAN);
            let db = &store.interne.db;
            let n = etiquettes::creer(db, LABEL);
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(n, "id", Value::from(c.id.to_string()));
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(n, "constraint_type", Value::from("security"));
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(n, "description", Value::from("du double"));
            db.create_edge(double, n, CONTRAINT_PAR);
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
        assert!(
            store.get_plan_constraints(p.id).await.unwrap().is_empty(),
            "the constraint of the quarantined node is not the indexed plan's"
        );
        assert!(store.get_constraint(c.id).await.unwrap().is_some());
    }

    /// Review #1210, point 2: a `HAS_PLAN` edge from a QUARANTINED `Project`
    /// node that shares the id of an indexed project does not put the plan in
    /// that project (reads and the `delete_project` guard).
    #[tokio::test]
    async fn arete_d_un_projet_en_quarantaine_ne_rattache_pas_le_plan() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let a = projet("a");
        let p = un_plan(None);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&a).await.unwrap();
            store.create_plan(&p).await.unwrap();
            let double = dupliquer(&store, noeud_projet(&store, a.id), LABEL_PROJET);
            let plan = store.interne.etat.read().unwrap().plans.par_id[&p.id].noeud;
            store.interne.db.create_edge(double, plan, A_LE_PLAN);
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
        assert_eq!(store.count_project_plans(a.id).await.unwrap(), 0);
        assert!(store.list_project_plans(a.id).await.unwrap().is_empty());
        assert!(store
            .list_plan_project_slugs(p.id)
            .await
            .unwrap()
            .is_empty());
        // Nor is the project deleted: its quarantined double would come back in its place.
        let err = store.delete_project(a.id, &a.name).await.unwrap_err();
        assert!(format!("{err:#}").contains("1 nœud(s) Project"), "{err:#}");
    }

    /// Review #1210, point 3: a duplicate constraint id quarantined at open is
    /// reserved: once the indexed one is deleted, the id cannot be reused (the
    /// old quarantined node would win the next open and hide the new one).
    #[tokio::test]
    async fn doublon_de_contrainte_reserve_son_id() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = un_plan(None);
        let c = contrainte("c");
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_plan(&p).await.unwrap();
            store.create_constraint(p.id, &c).await.unwrap();
            let n = store.interne.etat.read().unwrap().contraintes.par_id[&c.id].noeud;
            dupliquer(&store, n, LABEL);
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
        store.delete_constraint(c.id).await.unwrap();
        let err = store.create_constraint(p.id, &c).await.unwrap_err();
        assert!(format!("{err:#}").contains("existe déjà"), "{err:#}");
    }

    /// Review #1210, point 5: linking to a project, or a plan, that the base
    /// holds but this backend quarantined is REFUSED by name (Neo4j's `MATCH`
    /// would find the node and link it); an id the base does not hold at all is
    /// still a silent no-op.
    #[tokio::test]
    async fn liaison_a_un_noeud_en_quarantaine_est_refusee() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let (a, b) = (projet("a"), projet("b"));
        let (p, q) = (un_plan(None), un_plan(None));
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&a).await.unwrap();
            store.create_project(&b).await.unwrap();
            store.create_plan(&p).await.unwrap();
            store.create_plan(&q).await.unwrap();
            let db = &store.interne.db;
            db.remove_node_property(noeud_projet(&store, b.id), "name");
            let nq = store.interne.etat.read().unwrap().plans.par_id[&q.id].noeud;
            db.remove_node_property(nq, "title");
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 2);
        let err = store.link_plan_to_project(p.id, b.id).await.unwrap_err();
        assert!(format!("{err:#}").contains("quarantaine"), "{err:#}");
        let err = store.link_plan_to_project(q.id, a.id).await.unwrap_err();
        assert!(format!("{err:#}").contains("quarantaine"), "{err:#}");
        assert!(store
            .list_plan_project_slugs(p.id)
            .await
            .unwrap()
            .is_empty());
        // Absent from the base: Neo4j's MATCH finds nothing either.
        store
            .link_plan_to_project(p.id, Uuid::new_v4())
            .await
            .unwrap();
        store
            .link_plan_to_project(Uuid::new_v4(), a.id)
            .await
            .unwrap();
    }

    /// Review #1210, point 6: a plan still linked to two projects is deleted
    /// (DETACH DELETE), then both projects go, and nothing comes back at open.
    #[tokio::test]
    async fn suppression_d_un_plan_encore_lie_a_deux_projets() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let (a, b) = (projet("a"), projet("b"));
        let p = un_plan(Some(a.id));
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&a).await.unwrap();
            store.create_project(&b).await.unwrap();
            store.create_plan(&p).await.unwrap();
            store.link_plan_to_project(p.id, b.id).await.unwrap();
            store.delete_plan(p.id).await.unwrap();
            assert!(store.get_plan(p.id).await.unwrap().is_none());
            for proj in [&a, &b] {
                assert_eq!(store.count_project_plans(proj.id).await.unwrap(), 0);
                store.delete_project(proj.id, &proj.name).await.unwrap();
            }
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture(), &RapportOuverture::default());
        assert!(store.get_plan(p.id).await.unwrap().is_none());
        for proj in [&a, &b] {
            assert!(store.get_project(proj.id).await.unwrap().is_none());
        }
        assert_eq!(store.interne.db.store().node_count(), 0);
    }

    /// A constraint carrying a value past 256 bytes is journaled in the WAL with
    /// its value (obrain #123): it pays the SAME single WAL fsync as a short one,
    /// at creation and at update, no full flush. Observed without any close,
    /// through the engine's counter of fsyncs.
    #[tokio::test]
    async fn une_valeur_longue_paie_le_meme_fsync_qu_une_courte() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let fsyncs = || store.fsyncs_du_wal().unwrap();
        let p = un_plan(None);
        store.create_plan(&p).await.unwrap();
        let court = contrainte(&"x".repeat(256));
        let long = contrainte(&"x".repeat(257));

        let t = fsyncs();
        store.create_constraint(p.id, &court).await.unwrap();
        let cout_court = fsyncs() - t;
        let t = fsyncs();
        store.create_constraint(p.id, &long).await.unwrap();
        let cout_long = fsyncs() - t;
        assert!(cout_court >= 1, "the WAL fsync ran");
        assert_eq!(
            cout_long, cout_court,
            "create: no full flush for a long value"
        );

        let maj = |id: Uuid, d: String| store.update_constraint(id, Some(d), None, None);
        let t = fsyncs();
        maj(court.id, "y".into()).await.unwrap();
        let base = fsyncs() - t;
        // Replacing a long value, writing a long one, a long enforced_by: same cost.
        let t = fsyncs();
        maj(long.id, "y".into()).await.unwrap();
        assert_eq!(fsyncs() - t, base, "short over long");
        let t = fsyncs();
        maj(court.id, "z".repeat(257)).await.unwrap();
        assert_eq!(fsyncs() - t, base, "update to a long value");
        let t = fsyncs();
        store
            .update_constraint(long.id, None, None, Some("e".repeat(257)))
            .await
            .unwrap();
        assert_eq!(fsyncs() - t, base, "long enforced_by");
        assert_eq!(
            store
                .get_constraint(court.id)
                .await
                .unwrap()
                .unwrap()
                .description
                .len(),
            257
        );
    }

    /// A plan takes its constraints with it, and leaves those of the others.
    #[tokio::test]
    async fn supprimer_un_plan_emporte_ses_contraintes() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let (p, autre) = (un_plan(None), un_plan(None));
        store.create_plan(&p).await.unwrap();
        store.create_plan(&autre).await.unwrap();
        let (sienne, gardee) = (contrainte("sienne"), contrainte("gardée"));
        store.create_constraint(p.id, &sienne).await.unwrap();
        store.create_constraint(autre.id, &gardee).await.unwrap();
        store.delete_plan(p.id).await.unwrap();
        assert!(store.get_plan(p.id).await.unwrap().is_none());
        assert!(store.get_constraint(sienne.id).await.unwrap().is_none());
        let restantes = store.get_plan_constraints(autre.id).await.unwrap();
        assert_eq!(restantes.len(), 1);
        // The id is free again: nothing of the deleted constraint is left.
        store.create_constraint(autre.id, &sienne).await.unwrap();
    }
}
