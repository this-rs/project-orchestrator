//! The links of the planning domain on obrain: what a release or a milestone INCLUDES, the
//! plans that TARGET a milestone, and what is read through them; and the lists and progress
//! that run over all the plans of a project, of a workspace or of the base.
//!
//! The methods belong to `ReleaseStore` (`release.rs`), `WorkspaceStore` (`workspace.rs`) and
//! `GraphStore::get_progress_batch` (`mod.rs`), which delegate here. Reference:
//! `src/neo4j/release.rs`, `milestone.rs`, `workspace.rs`, `project.rs`, `plan.rs`
//! (`list_plans_filtered`, `get_progress_batch`) and `task.rs` (`list_all_tasks_filtered`).
//!
//! # Layout (the Neo4j one)
//!
//! - `(:Release)-[:INCLUDES_TASK]->(:Task)`, `(:Release)-[:INCLUDES_COMMIT]->(:Commit)`;
//! - `(:Milestone|WorkspaceMilestone)-[:INCLUDES_TASK]->(:Task)`;
//! - `(:Plan)-[:TARGETS_MILESTONE]->(:Milestone|WorkspaceMilestone)`.
//!
//! No link carries a property: the engine writes one in ONE record, it is there or it is not.
//!
//! # Rules
//!
//! - **One link per pair.** Linking twice keeps the edge that is there (Neo4j's `MERGE`). A
//!   base written elsewhere may hold two parallel edges: they read as one link, and unlinking
//!   deletes both.
//! - **An absent end is a silent no-op**, as Neo4j's `MATCH`. An end whose node is on disk but
//!   was quarantined at open refuses, by name: Neo4j would have linked it.
//! - **A task counts once.** The tasks of a milestone are those it includes and those of the
//!   plans that target it; one reached both ways is one task, everywhere.
//! - **Nothing partial.** A holder with a link to a node this backend could not read, a plan
//!   with a task or a step it could not read, a quarantined plan in the scope of a list: the
//!   read refuses, by name, instead of answering without it.
//!
//! # Orders
//!
//! Tasks: `priority DESC (none = 0), created_at, id`, the order of a plan's tasks. The lists:
//! the key asked for, then the id. The dependencies of a project: by id. Where Neo4j states no
//! order (the tasks and commits of a release's or a milestone's details), one is chosen here:
//! that of the tasks, and `timestamp DESC, hash DESC` for the commits, as a plan's.
//!
//! # Differences with the Neo4j adapter
//!
//! - The steps of a milestone's tasks come whole. Neo4j's batch reads leave out their
//!   `execution_context` and `persona`, which `get_task_steps` returns.
//! - A plan belongs to a project by its `project_id` or by a `HAS_PLAN` edge (`plan.rs`).
//!
//! # Deletions
//!
//! A holder goes with its links ([`supprimer_avec_ses_liens`]): the engine deletes edges and node in
//! as many records, so the marker `_suppression` is set first, and opening finishes a deletion
//! that carries it ([`achever_les_suppressions`]). A task, a plan or a commit that goes takes
//! its links with it the same way; its own module deletes the edges, then calls
//! [`IndexLiens::oublier`].

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::conversations::Cible;
use super::plan::Entree as EntreePlan;
use super::task::{self, ecritures, EntreeTache, SUPPRESSION};
use super::vues::{aretes_de_type, noeud_de_cet_id};
use super::{etiquettes, step, Ecriture, Etat, ObrainGraphStore};
use crate::graph::links::HandLink;
use crate::neo4j::client::{pascal_to_snake_case, snake_to_pascal_case};
use crate::neo4j::models::*;

pub(super) const INCLUT_TACHE: &str = "INCLUDES_TASK";
pub(super) const INCLUT_COMMIT: &str = "INCLUDES_COMMIT";
pub(super) const VISE: &str = "TARGETS_MILESTONE";

/// A release with its tasks and its commits (`ReleaseStore::get_release_details`).
pub(super) type DetailsDeRelease = (ReleaseNode, Vec<TaskNode>, Vec<CommitNode>);

/// The labels of what includes tasks.
pub(super) const ETIQUETTES_DES_PORTEURS: [&str; 3] =
    ["Release", "Milestone", "WorkspaceMilestone"];

// ============================================================================
// The two ends of a link
// ============================================================================

/// What holds links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Porteur {
    Release(Uuid),
    Jalon(Uuid),
    JalonEspace(Uuid),
}

impl fmt::Display for Porteur {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Release(id) => write!(f, "la release {id}"),
            Self::Jalon(id) => write!(f, "le jalon {id}"),
            Self::JalonEspace(id) => write!(f, "le jalon de workspace {id}"),
        }
    }
}

impl Porteur {
    /// Its node; `None` when the base holds none of this id. `Err` when it holds one that
    /// opening quarantined.
    fn noeud(self, db: &ObrainDB, etat: &Etat) -> Result<Option<NodeId>> {
        let (noeud, etiquette, id) = match self {
            Self::Release(id) => (etat.releases.noeud_de_release(id), "Release", id),
            Self::Jalon(id) => (etat.releases.noeud_de_jalon(id), "Milestone", id),
            Self::JalonEspace(id) => (etat.espaces.noeud_de_jalon(id), "WorkspaceMilestone", id),
        };
        if noeud.is_none() && noeud_de_cet_id(db, etiquette, id) {
            bail!(
                "{self} est en quarantaine (nœud illisible à l'ouverture) : le backend obrain ne \
                 répond pas pour lui et n'y attache rien"
            );
        }
        Ok(noeud)
    }
}

/// What is linked to a [`Porteur`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Lie {
    Tache(Uuid),
    Plan(Uuid),
    Commit(String),
}

impl Lie {
    /// Its node; `None` when the base holds none of this id. `Err` when it is reserved by a
    /// quarantined node.
    fn noeud(&self, etat: &Etat) -> Result<Option<NodeId>> {
        match self {
            Self::Tache(id) => Ok(etat.taches.tache(*id)?.map(|e| e.noeud)),
            Self::Plan(id) => Ok(etat.plans.plan(*id)?.map(|e| e.noeud)),
            Self::Commit(hash) => etat.commits.noeud_de(hash),
        }
    }

    /// Creates its edge with the holder: a plan points AT its milestone, the others are
    /// pointed at.
    fn tracer(&self, db: &ObrainDB, porteur: NodeId, lie: NodeId) -> EdgeId {
        match self {
            Self::Tache(_) => db.create_edge(porteur, lie, INCLUT_TACHE),
            Self::Commit(_) => db.create_edge(porteur, lie, INCLUT_COMMIT),
            Self::Plan(_) => db.create_edge(lie, porteur, VISE),
        }
    }
}

// ============================================================================
// The index
// ============================================================================

/// The links, rebuilt from the edges of their holders at open.
#[derive(Default)]
pub(super) struct IndexLiens {
    /// holder → what is linked to it → the edges (one, unless the base was written elsewhere).
    liens: HashMap<Porteur, BTreeMap<Lie, Vec<EdgeId>>>,
    /// The converse, for a linked entity that goes.
    porteurs: HashMap<Lie, HashSet<Porteur>>,
    /// The holders with a link this index could not read: their reads refuse.
    incomplets: HashMap<Porteur, Vec<String>>,
    /// The plans that target a milestone this index does not hold.
    plans_incomplets: HashMap<Uuid, Vec<String>>,
}

impl IndexLiens {
    /// Reads the edges of the releases and milestones `etat` holds. After every other domain:
    /// the other end is resolved against the tasks, the plans and the commits.
    pub(super) fn reconstruire(db: &ObrainDB, etat: &Etat) -> Self {
        let mut idx = Self::default();
        let taches: HashMap<NodeId, Uuid> = etat
            .taches
            .taches
            .iter()
            .map(|(id, e)| (e.noeud, *id))
            .collect();
        let plans: HashMap<NodeId, Uuid> = etat
            .plans
            .par_id
            .iter()
            .map(|(id, e)| (e.noeud, *id))
            .collect();
        let porteurs: HashMap<NodeId, Porteur> = etat
            .releases
            .porteurs()
            .chain(etat.espaces.porteurs())
            .collect();
        for (noeud, plan) in &plans {
            for (cible, arete) in db.store().edges_from(*noeud, Direction::Outgoing) {
                if db.get_edge(arete).is_some_and(|e| &*e.edge_type == VISE)
                    && !porteurs.contains_key(&cible)
                {
                    idx.plans_incomplets
                        .entry(*plan)
                        .or_default()
                        .push(format!("{VISE} vers {cible:?}, que l'index ne tient pas"));
                }
            }
        }
        for (noeud, porteur) in porteurs {
            for sens in [Direction::Outgoing, Direction::Incoming] {
                for (autre, arete) in db.store().edges_from(noeud, sens) {
                    let Some(e) = db.get_edge(arete) else {
                        continue;
                    };
                    let lie = match (sens, &*e.edge_type) {
                        (Direction::Outgoing, INCLUT_TACHE) => {
                            taches.get(&autre).map(|id| Lie::Tache(*id))
                        }
                        (Direction::Outgoing, INCLUT_COMMIT) => {
                            etat.commits.hash_du_noeud(autre).map(Lie::Commit)
                        }
                        (Direction::Incoming, VISE) => plans.get(&autre).map(|id| Lie::Plan(*id)),
                        // The edges of other domains (`HAS_WORKSPACE_MILESTONE`, and a
                        // migrated `HAS_RELEASE` or `HAS_MILESTONE`).
                        _ => continue,
                    };
                    match lie {
                        Some(lie) => idx.publier(porteur, lie, arete),
                        None => idx.incomplets.entry(porteur).or_default().push(format!(
                            "{} avec le nœud {autre:?}, que l'index ne tient pas",
                            e.edge_type
                        )),
                    }
                }
            }
        }
        idx
    }

    fn publier(&mut self, porteur: Porteur, lie: Lie, arete: EdgeId) {
        self.porteurs
            .entry(lie.clone())
            .or_default()
            .insert(porteur);
        self.liens
            .entry(porteur)
            .or_default()
            .entry(lie)
            .or_default()
            .push(arete);
    }

    fn retirer(&mut self, porteur: Porteur, lie: &Lie) {
        if let Some(m) = self.liens.get_mut(&porteur) {
            m.remove(lie);
        }
        if let Some(s) = self.porteurs.get_mut(lie) {
            s.remove(&porteur);
        }
    }

    /// A linked entity is gone, with its edges.
    pub(super) fn oublier(&mut self, lie: &Lie) {
        for porteur in self.porteurs.remove(lie).unwrap_or_default() {
            if let Some(m) = self.liens.get_mut(&porteur) {
                m.remove(lie);
            }
        }
        if let Lie::Plan(id) = lie {
            self.plans_incomplets.remove(id);
        }
    }

    /// A holder is gone, with its edges.
    pub(super) fn oublier_porteur(&mut self, porteur: Porteur) {
        for lie in self.liens.remove(&porteur).unwrap_or_default().into_keys() {
            if let Some(s) = self.porteurs.get_mut(&lie) {
                s.remove(&porteur);
            }
        }
        self.incomplets.remove(&porteur);
    }

    /// What is linked to `porteur`; `Err` when a link of it could not be read.
    fn lies(&self, porteur: Porteur) -> Result<impl Iterator<Item = &Lie>> {
        if let Some(raisons) = self.incomplets.get(&porteur) {
            bail!(
                "{porteur} : la base porte des liens que l'index n'a pas pu lire ({}) ; la \
                 réponse serait partielle, elle est refusée",
                raisons.join(" ; ")
            );
        }
        Ok(self.liens.get(&porteur).into_iter().flat_map(|m| m.keys()))
    }

    /// The project milestones that `plan` targets; `Err` when it targets one that could not be
    /// read.
    pub(super) fn jalons_du_plan(&self, plan: Uuid) -> Result<impl Iterator<Item = Uuid> + '_> {
        Ok(self.vises_par(plan)?.filter_map(|p| match p {
            Porteur::Jalon(id) => Some(id),
            _ => None,
        }))
    }

    /// The milestones that `plan` targets, of a project or of a workspace.
    fn vises_par(&self, plan: Uuid) -> Result<impl Iterator<Item = Porteur> + '_> {
        if let Some(raisons) = self.plans_incomplets.get(&plan) {
            bail!(
                "plan {plan} : la base porte des liens que l'index n'a pas pu lire ({}) ; la \
                 réponse serait partielle, elle est refusée",
                raisons.join(" ; ")
            );
        }
        let vises = self.porteurs.get(&Lie::Plan(plan)).into_iter().flatten();
        Ok(vises.copied())
    }

    /// What `tache` was put in by itself. A task has few edges: they are read again, and one that comes from what this
    /// index does not hold refuses, instead of being left out.
    fn porteurs_de_la_tache(
        &self,
        db: &ObrainDB,
        tache: Uuid,
        noeud: NodeId,
    ) -> Result<Vec<Porteur>> {
        let porteurs = self.porteurs.get(&Lie::Tache(tache));
        let porteurs: Vec<Porteur> = porteurs.into_iter().flatten().copied().collect();
        let lues = porteurs
            .iter()
            .filter_map(|p| self.liens.get(p)?.get(&Lie::Tache(tache)));
        let lues: HashSet<EdgeId> = lues.flatten().copied().collect();
        let aretes = aretes_de_type(db, noeud, Direction::Incoming, INCLUT_TACHE);
        if let Some((de, _)) = aretes.iter().find(|(_, arete)| !lues.contains(arete)) {
            bail!(
                "tâche {tache} : la base porte un lien que l'index n'a pas pu lire ({INCLUT_TACHE} depuis {de:?}) ; la \
                 réponse serait partielle, elle est refusée"
            );
        }
        Ok(porteurs)
    }
}

/// The tasks of a holder, each one once: those it includes, those of the plans that target it.
fn taches_du_porteur(etat: &Etat, porteur: Porteur) -> Result<Vec<&EntreeTache>> {
    let mut ids: BTreeSet<Uuid> = BTreeSet::new();
    for lie in etat.liens.lies(porteur)? {
        match lie {
            Lie::Tache(id) => {
                ids.insert(*id);
            }
            Lie::Plan(id) => ids.extend(etat.taches.ids_du_plan(*id)?),
            Lie::Commit(_) => {}
        }
    }
    let mut taches: Vec<&EntreeTache> = ids
        .iter()
        .filter_map(|id| etat.taches.taches.get(id))
        .collect();
    taches.sort_by(|a, b| task::ordre_du_plan(&a.tache, &b.tache));
    Ok(taches)
}

/// The commits of a release, the latest first.
fn commits_de_la_release(etat: &Etat, porteur: Porteur) -> Result<Vec<CommitNode>> {
    let mut commits = Vec::new();
    for lie in etat.liens.lies(porteur)? {
        if let Lie::Commit(hash) = lie {
            commits.extend(etat.commits.commit(hash).cloned());
        }
    }
    commits.sort_by(|a: &CommitNode, b| {
        (b.timestamp, b.hash.as_str()).cmp(&(a.timestamp, a.hash.as_str()))
    });
    Ok(commits)
}

/// A task with the plan that owns it.
fn avec_son_plan(etat: &Etat, e: &EntreeTache) -> Result<TaskWithPlan> {
    let plan = etat.plans.par_id.get(&e.plan).ok_or_else(|| {
        anyhow!(
            "tâche {} : son plan {} n'est pas dans l'index",
            e.tache.id,
            e.plan
        )
    })?;
    Ok(TaskWithPlan {
        task: e.tache.clone(),
        plan_id: e.plan,
        plan_title: plan.plan.title.clone(),
        plan_status: Some(pascal_to_snake_case(plan.statut())).filter(|s| !s.is_empty()),
    })
}

/// `(total, completed, in_progress, pending)`: a task that is blocked, failed or interrupted is
/// in the total only.
fn progres(taches: &[&EntreeTache]) -> (u32, u32, u32, u32) {
    let compte = |s: TaskStatus| taches.iter().filter(|e| e.tache.status == s).count() as u32;
    (
        taches.len() as u32,
        compte(TaskStatus::Completed),
        compte(TaskStatus::InProgress),
        compte(TaskStatus::Pending),
    )
}

// ============================================================================
// Deleting a holder
// ============================================================================

/// Deletes a node and its edges. With edges, the marker goes first: a deletion cut between two
/// of them is finished at open, it never leaves the node with part of its links.
pub(super) fn supprimer_avec_ses_liens(
    w: &mut Ecriture<'_>,
    quoi: impl fmt::Display,
    noeud: NodeId,
) -> Result<()> {
    let quoi = format!("suppression : {quoi}");
    let store = w.db.store();
    if store.out_degree(noeud) == 0 && store.in_degree(noeud) == 0 {
        return w.supprimer_noeuds(&[noeud], &quoi);
    }
    w.verifier_vivants(&[noeud], &quoi)?;
    ecritures(w, |w| {
        w.etape()?;
        w.poser(noeud, SUPPRESSION, Value::from(true));
        task::detacher(w, noeud)
    })
}

/// What goes with its links under the marker, and with nothing else: a workspace takes its
/// children (`workspace.rs`), a plan its tasks and its constraints (`plan.rs`), a protocol its
/// states, its transitions and its runs (`protocol.rs`).
pub(super) const SUPPRIMES_AVEC_LEURS_LIENS: &[&str] = &[
    "Constraint",
    "Commit",
    "Release",
    "Milestone",
    "Skill",
    "ProtocolState",
    "ProtocolTransition",
];

/// At open, before anything is read: finishes the deletions that carry the marker, among the
/// nodes of these labels. Answers how many.
pub(super) fn achever_les_suppressions(db: &ObrainDB, etiquettes: &[&str]) -> usize {
    let marque = |noeud: &NodeId| {
        db.get_node(*noeud).is_some_and(|n| {
            n.get_property(SUPPRESSION)
                .is_some_and(|v| !matches!(v, Value::Null))
        })
    };
    let noeuds = etiquettes.iter().flat_map(|e| etiquettes::noeuds(db, e));
    let marques: Vec<NodeId> = noeuds.filter(marque).collect();
    marques.into_iter().filter(|n| db.delete_node(*n)).count()
}

// ============================================================================
// What a list runs over
// ============================================================================

/// The scope of a list. The narrowest one given is the one that counts, as in the Neo4j
/// queries: the plan, else the project, else the workspace, else everything.
pub(super) enum Portee {
    Plan(Uuid),
    Projet(Uuid),
    Espace(String),
    Tout,
}

impl Portee {
    pub(super) fn de(plan: Option<Uuid>, projet: Option<Uuid>, espace: Option<&str>) -> Self {
        match (plan, projet, espace) {
            (Some(id), _, _) => Self::Plan(id),
            (None, Some(id), _) => Self::Projet(id),
            (None, None, Some(slug)) => Self::Espace(slug.to_string()),
            (None, None, None) => Self::Tout,
        }
    }

    /// The projects in scope; `None` when it is not a matter of projects (one plan, or
    /// everything). A project that opening quarantined refuses the list.
    pub(super) fn projets(&self, db: &ObrainDB, etat: &Etat) -> Result<Option<BTreeSet<Uuid>>> {
        Ok(match self {
            Self::Plan(_) | Self::Tout => None,
            Self::Projet(id) if etat.projets.contient(*id) => Some(BTreeSet::from([*id])),
            Self::Projet(id) => {
                if noeud_de_cet_id(db, "Project", *id) {
                    bail!(
                        "projet {id} : un nœud de cet id est sur disque, illisible à l'ouverture \
                         (quarantaine) ; ce qu'il contient ne peut pas être lu"
                    );
                }
                Some(BTreeSet::new())
            }
            Self::Espace(slug) => Some(etat.espaces.projets_du_slug(slug).into_iter().collect()),
        })
    }

    /// The plans in scope, each one once, in no order. A plan of the scope that opening
    /// quarantined refuses the list.
    fn plans<'a>(&self, db: &ObrainDB, etat: &'a Etat) -> Result<Vec<&'a EntreePlan>> {
        if let Self::Plan(id) = self {
            return Ok(etat.plans.plan(*id)?.into_iter().collect());
        }
        let Some(projets) = self.projets(db, etat)? else {
            refuser_les_illisibles(etat.plans.quarantaine())?;
            return Ok(etat.plans.par_id.values().collect());
        };
        for projet in &projets {
            refuser_les_illisibles(
                etat.plans
                    .quarantaine_du_projet(*projet)
                    .map_or(&[], Vec::as_slice),
            )?;
        }
        let dedans = |e: &&EntreePlan| projets.iter().any(|p| e.appartient_a(*p));
        Ok(etat.plans.par_id.values().filter(dedans).collect())
    }

    /// The tasks of those plans, in no order.
    fn taches<'a>(&self, db: &ObrainDB, etat: &'a Etat) -> Result<Vec<&'a EntreeTache>> {
        let mut taches = Vec::new();
        for plan in self.plans(db, etat)? {
            let ids = etat.taches.ids_du_plan(plan.plan.id)?;
            taches.extend(ids.filter_map(|id| etat.taches.taches.get(&id)));
        }
        Ok(taches)
    }
}

fn refuser_les_illisibles(raisons: &[String]) -> Result<()> {
    if raisons.is_empty() {
        return Ok(());
    }
    bail!(
        "plan(s) en quarantaine, non lu(s) à l'ouverture ({}) ; la liste serait partielle, elle \
         est refusée",
        raisons.join(" ; ")
    )
}

/// What the lists of plans and tasks filter on, whichever the entity.
pub(super) struct Filtre {
    /// The stored spellings; `None` for every status.
    statuts: Option<Vec<String>>,
    priorites: (Option<i32>, Option<i32>),
}

impl Filtre {
    pub(super) fn de(
        statuts: Option<Vec<String>>,
        priorite_min: Option<i32>,
        priorite_max: Option<i32>,
    ) -> Self {
        Self {
            statuts: statuts
                .filter(|s| !s.is_empty())
                .map(|s| s.iter().map(|x| snake_to_pascal_case(x)).collect()),
            priorites: (priorite_min, priorite_max),
        }
    }

    fn accepte(&self, statut: &str, priorite: i32) -> bool {
        self.statuts
            .as_ref()
            .is_none_or(|s| s.iter().any(|x| x == statut))
            && self.priorites.0.is_none_or(|min| priorite >= min)
            && self.priorites.1.is_none_or(|max| priorite <= max)
    }
}

/// How a list is sorted and cut.
pub(super) struct Page {
    pub(super) tri: Option<String>,
    pub(super) croissant: bool,
    pub(super) limite: usize,
    pub(super) decalage: usize,
}

impl Page {
    pub(super) fn de(limite: usize, decalage: usize, tri: Option<&str>, sens: &str) -> Self {
        Self {
            tri: tri.map(str::to_string),
            croissant: sens == "asc",
            limite,
            decalage,
        }
    }

    /// One key, in the direction asked for.
    fn sens(&self, o: Ordering) -> Ordering {
        if self.croissant {
            o
        } else {
            o.reverse()
        }
    }

    fn couper<T>(&self, v: Vec<T>) -> impl Iterator<Item = T> {
        v.into_iter().skip(self.decalage).take(self.limite)
    }
}

/// The key of a list of plans: `created_at` unless another one is named.
fn ordre_des_plans(a: &EntreePlan, b: &EntreePlan, page: &Page) -> Ordering {
    let cle = match page.tri.as_deref() {
        Some("priority") => a.plan.priority.cmp(&b.plan.priority),
        Some("title") => a.plan.title.cmp(&b.plan.title),
        Some("status") => a.statut().cmp(b.statut()),
        _ => a.plan.created_at.cmp(&b.plan.created_at),
    };
    page.sens(cle).then_with(|| a.plan.id.cmp(&b.plan.id))
}

/// The key of a list of tasks. Without a key it is that of a plan's tasks; an unknown key is
/// the same, its age taken in the direction asked for, as the Neo4j query is spelled.
fn ordre_des_taches(a: &TaskNode, b: &TaskNode, page: &Page) -> Ordering {
    let priorite = |t: &TaskNode| t.priority.unwrap_or(0);
    let titre = |t: &TaskNode| t.title.clone().unwrap_or_default();
    let cle = match page.tri.as_deref() {
        None => return task::ordre_du_plan(a, b),
        Some("priority") => page.sens(priorite(a).cmp(&priorite(b))),
        Some("title") => page.sens(titre(a).cmp(&titre(b))),
        Some("status") => page.sens(task::nom_statut(&a.status).cmp(task::nom_statut(&b.status))),
        Some("created_at") => page.sens(a.created_at.cmp(&b.created_at)),
        // Neo4j's null sorts after every value, hence first when descending.
        Some("updated_at") => page.sens(match (a.updated_at, b.updated_at) {
            (Some(x), Some(y)) => x.cmp(&y),
            (x, y) => y.is_some().cmp(&x.is_some()),
        }),
        Some(_) => priorite(b)
            .cmp(&priorite(a))
            .then_with(|| page.sens(a.created_at.cmp(&b.created_at))),
    };
    cle.then_with(|| a.id.cmp(&b.id))
}

/// Deletes these edges, one write each. One that the engine keeps stops everything: it would come back with the next
/// opening.
pub(super) fn couper_les_aretes(
    w: &mut Ecriture<'_>,
    aretes: impl IntoIterator<Item = EdgeId>,
) -> Result<()> {
    for arete in aretes {
        w.etape()?;
        if !w.db.delete_edge(arete) {
            bail!("obrain a refusé la suppression de l'arête {arete:?}");
        }
    }
    Ok(())
}

/// The edges to delete: those of one type at `pres`, and among them those that go to `loin`, or all.
pub(super) struct Coupe {
    pub(super) pres: NodeId,
    pub(super) sens: Direction,
    pub(super) relation: &'static str,
    pub(super) loin: Option<NodeId>,
}

// ============================================================================
// The methods (`release.rs`, `workspace.rs` and `mod.rs` delegate to them)
// ============================================================================

impl ObrainGraphStore {
    /// Links `lie` to `porteur`, once.
    pub(super) async fn lien_poser(&self, porteur: Porteur, lie: Lie) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (p, l) = {
                    let etat = w.index()?;
                    let (Some(p), Some(l)) = (porteur.noeud(w.db, &etat)?, lie.noeud(&etat)?)
                    else {
                        return Ok(());
                    };
                    if etat
                        .liens
                        .liens
                        .get(&porteur)
                        .is_some_and(|m| m.contains_key(&lie))
                    {
                        return Ok(());
                    }
                    (p, l)
                };
                let arete = ecritures(w, |w| {
                    w.etape()?;
                    Ok(lie.tracer(w.db, p, l))
                })?;
                w.rendre_durable()?;
                w.index_mut()?.liens.publier(porteur, lie, arete);
                Ok(())
            },
        )
        .await
    }

    /// Takes the link away. Says whether it was there.
    pub(super) async fn lien_retirer(&self, porteur: Porteur, lie: Lie) -> Result<bool> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let aretes = {
                    let etat = w.index()?;
                    porteur.noeud(w.db, &etat)?;
                    lie.noeud(&etat)?;
                    match etat.liens.liens.get(&porteur).and_then(|m| m.get(&lie)) {
                        Some(a) => a.clone(),
                        None => return Ok(false),
                    }
                };
                ecritures(w, |w| couper_les_aretes(w, aretes))?;
                w.rendre_durable()?;
                w.index_mut()?.liens.retirer(porteur, &lie);
                Ok(true)
            },
        )
        .await
    }

    /// Deletes the edges of one type between two nodes, looked for from `pres`, the end that has few of any type. Says
    /// whether there was one; `oublier` then takes the link from the index.
    pub(super) async fn couper(
        &self,
        trouver: impl FnOnce(&Etat) -> Result<Option<Coupe>> + Send + 'static,
        oublier: impl FnOnce(&mut Etat) + Send + 'static,
    ) -> Result<bool> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(coupe) = trouver(&*w.index()?)? else {
                    return Ok(false);
                };
                let mut aretes = aretes_de_type(w.db, coupe.pres, coupe.sens, coupe.relation);
                aretes.retain(|(autre, _)| coupe.loin.is_none_or(|loin| loin == *autre));
                if aretes.is_empty() {
                    return Ok(false);
                }
                let aretes = aretes.into_iter().map(|(_, arete)| arete);
                ecritures(w, |w| couper_les_aretes(w, aretes))?;
                w.rendre_durable()?;
                oublier(&mut *w.index_mut()?);
                Ok(true)
            },
        )
        .await
    }

    /// Takes away a link that was set by hand. Says whether it was there.
    pub(super) async fn delier(&self, lien: &HandLink) -> Result<bool> {
        match lien {
            HandLink::MilestoneTask { milestone, task } => {
                self.lien_retirer(Porteur::Jalon(*milestone), Lie::Tache(*task))
                    .await
            }
            HandLink::WorkspaceMilestoneTask { milestone, task } => {
                self.lien_retirer(Porteur::JalonEspace(*milestone), Lie::Tache(*task))
                    .await
            }
            HandLink::ReleaseTask { release, task } => {
                self.lien_retirer(Porteur::Release(*release), Lie::Tache(*task))
                    .await
            }
            HandLink::TaskCommit { task, commit } => self.delier_tache_commit(*task, commit).await,
            HandLink::PlanCommit { plan, commit } => self.delier_plan_commit(*plan, commit).await,
            HandLink::ProjectResource {
                project,
                resource,
                relation,
            } => self.delier_ressource(*project, *resource, *relation).await,
            HandLink::ComponentProject { component } => self.delier_composant(*component).await,
            HandLink::SessionTask { session, task } => {
                self.dissocier(*session, Cible::Tache(*task)).await
            }
            HandLink::SessionPlan { session, plan } => {
                self.dissocier(*session, Cible::Plan(*plan)).await
            }
        }
    }

    /// Reads the tasks of a holder the base holds; `R::default()` when it holds none of this
    /// id, as the Neo4j queries that match nothing.
    fn lire_porteur<R: Default>(
        &self,
        porteur: Porteur,
        f: impl FnOnce(&Etat, Vec<&EntreeTache>) -> Result<R>,
    ) -> Result<R> {
        self.lire(|db, etat| {
            if porteur.noeud(db, etat)?.is_none() {
                return Ok(R::default());
            }
            f(etat, taches_du_porteur(etat, porteur)?)
        })
    }

    pub(super) fn porteur_taches(&self, porteur: Porteur) -> Result<Vec<TaskNode>> {
        self.lire_porteur(porteur, |_, taches| {
            Ok(taches.into_iter().map(|e| e.tache.clone()).collect())
        })
    }

    pub(super) fn porteur_taches_et_plans(&self, porteur: Porteur) -> Result<Vec<TaskWithPlan>> {
        self.lire_porteur(porteur, |etat, taches| {
            taches.into_iter().map(|e| avec_son_plan(etat, e)).collect()
        })
    }

    /// The steps of each task of a holder; a task without any is not a key.
    pub(super) fn porteur_etapes(&self, porteur: Porteur) -> Result<HashMap<Uuid, Vec<StepNode>>> {
        self.lire_porteur(porteur, |etat, taches| {
            let mut par_tache = HashMap::new();
            for id in taches.iter().map(|e| e.tache.id) {
                etat.taches.complet(id)?;
                let etapes = step::etapes_triees(&etat.taches, id);
                if !etapes.is_empty() {
                    par_tache.insert(id, etapes);
                }
            }
            Ok(par_tache)
        })
    }

    pub(super) fn porteur_progres(&self, porteur: Porteur) -> Result<(u32, u32, u32, u32)> {
        self.lire_porteur(porteur, |_, taches| Ok(progres(&taches)))
    }

    pub(super) fn release_details(&self, id: Uuid) -> Result<Option<DetailsDeRelease>> {
        let porteur = Porteur::Release(id);
        self.lire_porteur(porteur, |etat, taches| {
            let Some(release) = etat.releases.release(id) else {
                return Ok(None);
            };
            Ok(Some((
                release.clone(),
                taches.into_iter().map(|e| e.tache.clone()).collect(),
                commits_de_la_release(etat, porteur)?,
            )))
        })
    }

    pub(super) fn jalon_details(&self, id: Uuid) -> Result<Option<(MilestoneNode, Vec<TaskNode>)>> {
        self.lire_porteur(Porteur::Jalon(id), |etat, taches| {
            let Some(jalon) = etat.releases.jalon(id) else {
                return Ok(None);
            };
            Ok(Some((
                jalon.clone(),
                taches.into_iter().map(|e| e.tache.clone()).collect(),
            )))
        })
    }

    // ------------------------------------------------- over a project, or more

    /// The tasks of a project, in the order of a plan's tasks.
    fn lire_taches_du_projet<R>(
        &self,
        projet: Uuid,
        f: impl FnOnce(&Etat, Vec<&EntreeTache>) -> Result<R>,
    ) -> Result<R> {
        self.lire(|db, etat| {
            let mut taches = Portee::Projet(projet).taches(db, etat)?;
            taches.sort_by(|a, b| task::ordre_du_plan(&a.tache, &b.tache));
            f(etat, taches)
        })
    }

    pub(super) fn projet_taches(&self, projet: Uuid) -> Result<Vec<TaskNode>> {
        self.lire_taches_du_projet(projet, |_, taches| {
            Ok(taches.into_iter().map(|e| e.tache.clone()).collect())
        })
    }

    pub(super) fn projet_progres(&self, projet: Uuid) -> Result<(u32, u32, u32, u32)> {
        self.lire_taches_du_projet(projet, |_, taches| Ok(progres(&taches)))
    }

    /// `(task, the task it depends on)`, both in the project, by id.
    pub(super) fn projet_dependances(&self, projet: Uuid) -> Result<Vec<(Uuid, Uuid)>> {
        self.lire(|db, etat| {
            let taches = Portee::Projet(projet).taches(db, etat)?;
            let dedans: BTreeSet<Uuid> = taches.iter().map(|e| e.tache.id).collect();
            let mut aretes: Vec<(Uuid, Uuid)> = Vec::new();
            for id in &dedans {
                let vers = etat.taches.ids_des_dependances(*id);
                aretes.extend(vers.filter(|d| dedans.contains(d)).map(|d| (*id, d)));
            }
            aretes.sort();
            Ok(aretes)
        })
    }

    /// One page of the plans in scope, and how many there are. `recherche` is looked for in
    /// the title and the description, whatever the case; blank, it filters nothing.
    pub(super) fn plans_filtres(
        &self,
        portee: &Portee,
        filtre: &Filtre,
        recherche: Option<&str>,
        page: &Page,
    ) -> Result<(Vec<PlanNode>, usize)> {
        let aiguille = recherche
            .filter(|r| !r.trim().is_empty())
            .map(str::to_lowercase);
        self.lire(|db, etat| {
            let mut plans = portee.plans(db, etat)?;
            plans.retain(|e| {
                filtre.accepte(e.statut(), e.plan.priority)
                    && aiguille.as_ref().is_none_or(|a| {
                        e.plan.title.to_lowercase().contains(a)
                            || e.plan.description.to_lowercase().contains(a)
                    })
            });
            plans.sort_by(|a, b| ordre_des_plans(a, b, page));
            let total = plans.len();
            Ok((page.couper(plans).map(|e| e.plan.clone()).collect(), total))
        })
    }

    /// One page of the tasks in scope with their plan, and how many there are. A task must
    /// carry ALL of `etiquettes`.
    pub(super) fn taches_filtrees(
        &self,
        portee: &Portee,
        filtre: &Filtre,
        etiquettes: &[String],
        assignee: Option<&str>,
        page: &Page,
    ) -> Result<(Vec<TaskWithPlan>, usize)> {
        self.lire(|db, etat| {
            let mut taches = portee.taches(db, etat)?;
            taches.retain(|e| {
                let t = &e.tache;
                filtre.accepte(task::nom_statut(&t.status), t.priority.unwrap_or(0))
                    && etiquettes.iter().all(|x| t.tags.contains(x))
                    && assignee.is_none_or(|a| t.assigned_to.as_deref() == Some(a))
            });
            taches.sort_by(|a, b| ordre_des_taches(&a.tache, &b.tache, page));
            let total = taches.len();
            let page: Result<Vec<TaskWithPlan>> = page
                .couper(taches)
                .map(|e| avec_son_plan(etat, e))
                .collect();
            Ok((page?, total))
        })
    }

    /// The plans that target a milestone, the latest first. One the base does not hold has none.
    pub(super) fn plans_du_porteur(&self, porteur: Porteur) -> Result<Vec<PlanNode>> {
        self.lire(|db, etat| {
            if porteur.noeud(db, etat)?.is_none() {
                return Ok(Vec::new());
            }
            let mut plans = Vec::new();
            for lie in etat.liens.lies(porteur)? {
                if let Lie::Plan(id) = lie {
                    plans.extend(etat.plans.plan(*id)?.map(|e| e.plan.clone()));
                }
            }
            plans.sort_by(|a, b| (b.created_at, a.id).cmp(&(a.created_at, b.id)));
            Ok(plans)
        })
    }

    /// The milestones that a plan targets, or where a task was put: those of a project first, then by id.
    pub(super) fn jalons_de(&self, quoi: WorksToward) -> Result<Vec<MilestoneRef>> {
        self.lire(|db, etat| {
            // One that opening quarantined refuses, by name.
            let porteurs: Vec<Porteur> = match quoi {
                WorksToward::Plan(plan) => match etat.plans.plan(plan)? {
                    Some(_) => etat.liens.vises_par(plan)?.collect(),
                    None => Vec::new(),
                },
                WorksToward::Task(tache) => match etat.taches.tache(tache)? {
                    Some(e) => etat.liens.porteurs_de_la_tache(db, tache, e.noeud)?,
                    None => Vec::new(),
                },
            };
            let mut jalons: Vec<(bool, Uuid)> = porteurs
                .into_iter()
                .filter_map(|porteur| match porteur {
                    Porteur::Jalon(id) => Some((false, id)),
                    Porteur::JalonEspace(id) => Some((true, id)),
                    Porteur::Release(_) => None,
                })
                .collect();
            jalons.sort_unstable();
            let dit = |(espace, id)| match espace {
                true => MilestoneRef::OfWorkspace(id),
                false => MilestoneRef::OfProject(id),
            };
            Ok(jalons.into_iter().map(dit).collect())
        })
    }

    /// The counters of many entities at once. An id the base does not hold counts nothing.
    pub(super) fn progres_par_lot(
        &self,
        genre: ProgressKind,
        ids: &[Uuid],
    ) -> Result<HashMap<Uuid, TaskCounts>> {
        self.lire(|db, etat| {
            let mut comptes = HashMap::with_capacity(ids.len());
            let du_porteur = |porteur: Porteur| match porteur.noeud(db, etat)? {
                Some(_) => taches_du_porteur(etat, porteur),
                None => Ok(Vec::new()),
            };
            for id in ids {
                let taches = match genre {
                    ProgressKind::Plan => Portee::Plan(*id).taches(db, etat)?,
                    ProgressKind::Project => Portee::Projet(*id).taches(db, etat)?,
                    ProgressKind::Milestone => du_porteur(Porteur::Jalon(*id))?,
                    ProgressKind::WorkspaceMilestone => du_porteur(Porteur::JalonEspace(*id))?,
                };
                let taches: Vec<TaskNode> = taches.into_iter().map(|e| e.tache.clone()).collect();
                comptes.insert(*id, TaskCounts::from_tasks(&taches));
            }
            Ok(comptes)
        })
    }
}
