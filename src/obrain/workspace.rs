//! `WorkspaceStore` on obrain — the workspace domain (V2 of `CONSOLIDATION.md`).
//!
//! The domain is four kinds of node, labelled and propertied EXACTLY as the
//! Neo4j adapter (`src/neo4j/workspace.rs`), which is the specification:
//! `Workspace`, `WorkspaceMilestone`, `Resource`, `Component`. The relations
//! are edges of the same names (`BELONGS_TO_WORKSPACE` from a project,
//! `HAS_WORKSPACE_MILESTONE` / `HAS_RESOURCE` / `HAS_COMPONENT` from a
//! workspace, `IMPLEMENTS_RESOURCE` / `USES_RESOURCE` from a project,
//! `DEPENDS_ON_COMPONENT` between components, `MAPS_TO_PROJECT` from a
//! component).
//!
//! Conventions copied from the Neo4j adapter (the conformance suite compares):
//! - an absent optional string is stored as `""` and reads back as `Some("")`
//!   (Neo4j's `node.get(..).ok()`); an absent `tags` list reads as empty;
//! - `resource_type` / `component_type` are stored in their `Debug` spelling
//!   and decoded with Neo4j's lowercase mapping; a milestone `status` is stored
//!   snake_case; timestamps are RFC 3339 strings;
//! - a create that names a parent which does not exist writes NOTHING for a
//!   milestone or a component (Neo4j's `MATCH` finds no parent, so its `CREATE`
//!   never runs). A resource is written, and simply not linked to a workspace
//!   that does not exist (Neo4j's `MERGE` after a `MATCH` that finds nothing);
//! - the link and update of an unknown id are silent no-ops, except the
//!   partial-update answers (`update_*` returning `bool`).
//!
//! `create_*` refuses a duplicate `id`, and a workspace a duplicate `slug`, as the
//! constraints of Neo4j do. A component's name is no identity: two may have it.
//!
//! Named differences:
//! - a milestone status is decoded like Neo4j (`pascal_to_snake_case`, unknown or
//!   absent → `open`), but `list_workspace_milestones_filtered` filters on the
//!   DECODED status where Neo4j filters the stored string: a migrated unknown
//!   status (`"Foo"`) is counted under `open` here and under no filter value there;
//! - `get_workspace_topology` gives one row per mapped project. When a component
//!   maps to two projects with the SAME name, Neo4j aggregates by `(c, p.name)`
//!   and gives one row (its dependencies repeated by the cartesian product); this
//!   gives two rows with the dependencies once each;
//! - `get_project_workspace` answers the workspace of smallest id when a project
//!   belongs to several; Neo4j answers any one of them.
//!
//! # Order
//!
//! Each list is sorted by a TOTAL key: `workspaces` by `(name, id)`, `resources`
//! and `components` by `(name, id)`, `milestones` by `(target_date, title, id)`
//! with `target_date` as `to_rfc3339` of the DECODED date (`""` when absent or
//! unreadable, which sorts first, as in Neo4j). For a date this backend wrote,
//! that is the stored string; Neo4j sorts the raw stored string, so a migrated
//! date with an offset (`2026-01-01T01:00:00+02:00`) or an unreadable one sorts
//! differently here (by its UTC instant, or as absent). Projects by `(name, id)`,
//! the project's order. The Neo4j queries of `get_resource_implementers`,
//! `get_resource_consumers` and `get_workspace_topology` state NO order: here
//! they are sorted by the keys above, which is a stricter contract.
//!
//! # Reads are served from memory, and a write is visible once durable
//!
//! Same discipline as `project.rs`: every write is published to the index AFTER
//! its durability step, and the index is rebuilt at open from the base. The
//! index holds the decoded domain values and the relations as sets of ids, so a
//! read costs O(size of its answer), never O(base).
//!
//! The rebuild at open reads the four labels (a scan of those nodes, not of the
//! base) and the edges of each node it indexes. The edges are the truth of the
//! relations: a child whose edge to its parent is missing is stored, but it is
//! listed under no parent — the same answer Neo4j gives.
//!
//! # Atomicity, built by ordering
//!
//! As for `project.rs`: a creation sets the draft marker `_brouillon` first and
//! removes it LAST, after its edges; opening deletes every draft of these four
//! labels. Multi-property updates
//! are not atomic (obrain has no multi-property write): an interruption can leave
//! some of the properties of one update and not the others; each state is a
//! valid value of the node.
//!
//! `delete_workspace` is one operation in several engine records. Every node is
//! checked live first (a node the index holds and the engine lacks refuses with
//! nothing written). The children are those the index holds AND those the
//! workspace's `HAS_*` edges reach (a quarantined child included), the same set
//! the repair at open reaches. The workspace is then marked `_suppression` — the commit
//! point —, its children are marked, then deleted, the workspace LAST. A restart that
//! finds the marker deletes what the workspace's `HAS_*` edges still reach, the
//! workspace, then the marked children that had lost their edge to it, the engine
//! deleting the edges of a node before the node
//! (`RapportOuverture::suppressions_achevees`): a cut never leaves a
//! workspace with part of its children, as Neo4j's `DETACH DELETE` never does. A
//! failure after the marker makes the store indeterminate until that restart.
//! (The marker idea comes from the unfinished `obrain/workspace-wip`, 6384ebcf,
//! which used a separate marker node.)
//!
//! What a milestone links (tasks, plans) and what is read through it is in
//! `liens.rs`, which its methods call; `delete_workspace_milestone` marks the
//! milestone too. What couples the projects of a workspace is in `bilans.rs`.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::liens::{self, Coupe, Lie, Porteur};
use super::project::{self, IndexProjets};
use super::vues::aretes_de_type;
use super::{date_changee, etiquettes, task, Ecriture, Etat, ObrainGraphStore, RapportOuverture};
use crate::graph::links::ResourceRelation;
use crate::neo4j::client::{pascal_to_snake_case, status_variants};
use crate::neo4j::models::{
    ComponentDependency, ComponentNode, ComponentType, ComponentUpdate, CouplingMatrix, DateChange,
    DerivedComponentWrite, MilestoneStatus, ProjectNode, ProjectWorkspaceRow, ResourceNode,
    ResourceType, StepNode, TaskWithPlan, WorkspaceMilestoneNode, WorkspaceNode,
};
use crate::neo4j::traits::WorkspaceStore;

const ESPACE: &str = "Workspace";
const JALON: &str = "WorkspaceMilestone";
const RESSOURCE: &str = "Resource";
const COMPOSANT: &str = "Component";
const BROUILLON: &str = "_brouillon";
/// The deletion marker of a workspace: set before its children are deleted, gone
/// with the workspace. Opening finishes a deletion that carries it.
const SUPPRESSION: &str = "_suppression";

pub(super) const APPARTIENT: &str = "BELONGS_TO_WORKSPACE";
const A_JALON: &str = "HAS_WORKSPACE_MILESTONE";
const A_RESSOURCE: &str = "HAS_RESOURCE";
const A_COMPOSANT: &str = "HAS_COMPONENT";
const IMPLEMENTE: &str = "IMPLEMENTS_RESOURCE";
const UTILISE: &str = "USES_RESOURCE";
const DEPEND: &str = "DEPENDS_ON_COMPONENT";
const MAPPE: &str = "MAPS_TO_PROJECT";

// ============================================================================
// The index
// ============================================================================

/// One node of the domain: where it lives, and what the base says about it.
struct Fiche<T> {
    noeud: NodeId,
    valeur: T,
}

/// The workspace domain's index. Relations are sets of ids; the engine is read
/// only for what the index does not hold (the edges' properties, at open).
#[derive(Default)]
pub(super) struct IndexEspaces {
    espaces: HashMap<Uuid, Fiche<WorkspaceNode>>,
    par_slug: HashMap<String, Uuid>,
    jalons: HashMap<Uuid, Fiche<WorkspaceMilestoneNode>>,
    ressources: HashMap<Uuid, Fiche<ResourceNode>>,
    composants: HashMap<Uuid, Fiche<ComponentNode>>,
    /// (workspace, name) → the components of that name. Several, when somebody created several: only
    /// `upsert_derived_component` looks for one by its name.
    par_nom_composant: HashMap<(Uuid, String), BTreeSet<Uuid>>,
    /// workspace → its milestones / resources / components.
    jalons_de: HashMap<Uuid, BTreeSet<Uuid>>,
    ressources_de: HashMap<Uuid, BTreeSet<Uuid>>,
    composants_de: HashMap<Uuid, BTreeSet<Uuid>>,
    /// workspace → projects (`BELONGS_TO_WORKSPACE`), and the converse.
    projets_de: HashMap<Uuid, BTreeSet<Uuid>>,
    espaces_de: HashMap<Uuid, BTreeSet<Uuid>>,
    /// resource → projects implementing / using it.
    implementeurs: HashMap<Uuid, BTreeSet<Uuid>>,
    consommateurs: HashMap<Uuid, BTreeSet<Uuid>>,
    /// component → projects it maps to.
    projets_du_composant: HashMap<Uuid, BTreeSet<Uuid>>,
    /// component → (dependency → (protocol, required)), and the converse.
    dependances: HashMap<Uuid, BTreeMap<Uuid, (String, bool)>>,
    dependants: HashMap<Uuid, BTreeSet<Uuid>>,
}

impl IndexEspaces {
    pub(super) fn noeud_de_jalon(&self, id: Uuid) -> Option<NodeId> {
        self.jalons.get(&id).map(|f| f.noeud)
    }

    pub(super) fn noeud_de_ressource(&self, id: Uuid) -> Option<NodeId> {
        self.ressources.get(&id).map(|f| f.noeud)
    }

    pub(super) fn noeud_de_composant(&self, id: Uuid) -> Option<NodeId> {
        self.composants.get(&id).map(|f| f.noeud)
    }

    /// Every milestone, for `liens.rs`.
    pub(super) fn porteurs(&self) -> impl Iterator<Item = (NodeId, Porteur)> + '_ {
        let jalons = self.jalons.iter();
        jalons.map(|(id, f)| (f.noeud, Porteur::JalonEspace(*id)))
    }

    /// The milestones of every workspace, or of one, with their workspace; `statut` in
    /// either spelling.
    fn jalons_filtres(
        &self,
        espace: Option<Uuid>,
        statut: Option<&str>,
    ) -> Vec<(&WorkspaceNode, &WorkspaceMilestoneNode)> {
        let variantes = statut.map(status_variants);
        let espaces = self.espaces.values().map(|f| &f.valeur);
        espaces
            .filter(|w| espace.is_none_or(|id| w.id == id))
            .flat_map(|w| {
                let ids = self.jalons_de.get(&w.id).into_iter().flatten();
                ids.filter_map(move |j| Some((w, &self.jalons.get(j)?.valeur)))
            })
            .filter(|(_, m)| {
                variantes
                    .as_ref()
                    .is_none_or(|v| v.contains(&m.status.to_string()))
            })
            .collect()
    }

    /// The projects of the workspace `slug` (none for an unknown slug): what the
    /// protocol domain resolves a run's scope through.
    pub(super) fn projets_du_slug(&self, slug: &str) -> std::collections::HashSet<Uuid> {
        self.par_slug
            .get(slug)
            .and_then(|id| self.projets_de.get(id))
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default()
    }

    /// A deleted project is in no workspace, and nothing is said of it here.
    pub(super) fn oublier_le_projet(&mut self, projet: Uuid) {
        self.espaces_de.remove(&projet);
        for siens in [
            &mut self.projets_de,
            &mut self.implementeurs,
            &mut self.consommateurs,
            &mut self.projets_du_composant,
        ] {
            for projets in siens.values_mut() {
                projets.remove(&projet);
            }
        }
    }

    /// The node of a workspace this backend serves.
    pub(super) fn noeud_d_espace(&self, id: Uuid) -> Option<NodeId> {
        self.espaces.get(&id).map(|f| f.noeud)
    }

    /// Whether this node is a workspace this backend serves.
    pub(super) fn sert(&self, noeud: NodeId) -> bool {
        self.espaces.values().any(|f| f.noeud == noeud)
    }

    /// The workspaces a project belongs to: their node, their name.
    pub(super) fn espaces_du_projet(&self, projet: Uuid) -> impl Iterator<Item = (NodeId, &str)> {
        let ids = self.espaces_de.get(&projet).into_iter().flatten();
        ids.filter_map(|id| self.espaces.get(id))
            .map(|f| (f.noeud, f.valeur.name.as_str()))
    }

    /// The projects linked to the workspace `id` (`BELONGS_TO_WORKSPACE`), or `None` when
    /// this backend does not hold that workspace.
    pub(super) fn projets_de_l_espace(&self, id: Uuid) -> Option<BTreeSet<Uuid>> {
        self.espaces
            .contains_key(&id)
            .then(|| self.projets_de.get(&id).cloned().unwrap_or_default())
    }

    /// Rebuild the index from the base at open: the four labels' nodes (drafts
    /// deleted, unreadable ones quarantined), then the relations, read from the
    /// edges of those nodes and of the projects.
    pub(super) fn reconstruire(
        db: &ObrainDB,
        projets: &IndexProjets,
        rapport: &mut RapportOuverture,
    ) -> Result<Self> {
        let mut idx = Self::default();
        // A deletion that had started (module doc): its workspace still carries the
        // marker. The children its edges reach, then the workspace, are deleted now,
        // before anything is read.
        let mut espace_supprime = false;
        for noeud in etiquettes::noeuds(db, ESPACE) {
            let marque = db.get_node(noeud).is_some_and(|n| {
                n.get_property(SUPPRESSION)
                    .is_some_and(|v| !matches!(v, Value::Null))
            });
            if !marque {
                continue;
            }
            for type_ in [A_JALON, A_RESSOURCE, A_COMPOSANT] {
                for (enfant, _) in voisins(db, noeud, type_) {
                    db.delete_node(enfant);
                }
            }
            db.delete_node(noeud);
            rapport.suppressions_achevees += 1;
            espace_supprime = true;
        }
        // Then what carries the marker and no edge from a workspace any more: a child of the
        // one above, part of the same deletion, or a milestone deleted on its own.
        let restes = liens::achever_les_suppressions(db, &[JALON, RESSOURCE, COMPOSANT]);
        if !espace_supprime {
            rapport.suppressions_achevees += restes;
        }
        // Engine node → domain id, for every node the index accepts (projects too:
        // the edges of a project are read through this map).
        let mut uuid_de: HashMap<NodeId, Uuid> = projets.entrees().map(|(id, n)| (n, id)).collect();

        for (noeud, id, valeur) in charger(db, ESPACE, rapport, decoder_espace)? {
            if idx.espaces.contains_key(&id) || idx.par_slug.contains_key(&valeur.slug) {
                quarantaine(rapport, ESPACE, noeud, "id ou slug déjà pris");
                continue;
            }
            idx.par_slug.insert(valeur.slug.clone(), id);
            uuid_de.insert(noeud, id);
            idx.espaces.insert(id, Fiche { noeud, valeur });
        }
        for (noeud, id, valeur) in charger(db, JALON, rapport, decoder_jalon)? {
            if idx.jalons.contains_key(&id) {
                quarantaine(rapport, JALON, noeud, "id déjà pris");
                continue;
            }
            uuid_de.insert(noeud, id);
            idx.jalons.insert(id, Fiche { noeud, valeur });
        }
        for (noeud, id, valeur) in charger(db, RESSOURCE, rapport, decoder_ressource)? {
            if idx.ressources.contains_key(&id) {
                quarantaine(rapport, RESSOURCE, noeud, "id déjà pris");
                continue;
            }
            uuid_de.insert(noeud, id);
            idx.ressources.insert(id, Fiche { noeud, valeur });
        }
        for (noeud, id, valeur) in charger(db, COMPOSANT, rapport, decoder_composant)? {
            if idx.composants.contains_key(&id) {
                quarantaine(rapport, COMPOSANT, noeud, "id déjà pris");
                continue;
            }
            idx.nommer_composant(id, &valeur);
            uuid_de.insert(noeud, id);
            idx.composants.insert(id, Fiche { noeud, valeur });
        }

        // Workspace → its children (`HAS_*`). A child is listed only where its
        // edge says so.
        let espaces: Vec<(Uuid, NodeId)> = idx.espaces.iter().map(|(i, f)| (*i, f.noeud)).collect();
        for (ws, wn) in espaces {
            for (c, _) in cibles(db, wn, A_JALON, &uuid_de) {
                if idx.jalons.contains_key(&c) {
                    idx.jalons_de.entry(ws).or_default().insert(c);
                }
            }
            for (c, _) in cibles(db, wn, A_RESSOURCE, &uuid_de) {
                if idx.ressources.contains_key(&c) {
                    idx.ressources_de.entry(ws).or_default().insert(c);
                }
            }
            for (c, _) in cibles(db, wn, A_COMPOSANT, &uuid_de) {
                if idx.composants.contains_key(&c) {
                    idx.composants_de.entry(ws).or_default().insert(c);
                }
            }
        }

        // Project → workspace, and project → resource (implements / uses).
        for (pid, pn) in projets.entrees() {
            for (ws, _) in cibles(db, pn, APPARTIENT, &uuid_de) {
                if idx.espaces.contains_key(&ws) {
                    idx.projets_de.entry(ws).or_default().insert(pid);
                    idx.espaces_de.entry(pid).or_default().insert(ws);
                }
            }
            for (r, _) in cibles(db, pn, IMPLEMENTE, &uuid_de) {
                if idx.ressources.contains_key(&r) {
                    idx.implementeurs.entry(r).or_default().insert(pid);
                }
            }
            for (r, _) in cibles(db, pn, UTILISE, &uuid_de) {
                if idx.ressources.contains_key(&r) {
                    idx.consommateurs.entry(r).or_default().insert(pid);
                }
            }
        }

        // Component → project (`MAPS_TO_PROJECT`), and component → component.
        let composants: Vec<(Uuid, NodeId)> =
            idx.composants.iter().map(|(i, f)| (*i, f.noeud)).collect();
        for (cid, cn) in composants {
            for (p, _) in cibles(db, cn, MAPPE, &uuid_de) {
                if projets.projet(p).is_some() {
                    idx.projets_du_composant.entry(cid).or_default().insert(p);
                }
            }
            for (to, eid) in cibles(db, cn, DEPEND, &uuid_de) {
                if idx.composants.contains_key(&to) {
                    let (protocole, requis) = lire_dependance(db, eid);
                    idx.dependances
                        .entry(cid)
                        .or_default()
                        .insert(to, (protocole, requis));
                    idx.dependants.entry(to).or_default().insert(cid);
                }
            }
        }
        Ok(idx)
    }

    /// Project → workspace rows (`BELONGS_TO_WORKSPACE`), for
    /// `ChatStore::list_project_workspace_rows`.
    pub(super) fn lignes_projets_espaces(
        &self,
        projets: &IndexProjets,
    ) -> Vec<ProjectWorkspaceRow> {
        let mut lignes = Vec::new();
        for (wid, pids) in &self.projets_de {
            let Some(fiche) = self.espaces.get(wid) else {
                continue;
            };
            for pid in pids {
                let Some(p) = projets.projet(*pid) else {
                    continue;
                };
                lignes.push(ProjectWorkspaceRow {
                    project_id: *pid,
                    project_slug: p.slug.clone(),
                    workspace_id: *wid,
                    workspace_slug: fiche.valeur.slug.clone(),
                });
            }
        }
        lignes
    }

    fn nommer_composant(&mut self, id: Uuid, composant: &ComponentNode) {
        self.par_nom_composant
            .entry((composant.workspace_id, composant.name.clone()))
            .or_default()
            .insert(id);
    }

    fn oublier_nom_de_composant(&mut self, id: Uuid, workspace: Uuid, nom: String) {
        if let Entry::Occupied(mut du_nom) = self.par_nom_composant.entry((workspace, nom)) {
            du_nom.get_mut().remove(&id);
            if du_nom.get().is_empty() {
                du_nom.remove();
            }
        }
    }

    /// Forget a component everywhere the index holds it (its own node, its name,
    /// its workspace, its projects, its dependencies in both directions).
    fn oublier_composant(&mut self, cid: Uuid) {
        if let Some(f) = self.composants.remove(&cid) {
            self.oublier_nom_de_composant(cid, f.valeur.workspace_id, f.valeur.name);
            if let Some(s) = self.composants_de.get_mut(&f.valeur.workspace_id) {
                s.remove(&cid);
            }
        }
        self.projets_du_composant.remove(&cid);
        if let Some(sortants) = self.dependances.remove(&cid) {
            for to in sortants.keys() {
                if let Some(s) = self.dependants.get_mut(to) {
                    s.remove(&cid);
                }
            }
        }
        if let Some(entrants) = self.dependants.remove(&cid) {
            for from in entrants {
                if let Some(m) = self.dependances.get_mut(&from) {
                    m.remove(&cid);
                }
            }
        }
    }

    /// Forget a milestone (its node and its workspace's list).
    fn oublier_jalon(&mut self, jid: Uuid) {
        if let Some(f) = self.jalons.remove(&jid) {
            if let Some(s) = self.jalons_de.get_mut(&f.valeur.workspace_id) {
                s.remove(&jid);
            }
        }
    }

    /// Forget a resource (its node, its workspace's list, its implementers and
    /// consumers).
    fn oublier_ressource(&mut self, rid: Uuid) {
        if let Some(f) = self.ressources.remove(&rid) {
            if let Some(ws) = f.valeur.workspace_id {
                if let Some(s) = self.ressources_de.get_mut(&ws) {
                    s.remove(&rid);
                }
            }
        }
        self.implementeurs.remove(&rid);
        self.consommateurs.remove(&rid);
    }
}

/// Every node of `etiquette` the index may hold, as `(node, id, value)`. A draft
/// (the marker still there, or an empty node with no edge: a creation killed
/// before its commit point) is deleted, whatever it holds, and counted in the
/// report; an unreadable node is quarantined there.
fn charger<T>(
    db: &ObrainDB,
    etiquette: &str,
    rapport: &mut RapportOuverture,
    decoder: Decodeur<T>,
) -> Result<Vec<(NodeId, Uuid, T)>> {
    let store = db.store();
    let mut out = Vec::new();
    for noeud in etiquettes::noeuds(db, etiquette) {
        let Some(n) = db.get_node(noeud) else {
            quarantaine(rapport, etiquette, noeud, "illisible");
            continue;
        };
        let get = |cle: &str| {
            n.get_property(cle)
                .filter(|v| !matches!(v, Value::Null))
                .cloned()
        };
        if get(BROUILLON).is_some() || (n.properties.is_empty() && store.out_degree(noeud) == 0) {
            db.delete_node(noeud);
            rapport.brouillons_supprimes += 1;
            continue;
        }
        match decoder(&get) {
            Ok((id, valeur)) => out.push((noeud, id, valeur)),
            Err(e) => quarantaine(rapport, etiquette, noeud, &e.to_string()),
        }
    }
    Ok(out)
}

fn quarantaine(rapport: &mut RapportOuverture, etiquette: &str, noeud: NodeId, raison: &str) {
    rapport
        .en_quarantaine
        .push(format!("nœud {etiquette} {noeud:?} : {raison}"));
}

/// The domain ids of the nodes `noeud` points to through edges of `type_`, with
/// the edge. A target the map does not know (not indexed) is left out.
fn cibles(
    db: &ObrainDB,
    noeud: NodeId,
    type_: &str,
    uuid_de: &HashMap<NodeId, Uuid>,
) -> Vec<(Uuid, EdgeId)> {
    voisins(db, noeud, type_)
        .into_iter()
        .filter_map(|(cible, eid)| uuid_de.get(&cible).map(|id| (*id, eid)))
        .collect()
}

/// Outgoing neighbours of `noeud` through edges of `type_`, read by the engine.
fn voisins(db: &ObrainDB, noeud: NodeId, type_: &str) -> Vec<(NodeId, EdgeId)> {
    db.session().get_neighbors_outgoing_by_type(noeud, type_)
}

fn lire_dependance(db: &ObrainDB, eid: EdgeId) -> (String, bool) {
    let session = db.session();
    let protocole = session
        .get_edge_property(eid, "protocol")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let requis = session
        .get_edge_property(eid, "required")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    (protocole, requis)
}

// ============================================================================
// Decoding (the counterpart of the Neo4j `node_to_*` helpers)
// ============================================================================

type Get<'a> = &'a dyn Fn(&str) -> Option<Value>;

/// A decoder of one node: its domain id and value, from a property lookup.
type Decodeur<T> = fn(Get<'_>) -> Result<(Uuid, T)>;

fn chaine(get: Get<'_>, cle: &str) -> Option<String> {
    get(cle).and_then(|v| v.as_str().map(str::to_string))
}

fn liste(get: Get<'_>, cle: &str) -> Vec<String> {
    get(cle)
        .and_then(|v| {
            v.as_list().map(|l| {
                l.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
        })
        .unwrap_or_default()
}

fn id_requis(get: Get<'_>, cle: &str, quoi: &str) -> Result<Uuid> {
    chaine(get, cle)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("{quoi} sans propriété `{cle}` lisible"))
}

fn date_requise(get: Get<'_>, cle: &str, quoi: &str) -> Result<DateTime<Utc>> {
    // The three stored shapes (ISO string, Timestamp, ZonedDatetime), never the
    // string only: the migrator wrote `ZonedDatetime`, and a string-only read
    // quarantined every migrated node as if its date were absent.
    super::date_propriete(get, cle)?.ok_or_else(|| anyhow!("{quoi} sans propriété `{cle}`"))
}

fn optionnelle_id(get: Get<'_>, cle: &str) -> Option<Uuid> {
    chaine(get, cle).and_then(|s| s.parse().ok())
}

fn valeur_liste(items: &[String]) -> Value {
    Value::List(
        items
            .iter()
            .map(|s| Value::from(s.as_str()))
            .collect::<Vec<Value>>()
            .into(),
    )
}

fn decoder_espace(get: Get<'_>) -> Result<(Uuid, WorkspaceNode)> {
    let id = id_requis(get, "id", "nœud Workspace")?;
    let quoi = format!("workspace {id}");
    let valeur = WorkspaceNode {
        id,
        name: chaine(get, "name").ok_or_else(|| anyhow!("{quoi} sans `name`"))?,
        slug: chaine(get, "slug").ok_or_else(|| anyhow!("{quoi} sans `slug`"))?,
        description: chaine(get, "description"),
        created_at: date_requise(get, "created_at", &quoi)?,
        updated_at: super::date_propriete(get, "updated_at")?,
        metadata: chaine(get, "metadata")
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| serde_json::json!({})),
    };
    Ok((id, valeur))
}

fn decoder_jalon(get: Get<'_>) -> Result<(Uuid, WorkspaceMilestoneNode)> {
    let id = id_requis(get, "id", "nœud WorkspaceMilestone")?;
    let quoi = format!("jalon {id}");
    // As `node_to_workspace_milestone`: through `pascal_to_snake_case`, so a
    // legacy `InProgress` reads as `in_progress`; absent or unknown is `open`.
    let status = chaine(get, "status")
        .and_then(|s| {
            serde_json::from_value::<MilestoneStatus>(serde_json::Value::String(
                pascal_to_snake_case(&s),
            ))
            .ok()
        })
        .unwrap_or(MilestoneStatus::Open);
    let valeur = WorkspaceMilestoneNode {
        id,
        workspace_id: id_requis(get, "workspace_id", &quoi)?,
        title: chaine(get, "title").ok_or_else(|| anyhow!("{quoi} sans `title`"))?,
        description: chaine(get, "description"),
        status,
        target_date: super::date_propriete(get, "target_date")?,
        closed_at: super::date_propriete(get, "closed_at")?,
        created_at: date_requise(get, "created_at", &quoi)?,
        tags: liste(get, "tags"),
    };
    Ok((id, valeur))
}

/// Neo4j's mapping of a stored resource type (lowercase, underscores ignored).
fn type_de_ressource(s: &str) -> ResourceType {
    match s.to_lowercase().as_str() {
        "apicontract" | "api_contract" => ResourceType::ApiContract,
        "protobuf" => ResourceType::Protobuf,
        "graphqlschema" | "graphql_schema" => ResourceType::GraphqlSchema,
        "jsonschema" | "json_schema" => ResourceType::JsonSchema,
        "databaseschema" | "database_schema" => ResourceType::DatabaseSchema,
        "sharedtypes" | "shared_types" => ResourceType::SharedTypes,
        "config" => ResourceType::Config,
        "documentation" => ResourceType::Documentation,
        _ => ResourceType::Other,
    }
}

fn decoder_ressource(get: Get<'_>) -> Result<(Uuid, ResourceNode)> {
    let id = id_requis(get, "id", "nœud Resource")?;
    let quoi = format!("ressource {id}");
    let valeur = ResourceNode {
        id,
        workspace_id: optionnelle_id(get, "workspace_id"),
        project_id: optionnelle_id(get, "project_id"),
        name: chaine(get, "name").ok_or_else(|| anyhow!("{quoi} sans `name`"))?,
        resource_type: type_de_ressource(&chaine(get, "resource_type").unwrap_or_default()),
        file_path: chaine(get, "file_path").ok_or_else(|| anyhow!("{quoi} sans `file_path`"))?,
        url: chaine(get, "url"),
        format: chaine(get, "format"),
        version: chaine(get, "version"),
        description: chaine(get, "description"),
        created_at: date_requise(get, "created_at", &quoi)?,
        updated_at: super::date_propriete(get, "updated_at")?,
        metadata: chaine(get, "metadata")
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| serde_json::json!({})),
    };
    Ok((id, valeur))
}

/// Neo4j's mapping of a stored component type; an unknown spelling is `Other`.
fn type_de_composant(s: &str) -> ComponentType {
    match s.to_lowercase().as_str() {
        "service" => ComponentType::Service,
        "frontend" => ComponentType::Frontend,
        "worker" => ComponentType::Worker,
        "database" => ComponentType::Database,
        "messagequeue" | "message_queue" => ComponentType::MessageQueue,
        "cache" => ComponentType::Cache,
        "gateway" => ComponentType::Gateway,
        "external" => ComponentType::External,
        "library" => ComponentType::Library,
        "cli" => ComponentType::Cli,
        _ => ComponentType::Other,
    }
}

fn decoder_composant(get: Get<'_>) -> Result<(Uuid, ComponentNode)> {
    let id = id_requis(get, "id", "nœud Component")?;
    let quoi = format!("composant {id}");
    let valeur = ComponentNode {
        id,
        workspace_id: id_requis(get, "workspace_id", &quoi)?,
        name: chaine(get, "name").ok_or_else(|| anyhow!("{quoi} sans `name`"))?,
        component_type: type_de_composant(&chaine(get, "component_type").unwrap_or_default()),
        description: chaine(get, "description"),
        runtime: chaine(get, "runtime"),
        config: chaine(get, "config")
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| serde_json::json!({})),
        created_at: date_requise(get, "created_at", &quoi)?,
        tags: liste(get, "tags"),
    };
    Ok((id, valeur))
}

/// Decode the node `noeud` now (after its writes), as the index will hold it.
fn relire<T>(db: &ObrainDB, noeud: NodeId, decoder: Decodeur<T>) -> Result<(Uuid, T)> {
    let get = project::noeud_lisible(db, noeud)?;
    decoder(&get)
}

/// Create a node of `etiquette` as a draft: the marker first, the properties,
/// the edges (`liens`), then the marker removed last — the commit point. Returns
/// the node; the caller decodes and publishes it once durable.
fn creer_noeud(
    w: &mut Ecriture<'_>,
    etiquette: &'static str,
    proprietes: Vec<(&'static str, Value)>,
    liens: impl FnOnce(&ObrainDB, NodeId),
) -> Result<NodeId> {
    let db = w.db;
    let noeud = etiquettes::nouveau(w, etiquette);
    w.poser(noeud, BROUILLON, Value::from(true));
    for (cle, valeur) in proprietes {
        w.poser(noeud, cle, valeur);
    }
    liens(db, noeud);
    w.etape()?;
    db.remove_node_property(noeud, BROUILLON);
    Ok(noeud)
}

/// Sort key of a milestone: its target date as stored (`""` when absent), then
/// title, then id.
fn cle_jalon(m: &WorkspaceMilestoneNode) -> (String, String, Uuid) {
    (
        m.target_date.map(|d| d.to_rfc3339()).unwrap_or_default(),
        m.title.clone(),
        m.id,
    )
}

/// Neo4j's slug rule (`src/neo4j/workspace.rs::validate_workspace_slug`), which
/// that module keeps private to the Neo4j adapter: same bounds, same message.
fn valider_slug(slug: &str) -> Result<()> {
    let longueur_ok = (2..=64).contains(&slug.len());
    let forme_ok = {
        let b = slug.as_bytes();
        let alnum = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
        longueur_ok
            && b.first().is_some_and(|&c| alnum(c))
            && b.last().is_some_and(|&c| alnum(c))
            && b.iter().all(|&c| alnum(c) || c == b'-')
    };
    if !longueur_ok {
        bail!(
            "Slug must be between 2 and 64 characters, got {}. \
             Expected format: ^[a-z0-9][a-z0-9-]*[a-z0-9]$",
            slug.len()
        );
    }
    if !forme_ok {
        bail!(
            "Invalid slug '{}'. Slugs must match ^[a-z0-9][a-z0-9-]*[a-z0-9]$ \
             (lowercase alphanumeric + hyphens, no leading/trailing hyphens)",
            slug
        );
    }
    Ok(())
}

// ============================================================================
// The contract
// ============================================================================

#[async_trait]
impl WorkspaceStore for ObrainGraphStore {
    // ----- workspaces -------------------------------------------------------

    async fn create_workspace(&self, workspace: &WorkspaceNode) -> Result<()> {
        let ws = workspace.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                {
                    let etat = w.index()?;
                    if etat.espaces.espaces.contains_key(&ws.id) {
                        bail!(
                            "un workspace d'id {} existe déjà (unicité de Workspace.id)",
                            ws.id
                        );
                    }
                    if let Some(autre) = etat.espaces.par_slug.get(&ws.slug) {
                        bail!(
                            "le slug « {} » est déjà celui du workspace {autre} (unicité de \
                             Workspace.slug)",
                            ws.slug
                        );
                    }
                }
                let proprietes = vec![
                    ("id", Value::from(ws.id.to_string())),
                    ("name", Value::from(ws.name.clone())),
                    ("slug", Value::from(ws.slug.clone())),
                    (
                        "description",
                        Value::from(ws.description.clone().unwrap_or_default()),
                    ),
                    ("created_at", Value::from(ws.created_at.to_rfc3339())),
                    ("metadata", Value::from(ws.metadata.to_string())),
                ];
                let noeud = creer_noeud(w, ESPACE, proprietes, |_, _| {})?;
                let (id, valeur) = w.apres_ecriture(relire(w.db, noeud, decoder_espace))?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.espaces.par_slug.insert(valeur.slug.clone(), id);
                etat.espaces.espaces.insert(id, Fiche { noeud, valeur });
                Ok(())
            },
        )
        .await
    }

    async fn get_workspace(&self, id: Uuid) -> Result<Option<WorkspaceNode>> {
        self.lire(|_, etat| Ok(etat.espaces.espaces.get(&id).map(|f| f.valeur.clone())))
    }

    async fn get_workspace_by_slug(&self, slug: &str) -> Result<Option<WorkspaceNode>> {
        self.lire(|_, etat| {
            Ok(etat
                .espaces
                .par_slug
                .get(slug)
                .and_then(|id| etat.espaces.espaces.get(id))
                .map(|f| f.valeur.clone()))
        })
    }

    async fn list_workspaces(&self) -> Result<Vec<WorkspaceNode>> {
        self.lire(|_, etat| {
            let mut out: Vec<WorkspaceNode> = etat
                .espaces
                .espaces
                .values()
                .map(|f| f.valeur.clone())
                .collect();
            // ORDER BY w.name, w.id ASC — total.
            out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
            Ok(out)
        })
    }

    async fn update_workspace(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<String>,
        metadata: Option<serde_json::Value>,
        slug: Option<String>,
    ) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                // The slug is validated and its uniqueness checked whether or not
                // the workspace exists (Neo4j runs the check first, then `SET`).
                if let Some(nouveau) = &slug {
                    valider_slug(nouveau)?;
                    let etat = w.index()?;
                    if let Some(autre) = etat.espaces.par_slug.get(nouveau) {
                        if *autre != id {
                            bail!(
                                "CONFLICT: Slug '{}' is already taken by another workspace",
                                nouveau
                            );
                        }
                    }
                }
                let trouve = {
                    let etat = w.index()?;
                    etat.espaces
                        .espaces
                        .get(&id)
                        .map(|f| (f.noeud, f.valeur.slug.clone()))
                };
                let Some((noeud, ancien_slug)) = trouve else {
                    return Ok(());
                };
                let db = w.db;
                if let Some(n) = &name {
                    w.poser(noeud, "name", Value::from(n.clone()));
                }
                if let Some(d) = &description {
                    w.poser(noeud, "description", Value::from(d.clone()));
                }
                if let Some(m) = &metadata {
                    w.poser(noeud, "metadata", Value::from(m.to_string()));
                }
                if let Some(s) = &slug {
                    w.poser(noeud, "slug", Value::from(s.clone()));
                }
                // Neo4j always sets `updated_at`, even for an empty update.
                w.poser(noeud, "updated_at", Value::from(Utc::now().to_rfc3339()));
                let (nouvel_id, valeur) = w.apres_ecriture(relire(db, noeud, decoder_espace))?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if valeur.slug != ancien_slug {
                    etat.espaces.par_slug.remove(&ancien_slug);
                    etat.espaces.par_slug.insert(valeur.slug.clone(), nouvel_id);
                }
                etat.espaces
                    .espaces
                    .insert(nouvel_id, Fiche { noeud, valeur });
                Ok(())
            },
        )
        .await
    }

    async fn delete_workspace(&self, id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (noeud, jalons, ressources, composants) = {
                    let etat = w.index()?;
                    let Some(f) = etat.espaces.espaces.get(&id) else {
                        return Ok(());
                    };
                    let de = |m: Option<&BTreeSet<Uuid>>| -> Vec<Uuid> {
                        m.into_iter().flatten().copied().collect::<Vec<_>>()
                    };
                    let jalons: Vec<Uuid> = de(etat.espaces.jalons_de.get(&id));
                    let ressources: Vec<Uuid> = de(etat.espaces.ressources_de.get(&id));
                    let composants: Vec<Uuid> = de(etat.espaces.composants_de.get(&id));
                    (f.noeud, jalons, ressources, composants)
                };
                let mut supprimes: Vec<(Uuid, NodeId, &'static str)> = Vec::new();
                {
                    let etat = w.index()?;
                    for j in &jalons {
                        if let Some(f) = etat.espaces.jalons.get(j) {
                            supprimes.push((*j, f.noeud, "jalon"));
                        }
                    }
                    for r in &ressources {
                        if let Some(f) = etat.espaces.ressources.get(r) {
                            supprimes.push((*r, f.noeud, "ressource"));
                        }
                    }
                    for c in &composants {
                        if let Some(f) = etat.espaces.composants.get(c) {
                            supprimes.push((*c, f.noeud, "composant"));
                        }
                    }
                }
                // Every node checked live first (nothing written otherwise), then the
                // marker on the workspace — the commit point of the deletion: from
                // there a restart finishes it — then the children, the workspace last.
                let mut noeuds: Vec<NodeId> = supprimes.iter().map(|(_, n, _)| *n).collect();
                // The children the `HAS_*` edges reach, indexed or not (a quarantined
                // milestone, resource or component): what Neo4j's cascade and the
                // repair at open reach. The final base does not depend on a cut.
                for type_ in [A_JALON, A_RESSOURCE, A_COMPOSANT] {
                    for (enfant, _) in voisins(w.db, noeud, type_) {
                        if !noeuds.contains(&enfant) {
                            noeuds.push(enfant);
                        }
                    }
                }
                noeuds.push(noeud);
                let quoi = format!("suppression du workspace {id}");
                w.verifier_vivants(&noeuds, &quoi)?;
                // Past the marker, a failure leaves a deletion the next open finishes:
                // the index no longer says what the base holds (indeterminate).
                task::ecritures(w, |w| {
                    w.poser(noeud, SUPPRESSION, Value::from(true));
                    w.etape()?;
                    // The engine deletes the edges of a node, then the node: a child may
                    // lose its edge to the workspace first. Marked, it is still recognised
                    // at open.
                    for enfant in noeuds.iter().filter(|n| **n != noeud) {
                        w.poser(*enfant, SUPPRESSION, Value::from(true));
                    }
                    w.supprimer_noeuds(&noeuds, &quoi)
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for (cid, _, genre) in &supprimes {
                    match *genre {
                        "jalon" => {
                            etat.espaces.oublier_jalon(*cid);
                            etat.liens.oublier_porteur(Porteur::JalonEspace(*cid));
                        }
                        "ressource" => etat.espaces.oublier_ressource(*cid),
                        _ => etat.espaces.oublier_composant(*cid),
                    }
                }
                if let Some(f) = etat.espaces.espaces.remove(&id) {
                    etat.espaces.par_slug.remove(&f.valeur.slug);
                }
                etat.espaces.jalons_de.remove(&id);
                etat.espaces.ressources_de.remove(&id);
                etat.espaces.composants_de.remove(&id);
                if let Some(projets) = etat.espaces.projets_de.remove(&id) {
                    for p in projets {
                        if let Some(s) = etat.espaces.espaces_de.get_mut(&p) {
                            s.remove(&id);
                        }
                    }
                }
                Ok(())
            },
        )
        .await
    }

    async fn add_project_to_workspace(&self, workspace_id: Uuid, project_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (wn, pn) = {
                    let etat = w.index()?;
                    let Some(wn) = etat.espaces.espaces.get(&workspace_id).map(|f| f.noeud) else {
                        return Ok(());
                    };
                    let Some(pn) = etat.projets.noeud_de(project_id) else {
                        return Ok(());
                    };
                    // MERGE: an existing membership is not written twice.
                    if etat
                        .espaces
                        .projets_de
                        .get(&workspace_id)
                        .is_some_and(|s| s.contains(&project_id))
                    {
                        return Ok(());
                    }
                    (wn, pn)
                };
                let _ = w.db.create_edge(pn, wn, APPARTIENT);
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.espaces
                    .projets_de
                    .entry(workspace_id)
                    .or_default()
                    .insert(project_id);
                etat.espaces
                    .espaces_de
                    .entry(project_id)
                    .or_default()
                    .insert(workspace_id);
                Ok(())
            },
        )
        .await
    }

    async fn remove_project_from_workspace(
        &self,
        workspace_id: Uuid,
        project_id: Uuid,
    ) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (wn, pn) = {
                    let etat = w.index()?;
                    let membre = etat
                        .espaces
                        .projets_de
                        .get(&workspace_id)
                        .is_some_and(|s| s.contains(&project_id));
                    if !membre {
                        return Ok(());
                    }
                    let (Some(wn), Some(pn)) = (
                        etat.espaces.espaces.get(&workspace_id).map(|f| f.noeud),
                        etat.projets.noeud_de(project_id),
                    ) else {
                        return Ok(());
                    };
                    (wn, pn)
                };
                for (cible, eid) in voisins(w.db, pn, APPARTIENT) {
                    if cible == wn {
                        w.db.delete_edge(eid);
                    }
                }
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(s) = etat.espaces.projets_de.get_mut(&workspace_id) {
                    s.remove(&project_id);
                }
                if let Some(s) = etat.espaces.espaces_de.get_mut(&project_id) {
                    s.remove(&workspace_id);
                }
                Ok(())
            },
        )
        .await
    }

    async fn list_workspace_projects(&self, workspace_id: Uuid) -> Result<Vec<ProjectNode>> {
        self.lire(|_, etat| {
            let mut out: Vec<ProjectNode> = etat
                .espaces
                .projets_de
                .get(&workspace_id)
                .into_iter()
                .flatten()
                .filter_map(|p| etat.projets.projet(*p).cloned())
                .collect();
            // ORDER BY p.name, p.id ASC — total.
            out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
            Ok(out)
        })
    }

    async fn get_project_workspace(&self, project_id: Uuid) -> Result<Option<WorkspaceNode>> {
        // Neo4j answers any one of the workspaces a project belongs to; this
        // answers the smallest id, which is deterministic.
        self.lire(|_, etat| {
            Ok(etat
                .espaces
                .espaces_de
                .get(&project_id)
                .and_then(|s| s.iter().next())
                .and_then(|id| etat.espaces.espaces.get(id))
                .map(|f| f.valeur.clone()))
        })
    }

    async fn compute_coupling_matrix(&self, workspace_id: Uuid) -> Result<CouplingMatrix> {
        let projets = self.list_workspace_projects(workspace_id).await?;
        self.couplages(workspace_id, projets).await
    }

    // ----- workspace milestones ---------------------------------------------

    async fn create_workspace_milestone(&self, milestone: &WorkspaceMilestoneNode) -> Result<()> {
        let m = milestone.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let wn = {
                    let etat = w.index()?;
                    if etat.espaces.jalons.contains_key(&m.id) {
                        bail!(
                            "un jalon d'id {} existe déjà (unicité de WorkspaceMilestone.id)",
                            m.id
                        );
                    }
                    // Neo4j's `MATCH` on the workspace: no workspace, nothing is created.
                    match etat.espaces.espaces.get(&m.workspace_id) {
                        Some(f) => f.noeud,
                        None => return Ok(()),
                    }
                };
                let proprietes = vec![
                    ("id", Value::from(m.id.to_string())),
                    ("workspace_id", Value::from(m.workspace_id.to_string())),
                    ("title", Value::from(m.title.clone())),
                    (
                        "description",
                        Value::from(m.description.clone().unwrap_or_default()),
                    ),
                    ("status", Value::from(m.status.to_string())),
                    (
                        "target_date",
                        Value::from(m.target_date.map(|d| d.to_rfc3339()).unwrap_or_default()),
                    ),
                    ("created_at", Value::from(m.created_at.to_rfc3339())),
                    ("tags", valeur_liste(&m.tags)),
                ];
                let noeud = creer_noeud(w, JALON, proprietes, |db, noeud| {
                    let _ = db.create_edge(wn, noeud, A_JALON);
                })?;
                let (id, valeur) = w.apres_ecriture(relire(w.db, noeud, decoder_jalon))?;
                let ws = valeur.workspace_id;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.espaces.jalons_de.entry(ws).or_default().insert(id);
                etat.espaces.jalons.insert(id, Fiche { noeud, valeur });
                Ok(())
            },
        )
        .await
    }

    async fn get_workspace_milestone(&self, id: Uuid) -> Result<Option<WorkspaceMilestoneNode>> {
        self.lire(|_, etat| Ok(etat.espaces.jalons.get(&id).map(|f| f.valeur.clone())))
    }

    async fn list_workspace_milestones(
        &self,
        workspace_id: Uuid,
    ) -> Result<Vec<WorkspaceMilestoneNode>> {
        self.lire(|_, etat| {
            // Sort the references (the keys are computed once per milestone), clone
            // what is returned only.
            let mut refs: Vec<&WorkspaceMilestoneNode> = etat
                .espaces
                .jalons_de
                .get(&workspace_id)
                .into_iter()
                .flatten()
                .filter_map(|j| etat.espaces.jalons.get(j).map(|f| &f.valeur))
                .collect();
            refs.sort_by_cached_key(|m| cle_jalon(m));
            Ok(refs.into_iter().cloned().collect())
        })
    }

    async fn list_workspace_milestones_filtered(
        &self,
        workspace_id: Uuid,
        status: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<WorkspaceMilestoneNode>, usize)> {
        let variantes = status.map(status_variants);
        self.lire(|_, etat| {
            let mut refs: Vec<&WorkspaceMilestoneNode> = etat
                .espaces
                .jalons_de
                .get(&workspace_id)
                .into_iter()
                .flatten()
                .filter_map(|j| etat.espaces.jalons.get(j).map(|f| &f.valeur))
                .filter(|m| {
                    variantes
                        .as_ref()
                        .is_none_or(|v| v.contains(&m.status.to_string()))
                })
                .collect();
            refs.sort_by_cached_key(|m| cle_jalon(m));
            let total = refs.len();
            let page = refs.into_iter().skip(offset).take(limit).cloned().collect();
            Ok((page, total))
        })
    }

    async fn list_all_workspace_milestones_filtered(
        &self,
        workspace_id: Option<Uuid>,
        status: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<(WorkspaceMilestoneNode, String, String, String)>> {
        self.lire(|_, etat| {
            let mut refs = etat.espaces.jalons_filtres(workspace_id, status);
            refs.sort_by_cached_key(|(_, m)| cle_jalon(m));
            let page = refs.into_iter().skip(offset).take(limit);
            Ok(page
                .map(|(w, m)| (m.clone(), w.id.to_string(), w.name.clone(), w.slug.clone()))
                .collect())
        })
    }

    async fn count_all_workspace_milestones(
        &self,
        workspace_id: Option<Uuid>,
        status: Option<&str>,
    ) -> Result<usize> {
        self.lire(|_, etat| Ok(etat.espaces.jalons_filtres(workspace_id, status).len()))
    }

    async fn update_workspace_milestone(
        &self,
        id: Uuid,
        title: Option<String>,
        description: Option<String>,
        status: Option<MilestoneStatus>,
        target_date: DateChange,
        closed_at: DateChange,
    ) -> Result<bool> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let trouve = {
                    let etat = w.index()?;
                    etat.espaces.jalons.get(&id).map(|f| f.noeud)
                };
                let Some(noeud) = trouve else {
                    return Ok(false);
                };
                let db = w.db;
                if let Some(t) = &title {
                    w.poser(noeud, "title", Value::from(t.clone()));
                }
                if let Some(d) = &description {
                    w.poser(noeud, "description", Value::from(d.clone()));
                }
                if let Some(s) = status {
                    w.poser(noeud, "status", Value::from(s.to_string()));
                }
                let dates = [
                    date_changee("target_date", target_date),
                    date_changee("closed_at", closed_at),
                ];
                for (cle, date) in dates.into_iter().flatten() {
                    w.poser_ou_oter(noeud, cle, date);
                }
                let (nid, valeur) = w.apres_ecriture(relire(db, noeud, decoder_jalon))?;
                w.rendre_durable()?;
                w.index_mut()?
                    .espaces
                    .jalons
                    .insert(nid, Fiche { noeud, valeur });
                Ok(true)
            },
        )
        .await
    }

    async fn delete_workspace_milestone(&self, id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let trouve = {
                    let etat = w.index()?;
                    etat.espaces.jalons.get(&id).map(|f| f.noeud)
                };
                let Some(noeud) = trouve else {
                    return Ok(());
                };
                let porteur = Porteur::JalonEspace(id);
                liens::supprimer_avec_ses_liens(w, porteur, noeud)?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.espaces.oublier_jalon(id);
                etat.liens.oublier_porteur(porteur);
                Ok(())
            },
        )
        .await
    }

    async fn add_task_to_workspace_milestone(
        &self,
        milestone_id: Uuid,
        task_id: Uuid,
    ) -> Result<()> {
        self.lien_poser(Porteur::JalonEspace(milestone_id), Lie::Tache(task_id))
            .await
    }

    async fn link_plan_to_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> Result<()> {
        self.lien_poser(Porteur::JalonEspace(milestone_id), Lie::Plan(plan_id))
            .await
    }

    async fn unlink_plan_from_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> Result<()> {
        self.lien_retirer(Porteur::JalonEspace(milestone_id), Lie::Plan(plan_id))
            .await?;
        Ok(())
    }

    async fn get_workspace_milestone_progress(
        &self,
        milestone_id: Uuid,
    ) -> Result<(u32, u32, u32, u32)> {
        self.porteur_progres(Porteur::JalonEspace(milestone_id))
    }

    async fn get_workspace_milestone_tasks(&self, milestone_id: Uuid) -> Result<Vec<TaskWithPlan>> {
        self.porteur_taches_et_plans(Porteur::JalonEspace(milestone_id))
    }

    async fn get_workspace_milestone_steps(
        &self,
        milestone_id: Uuid,
    ) -> Result<std::collections::HashMap<Uuid, Vec<StepNode>>> {
        self.porteur_etapes(Porteur::JalonEspace(milestone_id))
    }

    // ----- resources --------------------------------------------------------

    async fn create_resource(&self, resource: &ResourceNode) -> Result<()> {
        let r = resource.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (wn, pn) = {
                    let etat = w.index()?;
                    if etat.espaces.ressources.contains_key(&r.id) {
                        bail!(
                            "une ressource d'id {} existe déjà (unicité de Resource.id)",
                            r.id
                        );
                    }
                    // Neo4j creates the resource, then links it to each parent that exists.
                    let wn = r
                        .workspace_id
                        .and_then(|id| etat.espaces.espaces.get(&id).map(|f| f.noeud));
                    let pn = r.project_id.and_then(|id| etat.projets.noeud_de(id));
                    (wn, pn)
                };
                let proprietes = vec![
                    ("id", Value::from(r.id.to_string())),
                    (
                        "workspace_id",
                        Value::from(r.workspace_id.map(|i| i.to_string()).unwrap_or_default()),
                    ),
                    (
                        "project_id",
                        Value::from(r.project_id.map(|i| i.to_string()).unwrap_or_default()),
                    ),
                    ("name", Value::from(r.name.clone())),
                    (
                        "resource_type",
                        Value::from(format!("{:?}", r.resource_type)),
                    ),
                    ("file_path", Value::from(r.file_path.clone())),
                    ("url", Value::from(r.url.clone().unwrap_or_default())),
                    ("format", Value::from(r.format.clone().unwrap_or_default())),
                    (
                        "version",
                        Value::from(r.version.clone().unwrap_or_default()),
                    ),
                    (
                        "description",
                        Value::from(r.description.clone().unwrap_or_default()),
                    ),
                    ("created_at", Value::from(r.created_at.to_rfc3339())),
                    ("metadata", Value::from(r.metadata.to_string())),
                ];
                let noeud = creer_noeud(w, RESSOURCE, proprietes, |db, noeud| {
                    if let Some(wn) = wn {
                        let _ = db.create_edge(wn, noeud, A_RESSOURCE);
                    }
                    if let Some(pn) = pn {
                        let _ = db.create_edge(pn, noeud, A_RESSOURCE);
                    }
                })?;
                let (id, valeur) = w.apres_ecriture(relire(w.db, noeud, decoder_ressource))?;
                let ws = valeur.workspace_id;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let (Some(ws), true) = (ws, wn.is_some()) {
                    etat.espaces.ressources_de.entry(ws).or_default().insert(id);
                }
                etat.espaces.ressources.insert(id, Fiche { noeud, valeur });
                Ok(())
            },
        )
        .await
    }

    async fn get_resource(&self, id: Uuid) -> Result<Option<ResourceNode>> {
        self.lire(|_, etat| Ok(etat.espaces.ressources.get(&id).map(|f| f.valeur.clone())))
    }

    async fn list_workspace_resources(&self, workspace_id: Uuid) -> Result<Vec<ResourceNode>> {
        self.lire(|_, etat| {
            let mut out: Vec<ResourceNode> = etat
                .espaces
                .ressources_de
                .get(&workspace_id)
                .into_iter()
                .flatten()
                .filter_map(|r| etat.espaces.ressources.get(r).map(|f| f.valeur.clone()))
                .collect();
            out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
            Ok(out)
        })
    }

    async fn update_resource(
        &self,
        id: Uuid,
        name: Option<String>,
        file_path: Option<String>,
        url: Option<String>,
        version: Option<String>,
        description: Option<String>,
    ) -> Result<bool> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let trouve = {
                    let etat = w.index()?;
                    etat.espaces.ressources.get(&id).map(|f| f.noeud)
                };
                let Some(noeud) = trouve else {
                    return Ok(false);
                };
                let db = w.db;
                for (cle, v) in [
                    ("name", name),
                    ("file_path", file_path),
                    ("url", url),
                    ("version", version),
                    ("description", description),
                ] {
                    if let Some(v) = v {
                        w.poser(noeud, cle, Value::from(v));
                    }
                }
                let (rid, valeur) = w.apres_ecriture(relire(db, noeud, decoder_ressource))?;
                w.rendre_durable()?;
                w.index_mut()?
                    .espaces
                    .ressources
                    .insert(rid, Fiche { noeud, valeur });
                Ok(true)
            },
        )
        .await
    }

    async fn delete_resource(&self, id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let trouve = {
                    let etat = w.index()?;
                    etat.espaces.ressources.get(&id).map(|f| f.noeud)
                };
                let Some(noeud) = trouve else {
                    return Ok(());
                };
                liens::supprimer_avec_ses_liens(w, format!("la ressource {id}"), noeud)?;
                w.rendre_durable()?;
                w.index_mut()?.espaces.oublier_ressource(id);
                Ok(())
            },
        )
        .await
    }

    async fn link_project_implements_resource(
        &self,
        project_id: Uuid,
        resource_id: Uuid,
    ) -> Result<()> {
        lier_projet_ressource(self, project_id, resource_id, IMPLEMENTE).await
    }

    async fn link_project_uses_resource(&self, project_id: Uuid, resource_id: Uuid) -> Result<()> {
        lier_projet_ressource(self, project_id, resource_id, UTILISE).await
    }

    async fn get_resource_implementers(&self, resource_id: Uuid) -> Result<Vec<ProjectNode>> {
        self.lire(|_, etat| {
            Ok(projets_de_ressource(
                etat,
                resource_id,
                &etat.espaces.implementeurs,
            ))
        })
    }

    async fn get_resource_consumers(&self, resource_id: Uuid) -> Result<Vec<ProjectNode>> {
        self.lire(|_, etat| {
            Ok(projets_de_ressource(
                etat,
                resource_id,
                &etat.espaces.consommateurs,
            ))
        })
    }

    // ----- components -------------------------------------------------------

    async fn create_component(&self, component: &ComponentNode) -> Result<()> {
        let c = component.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let wn = {
                    let etat = w.index()?;
                    if etat.espaces.composants.contains_key(&c.id) {
                        bail!(
                            "un composant d'id {} existe déjà (unicité de Component.id)",
                            c.id
                        );
                    }
                    // Neo4j's `MATCH` on the workspace: no workspace, nothing is created.
                    match etat.espaces.espaces.get(&c.workspace_id) {
                        Some(f) => f.noeud,
                        None => return Ok(()),
                    }
                };
                let proprietes = vec![
                    ("id", Value::from(c.id.to_string())),
                    ("workspace_id", Value::from(c.workspace_id.to_string())),
                    ("name", Value::from(c.name.clone())),
                    (
                        "component_type",
                        Value::from(format!("{:?}", c.component_type)),
                    ),
                    (
                        "description",
                        Value::from(c.description.clone().unwrap_or_default()),
                    ),
                    (
                        "runtime",
                        Value::from(c.runtime.clone().unwrap_or_default()),
                    ),
                    ("config", Value::from(c.config.to_string())),
                    ("created_at", Value::from(c.created_at.to_rfc3339())),
                    ("tags", valeur_liste(&c.tags)),
                ];
                let noeud = creer_noeud(w, COMPOSANT, proprietes, |db, noeud| {
                    let _ = db.create_edge(wn, noeud, A_COMPOSANT);
                })?;
                let (id, valeur) = w.apres_ecriture(relire(w.db, noeud, decoder_composant))?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.espaces
                    .composants_de
                    .entry(valeur.workspace_id)
                    .or_default()
                    .insert(id);
                etat.espaces.nommer_composant(id, &valeur);
                etat.espaces.composants.insert(id, Fiche { noeud, valeur });
                Ok(())
            },
        )
        .await
    }

    async fn upsert_derived_component(&self, write: DerivedComponentWrite) -> Result<Uuid> {
        let DerivedComponentWrite {
            workspace_id,
            name,
            component_type,
            description,
            runtime,
            tags,
            config,
        } = write;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (wn, du_nom) = {
                    let etat = w.index()?;
                    let Some(wn) = etat.espaces.espaces.get(&workspace_id).map(|f| f.noeud) else {
                        bail!(
                            "workspace {workspace_id} not found while upserting component '{name}'"
                        );
                    };
                    let du_nom = etat
                        .espaces
                        .par_nom_composant
                        .get(&(workspace_id, name.clone()));
                    let du_nom: Vec<(NodeId, ComponentNode)> = du_nom
                        .into_iter()
                        .flatten()
                        .filter_map(|cid| etat.espaces.composants.get(cid))
                        .map(|f| (f.noeud, f.valeur.clone()))
                        .collect();
                    (wn, du_nom)
                };
                let db = w.db;
                match du_nom.first().map(|(_, premier)| premier.id) {
                    // MERGE matched: the SET rules of the Neo4j query, field by field, on every component of that name.
                    Some(premier) => {
                        let mut relus = Vec::with_capacity(du_nom.len());
                        for (noeud, ancien) in du_nom {
                            w.poser(
                                noeud,
                                "component_type",
                                Value::from(format!("{:?}", component_type)),
                            );
                            if let Some(runtime) = runtime.as_ref().filter(|r| !r.is_empty()) {
                                w.poser(noeud, "runtime", Value::from(runtime.clone()));
                            }
                            w.poser(noeud, "config", Value::from(config.to_string()));
                            if ancien.description.as_deref().unwrap_or("").is_empty() {
                                w.poser(
                                    noeud,
                                    "description",
                                    Value::from(description.clone().unwrap_or_default()),
                                );
                            }
                            if ancien.tags.is_empty() {
                                w.poser(noeud, "tags", valeur_liste(&tags));
                            }
                            let relu = relire(db, noeud, decoder_composant);
                            relus.push((noeud, w.apres_ecriture(relu)?));
                        }
                        w.rendre_durable()?;
                        let mut etat = w.index_mut()?;
                        for (noeud, (cid, valeur)) in relus {
                            etat.espaces.composants.insert(cid, Fiche { noeud, valeur });
                        }
                        Ok(premier)
                    }
                    // MERGE created: the ON CREATE values, then the same SET rules.
                    None => {
                        let cid = Uuid::new_v4();
                        let proprietes = vec![
                            ("id", Value::from(cid.to_string())),
                            ("workspace_id", Value::from(workspace_id.to_string())),
                            ("name", Value::from(name.clone())),
                            (
                                "component_type",
                                Value::from(format!("{:?}", component_type)),
                            ),
                            ("description", Value::from(description.unwrap_or_default())),
                            ("runtime", Value::from(runtime.unwrap_or_default())),
                            ("config", Value::from(config.to_string())),
                            ("created_at", Value::from(Utc::now().to_rfc3339())),
                            ("tags", valeur_liste(&tags)),
                        ];
                        let noeud = creer_noeud(w, COMPOSANT, proprietes, |db, noeud| {
                            let _ = db.create_edge(wn, noeud, A_COMPOSANT);
                        })?;
                        let (id, valeur) =
                            w.apres_ecriture(relire(w.db, noeud, decoder_composant))?;
                        w.rendre_durable()?;
                        let mut etat = w.index_mut()?;
                        etat.espaces
                            .composants_de
                            .entry(workspace_id)
                            .or_default()
                            .insert(id);
                        etat.espaces.nommer_composant(id, &valeur);
                        etat.espaces.composants.insert(id, Fiche { noeud, valeur });
                        Ok(id)
                    }
                }
            },
        )
        .await
    }

    async fn get_component(&self, id: Uuid) -> Result<Option<ComponentNode>> {
        self.lire(|_, etat| Ok(etat.espaces.composants.get(&id).map(|f| f.valeur.clone())))
    }

    async fn list_components(&self, workspace_id: Uuid) -> Result<Vec<ComponentNode>> {
        self.lire(|_, etat| {
            let mut out: Vec<ComponentNode> = etat
                .espaces
                .composants_de
                .get(&workspace_id)
                .into_iter()
                .flatten()
                .filter_map(|c| etat.espaces.composants.get(c).map(|f| f.valeur.clone()))
                .collect();
            out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
            Ok(out)
        })
    }

    async fn update_component(&self, id: Uuid, patch: ComponentUpdate) -> Result<bool> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let trouve = {
                    let etat = w.index()?;
                    etat.espaces
                        .composants
                        .get(&id)
                        .map(|f| (f.noeud, f.valeur.workspace_id, f.valeur.name.clone()))
                };
                let Some((noeud, ws, ancien_nom)) = trouve else {
                    return Ok(false);
                };
                let db = w.db;
                if let Some(n) = &patch.name {
                    w.poser(noeud, "name", Value::from(n.clone()));
                }
                if let Some(t) = &patch.component_type {
                    w.poser(noeud, "component_type", Value::from(format!("{:?}", t)));
                }
                if let Some(d) = &patch.description {
                    w.poser(noeud, "description", Value::from(d.clone()));
                }
                if let Some(r) = &patch.runtime {
                    w.poser(noeud, "runtime", Value::from(r.clone()));
                }
                if let Some(c) = &patch.config {
                    w.poser(noeud, "config", Value::from(c.to_string()));
                }
                if let Some(t) = &patch.tags {
                    w.poser(noeud, "tags", valeur_liste(t));
                }
                let (cid, valeur) = w.apres_ecriture(relire(db, noeud, decoder_composant))?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if valeur.name != ancien_nom {
                    etat.espaces.oublier_nom_de_composant(cid, ws, ancien_nom);
                    etat.espaces.nommer_composant(cid, &valeur);
                }
                etat.espaces.composants.insert(cid, Fiche { noeud, valeur });
                Ok(true)
            },
        )
        .await
    }

    async fn delete_component(&self, id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let trouve = {
                    let etat = w.index()?;
                    etat.espaces.composants.get(&id).map(|f| f.noeud)
                };
                let Some(noeud) = trouve else {
                    return Ok(());
                };
                // DETACH DELETE: the component's dependencies and mappings go with it.
                liens::supprimer_avec_ses_liens(w, format!("le composant {id}"), noeud)?;
                w.rendre_durable()?;
                w.index_mut()?.espaces.oublier_composant(id);
                Ok(())
            },
        )
        .await
    }

    async fn add_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
        protocol: Option<String>,
        required: bool,
    ) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (c1, c2) = {
                    let etat = w.index()?;
                    let (Some(a), Some(b)) = (
                        etat.espaces.composants.get(&component_id).map(|f| f.noeud),
                        etat.espaces.composants.get(&depends_on_id).map(|f| f.noeud),
                    ) else {
                        return Ok(());
                    };
                    (a, b)
                };
                let protocole = protocol.unwrap_or_default();
                // MERGE the relation, then SET its two properties (on the existing
                // one or on the new one).
                let existante = voisins(w.db, c1, DEPEND)
                    .into_iter()
                    .find(|(cible, _)| *cible == c2)
                    .map(|(_, eid)| eid);
                let eid = match existante {
                    Some(eid) => eid,
                    None => w.db.create_edge(c1, c2, DEPEND),
                };
                w.poser_arete(eid, "protocol", Value::from(protocole.clone()));
                w.poser_arete(eid, "required", Value::from(required));
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.espaces
                    .dependances
                    .entry(component_id)
                    .or_default()
                    .insert(depends_on_id, (protocole, required));
                etat.espaces
                    .dependants
                    .entry(depends_on_id)
                    .or_default()
                    .insert(component_id);
                Ok(())
            },
        )
        .await
    }

    async fn remove_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
    ) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (c1, c2) = {
                    let etat = w.index()?;
                    let (Some(a), Some(b)) = (
                        etat.espaces.composants.get(&component_id).map(|f| f.noeud),
                        etat.espaces.composants.get(&depends_on_id).map(|f| f.noeud),
                    ) else {
                        return Ok(());
                    };
                    (a, b)
                };
                for (cible, eid) in voisins(w.db, c1, DEPEND) {
                    if cible == c2 {
                        w.db.delete_edge(eid);
                    }
                }
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(m) = etat.espaces.dependances.get_mut(&component_id) {
                    m.remove(&depends_on_id);
                }
                if let Some(s) = etat.espaces.dependants.get_mut(&depends_on_id) {
                    s.remove(&component_id);
                }
                Ok(())
            },
        )
        .await
    }

    async fn map_component_to_project(&self, component_id: Uuid, project_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (cn, pn) = {
                    let etat = w.index()?;
                    let (Some(c), Some(p)) = (
                        etat.espaces.composants.get(&component_id).map(|f| f.noeud),
                        etat.projets.noeud_de(project_id),
                    ) else {
                        return Ok(());
                    };
                    let siens = etat.espaces.projets_du_composant.get(&component_id);
                    if siens.is_some_and(|s| s.len() == 1 && s.contains(&project_id)) {
                        return Ok(());
                    }
                    (c, p)
                };
                // The new one first: a stop in between leaves the component mapped.
                let siens = aretes_de_type(w.db, cn, Direction::Outgoing, MAPPE);
                let deja = siens.iter().any(|(projet, _)| *projet == pn);
                task::ecritures(w, |w| {
                    if !deja {
                        w.etape()?;
                        w.db.create_edge(cn, pn, MAPPE);
                    }
                    let autres = siens.into_iter().filter(|(projet, _)| *projet != pn);
                    liens::couper_les_aretes(w, autres.map(|(_, arete)| arete))
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                let sien = BTreeSet::from([project_id]);
                etat.espaces.projets_du_composant.insert(component_id, sien);
                Ok(())
            },
        )
        .await
    }

    async fn get_workspace_topology(
        &self,
        workspace_id: Uuid,
    ) -> Result<Vec<(ComponentNode, Option<String>, Vec<ComponentDependency>)>> {
        self.lire(|_, etat| {
            let mut composants: Vec<&ComponentNode> = etat
                .espaces
                .composants_de
                .get(&workspace_id)
                .into_iter()
                .flatten()
                .filter_map(|c| etat.espaces.composants.get(c).map(|f| &f.valeur))
                .collect();
            composants.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
            let mut out = Vec::new();
            for c in composants {
                let dependances: Vec<ComponentDependency> = etat
                    .espaces
                    .dependances
                    .get(&c.id)
                    .into_iter()
                    .flat_map(|m| m.iter())
                    .map(|(to, (protocole, requis))| ComponentDependency {
                        from_id: c.id,
                        to_id: *to,
                        protocol: Some(protocole.clone()),
                        required: *requis,
                    })
                    .collect();
                // One row per mapped project, as the Neo4j `OPTIONAL MATCH` gives; a
                // component mapped to none is one row with no project name.
                let mut noms: Vec<(String, Uuid)> = etat
                    .espaces
                    .projets_du_composant
                    .get(&c.id)
                    .into_iter()
                    .flatten()
                    .filter_map(|p| etat.projets.projet(*p).map(|pn| (pn.name.clone(), pn.id)))
                    .collect();
                noms.sort();
                if noms.is_empty() {
                    out.push((c.clone(), None, dependances));
                } else {
                    for (nom, _) in noms {
                        out.push((c.clone(), Some(nom), dependances.clone()));
                    }
                }
            }
            Ok(out)
        })
    }
}

/// `MERGE (p)-[:IMPLEMENTS_RESOURCE|USES_RESOURCE]->(r)` when both exist.
impl ObrainGraphStore {
    /// A resource has few edges, a project has those of all that is in it: the link is looked for from the resource.
    pub(super) async fn delier_ressource(
        &self,
        projet: Uuid,
        ressource: Uuid,
        relation: ResourceRelation,
    ) -> Result<bool> {
        let trouver = move |etat: &Etat| {
            let pres = etat.espaces.ressources.get(&ressource).map(|f| f.noeud);
            let ends = pres.zip(etat.projets.noeud_de(projet));
            Ok(ends.map(|(pres, loin)| Coupe {
                pres,
                sens: Direction::Incoming,
                relation: relation.edge(),
                loin: Some(loin),
            }))
        };
        self.couper(trouver, move |etat| {
            let carte = match relation {
                ResourceRelation::Implements => &mut etat.espaces.implementeurs,
                ResourceRelation::Uses => &mut etat.espaces.consommateurs,
            };
            if let Some(projets) = carte.get_mut(&ressource) {
                projets.remove(&projet);
            }
        })
        .await
    }

    pub(super) async fn delier_composant(&self, composant: Uuid) -> Result<bool> {
        let trouver = move |etat: &Etat| {
            let pres = etat.espaces.composants.get(&composant).map(|f| f.noeud);
            Ok(pres.map(|pres| Coupe {
                pres,
                sens: Direction::Outgoing,
                relation: MAPPE,
                loin: None,
            }))
        };
        self.couper(trouver, move |etat| {
            etat.espaces.projets_du_composant.remove(&composant);
        })
        .await
    }
}

async fn lier_projet_ressource(
    store: &ObrainGraphStore,
    project_id: Uuid,
    resource_id: Uuid,
    type_: &'static str,
) -> Result<()> {
    store
        .ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (pn, rn) = {
                    let etat = w.index()?;
                    let (Some(p), Some(r)) = (
                        etat.projets.noeud_de(project_id),
                        etat.espaces.ressources.get(&resource_id).map(|f| f.noeud),
                    ) else {
                        return Ok(());
                    };
                    let deja = if type_ == IMPLEMENTE {
                        &etat.espaces.implementeurs
                    } else {
                        &etat.espaces.consommateurs
                    };
                    if deja
                        .get(&resource_id)
                        .is_some_and(|s| s.contains(&project_id))
                    {
                        return Ok(());
                    }
                    (p, r)
                };
                let _ = w.db.create_edge(pn, rn, type_);
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                let carte = if type_ == IMPLEMENTE {
                    &mut etat.espaces.implementeurs
                } else {
                    &mut etat.espaces.consommateurs
                };
                carte.entry(resource_id).or_default().insert(project_id);
                Ok(())
            },
        )
        .await
}

/// The projects of a resource through one of its two relations, sorted by
/// `(name, id)`.
fn projets_de_ressource(
    etat: &super::Etat,
    resource_id: Uuid,
    carte: &HashMap<Uuid, BTreeSet<Uuid>>,
) -> Vec<ProjectNode> {
    let mut out: Vec<ProjectNode> = carte
        .get(&resource_id)
        .into_iter()
        .flatten()
        .filter_map(|p| etat.projets.projet(*p).cloned())
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
    out
}
