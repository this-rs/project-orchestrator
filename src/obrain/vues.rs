//! `AnalyticsStore` on obrain, sub-lot "views": the pure reads that feed the graph
//! visualisation, written on the indexes of the ported domains. The trait `impl` is in
//! `analytics.rs`. Reference: `src/neo4j/decision.rs`, `src/neo4j/constraint.rs`,
//! `src/neo4j/chat.rs`.
//!
//! Three reads serve; each is exact for what a base written by this backend holds, and
//! REFUSES, by name, the one shape of base (a migrated one) where it could not be exact.
//! None answers an empty value in place of a refusal.
//!
//! - **`get_project_decisions_for_graph`**: the decisions of the project, those it holds
//!   (`HAS_DECISION`) and those of the tasks of its plans (`INFORMED_BY`), each once, with
//!   what it affects (`decision/effets.rs`). A decision this backend quarantined at
//!   open, and still attached to the project, refuses by name: Neo4j serves it, dropping it
//!   in silence would be a loss. Order: `(decided_at, id)` (Neo4j states none). As the
//!   reference, `embedding`, `embedding_model` and `scar_intensity` are not returned;
//!   `chosen_option` is `None` for none (the reference returns `Some("")`, an artefact of
//!   its column read, and `get_decision` returns `None`).
//! - **`get_project_constraints`**: the constraints of the plans of the project. A plan or a
//!   constraint quarantined at open refuses (Neo4j serves it; dropping it in silence would be
//!   a loss). Order: `(constraint id, plan id)`.
//! - **`get_pm_graph_data`**: plans, tasks, steps, milestones, releases and commits of the
//!   project, and the edges `HAS_TASK`, `HAS_STEP`, `DEPENDS_ON`, `TARGETS_MILESTONE`,
//!   `RESULTED_IN` (a plan, a commit), `RESOLVED_BY` (a task, a commit) and `TOUCHES` (a commit
//!   that is shown, a file). Membership is the one the ported domains use (a plan: its
//!   `project_id` or a `HAS_PLAN` edge; a task and a step: the index of `task.rs`; a milestone
//!   and a release: their `project_id`; a commit: the plans and the tasks that led to it), the
//!   properties are read RAW from the nodes as the Cypher reads them (a status is the stored
//!   string). A plan with a part the task index could not read refuses; so does a plan, a
//!   milestone or a release quarantined at open and still attached to the project, and a plan
//!   or a task linked to such a commit (Neo4j serves them, dropping them in silence would be a
//!   loss). Each branch has its own `LIMIT` as the reference, and no order but the plans'
//!   (`priority DESC, id DESC`) and the commits' (the latest first): the others are served in
//!   id order, the edges sorted by `(type, source, target)`. A date is decoded by the single
//!   decoder and written RFC 3339.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::commit::{RESOUT, RESULTAT};
use super::decision::effets::effets;
use super::{etiquettes, NonPorte, ObrainGraphStore};
use crate::neo4j::models::{
    AffectsRelation, ConstraintNode, DecisionNode, PmGraphDetails, PmGraphEdge, PmGraphNode,
};

fn refus_contextuel<T>(methode: &'static str, raison: String) -> Result<T> {
    Err(anyhow::Error::new(NonPorte(methode)).context(raison))
}

/// Is a node of this label and this id on disk? Called for an id the index does not hold:
/// then the node was quarantined at open.
pub(super) fn noeud_de_cet_id(db: &ObrainDB, etiquette: &str, id: Uuid) -> bool {
    let voulu = id.to_string();
    etiquettes::noeuds(db, etiquette).into_iter().any(|n| {
        db.get_node(n).is_some_and(|nd| {
            nd.get_property("id")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s == voulu)
        })
    })
}

/// [`noeud_de_cet_id`] for a project.
pub(super) fn projet_en_quarantaine(db: &ObrainDB, id: Uuid) -> bool {
    noeud_de_cet_id(db, "Project", id)
}

/// A property of a node, when it is a text.
pub(super) fn texte(db: &ObrainDB, noeud: NodeId, cle: &str) -> Option<String> {
    let valeur = db
        .store()
        .get_node_property(noeud, &PropertyKey::new(cle))?;
    valeur.as_str().map(str::to_string)
}

/// A number, whole or not.
pub(super) fn en_nombre(valeur: &Value) -> Option<f64> {
    let entier = || valeur.as_int64().map(|v| v as f64);
    valeur.as_float64().or_else(entier)
}

/// A property of a node, when it is a number.
pub(super) fn nombre(db: &ObrainDB, noeud: NodeId, cle: &str) -> Option<f64> {
    let valeur = db.store().get_node_property(noeud, &PropertyKey::new(cle));
    en_nombre(&valeur?)
}

/// How many edges of this type a node has, when the engine keeps the count.
pub(super) fn degre_tenu(
    db: &ObrainDB,
    noeud: NodeId,
    sens: Direction,
    relation: &str,
) -> Option<usize> {
    let store = db.store();
    let sortantes = || store.out_degree_by_type(noeud, Some(relation));
    let entrantes = || store.in_degree_by_type(noeud, Some(relation));
    if !store.supports_typed_degree() || !store.typed_degree_reliable(relation) {
        return None;
    }
    match sens {
        Direction::Outgoing => Some(sortantes()),
        Direction::Incoming => Some(entrantes()),
        Direction::Both => Some(sortantes() + entrantes()),
        // Asked for once, an edge from a node to itself is in both counts.
        Direction::Undirected => None,
    }
}

/// How many edges of this type a node has.
pub(super) fn degre(db: &ObrainDB, noeud: NodeId, sens: Direction, relation: &str) -> usize {
    let tenu = degre_tenu(db, noeud, sens, relation);
    tenu.unwrap_or_else(|| aretes_de_type(db, noeud, sens, relation).len())
}

/// The edges of this type at a node, with the other end of each. A node may have many edges and none
/// of this type: they are not walked, when the engine knows it.
pub(super) fn aretes_de_type(
    db: &ObrainDB,
    noeud: NodeId,
    sens: Direction,
    relation: &str,
) -> Vec<(NodeId, EdgeId)> {
    if degre_tenu(db, noeud, sens, relation) == Some(0) {
        return Vec::new();
    }
    let store = db.store();
    let du_type =
        |(_, arete): &(NodeId, EdgeId)| store.edge_type(*arete).as_deref() == Some(relation);
    let aretes = store.edges_from(noeud, sens).into_iter();
    aretes.filter(du_type).collect()
}

/// The nodes at the other end of the edges of this type, each once.
pub(super) fn voisins(
    db: &ObrainDB,
    noeud: NodeId,
    sens: Direction,
    relation: &str,
) -> Vec<(NodeId, EdgeId)> {
    let mut voisins = aretes_de_type(db, noeud, sens, relation);
    voisins.sort_unstable();
    voisins.dedup_by_key(|(noeud, _)| *noeud);
    voisins
}

impl ObrainGraphStore {
    pub(super) async fn vue_decisions(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(DecisionNode, Vec<AffectsRelation>)>> {
        const M: &str = "AnalyticsStore::get_project_decisions_for_graph";
        self.lire_le_graphe_indexe(move |db, etat| {
            let raisons = etat.decisions.quarantaine_du_projet(etat, project_id);
            if !raisons.is_empty() {
                return refus_contextuel(
                    M,
                    format!(
                        "décision(s) de ce projet en quarantaine (non lue à l'ouverture) : {}",
                        raisons.join("; ")
                    ),
                );
            }
            let mut sortie = Vec::new();
            for (mut d, noeud) in etat.decisions.du_projet(etat, project_id) {
                // The columns the reference does not return.
                d.embedding = None;
                d.embedding_model = None;
                d.scar_intensity = 0.0;
                sortie.push((d, effets(db, etat, noeud)?));
            }
            Ok(sortie)
        })
        .await
    }

    pub(super) fn vue_contraintes(&self, project_id: Uuid) -> Result<Vec<(ConstraintNode, Uuid)>> {
        const M: &str = "AnalyticsStore::get_project_constraints";
        self.lire(move |db, etat| {
            if !etat.projets.contient(project_id) && projet_en_quarantaine(db, project_id) {
                bail!(
                    "projet {project_id} : un nœud de cet id est sur disque, illisible à \
                     l'ouverture (quarantaine) ; ses plans ne peuvent pas être lus"
                );
            }
            let plans = etat.plans.par_id.values();
            let plans = plans.filter(|e| e.appartient_a(project_id));
            let plans: BTreeSet<Uuid> = plans.map(|e| e.plan.id).collect();
            let illisibles = plans
                .iter()
                .filter_map(|p| etat.contraintes.quarantaine_du_plan(*p));
            let illisibles = etat
                .plans
                .quarantaine_du_projet(project_id)
                .into_iter()
                .chain(illisibles);
            let illisibles: Vec<&str> = illisibles.flatten().map(String::as_str).collect();
            if !illisibles.is_empty() {
                return refus_contextuel(
                    M,
                    format!(
                        "plan(s) ou contrainte(s) de ce projet en quarantaine (non lus à \
                         l'ouverture) : {}",
                        illisibles.join("; ")
                    ),
                );
            }
            let contraintes = etat.contraintes.des_plans(&plans);
            let mut contraintes: Vec<_> = contraintes.map(|(c, plan)| (c.clone(), plan)).collect();
            contraintes.sort_by_key(|(c, plan)| (c.id, *plan));
            Ok(contraintes)
        })
    }
}

/// A string property read raw: absent or null is `None`; present with another type is an
/// error naming the node (never read as absent).
fn texte_brut(db: &ObrainDB, noeud: NodeId, cle: &str) -> Result<Option<String>> {
    match db
        .get_node(noeud)
        .and_then(|n| n.get_property(cle).cloned())
    {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| anyhow!("nœud {noeud:?} : `{cle}` n'est pas une chaîne")),
    }
}

fn entier_brut(db: &ObrainDB, noeud: NodeId, cle: &str) -> Result<Option<i64>> {
    match db
        .get_node(noeud)
        .and_then(|n| n.get_property(cle).cloned())
    {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_int64()
            .map(Some)
            .ok_or_else(|| anyhow!("nœud {noeud:?} : `{cle}` n'est pas un entier")),
    }
}

/// A date property, by the single decoder, written RFC 3339.
fn date_brute(db: &ObrainDB, noeud: NodeId, cle: &str) -> Result<Option<String>> {
    match db
        .get_node(noeud)
        .and_then(|n| n.get_property(cle).cloned())
    {
        None => Ok(None),
        Some(v) => Ok(super::date_valeur(&v, cle)
            .map_err(|e| anyhow!("nœud {noeud:?} : {e}"))?
            .map(|d| d.to_rfc3339())),
    }
}

impl ObrainGraphStore {
    pub(super) async fn vue_pm(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<(Vec<PmGraphNode>, Vec<PmGraphEdge>)> {
        const M: &str = "AnalyticsStore::get_pm_graph_data";
        self.lire_le_graphe_indexe(move |db, etat| {
            if !etat.projets.contient(project_id) {
                if projet_en_quarantaine(db, project_id) {
                    bail!(
                        "projet {project_id} : un nœud de cet id est sur disque, illisible à \
                         l'ouverture (quarantaine) ; ses plans ne peuvent pas être lus"
                    );
                }
                return Ok((Vec::new(), Vec::new()));
            }
            if let Some(raisons) = etat.plans.quarantaine_du_projet(project_id) {
                return refus_contextuel(
                    M,
                    format!(
                        "plan(s) de ce projet en quarantaine (non lu à l'ouverture) : {}",
                        raisons.join("; ")
                    ),
                );
            }
            if let Some(raisons) = etat.releases.quarantaine_du_projet(project_id) {
                return refus_contextuel(
                    M,
                    format!(
                        "jalon(s)/version(s) de ce projet en quarantaine (non lu à \
                         l'ouverture) : {}",
                        raisons.join("; ")
                    ),
                );
            }
            let mut plans: Vec<(&super::plan::Entree, i64)> = Vec::new();
            for e in etat
                .plans
                .par_id
                .values()
                .filter(|e| e.appartient_a(project_id))
            {
                let priorite = entier_brut(db, e.noeud, "priority")?
                    .ok_or_else(|| anyhow!("plan {} sans propriété `priority`", e.plan.id))?;
                plans.push((e, priorite));
            }
            for (e, _) in &plans {
                if let Some(raisons) = etat.taches.incomplets.get(&e.plan.id) {
                    bail!(
                        "plan {} : le backend n'a pas pu lire une partie de ses tâches ({}) ; \
                         le graphe serait faux",
                        e.plan.id,
                        raisons.join("; ")
                    );
                }
            }
            let ids_plans: BTreeSet<Uuid> = plans.iter().map(|(e, _)| e.plan.id).collect();
            let mut taches: Vec<&super::task::EntreeTache> = etat
                .taches
                .taches
                .values()
                .filter(|t| ids_plans.contains(&t.plan))
                .collect();
            taches.sort_by_key(|t| t.tache.id);
            let ids_taches: BTreeSet<Uuid> = taches.iter().map(|t| t.tache.id).collect();
            let mut etapes: Vec<&super::task::EntreeEtape> = etat
                .taches
                .etapes
                .values()
                .filter(|s| ids_taches.contains(&s.tache))
                .collect();
            etapes.sort_by_key(|s| s.etape.id);

            // The commits that each led to, and those shown: the latest, each once.
            let mut menes: Vec<(&str, String, String)> = Vec::new();
            let mut commits: BTreeMap<_, String> = BTreeMap::new();
            let sources = plans.iter().map(|(e, _)| (RESULTAT, e.plan.id, e.noeud));
            let sources = sources.chain(taches.iter().map(|t| (RESOUT, t.tache.id, t.noeud)));
            for (relation, source, noeud) in sources {
                for commit in etat.commits.de(noeud)? {
                    menes.push((relation, source.to_string(), commit.hash.clone()));
                    let rang = Reverse((commit.timestamp, commit.hash));
                    commits.entry(rang).or_insert(commit.message);
                }
            }

            let lim = limit;
            let mut noeuds: Vec<PmGraphNode> = Vec::new();
            // 1. plans: ORDER BY priority DESC, id DESC.
            plans.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.plan.id.cmp(&a.0.plan.id)));
            for (e, priorite) in plans.iter().take(lim) {
                noeuds.push(PmGraphNode::new(
                    e.plan.id,
                    "plan",
                    &texte_brut(db, e.noeud, "title")?.unwrap_or_default(),
                    PmGraphDetails {
                        status: texte_brut(db, e.noeud, "status")?,
                        priority: Some(*priorite),
                        ..Default::default()
                    },
                ));
            }
            // 2. tasks.
            for t in taches.iter().take(lim) {
                noeuds.push(PmGraphNode::new(
                    t.tache.id,
                    "task",
                    &texte_brut(db, t.noeud, "title")?.unwrap_or_default(),
                    PmGraphDetails {
                        status: texte_brut(db, t.noeud, "status")?,
                        priority: entier_brut(db, t.noeud, "priority")?,
                        ..Default::default()
                    },
                ));
            }
            // 3. steps.
            for s in etapes.iter().take(lim) {
                noeuds.push(PmGraphNode::new(
                    s.etape.id,
                    "step",
                    &texte_brut(db, s.noeud, "description")?.unwrap_or_default(),
                    PmGraphDetails {
                        status: texte_brut(db, s.noeud, "status")?,
                        order: entier_brut(db, s.noeud, "order")?,
                        ..Default::default()
                    },
                ));
            }
            // 4. milestones, 5. releases.
            for (id, n) in etat
                .releases
                .jalons_du_projet(project_id)
                .into_iter()
                .take(lim)
            {
                noeuds.push(PmGraphNode::new(
                    id,
                    "milestone",
                    &texte_brut(db, n, "title")?.unwrap_or_default(),
                    PmGraphDetails {
                        status: texte_brut(db, n, "status")?,
                        target_date: date_brute(db, n, "target_date")?,
                        ..Default::default()
                    },
                ));
            }
            for (id, n) in etat
                .releases
                .versions_du_projet(project_id)
                .into_iter()
                .take(lim)
            {
                noeuds.push(PmGraphNode::new(
                    id,
                    "release",
                    &texte_brut(db, n, "title")?.unwrap_or_default(),
                    PmGraphDetails {
                        status: texte_brut(db, n, "status")?,
                        target_date: date_brute(db, n, "target_date")?,
                        version: texte_brut(db, n, "version")?,
                        ..Default::default()
                    },
                ));
            }
            // 6. commits: ORDER BY timestamp DESC, hash DESC. And the files that each touched.
            let mut touches = Vec::new();
            for (Reverse((le, hash)), message) in commits.iter().take(lim) {
                let details = PmGraphDetails {
                    created_at: Some(le.to_rfc3339()),
                    ..Default::default()
                };
                noeuds.push(PmGraphNode::new(hash, "commit", message, details));
                let Some(commit) = etat.commits.noeud_de(hash)? else {
                    continue;
                };
                for (fichier, _) in voisins(db, commit, Direction::Outgoing, "TOUCHES") {
                    let chemin = texte(db, fichier, "path");
                    touches.extend(chemin.map(|chemin| (hash.clone(), chemin)));
                }
            }

            // The edges, one group per branch of the reference, each sorted.
            let mut aretes: Vec<PmGraphEdge> = Vec::new();
            let mut groupe = |type_: &str, mut paires: Vec<(String, String)>| {
                paires.sort();
                for (source, target) in paires {
                    aretes.push(PmGraphEdge {
                        source,
                        target,
                        rel_type: type_.to_string(),
                        attributes: None,
                    });
                }
            };
            groupe(
                "HAS_TASK",
                taches
                    .iter()
                    .map(|t| (t.plan.to_string(), t.tache.id.to_string()))
                    .collect(),
            );
            groupe(
                "HAS_STEP",
                etapes
                    .iter()
                    .map(|s| (s.tache.to_string(), s.etape.id.to_string()))
                    .collect(),
            );
            let mut dependances: Vec<(String, String)> = Vec::new();
            for t in &taches {
                for (cible, _) in aretes_de_type(db, t.noeud, Direction::Outgoing, "DEPENDS_ON") {
                    if !etiquettes::porte(db, cible, "Task") {
                        continue;
                    }
                    let id = texte_brut(db, cible, "id")?.ok_or_else(|| {
                        anyhow!("tâche {} : DEPENDS_ON vers un nœud sans `id`", t.tache.id)
                    })?;
                    dependances.push((t.tache.id.to_string(), id));
                }
            }
            groupe("DEPENDS_ON", dependances);
            let mut jalons: Vec<(String, String)> = Vec::new();
            for (e, _) in &plans {
                let plan = e.plan.id;
                let vises = etat.liens.jalons_du_plan(plan)?;
                jalons.extend(vises.map(|jalon| (plan.to_string(), jalon.to_string())));
            }
            groupe("TARGETS_MILESTONE", jalons);
            for relation in [RESULTAT, RESOUT] {
                let siens = menes.iter().filter(|(mene, ..)| *mene == relation);
                groupe(
                    relation,
                    siens.map(|(_, s, h)| (s.clone(), h.clone())).collect(),
                );
            }
            groupe("TOUCHES", touches);
            Ok((noeuds, aretes))
        })
        .await
    }
}
