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
//! - **`get_project_constraints`**: the constraints of the plans that reach the project by
//!   the edge `(:Plan)-[:BELONGS_TO_PROJECT]->(:Project)`, which is what the reference
//!   matches. NO writer of this repository draws that edge (a plan reaches its project by
//!   `HAS_PLAN`, `plan.rs`), so on a base written here the answer is empty, as it is on
//!   Neo4j today; the port reproduces the reference, it does not correct it. Whether the
//!   reference meant `HAS_PLAN` is a question for its owner. A plan that carries that edge
//!   and that this backend quarantined refuses, as does a constraint quarantined at open
//!   and still hung from such a plan (Neo4j serves it; dropping it in silence would be a
//!   loss). Order: `(constraint id, plan id)`.
//! - **`get_pm_graph_data`**: plans, tasks, steps, milestones and releases of the project,
//!   and the edges `HAS_TASK`, `HAS_STEP`, `DEPENDS_ON`, `TARGETS_MILESTONE`. Membership is
//!   the one the ported domains use (a plan: its `project_id` or a `HAS_PLAN` edge; a task
//!   and a step: the index of `task.rs`; a milestone and a release: their `project_id`),
//!   the properties are read RAW from the nodes as the Cypher reads them (a status is the
//!   stored string). The commit branches match `(:Commit)-[:LINKED_TO_PLAN|LINKED_TO_TASK]`
//!   edges that no writer of this repository draws (a plan's commits are `RESULTED_IN`
//!   edges, `commit.rs`; `LINKED_TO_PLAN` is drawn from a `ProtocolRun`): they are empty
//!   on a base written here, as on Neo4j, and the call REFUSES if such an edge from a
//!   `Commit` exists (migrated): this read tells neither those commits nor the files they
//!   touch. A plan with a part the task index could not read
//!   refuses; so does a plan, a milestone or a release quarantined at open and still
//!   attached to the project (Neo4j serves them, dropping them in silence would be a loss). Each branch has its own `LIMIT` as the reference, and no order but the plans'
//!   (`priority DESC, id DESC`): the others are served in id order, the edges sorted by
//!   `(type, source, target)`. A date (`target_date`) is decoded by the single decoder and
//!   written RFC 3339 (the reference reads a string that a `datetime` does not give).
//!
//! Not here, refused by name in `analytics.rs`: the two neighbourhoods (they read any
//! entity, `File` and `Function` among them), and `schema_catalog`, `causal_walk`,
//! `typed_path`.

use std::collections::BTreeSet;

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::decision::effets::effets;
use super::{NonPorte, ObrainGraphStore};
use crate::neo4j::models::{
    AffectsRelation, ConstraintNode, DecisionNode, PmGraphEdge, PmGraphNode,
};

fn refus_contextuel<T>(methode: &'static str, raison: String) -> Result<T> {
    Err(anyhow::Error::new(NonPorte(methode)).context(raison))
}

/// Is a node of this label and this id on disk? Called for an id the index does not hold:
/// then the node was quarantined at open.
pub(super) fn noeud_de_cet_id(db: &ObrainDB, etiquette: &str, id: Uuid) -> bool {
    let voulu = id.to_string();
    db.store().nodes_by_label(etiquette).into_iter().any(|n| {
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
fn degre_tenu(db: &ObrainDB, noeud: NodeId, sens: Direction, relation: &str) -> Option<usize> {
    let store = db.store();
    let sortantes = || store.out_degree_by_type(noeud, Some(relation));
    let entrantes = || store.in_degree_by_type(noeud, Some(relation));
    let tenu = store.supports_typed_degree() && store.typed_degree_reliable(relation);
    tenu.then(|| match sens {
        Direction::Outgoing => sortantes(),
        Direction::Incoming => entrantes(),
        Direction::Both => sortantes() + entrantes(),
    })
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
            let Some(projet) = etat.projets.noeud_de(project_id) else {
                if projet_en_quarantaine(db, project_id) {
                    bail!(
                        "projet {project_id} : un nœud de cet id est sur disque, illisible à \
                         l'ouverture (quarantaine) ; ses plans ne peuvent pas être lus"
                    );
                }
                return Ok(Vec::new());
            };
            let mut sortie: Vec<(ConstraintNode, Uuid)> = Vec::new();
            for (source, arete) in
                aretes_de_type(db, projet, Direction::Incoming, "BELONGS_TO_PROJECT")
            {
                if !db
                    .get_node_labels(source)
                    .unwrap_or_default()
                    .iter()
                    .any(|l| l == "Plan")
                {
                    continue;
                }
                let plan = db
                    .get_node(source)
                    .and_then(|n| {
                        n.get_property("id")
                            .and_then(|v| v.as_str().and_then(|s| s.parse::<Uuid>().ok()))
                    })
                    .filter(|id| etat.plans.par_id.get(id).is_some_and(|e| e.noeud == source))
                    .ok_or_else(|| {
                        anyhow!(
                            "arête BELONGS_TO_PROJECT {arete:?} : son plan {source:?} n'est pas \
                             adressé par ce backend (quarantaine) ; ses contraintes ne peuvent \
                             pas être lues"
                        )
                    })?;
                if let Some(raisons) = etat.contraintes.quarantaine_du_plan(plan) {
                    return refus_contextuel(
                        M,
                        format!(
                            "contrainte(s) de ce plan en quarantaine (non lue à \
                             l'ouverture) : {}",
                            raisons.join("; ")
                        ),
                    );
                }
                for c in etat.contraintes.du_plan(plan) {
                    sortie.push((c, plan));
                }
            }
            sortie.sort_by(|a, b| a.0.id.cmp(&b.0.id).then_with(|| a.1.cmp(&b.1)));
            Ok(sortie)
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

/// The label of a node, cut as the reference cuts it: past 80 characters, 79 and `…`.
fn etiquette_coupee(label: String) -> String {
    if label.chars().count() > 80 {
        let coupe: String = label.chars().take(79).collect();
        format!("{coupe}…")
    } else {
        label
    }
}

/// What a PM node carries beside its id, type and label (the reference's `attributes`).
#[derive(Default)]
struct ChampsPm {
    status: Option<String>,
    priority: Option<i64>,
    target_date: Option<String>,
    version: Option<String>,
    order: Option<i64>,
}

fn noeud_pm(id: Uuid, type_: &str, label: Option<String>, c: ChampsPm) -> PmGraphNode {
    PmGraphNode {
        id: id.to_string(),
        node_type: type_.to_string(),
        label: etiquette_coupee(label.unwrap_or_default()),
        attributes: serde_json::json!({
            "status": c.status,
            "priority": c.priority,
            "target_date": c.target_date,
            "version": c.version,
            "order": c.order,
        }),
    }
}

impl ObrainGraphStore {
    pub(super) fn vue_pm(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<(Vec<PmGraphNode>, Vec<PmGraphEdge>)> {
        const M: &str = "AnalyticsStore::get_pm_graph_data";
        self.lire(move |db, etat| {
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

            // The commit branches: nothing draws these edges here (module doc).
            let from_commit = |cible: NodeId, type_: &str| -> bool {
                aretes_de_type(db, cible, Direction::Incoming, type_)
                    .into_iter()
                    .any(|(source, _)| {
                        db.get_node_labels(source)
                            .unwrap_or_default()
                            .iter()
                            .any(|l| l == "Commit")
                    })
            };
            if plans
                .iter()
                .any(|(e, _)| from_commit(e.noeud, "LINKED_TO_PLAN"))
                || taches
                    .iter()
                    .any(|t| from_commit(t.noeud, "LINKED_TO_TASK"))
            {
                return refus_contextuel(
                    M,
                    "un Commit porte une arête LINKED_TO_PLAN ou LINKED_TO_TASK vers ce \
                     projet (migrée) : les commits et leurs TOUCHES vers des File ne sont pas \
                     lus par ce backend"
                        .to_string(),
                );
            }

            let lim = limit;
            let mut noeuds: Vec<PmGraphNode> = Vec::new();
            // 1. plans: ORDER BY priority DESC, id DESC.
            plans.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.plan.id.cmp(&a.0.plan.id)));
            for (e, priorite) in plans.iter().take(lim) {
                noeuds.push(noeud_pm(
                    e.plan.id,
                    "plan",
                    texte_brut(db, e.noeud, "title")?,
                    ChampsPm {
                        status: texte_brut(db, e.noeud, "status")?,
                        priority: Some(*priorite),
                        ..Default::default()
                    },
                ));
            }
            // 2. tasks.
            for t in taches.iter().take(lim) {
                noeuds.push(noeud_pm(
                    t.tache.id,
                    "task",
                    texte_brut(db, t.noeud, "title")?,
                    ChampsPm {
                        status: texte_brut(db, t.noeud, "status")?,
                        priority: entier_brut(db, t.noeud, "priority")?,
                        ..Default::default()
                    },
                ));
            }
            // 3. steps.
            for s in etapes.iter().take(lim) {
                noeuds.push(noeud_pm(
                    s.etape.id,
                    "step",
                    texte_brut(db, s.noeud, "description")?,
                    ChampsPm {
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
                noeuds.push(noeud_pm(
                    id,
                    "milestone",
                    texte_brut(db, n, "title")?,
                    ChampsPm {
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
                noeuds.push(noeud_pm(
                    id,
                    "release",
                    texte_brut(db, n, "title")?,
                    ChampsPm {
                        status: texte_brut(db, n, "status")?,
                        target_date: date_brute(db, n, "target_date")?,
                        version: texte_brut(db, n, "version")?,
                        ..Default::default()
                    },
                ));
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
                    if !db
                        .get_node_labels(cible)
                        .unwrap_or_default()
                        .iter()
                        .any(|l| l == "Task")
                    {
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
            Ok((noeuds, aretes))
        })
    }
}
