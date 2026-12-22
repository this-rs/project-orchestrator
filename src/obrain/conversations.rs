//! What links a chat session to the work, on obrain: the tasks and plans it is associated with,
//! the runs it was started for, the tasks the runner executed in it; read from the session, or
//! from the task and the plan.
//!
//! The methods belong to `ChatStore` (`chat.rs`), which delegates here. Reference:
//! `src/neo4j/chat.rs`, and `src/neo4j/task.rs` for `get_plans_task_graph`.
//!
//! # Layout (the Neo4j one)
//!
//! - `(:ChatSession)-[:ASSOCIATED_WITH {source, created_at}]->(:Task|Plan)`;
//! - `(:ChatSession)-[:SPAWNED_BY_RUN {run_id, plan_id, task_id, created_at}]->(:PlanRun)`.
//!
//! What the runner executed has no edge here: an `AgentExecution` carries the ids of its session
//! and of its task (`planrun.rs`).
//!
//! # Rules
//!
//! - **One link per pair.** Associating twice keeps the first source; linking a run twice keeps
//!   the plan and the task of the last call (Neo4j's `MERGE`).
//! - **An absent end links nothing**, and the answer says `false`, as Neo4j's `MATCH`. An end that
//!   was quarantined at open refuses, by name.
//! - **Nothing partial.** A session linked to what this backend could not read refuses the reads
//!   of its links; so does a task or a plan linked to a session it could not read. An unreadable
//!   `AgentExecution` is named at open, and missed here as in every read of `planrun.rs`.
//!
//! # Writes
//!
//! An edge and its properties are as many engine writes. The whole link goes first on the session,
//! in one property: from there, opening finishes it ([`achever_les_liens`]).
//!
//! # Orders
//!
//! The sessions of a task or of a plan: `created_at DESC, id DESC`, as the reference, then the
//! source. Where it states none, one is chosen: the tasks and the plans of a session, what the
//! runner executed first, by `created_at, id`; the rows of `get_session_link_rows`, as its four
//! branches, each in the order of the sessions asked for. A session asked for twice has its rows
//! once, where the reference repeats those of its first three branches.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use anyhow::{bail, Result};
use chrono::Utc;
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::chat::AreteDeSession;
use super::plan::Entree as EntreePlan;
use super::task::{self, ecritures, EntreeTache};
use super::{Ecriture, Etat, ObrainGraphStore, RapportOuverture};
use crate::neo4j::models::*;

pub(super) const ASSOCIE: &str = "ASSOCIATED_WITH";
pub(super) const DU_RUN: &str = "SPAWNED_BY_RUN";
/// The link being written, on the `ChatSession` node.
const COMMENCE: &str = "_lien";
/// The source of a link that the runner's execution makes.
const RUNNER: &str = "runner";
/// The source of an association that carries none.
const MANUEL: &str = "manual";

/// What a session is associated with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Cible {
    Tache(Uuid),
    Plan(Uuid),
}

impl fmt::Display for Cible {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tache(id) => write!(f, "la tâche {id}"),
            Self::Plan(id) => write!(f, "le plan {id}"),
        }
    }
}

impl Cible {
    /// Its node; `None` when the base holds none of this id. `Err` when it holds one that opening
    /// quarantined.
    fn noeud(self, etat: &Etat) -> Result<Option<NodeId>> {
        Ok(match self {
            Self::Tache(id) => etat.taches.tache(id)?.map(|e| e.noeud),
            Self::Plan(id) => etat.plans.plan(id)?.map(|e| e.noeud),
        })
    }
}

/// The link of a session to a run.
struct LienDeRun {
    arete: EdgeId,
    plan: Option<Uuid>,
    tache: Option<Uuid>,
}

/// The links, rebuilt from the edges of the sessions at open.
#[derive(Default)]
pub(super) struct IndexConversations {
    /// session → what it is associated with → where the link comes from (one source, unless the
    /// base was written elsewhere).
    associations: HashMap<Uuid, BTreeMap<Cible, BTreeSet<String>>>,
    /// The converse.
    associees: HashMap<Cible, BTreeSet<Uuid>>,
    /// session → run → the link.
    runs: HashMap<Uuid, BTreeMap<Uuid, LienDeRun>>,
    /// The sessions with a link this index could not read, and the tasks and plans linked to a
    /// session it could not read: their reads refuse.
    sessions_incompletes: HashMap<Uuid, Vec<String>>,
    cibles_incompletes: HashMap<Cible, Vec<String>>,
}

impl IndexConversations {
    /// From the edges that `chat.rs` met while it read the sessions. After every domain they
    /// reach.
    pub(super) fn reconstruire(db: &ObrainDB, etat: &Etat, aretes: Vec<AreteDeSession>) -> Self {
        let mut idx = Self::default();
        let taches = etat.taches.taches.iter();
        let taches = taches.map(|(id, e)| (e.noeud, Cible::Tache(*id)));
        let plans = etat.plans.par_id.iter();
        let plans = plans.map(|(id, e)| (e.noeud, Cible::Plan(*id)));
        let cibles: HashMap<NodeId, Cible> = taches.chain(plans).collect();
        let runs: HashMap<NodeId, Uuid> = etat.executions.noeuds_des_runs().collect();
        for AreteDeSession {
            session,
            vers,
            arete,
        } in aretes
        {
            let Some(e) = db.get_edge(arete) else {
                continue;
            };
            let texte = |cle: &str| e.get_property(cle).and_then(|v| v.as_str());
            let id = |cle: &str| texte(cle).and_then(|t| t.parse().ok());
            let Some(session) = session else {
                if let Some(cible) = cibles.get(&vers) {
                    let raisons = idx.cibles_incompletes.entry(*cible).or_default();
                    raisons.push(format!("{ASSOCIE} depuis une session en quarantaine"));
                }
                continue;
            };
            let lien = if &*e.edge_type == ASSOCIE {
                let source = texte("source").unwrap_or(MANUEL);
                let cible = cibles.get(&vers);
                cible.map(|cible| idx.associer(session, *cible, source))
            } else {
                let (plan, tache) = (id("plan_id"), id("task_id"));
                let lien = LienDeRun { arete, plan, tache };
                runs.get(&vers)
                    .map(|run| idx.lier_au_run(session, *run, lien))
            };
            if lien.is_none() {
                let raisons = idx.sessions_incompletes.entry(session).or_default();
                raisons.push(format!(
                    "{} vers {vers:?}, que l'index ne tient pas",
                    e.edge_type
                ));
            }
        }
        idx
    }

    fn associer(&mut self, session: Uuid, cible: Cible, source: &str) {
        let siennes = self.associations.entry(session).or_default();
        let sources = siennes.entry(cible).or_default();
        sources.insert(source.to_string());
        self.associees.entry(cible).or_default().insert(session);
    }

    fn lier_au_run(&mut self, session: Uuid, run: Uuid, lien: LienDeRun) {
        self.runs.entry(session).or_default().insert(run, lien);
    }

    /// A session is gone, with its edges.
    pub(super) fn oublier_session(&mut self, session: Uuid) {
        let siennes = self.associations.remove(&session).unwrap_or_default();
        for cible in siennes.into_keys() {
            if let Some(s) = self.associees.get_mut(&cible) {
                s.remove(&session);
            }
        }
        self.runs.remove(&session);
        self.sessions_incompletes.remove(&session);
    }

    /// A task or a plan is gone, with its edges.
    pub(super) fn oublier(&mut self, cible: Cible) {
        for session in self.associees.remove(&cible).unwrap_or_default() {
            if let Some(m) = self.associations.get_mut(&session) {
                m.remove(&cible);
            }
        }
        self.cibles_incompletes.remove(&cible);
    }

    /// What this session is associated with, one entry per source.
    fn associations_de(&self, session: Uuid) -> impl Iterator<Item = (Cible, &str)> {
        let siennes = self.associations.get(&session).into_iter().flatten();
        siennes.flat_map(|(cible, sources)| sources.iter().map(|s| (*cible, s.as_str())))
    }

    fn runs_de(&self, session: Uuid) -> impl Iterator<Item = (Uuid, &LienDeRun)> {
        let siens = self.runs.get(&session).into_iter().flatten();
        siens.map(|(run, lien)| (*run, lien))
    }

    /// `Err` when a link of this session could not be read.
    fn session_complete(&self, session: Uuid) -> Result<()> {
        complet(
            self.sessions_incompletes.get(&session),
            format_args!("la session {session}"),
        )
    }

    /// `Err` when it is linked to a session that could not be read.
    fn cible_complete(&self, cible: Cible) -> Result<()> {
        complet(self.cibles_incompletes.get(&cible), cible)
    }
}

fn complet(raisons: Option<&Vec<String>>, quoi: impl fmt::Display) -> Result<()> {
    if let Some(raisons) = raisons {
        bail!(
            "{quoi} : la base porte des liens que l'index n'a pas pu lire ({}) ; la réponse serait \
             partielle, elle est refusée",
            raisons.join(" ; ")
        );
    }
    Ok(())
}

// ============================================================================
// Writing a link
// ============================================================================

/// A link that is being written.
#[derive(Serialize, Deserialize)]
struct LienCommence {
    relation: String,
    vers: u64,
    proprietes: Vec<(String, String)>,
}

/// Draws the edge, or takes the one that is there, and gives it these properties.
fn tracer(
    w: &mut Ecriture<'_>,
    session: NodeId,
    vers: NodeId,
    relation: &str,
    existante: Option<EdgeId>,
    proprietes: Vec<(&str, String)>,
) -> Result<EdgeId> {
    w.verifier_vivants(&[session, vers], &format!("lien {relation}"))?;
    let commence = serde_json::to_string(&LienCommence {
        relation: relation.to_string(),
        vers: vers.as_u64(),
        proprietes: proprietes
            .iter()
            .map(|(cle, valeur)| (cle.to_string(), valeur.clone()))
            .collect(),
    })?;
    ecritures(w, |w| {
        w.etape()?;
        w.poser(session, COMMENCE, Value::from(commence));
        let arete = match existante {
            Some(arete) => arete,
            None => {
                w.etape()?;
                w.db.create_edge(session, vers, relation)
            }
        };
        for (cle, valeur) in proprietes {
            w.etape()?;
            w.poser_arete(arete, cle, Value::from(valeur));
        }
        w.etape()?;
        w.db.remove_node_property(session, COMMENCE);
        Ok(arete)
    })
}

/// At open, before the sessions are read: finishes the link that each of them says is under way.
pub(super) fn achever_les_liens(db: &ObrainDB, rapport: &mut RapportOuverture) {
    let store = db.store();
    for session in store.nodes_by_label("ChatSession") {
        let brut = db.get_node(session).and_then(|n| {
            let v = n.get_property(COMMENCE)?;
            v.as_str().map(str::to_string)
        });
        let Some(brut) = brut else {
            continue;
        };
        let Ok(lien) = serde_json::from_str::<LienCommence>(&brut) else {
            rapport.en_quarantaine.push(format!(
                "nœud ChatSession {session:?} : `{COMMENCE}` illisible, le lien commencé reste tel quel"
            ));
            continue;
        };
        let vers = NodeId::new(lien.vers);
        if db.get_node(vers).is_some() {
            let sienne = |(cible, arete): &(NodeId, EdgeId)| {
                *cible == vers
                    && db
                        .get_edge(*arete)
                        .is_some_and(|e| *e.edge_type == *lien.relation)
            };
            let sortantes = store.edges_from(session, Direction::Outgoing);
            let deja = sortantes.into_iter().find(sienne).map(|(_, arete)| arete);
            let arete = deja.unwrap_or_else(|| db.create_edge(session, vers, &lien.relation));
            for (cle, valeur) in lien.proprietes {
                // hors-poser: a word, an id or a date, which the WAL recovers
                db.set_edge_property(arete, &cle, Value::from(valeur));
            }
        }
        db.remove_node_property(session, COMMENCE);
        rapport.mises_a_jour_achevees += 1;
    }
}

impl ObrainGraphStore {
    pub(super) async fn associer(
        &self,
        session: Uuid,
        etiquette: &str,
        id: Uuid,
        source: &str,
    ) -> Result<bool> {
        let cible = match etiquette {
            "Task" => Cible::Tache(id),
            "Plan" => Cible::Plan(id),
            _ => bail!("Invalid entity_type for ASSOCIATED_WITH: {etiquette}"),
        };
        let source = source.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (de, vers) = {
                    let etat = w.index()?;
                    let de = etat.chat.session(session)?;
                    let (Some((_, de)), Some(vers)) = (de, cible.noeud(&etat)?) else {
                        return Ok(false);
                    };
                    let associees = etat.conversations.associees.get(&cible);
                    if associees.is_some_and(|s| s.contains(&session)) {
                        return Ok(true);
                    }
                    (de, vers)
                };
                let proprietes = vec![
                    ("source", source.clone()),
                    ("created_at", Utc::now().to_rfc3339()),
                ];
                tracer(w, de, vers, ASSOCIE, None, proprietes)?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.conversations.associer(session, cible, &source);
                Ok(true)
            },
        )
        .await
    }

    pub(super) async fn lier_au_run(
        &self,
        session: &str,
        run: Uuid,
        plan: Option<Uuid>,
        tache: Option<Uuid>,
    ) -> Result<bool> {
        let Ok(session) = session.parse::<Uuid>() else {
            return Ok(false);
        };
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (de, vers, existante) = {
                    let etat = w.index()?;
                    let (de, vers) = (etat.chat.session(session)?, etat.executions.run(run)?);
                    let (Some((_, de)), Some((_, vers))) = (de, vers) else {
                        return Ok(false);
                    };
                    let siens = etat.conversations.runs.get(&session);
                    let existante = siens.and_then(|m| m.get(&run)).map(|l| l.arete);
                    (de, vers, existante)
                };
                let vide = |id: Option<Uuid>| id.map(|id| id.to_string()).unwrap_or_default();
                let mut proprietes = vec![("plan_id", vide(plan)), ("task_id", vide(tache))];
                if existante.is_none() {
                    proprietes.push(("run_id", run.to_string()));
                    proprietes.push(("created_at", Utc::now().to_rfc3339()));
                }
                let arete = tracer(w, de, vers, DU_RUN, existante, proprietes)?;
                w.rendre_durable()?;
                let lien = LienDeRun { arete, plan, tache };
                let mut etat = w.index_mut()?;
                etat.conversations.lier_au_run(session, run, lien);
                Ok(true)
            },
        )
        .await
    }

    // ------------------------------------------------------------------
    // Reading the links
    // ------------------------------------------------------------------

    pub(super) fn liens_de_session(&self, session: Uuid) -> Result<LinkedSessionInfo> {
        self.lire(|db, etat| Ok(liens_de(db, etat, session)?.unwrap_or_default()))
    }

    /// One entry per session that exists.
    pub(super) fn liens_des_sessions(
        &self,
        sessions: &[Uuid],
    ) -> Result<HashMap<Uuid, LinkedSessionInfo>> {
        self.lire(|db, etat| {
            let mut tous = HashMap::new();
            for session in sessions {
                if let Some(liens) = liens_de(db, etat, *session)? {
                    tous.insert(*session, liens);
                }
            }
            Ok(tous)
        })
    }

    pub(super) fn sessions_de_la_tache(&self, tache: Uuid) -> Result<Vec<SessionWithLinks>> {
        self.lire(|_, etat| {
            let mut liees = BTreeSet::new();
            if etat.taches.tache(tache)?.is_some() {
                ajouter_les_sessions(etat, Cible::Tache(tache), &mut liees)?;
            }
            avec_leur_source(etat, liees)
        })
    }

    /// Those of its tasks included.
    pub(super) fn sessions_du_plan(&self, plan: Uuid) -> Result<Vec<SessionWithLinks>> {
        self.lire(|_, etat| {
            let mut liees = BTreeSet::new();
            if etat.plans.plan(plan)?.is_some() {
                ajouter_les_sessions(etat, Cible::Plan(plan), &mut liees)?;
                for tache in etat.taches.ids_du_plan(plan)? {
                    ajouter_les_sessions(etat, Cible::Tache(tache), &mut liees)?;
                }
            }
            avec_leur_source(etat, liees)
        })
    }

    pub(super) fn lignes_de_liens(&self, sessions: &[Uuid]) -> Result<Vec<SessionLinkRow>> {
        self.lire(|_, etat| lignes(etat, sessions))
    }

    pub(super) fn plan_de_la_tache(&self, tache: Uuid) -> Result<Option<Uuid>> {
        self.lire(|_, etat| Ok(etat.taches.tache(tache)?.map(|e| e.plan)))
    }

    /// The tasks of these plans, in the order of a plan's tasks whatever the plan, and the
    /// dependencies that have both ends in one of them.
    pub(super) fn graphe_des_plans(&self, plans: &[Uuid]) -> Result<PlansTaskGraph> {
        self.lire(|_, etat| {
            let mut graphe = PlansTaskGraph::default();
            for plan in plans {
                if etat.plans.plan(*plan)?.is_none() {
                    continue;
                }
                let ids: HashSet<Uuid> = etat.taches.ids_du_plan(*plan)?.collect();
                for e in ids.iter().filter_map(|id| etat.taches.taches.get(id)) {
                    let id = e.tache.id;
                    let internes = etat.taches.ids_des_dependances(id);
                    let internes = internes.filter(|d| ids.contains(d));
                    graphe.edges.extend(internes.map(|d| (id, d)));
                    graphe.tasks.push((*plan, e.tache.clone()));
                }
            }
            graphe
                .tasks
                .sort_by(|(_, a), (_, b)| task::ordre_du_plan(a, b));
            graphe.edges.sort_unstable();
            Ok(graphe)
        })
    }
}

/// What a session is linked to; `None` when there is no such session.
///
/// A task that the runner executed and that is associated too comes twice, with each source; the
/// plan of an associated task is said to come from the runner. Both are what the reference
/// answers.
fn liens_de(db: &ObrainDB, etat: &Etat, session: Uuid) -> Result<Option<LinkedSessionInfo>> {
    if etat.chat.session(session)?.is_none() {
        return Ok(None);
    }
    etat.conversations.session_complete(session)?;
    let mut executees: Vec<(&EntreeTache, &str)> = Vec::new();
    for id in etat.executions.taches_de_la_session(session) {
        executees.extend(etat.taches.tache(id)?.map(|e| (e, RUNNER)));
    }
    let mut associees: Vec<(&EntreeTache, &str)> = Vec::new();
    let mut directs: Vec<(&EntreePlan, &str)> = Vec::new();
    for (cible, source) in etat.conversations.associations_de(session) {
        match cible {
            Cible::Tache(id) => associees.extend(etat.taches.tache(id)?.map(|e| (e, source))),
            Cible::Plan(id) => directs.extend(etat.plans.plan(id)?.map(|e| (e, source))),
        }
    }
    let mut liens = LinkedSessionInfo::default();
    let mut plans: Vec<(&EntreePlan, &str)> = Vec::new();
    for mut taches in [executees, associees] {
        taches.sort_by_key(|(e, source)| (e.tache.created_at, e.tache.id, *source));
        let ids: BTreeSet<Uuid> = taches.iter().map(|(e, _)| e.plan).collect();
        let mut siens = Vec::new();
        for id in ids {
            siens.extend(etat.plans.plan(id)?.map(|e| (e, RUNNER)));
        }
        plans.extend(par_date(siens));
        let taches = taches.into_iter().map(|(e, source)| LinkedTaskInfo {
            id: e.tache.id,
            title: e.tache.title.clone().unwrap_or_default(),
            source: source.to_string(),
        });
        liens.linked_tasks.extend(taches);
    }
    plans.extend(par_date(directs));
    let mut rfcs = BTreeMap::new();
    for (e, _) in &plans {
        for rfc in etat.notes.rfcs_de(db, e.noeud)? {
            let cle = (rfc.created_at, rfc.id);
            rfcs.insert(cle, LinkedRfcInfo::of_note(rfc.id, &rfc.content));
        }
    }
    liens.linked_rfcs.extend(rfcs.into_values());
    let plans = plans.into_iter().map(|(e, source)| LinkedPlanInfo {
        id: e.plan.id,
        title: e.plan.title.clone(),
        source: source.to_string(),
    });
    liens.linked_plans.extend(plans);
    Ok(Some(liens))
}

fn par_date<'a>(mut plans: Vec<(&'a EntreePlan, &'a str)>) -> Vec<(&'a EntreePlan, &'a str)> {
    plans.sort_by_key(|(e, source)| (e.plan.created_at, e.plan.id, *source));
    plans
}

/// The sessions linked to this task or plan, each with where its link comes from.
fn ajouter_les_sessions<'a>(
    etat: &'a Etat,
    cible: Cible,
    liees: &mut BTreeSet<(Uuid, &'a str)>,
) -> Result<()> {
    let idx = &etat.conversations;
    idx.cible_complete(cible)?;
    if let Cible::Tache(id) = cible {
        let executantes = etat.executions.sessions_de_la_tache(id);
        liees.extend(executantes.map(|s| (s, RUNNER)));
    }
    for session in idx.associees.get(&cible).into_iter().flatten() {
        let sources = idx.associations.get(session).and_then(|m| m.get(&cible));
        let sources = sources.into_iter().flatten();
        liees.extend(sources.map(|source| (*session, source.as_str())));
    }
    Ok(())
}

/// These sessions, the last created first; one that no longer exists is left out, as by the
/// reference.
fn avec_leur_source(etat: &Etat, liees: BTreeSet<(Uuid, &str)>) -> Result<Vec<SessionWithLinks>> {
    let mut sessions = Vec::new();
    for (id, source) in liees {
        sessions.extend(etat.chat.session(id)?.map(|(s, _)| SessionWithLinks {
            session: s.clone(),
            links: LinkedSessionInfo::default(),
            source: source.to_string(),
        }));
    }
    let cle = |s: &SessionWithLinks| (s.session.created_at, s.session.id);
    sessions.sort_by(|a, b| cle(b).cmp(&cle(a)).then_with(|| a.source.cmp(&b.source)));
    Ok(sessions)
}

/// One row per stored relation: the four branches of the reference, in its order.
fn lignes(etat: &Etat, sessions: &[Uuid]) -> Result<Vec<SessionLinkRow>> {
    let idx = &etat.conversations;
    let (mut vues, mut connues) = (HashSet::new(), Vec::new());
    for session in sessions.iter().filter(|s| vues.insert(**s)) {
        if etat.chat.session(*session)?.is_some() {
            idx.session_complete(*session)?;
            connues.push(*session);
        }
    }
    let ligne = |session_id: Uuid, kind: SessionLinkKind| SessionLinkRow {
        session_id,
        kind,
        run_id: None,
        task_id: None,
        plan_id: None,
        thread_plan_id: None,
    };
    let mut lignes = Vec::new();
    for session in &connues {
        for (run, lien) in idx.runs_de(*session) {
            let du_run = etat.executions.run(run)?.map(|(plan, _)| plan);
            let plan = lien.plan.or(du_run);
            lignes.push(SessionLinkRow {
                run_id: Some(run),
                task_id: lien.tache,
                plan_id: plan,
                thread_plan_id: plan,
                ..ligne(*session, SessionLinkKind::RunRelation)
            });
        }
    }
    let associations = |session: Uuid| -> BTreeSet<Cible> {
        idx.associations_de(session).map(|(c, _)| c).collect()
    };
    for session in &connues {
        for cible in associations(*session) {
            if let Cible::Tache(id) = cible {
                lignes.push(SessionLinkRow {
                    task_id: Some(id),
                    thread_plan_id: etat.taches.tache(id)?.map(|e| e.plan),
                    ..ligne(*session, SessionLinkKind::TaskAssociation)
                });
            }
        }
    }
    for session in &connues {
        for cible in associations(*session) {
            if let Cible::Plan(id) = cible {
                lignes.push(SessionLinkRow {
                    plan_id: Some(id),
                    thread_plan_id: Some(id),
                    ..ligne(*session, SessionLinkKind::PlanAssociation)
                });
            }
        }
    }
    for session in &connues {
        let Some((parent, run, tache)) = etat.chat.origine(*session) else {
            continue;
        };
        for plan in plans_de_l_origine(etat, parent, run)? {
            lignes.push(SessionLinkRow {
                run_id: run,
                task_id: tache,
                plan_id: plan,
                thread_plan_id: plan,
                ..ligne(*session, SessionLinkKind::SpawnedByRelation)
            });
        }
    }
    Ok(lignes)
}

/// The plan of the run that a `SPAWNED_BY` edge names, else those of the runs of the parent, else
/// those the parent is associated with; one `None` when there is none of these.
fn plans_de_l_origine(
    etat: &Etat,
    parent: Uuid,
    run: Option<Uuid>,
) -> Result<BTreeSet<Option<Uuid>>> {
    if let Some(run) = run {
        if let Some((plan, _)) = etat.executions.run(run)? {
            return Ok(BTreeSet::from([Some(plan)]));
        }
    }
    let idx = &etat.conversations;
    idx.session_complete(parent)?;
    let mut plans = BTreeSet::new();
    for (run, _) in idx.runs_de(parent) {
        plans.extend(etat.executions.run(run)?.map(|(plan, _)| Some(plan)));
    }
    if plans.is_empty() {
        plans.extend(idx.associations_de(parent).filter_map(|(c, _)| match c {
            Cible::Plan(id) => Some(Some(id)),
            Cible::Tache(_) => None,
        }));
    }
    if plans.is_empty() {
        plans.insert(None);
    }
    Ok(plans)
}
